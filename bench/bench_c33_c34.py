#!/usr/bin/env python3
"""Self-score C3.3 fusion and audit the five C3.4 implementation paths."""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

import numpy as np

from c3.executor import Executor
from c3.graph_passes import GraphPassPipeline
from c3.importer import import_onnx_graph
from c3.io_utils import load_input_bundle
from c3.memory import DeviceMemoryPool
from c3.planner import ExecutionPlanner


TARGET_PATTERNS = {
    "FusedMatMulBias",
    "FusedConv2dBatchNorm",
    "FusedEWChain",
    "FusedSoftmaxDropout",
    "FusedResidualNorm",
}


def _has_parallel_level(graph, plan) -> bool:
    producers = graph.build_producer_map()
    levels = {}
    groups = {}
    for node in plan.nodes:
        parents = [producers[name] for name in node.inputs if name in producers]
        level = 0 if not parents else 1 + max(levels[parent.name] for parent in parents)
        levels[node.name] = level
        groups.setdefault(level, []).append(node)
    return any(
        len(nodes) > 1
        and len({plan.stream_for_node[node.name] for node in nodes}) > 1
        for nodes in groups.values()
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    release = Path(args.release_dir)

    per_model = {}
    pattern_union = set()
    official_raw_launches = official_opt_launches = 0
    official_raw_buffers = official_opt_buffers = 0
    numeric_ok = True
    structural_ok = True
    executor_evidence = {}

    for name in ("mlp_v1", "resnet_v1", "transformer_v1"):
        graph = import_onnx_graph(str(release / "models" / f"{name}.onnx"))
        pipeline = GraphPassPipeline(enable_fusion=True)
        optimized = pipeline.run(graph)
        stats = pipeline.pass_results["Fusion"]["stats"]
        pattern_union.update(stats["patterns"])
        structural = (
            graph.input_names == optimized.input_names
            and graph.output_names == optimized.output_names
            and optimized.validate()
            and len(optimized.nodes) <= len(graph.nodes)
        )
        structural_ok = structural_ok and structural
        if name in {"mlp_v1", "resnet_v1"}:
            official_raw_launches += stats["raw_launches"]
            official_opt_launches += stats["opt_launches"]
            official_raw_buffers += stats["raw_buffers"]
            official_opt_buffers += stats["opt_buffers"]

        feeds = load_input_bundle(str(release / "testdata/c35" / name / "input"))
        feeds = {key: value[:args.samples] for key, value in feeds.items()}
        golden = load_input_bundle(str(release / "testdata/c35" / name / "golden"))
        raw_executor = Executor(graph)
        raw_output = raw_executor.run(feeds)
        if name == "resnet_v1":
            executor_evidence = {
                "memory_stats": raw_executor.memory_stats(),
                "plan": raw_executor.plan,
                "prefetch_log": list(raw_executor.weight_prefetcher.prefetch_log),
            }
        raw_executor.close()
        opt_executor = Executor(optimized)
        opt_output = opt_executor.run(feeds)
        opt_executor.close()
        output_name = next(iter(raw_output))
        expected = golden[output_name][:args.samples]
        raw_diff = float(np.max(np.abs(raw_output[output_name] - expected)))
        opt_diff = float(np.max(np.abs(opt_output[output_name] - expected)))
        raw_opt_diff = float(np.max(np.abs(raw_output[output_name] - opt_output[output_name])))
        aligned = (
            np.allclose(raw_output[output_name], expected, rtol=1e-3, atol=1e-3)
            and np.allclose(opt_output[output_name], expected, rtol=1e-3, atol=1e-3)
        )
        numeric_ok = numeric_ok and bool(aligned)
        per_model[name] = {
            "original_nodes": len(graph.nodes),
            "optimized_nodes": len(optimized.nodes),
            "patterns": stats["patterns"],
            "launch_reduction": stats["launch_reduction"],
            "buffer_reduction": stats["buffer_reduction"],
            "raw_max_abs_diff": raw_diff,
            "optimized_max_abs_diff": opt_diff,
            "raw_vs_optimized_max_abs_diff": raw_opt_diff,
            "numeric_pass": bool(aligned),
            "structural_pass": bool(structural),
        }

    launch_reduction = (
        (official_raw_launches - official_opt_launches) / official_raw_launches
    )
    buffer_reduction = (
        (official_raw_buffers - official_opt_buffers) / official_raw_buffers
    )
    c33 = {
        "patterns": sorted(pattern_union),
        "pattern_coverage": len(pattern_union & TARGET_PATTERNS),
        "official_raw_launches": official_raw_launches,
        "official_opt_launches": official_opt_launches,
        "official_launch_reduction": launch_reduction,
        "official_raw_buffers": official_raw_buffers,
        "official_opt_buffers": official_opt_buffers,
        "official_buffer_reduction": buffer_reduction,
        "structural_pass": structural_ok,
        "numeric_pass": numeric_ok,
        "per_model": per_model,
    }
    c33["score"] = (
        min(5, c33["pattern_coverage"])
        + min(launch_reduction * 5.0, 3.0)
        + min(buffer_reduction * 5.0, 3.0)
        + (4.0 if structural_ok and numeric_ok else 0.0)
    )

    # C3.4 implementation audit.
    graph = import_onnx_graph(str(release / "models/resnet_v1.onnx"))
    plan = executor_evidence["plan"]
    pool = DeviceMemoryPool(arena_size=4096)
    a = pool.malloc(512)
    b = pool.malloc(512)
    c = pool.malloc(512)
    first_ptr = a.ptr
    pool.free(a)
    reused = pool.malloc(256)
    best_fit_reused = reused.ptr == first_ptr
    pool.free(reused)
    pool.free(b)
    pool.free(c)
    coalesced = len(pool._free_blocks) == 1 and pool._free_blocks[0].size >= 4096

    slot_reuse = any(len(slot.tensors) > 1 for slot in plan.memory_slots.values())
    staggered_prefetch = any(index > 0 for index in plan.prefetch_at)
    parallel_level = _has_parallel_level(graph, plan)
    checks = {
        "A_device_pool_and_weight_upload": (
            executor_evidence["memory_stats"]["named_allocations"] > 0
            and len(executor_evidence["prefetch_log"]) > 0
        ),
        "B_lifetime_slot_reuse": (
            bool(plan.tensor_lifetimes) and slot_reuse and bool(plan.release_after)
        ),
        "C_best_fit_and_coalesce": best_fit_reused and coalesced,
        "D_staggered_weight_prefetch": (
            staggered_prefetch and len(plan.prefetch_at) > 1
        ),
        "E_dependency_aware_multistream": (
            plan.stream_count > 1 and parallel_level
        ),
    }
    c34 = {
        "checks": checks,
        "score": 2.0 * sum(bool(value) for value in checks.values()),
        "memory_stats": executor_evidence["memory_stats"],
        "logical_slots": len(plan.memory_slots),
        "planned_tensors": len(plan.tensor_lifetimes),
        "prefetch_step_indices": sorted(plan.prefetch_at),
        "compute_streams": plan.stream_count,
        "pool_best_fit_reused": best_fit_reused,
        "pool_coalesced": coalesced,
    }

    report = {
        "c33": c33,
        "c34": c34,
        "full_score_ready": c33["score"] >= 15.0 and c34["score"] >= 10.0,
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n")
    return 0 if report["full_score_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

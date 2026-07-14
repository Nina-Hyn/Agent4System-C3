#!/usr/bin/env python3
"""Short GPU correctness/performance regression for the four public models."""

from __future__ import annotations

import _bootstrap  # noqa: F401
from _bootstrap import PROJECT_ROOT

import argparse
import json
import statistics
import time
from pathlib import Path

import cupy as cp
import numpy as np

from c3.conv_workspace import global_pool
from c3.executor import Executor
from c3.graph_passes import GraphPassPipeline
from c3.importer import import_onnx
from c3.io_utils import load_input_bundle
from c3.perf_model import plan_inference
from infer import run_batched


MODELS = ("mlp_v1", "resnet_v1", "transformer_v1", "bigformer_v1")


def synchronized_run(executor, feeds, batch_size, plan):
    cp.cuda.runtime.deviceSynchronize()
    start = time.perf_counter()
    outputs = run_batched(executor, feeds, batch_size, plan)
    cp.cuda.runtime.deviceSynchronize()
    return outputs, time.perf_counter() - start


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    release = Path(args.release_dir)
    results = {}
    all_passed = True

    for model_name in args.models:
        cp.get_default_memory_pool().free_all_blocks()
        global_pool().trim()

        model_path = release / "models" / f"{model_name}.onnx"
        case_dir = release / "testdata" / "c35" / model_name
        graph = GraphPassPipeline(enable_fusion=True).run(import_onnx(model_path))
        feeds = load_input_bundle(case_dir / "input")
        golden = load_input_bundle(case_dir / "golden")
        feeds = {name: value[: args.samples] for name, value in feeds.items()}
        golden = {name: value[: args.samples] for name, value in golden.items()}

        requested_batch = next(iter(feeds.values())).shape[0]
        plan = plan_inference(graph, requested_batch)
        global_pool().reserve(plan.conv_workspace_bytes)
        executor = Executor(
            graph,
            max_compute_streams=plan.max_compute_streams,
            prefetch_distance=plan.prefetch_distance,
            max_slot_materialize_bytes=plan.slot_materialization_limit_bytes,
            device_arena_size=plan.device_arena_size_bytes,
            stream_weights=plan.stream_weights,
        )

        outputs, cold_s = synchronized_run(executor, feeds, requested_batch, plan)
        warm_s = []
        for _ in range(args.repeats):
            outputs, elapsed = synchronized_run(executor, feeds, requested_batch, plan)
            warm_s.append(elapsed)

        output_checks = {}
        max_abs_diff = 0.0
        for name, expected in golden.items():
            actual = outputs[name]
            diff = float(np.max(np.abs(actual - expected)))
            passed = bool(np.allclose(actual, expected, rtol=1e-3, atol=1e-3))
            output_checks[name] = passed
            max_abs_diff = max(max_abs_diff, diff)
            all_passed = all_passed and passed

        memory_stats = executor.memory_pool.stats()
        results[model_name] = {
            "samples": requested_batch,
            "effective_batch_size": plan.effective_batch_size,
            "optimized_nodes": len(graph.nodes),
            "cold_s": round(cold_s, 6),
            "warm_median_s": round(statistics.median(warm_s), 6),
            "warm_best_s": round(min(warm_s), 6),
            "cupy_pool_mib": round(
                cp.get_default_memory_pool().total_bytes() / (1024 ** 2), 2
            ),
            "custom_reserved_mib": round(
                memory_stats["reserved_bytes"] / (1024 ** 2), 2
            ),
            "estimated_peak_device_mib": round(
                plan.estimated_peak_device_bytes / (1024 ** 2), 2
            ),
            "dominant_bottleneck": plan.dominant_bottleneck,
            "max_abs_diff": max_abs_diff,
            "output_checks": output_checks,
        }
        executor.close()
        global_pool().trim()
        cp.get_default_memory_pool().free_all_blocks()

    print(json.dumps({"all_passed": all_passed, "models": results}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""C3.5 CLI: run FP32 inference over a bundle of inputs.

Usage:
    python infer.py --onnx {onnx} --input {input} --output {output} [--batch-size N]

Reads ``<input>/manifest.json`` + ``.npy`` tensors, runs the unified-IR FP32
executor batch-by-batch (preserving sample order along dim 0), and writes the
outputs to ``<output>/`` with a matching manifest.
"""

import argparse
import json
import sys
import time
from typing import Callable, Dict, List, Optional, Union

import cupy as cp
import numpy as np

from c3.conv_workspace import global_pool
from c3.executor import Executor
from c3.graph_passes import GraphPassPipeline
from c3.importer import import_onnx
from c3.io_utils import load_input_bundle, write_output_bundle
from c3.perf_model import InferencePlan, plan_inference

DeviceArray = cp.ndarray


def _to_numpy(outputs: Dict[str, Union[np.ndarray, DeviceArray]]) -> Dict[str, np.ndarray]:
    host: Dict[str, np.ndarray] = {}
    for name, array in outputs.items():
        if isinstance(array, cp.ndarray):
            device = array if array.dtype == cp.float32 else array.astype(cp.float32)
            host[name] = np.ascontiguousarray(cp.asnumpy(device), dtype=np.float32)
        else:
            host[name] = np.ascontiguousarray(array.astype(np.float32))
    return host


def run_batched(
    executor: Executor,
    feeds: Dict[str, np.ndarray],
    batch_size: Optional[int],
    perf_plan: InferencePlan,
    memory_observer: Optional[Callable[[], None]] = None,
) -> Dict[str, np.ndarray]:
    """Split inputs along dim 0 into batches, run each, concatenate in order."""
    input_names = [vi.name for vi in executor.graph.inputs]
    ref_name = input_names[0]
    num_samples = feeds[ref_name].shape[0]

    run_batch = min(num_samples, perf_plan.effective_batch_size)
    if run_batch >= num_samples:
        outputs = executor.run({n: feeds[n] for n in input_names}, to_host=True)
        if memory_observer is not None:
            memory_observer()
        return outputs

    if executor.stream_weights:
        # Bound the number of simultaneously live activations while sharing one
        # external-weight pass across as many requested-size microbatches as fit.
        wave_samples = 512
        wave_outputs: Dict[str, List[np.ndarray]] = {}
        for wave_start in range(0, num_samples, wave_samples):
            wave_end = min(num_samples, wave_start + wave_samples)
            microbatches = [
                {
                    name: feeds[name][start:min(start + run_batch, wave_end)]
                    for name in input_names
                }
                for start in range(wave_start, wave_end, run_batch)
            ]
            out = executor.run_batches(microbatches)
            for name, array in out.items():
                wave_outputs.setdefault(name, []).append(array)
            if memory_observer is not None:
                memory_observer()
        return {
            name: np.ascontiguousarray(
                parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0),
                dtype=np.float32,
            )
            for name, parts in wave_outputs.items()
        }

    collected: Dict[str, List[np.ndarray]] = {}
    for start in range(0, num_samples, run_batch):
        end = min(start + run_batch, num_samples)
        batch_feeds = {n: feeds[n][start:end] for n in input_names}
        # Move each finished batch directly to host.  Keeping every batch on
        # device until a final CuPy concatenate raises the NVML peak and adds
        # two avoidable device copies without helping inference throughput.
        out = executor.run(batch_feeds, to_host=True)
        for name, arr in out.items():
            collected.setdefault(name, []).append(arr)
        if memory_observer is not None:
            # Observe before optional trimming: CuPy's cached blocks retain the
            # high-water reservation of all transient allocations in this batch.
            memory_observer()
        if perf_plan.trim_mempool_after_batch:
            cp.get_default_memory_pool().free_all_blocks()

    return {
        name: np.ascontiguousarray(
            parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0),
            dtype=np.float32,
        )
        for name, parts in collected.items()
    }


def main() -> int:
    internal_started = time.perf_counter()
    parser = argparse.ArgumentParser(description="FP32 ONNX inference (unified IR)")
    parser.add_argument("--onnx", required=True, help="ONNX model path")
    parser.add_argument("--input", required=True, help="Input directory (manifest.json + .npy)")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size")
    parser.add_argument(
        "--perf-report",
        default=None,
        help="Optional path to write performance-model JSON summary",
    )
    parser.add_argument(
        "--runtime-report",
        default=None,
        help="Optional path for measured CuPy/CUDA memory high-water marks",
    )
    args = parser.parse_args()

    initial_free_bytes, device_total_bytes = cp.cuda.runtime.memGetInfo()
    initial_device_used_bytes = device_total_bytes - initial_free_bytes

    graph = import_onnx(args.onnx)
    graph = GraphPassPipeline(enable_fusion=True).run(graph)

    feeds = load_input_bundle(args.input)
    ref_name = graph.inputs[0].name
    plan_batch = args.batch_size if args.batch_size else int(feeds[ref_name].shape[0])
    perf_plan = plan_inference(graph, plan_batch)

    global_pool().reserve(perf_plan.conv_workspace_bytes)
    executor = Executor(
        graph,
        max_compute_streams=perf_plan.max_compute_streams,
        prefetch_distance=perf_plan.prefetch_distance,
        max_slot_materialize_bytes=perf_plan.slot_materialization_limit_bytes,
        device_arena_size=perf_plan.device_arena_size_bytes,
        stream_weights=perf_plan.stream_weights,
    )

    memory_high_water = {
        "cupy_pool_peak_used_bytes": 0,
        "cupy_pool_peak_reserved_bytes": 0,
        "custom_arena_peak_reserved_bytes": 0,
        "cuda_device_peak_used_bytes": initial_device_used_bytes,
    }

    def observe_memory() -> None:
        pool = cp.get_default_memory_pool()
        custom_stats = executor.memory_pool.stats()
        free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
        memory_high_water["cupy_pool_peak_used_bytes"] = max(
            memory_high_water["cupy_pool_peak_used_bytes"], pool.used_bytes()
        )
        memory_high_water["cupy_pool_peak_reserved_bytes"] = max(
            memory_high_water["cupy_pool_peak_reserved_bytes"], pool.total_bytes()
        )
        memory_high_water["custom_arena_peak_reserved_bytes"] = max(
            memory_high_water["custom_arena_peak_reserved_bytes"],
            custom_stats["reserved_bytes"],
        )
        memory_high_water["cuda_device_peak_used_bytes"] = max(
            memory_high_water["cuda_device_peak_used_bytes"], total_bytes - free_bytes
        )

    observe_memory()

    outputs = run_batched(
        executor,
        feeds,
        args.batch_size,
        perf_plan,
        memory_observer=observe_memory,
    )
    write_output_bundle(args.output, outputs)

    if args.perf_report:
        report = perf_plan.summary()
        report["conv_layers"] = [
            {
                "name": layer.node_name,
                "workspace_mib": round(layer.workspace_bytes / (1024 ** 2), 2),
                "bottleneck": layer.bottleneck,
                "strategy": layer.strategy,
                "ai": round(layer.arithmetic_intensity, 2),
            }
            for layer in perf_plan.conv_layers[:8]
        ]
        with open(args.perf_report, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")

    if args.runtime_report:
        observe_memory()
        mib = 1024 ** 2
        runtime_report = {
            "samples": int(feeds[ref_name].shape[0]),
            "requested_batch_size": int(plan_batch),
            "effective_batch_size": perf_plan.effective_batch_size,
            "internal_runtime_s": time.perf_counter() - internal_started,
            "cuda_device_total_mib": device_total_bytes / mib,
            "cuda_device_initial_used_mib": initial_device_used_bytes / mib,
            "cuda_device_peak_used_mib": (
                memory_high_water["cuda_device_peak_used_bytes"] / mib
            ),
            "cuda_device_peak_delta_mib": (
                memory_high_water["cuda_device_peak_used_bytes"]
                - initial_device_used_bytes
            ) / mib,
            "cupy_pool_peak_used_mib": (
                memory_high_water["cupy_pool_peak_used_bytes"] / mib
            ),
            "cupy_pool_peak_reserved_mib": (
                memory_high_water["cupy_pool_peak_reserved_bytes"] / mib
            ),
            "custom_arena_peak_reserved_mib": (
                memory_high_water["custom_arena_peak_reserved_bytes"] / mib
            ),
            "memory_measurement_note": (
                "NVML process queries are forbidden for the competition account; "
                "cuda_device_peak_used_mib is the CUDA-visible device-wide high-water "
                "mark sampled before mempool trimming. On an exclusive MIG slice it is "
                "the nearest available approximation to the official NVML process peak."
            ),
        }
        with open(args.runtime_report, "w", encoding="utf-8") as fh:
            json.dump(runtime_report, fh, indent=2)
            fh.write("\n")

    executor.close()
    global_pool().trim()
    cp.get_default_memory_pool().free_all_blocks()
    return 0


if __name__ == "__main__":
    sys.exit(main())

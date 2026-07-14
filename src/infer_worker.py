#!/usr/bin/env python3
"""Persistent stdin/stdout worker for the official C3.5 protocol."""

from __future__ import annotations

import json
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cupy as cp
import numpy as np

from c3.conv_workspace import global_pool
from c3.executor import Executor
from c3.graph_passes import GraphPassPipeline
from c3.importer import import_onnx
from c3.io_utils import load_input_bundle, write_output_bundle
from c3.perf_model import InferencePlan, plan_inference
from c3.inference import run_batched


@dataclass
class CachedModel:
    key: Tuple[str, int]
    executor: Executor
    plan: InferencePlan

    def close(self) -> None:
        self.executor.close()


class InferenceWorker:
    """Keep framework/CUDA initialization and the current parsed graph warm."""

    def __init__(self) -> None:
        cp.cuda.Device(0).use()
        # Force CUDA context creation before READY; protocol excludes this cost.
        cp.cuda.runtime.memGetInfo()
        self.cached: Optional[CachedModel] = None

    def _load_model(self, onnx_path: str, batch_size: int) -> CachedModel:
        key = (str(Path(onnx_path).resolve()), int(batch_size))
        if self.cached is not None and self.cached.key == key:
            return self.cached

        if self.cached is not None:
            self.cached.close()
            self.cached = None
            global_pool().trim()
            cp.get_default_memory_pool().free_all_blocks()

        graph = GraphPassPipeline(enable_fusion=True).run(import_onnx(key[0]))
        plan = plan_inference(graph, batch_size)
        global_pool().reserve(plan.conv_workspace_bytes)
        executor = Executor(
            graph,
            max_compute_streams=plan.max_compute_streams,
            prefetch_distance=plan.prefetch_distance,
            max_slot_materialize_bytes=plan.slot_materialization_limit_bytes,
            device_arena_size=plan.device_arena_size_bytes,
            stream_weights=plan.stream_weights,
        )
        self.cached = CachedModel(key=key, executor=executor, plan=plan)
        return self.cached

    def run_task(self, task: Dict[str, object]) -> int:
        onnx_path = str(task["onnx"])
        input_dir = str(task["input"])
        output_dir = str(task["output"])
        batch_size = max(1, int(task.get("batch_size", 256)))
        cached = self._load_model(onnx_path, batch_size)

        # mmap avoids re-reading/copying the full 122 MiB ResNet input file on
        # every protocol repetition; batch slices are copied directly to CUDA.
        feeds = load_input_bundle(input_dir, mmap_mode="r")
        outputs = run_batched(cached.executor, feeds, batch_size, cached.plan)
        write_output_bundle(output_dir, outputs)
        return int(next(iter(feeds.values())).shape[0])

    def close(self) -> None:
        if self.cached is not None:
            self.cached.close()
            self.cached = None
        global_pool().trim()
        cp.get_default_memory_pool().free_all_blocks()


def _reply(payload: object) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    worker = InferenceWorker()
    sys.stdout.write("READY\n")
    sys.stdout.flush()

    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                task = json.loads(line)
                if task.get("cmd") == "exit":
                    worker.close()
                    return 0
                missing = [
                    name for name in ("onnx", "input", "output")
                    if name not in task
                ]
                if missing:
                    raise ValueError(f"missing task field(s): {', '.join(missing)}")
                samples = worker.run_task(task)
                _reply({"status": "ok", "samples": samples})
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                _reply({"status": "error", "error": str(exc)})
    finally:
        worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

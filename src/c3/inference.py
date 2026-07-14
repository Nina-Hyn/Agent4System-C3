"""Batched GPU inference helpers for the C3.5 worker."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import cupy as cp
import numpy as np

from .executor import Executor
from .perf_model import InferencePlan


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
        out = executor.run(batch_feeds, to_host=True)
        for name, arr in out.items():
            collected.setdefault(name, []).append(arr)
        if memory_observer is not None:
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

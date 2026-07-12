#!/usr/bin/env python3
"""C3.5 CLI: run FP32 inference over a bundle of inputs.

Usage:
    python infer.py --onnx {onnx} --input {input} --output {output} [--batch-size N]

Reads ``<input>/manifest.json`` + ``.npy`` tensors, runs the unified-IR FP32
executor batch-by-batch (preserving sample order along dim 0), and writes the
outputs to ``<output>/`` with a matching manifest.
"""

import argparse
import sys
from typing import Dict, List

import numpy as np

from c3.executor import Executor
from c3.importer import import_onnx
from c3.io_utils import load_input_bundle, write_output_bundle


def run_batched(
    executor: Executor,
    feeds: Dict[str, np.ndarray],
    batch_size: int,
) -> Dict[str, np.ndarray]:
    """Split inputs along dim 0 into batches, run each, concatenate in order."""
    input_names = [vi.name for vi in executor.graph.inputs]
    # Number of samples = dim 0 of the (first) real graph input.
    ref_name = input_names[0]
    num_samples = feeds[ref_name].shape[0]

    if batch_size is None or batch_size <= 0 or batch_size >= num_samples:
        return executor.run({n: feeds[n] for n in input_names})

    collected: Dict[str, List[np.ndarray]] = {}
    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        batch_feeds = {n: feeds[n][start:end] for n in input_names}
        out = executor.run(batch_feeds)
        for name, arr in out.items():
            collected.setdefault(name, []).append(arr)

    return {name: np.concatenate(parts, axis=0) for name, parts in collected.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="FP32 ONNX inference (unified IR)")
    parser.add_argument("--onnx", required=True, help="ONNX model path")
    parser.add_argument("--input", required=True, help="Input directory (manifest.json + .npy)")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size")
    args = parser.parse_args()

    graph = import_onnx(args.onnx)
    executor = Executor(graph)

    feeds = load_input_bundle(args.input)
    outputs = run_batched(executor, feeds, args.batch_size)
    write_output_bundle(args.output, outputs)
    return 0


if __name__ == "__main__":
    sys.exit(main())

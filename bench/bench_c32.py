#!/usr/bin/env python3
"""Self-score the observable C3.2 contract on the public models."""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

from c3.importer import import_onnx_graph
from c3.strategy import SchedulingStrategy


SENSITIVE = {
    "Softmax", "LayerNorm", "LayerNormalization", "BatchNorm",
    "BatchNormalization", "ReduceMax", "ReduceSum", "ReduceMean",
}
COMPUTE = {"MatMul", "Linear", "Gemm", "Conv", "Conv2d"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    strategy = SchedulingStrategy()
    records = []
    model_names = ("mlp_v1.onnx", "resnet_v1.onnx", "transformer_v1.onnx")
    for model_name in model_names:
        path = Path(args.models_dir) / model_name
        if not path.exists():
            continue
        graph = import_onnx_graph(str(path))
        for node in graph.nodes:
            precision = strategy.select_precision(node, graph)
            refs = strategy.decompose(node, graph, precision)
            tuning = [strategy.tune_kernel(ref, precision, 4096) for ref in refs]
            records.append({
                "model": model_name,
                "node": node.name,
                "op": node.op_type,
                "precision": precision.precision,
                "kernels": [ref.name for ref in refs],
                "has_intermediate": any(
                    bool(set(ref.outputs) - set(node.outputs)) for ref in refs
                ),
                "tuning_valid": all(
                    0 < item.block_x <= strategy.hardware.max_threads_per_block
                    and item.grid_x > 0
                    and (item.smem_bytes == -1 or item.smem_bytes <= strategy.hardware.smem_bytes)
                    for item in tuning
                ),
            })

    precisions = sorted({record["precision"] for record in records})
    sensitive = [record for record in records if record["op"] in SENSITIVE]
    compute = [record for record in records if record["op"] in COMPUTE]
    conv_kernels = {
        "winograd" if any(name.startswith("winograd_forward") for name in record["kernels"])
        else "im2col" if any(name.startswith("im2col") for name in record["kernels"])
        else "other"
        for record in records if record["op"] in {"Conv", "Conv2d"}
    }
    matmul_variants = sorted({
        name for record in records for name in record["kernels"]
        if name in {"matmul_f32", "matmul_f16", "matmul_f8", "matmul_f4"}
    })

    summary = {
        "nodes": len(records),
        "sequence_coverage": sum(bool(r["kernels"]) for r in records) / len(records),
        "intermediate_coverage": sum(r["has_intermediate"] for r in records) / len(records),
        "tuning_validity": sum(r["tuning_valid"] for r in records) / len(records),
        "precision_kinds": precisions,
        "sensitive_fp32_ratio": (
            sum(r["precision"] == "fp32" for r in sensitive) / len(sensitive)
            if sensitive else 1.0
        ),
        "compute_supported_ratio": (
            sum(r["precision"] in strategy.hardware.supported_precisions() for r in compute)
            / len(compute) if compute else 1.0
        ),
        "matmul_variants": matmul_variants,
        "conv_strategies": sorted(conv_kernels),
        "full_fp32_mode": all(
            SchedulingStrategy(mode="full_fp32").select_precision(
                node,
                import_onnx_graph(str(Path(args.models_dir) / "mlp_v1.onnx")),
            ).precision == "fp32"
            for node in import_onnx_graph(
                str(Path(args.models_dir) / "mlp_v1.onnx")
            ).nodes
        ),
    }
    summary["c32_full_score_ready"] = (
        summary["sequence_coverage"] == 1.0
        and summary["intermediate_coverage"] == 1.0
        and summary["tuning_validity"] == 1.0
        and set(summary["precision_kinds"]) == {"fp32", "fp16", "fp8", "fp4"}
        and set(summary["matmul_variants"]) == {
            "matmul_f32", "matmul_f16", "matmul_f8", "matmul_f4"
        }
        and {"im2col", "winograd"}.issubset(summary["conv_strategies"])
        and summary["sensitive_fp32_ratio"] == 1.0
        and summary["compute_supported_ratio"] == 1.0
    )
    print(json.dumps(summary, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if summary["c32_full_score_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Print C3 performance-model analysis for the four release models."""

from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

from c3.graph_passes import GraphPassPipeline
from c3.importer import import_onnx
from c3.perf_model import get_model, plan_inference


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    release = Path(args.release_dir)
    model = get_model()

    report = {
        "runtime_gpu": {
            "name": model.gpu.name,
            "probed": model.gpu.probed,
            "total_mem_gib": round(model.gpu.total_mem_bytes / (1024 ** 3), 2),
            "fp32_tflops_est": round(model.gpu.fp32_tflops, 1),
            "mem_bandwidth_gbps_est": round(model.gpu.mem_bandwidth_gbps, 1),
        },
        "aec_contract": {
            "name": model.aec.name,
            "max_threads_per_block": model.aec.max_threads_per_block,
            "smem_kib": model.aec.smem_bytes // 1024,
            "supports_winograd": model.aec.supports_winograd,
            "supports_im2col": model.aec.supports_im2col,
        },
        "models": {},
    }

    for name in ("mlp_v1", "resnet_v1", "transformer_v1", "bigformer_v1"):
        graph = import_onnx(str(release / "models" / f"{name}.onnx"))
        graph = GraphPassPipeline(enable_fusion=True).run(graph)
        plan = plan_inference(graph, args.batch_size)
        entry = plan.summary()
        entry["top_conv_layers"] = [
            {
                "name": layer.node_name,
                "workspace_mib": round(layer.workspace_bytes / (1024 ** 2), 1),
                "bottleneck": layer.bottleneck,
                "strategy": layer.strategy,
                "ai": round(layer.arithmetic_intensity, 2),
            }
            for layer in plan.conv_layers[:5]
        ]
        report["models"][name] = entry

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

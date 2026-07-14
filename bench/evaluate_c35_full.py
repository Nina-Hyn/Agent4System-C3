#!/usr/bin/env python3
"""Run one fresh-process diagnostic pass over all four public C3.5 models.

For the official persistent-worker 2-warmup/5-timed protocol, use
``bench_worker_protocol.py``.  This script remains useful for standalone
``infer.py`` memory diagnostics.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
from _bootstrap import PROJECT_ROOT

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from c3.io_utils import load_input_bundle


MODELS = ("mlp_v1", "resnet_v1", "transformer_v1", "bigformer_v1")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    project_dir = PROJECT_ROOT
    release_dir = Path(args.release_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    results = {}
    all_passed = True
    for model_name in MODELS:
        model_output = output_root / model_name
        model_output.mkdir(parents=True, exist_ok=True)
        runtime_report_path = model_output / "runtime_report.json"
        perf_report_path = model_output / "perf_model.json"
        model_path = release_dir / "models" / f"{model_name}.onnx"
        case_dir = release_dir / "testdata" / "c35" / model_name

        command = [
            sys.executable,
            str(project_dir / "infer.py"),
            "--onnx",
            str(model_path),
            "--input",
            str(case_dir / "input"),
            "--output",
            str(model_output),
            "--batch-size",
            str(args.batch_size),
            "--perf-report",
            str(perf_report_path),
            "--runtime-report",
            str(runtime_report_path),
        ]
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=project_dir,
            text=True,
            capture_output=True,
            check=False,
        )
        wall_runtime_s = time.perf_counter() - started
        (model_output / "stdout.log").write_text(completed.stdout, encoding="utf-8")
        (model_output / "stderr.log").write_text(completed.stderr, encoding="utf-8")

        if completed.returncode != 0:
            results[model_name] = {
                "returncode": completed.returncode,
                "wall_runtime_s": wall_runtime_s,
                "passed": False,
                "error": completed.stderr[-4000:],
            }
            all_passed = False
            continue

        actual = load_input_bundle(model_output)
        golden = load_input_bundle(case_dir / "golden")
        thresholds = json.loads((case_dir / "thresholds.json").read_text())
        precision_thresholds = thresholds.get("precision", thresholds)
        rtol = float(precision_thresholds.get("rtol", 1e-3))
        atol = float(precision_thresholds.get("atol", 1e-3))
        output_checks = {}
        max_abs_diff = 0.0
        for name, expected in golden.items():
            observed = actual[name]
            diff = float(np.max(np.abs(observed - expected)))
            output_checks[name] = bool(
                np.allclose(observed, expected, rtol=rtol, atol=atol)
            )
            max_abs_diff = max(max_abs_diff, diff)

        accuracy = None
        accuracy_threshold = None
        accuracy_pass = True
        if model_name in {"mlp_v1", "resnet_v1"}:
            labels = np.load(case_dir / "labels.npy")
            accuracy = float(np.mean(np.argmax(actual["logits"], axis=-1) == labels))
            accuracy_threshold = float((thresholds.get("accuracy") or {}).get("min", 0.0))
            accuracy_pass = accuracy >= accuracy_threshold

        runtime_report = json.loads(runtime_report_path.read_text())
        passed = all(output_checks.values()) and accuracy_pass
        all_passed = all_passed and passed
        results[model_name] = {
            "returncode": completed.returncode,
            "samples": int(next(iter(actual.values())).shape[0]),
            "wall_runtime_s": wall_runtime_s,
            "max_abs_diff": max_abs_diff,
            "rtol": rtol,
            "atol": atol,
            "output_checks": output_checks,
            "top1_accuracy": accuracy,
            "top1_threshold": accuracy_threshold,
            "accuracy_pass": accuracy_pass,
            "passed": passed,
            "memory": runtime_report,
        }

    report = {
        "all_passed": all_passed,
        "measurement": {
            "runtime": (
                "Wall clock around a fresh infer.py process; includes Python startup, "
                "model parsing, input loading, GPU execution, and output writing."
            ),
            "peak_memory": (
                "CUDA device-wide high-water mark because the competition account is "
                "not permitted to query per-process NVML memory."
            ),
        },
        "models": results,
    }
    report_path = output_root / "c35_full_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# C3.5 complete public evaluation",
        "",
        "| Model | Samples | Wall time (s) | CUDA peak (MiB) | Max abs diff | Top-1 | Pass |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for name in MODELS:
        item = results[name]
        if item.get("returncode") != 0:
            lines.append(
                f"| {name} | - | {item['wall_runtime_s']:.3f} | - | - | - | no |"
            )
            continue
        accuracy = item["top1_accuracy"]
        accuracy_text = "-" if accuracy is None else f"{accuracy * 100:.2f}%"
        lines.append(
            f"| {name} | {item['samples']} | {item['wall_runtime_s']:.3f} | "
            f"{item['memory']['cuda_device_peak_used_mib']:.2f} | "
            f"{item['max_abs_diff']:.3e} | {accuracy_text} | "
            f"{'yes' if item['passed'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "Peak-memory note: per-process NVML queries return `NoPermission` for the "
            "competition account. The table therefore reports CUDA's device-wide "
            "high-water mark sampled before mempool trimming; the JSON also records "
            "CuPy pool and custom-arena peaks.",
            "",
        ]
    )
    (output_root / "C35_FULL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

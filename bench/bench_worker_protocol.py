#!/usr/bin/env python3
"""Self-check the official persistent C3.5 worker protocol and timing loop."""

from __future__ import annotations

import _bootstrap  # noqa: F401
from _bootstrap import PROJECT_ROOT

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from c3.io_utils import load_input_bundle


ALL_MODELS = ("mlp_v1", "resnet_v1", "transformer_v1", "bigformer_v1")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    project = PROJECT_ROOT
    release = Path(args.release_dir).resolve()
    output_root = Path(args.output_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    report = {"models": {}, "all_passed": True}

    for model_name in args.models:
        stderr_path = output_root / f"{model_name}_worker.stderr.log"
        with stderr_path.open("w", encoding="utf-8") as stderr_file:
            worker = subprocess.Popen(
                [sys.executable, str(project / "infer_worker.py")],
                cwd=project,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
                bufsize=1,
            )
            assert worker.stdin is not None and worker.stdout is not None
            ready = worker.stdout.readline().rstrip("\n")
            if ready != "READY":
                raise RuntimeError(f"{model_name}: expected READY, got {ready!r}")

            timings = []
            last_output = None
            expected_samples = int(
                next(
                    iter(
                        load_input_bundle(
                            release / "testdata" / "c35" / model_name / "input",
                            mmap_mode="r",
                        ).values()
                    )
                ).shape[0]
            )
            total_runs = args.warmups + args.repeats
            for run_index in range(total_runs):
                run_output = output_root / model_name / f"run_{run_index}"
                task = {
                    "onnx": str(release / "models" / f"{model_name}.onnx"),
                    "input": str(release / "testdata" / "c35" / model_name / "input"),
                    "output": str(run_output),
                    "batch_size": args.batch_size,
                }
                started = time.perf_counter()
                worker.stdin.write(json.dumps(task, separators=(",", ":")) + "\n")
                worker.stdin.flush()
                response_line = worker.stdout.readline()
                elapsed = time.perf_counter() - started
                if not response_line:
                    raise RuntimeError(f"{model_name}: worker stdout closed")
                response = json.loads(response_line)
                if response.get("status") != "ok":
                    raise RuntimeError(f"{model_name}: {response}")
                if int(response.get("samples", -1)) != expected_samples:
                    raise RuntimeError(
                        f"{model_name}: worker reported {response.get('samples')} "
                        f"samples, expected {expected_samples}"
                    )
                if run_index >= args.warmups:
                    timings.append(elapsed)
                last_output = run_output
                phase = "warmup" if run_index < args.warmups else "timed"
                phase_index = (
                    run_index + 1
                    if phase == "warmup"
                    else run_index - args.warmups + 1
                )
                print(
                    f"[{model_name}] {phase} {phase_index}: {elapsed:.3f}s",
                    file=sys.stderr,
                    flush=True,
                )

            worker.stdin.write('{"cmd":"exit"}\n')
            worker.stdin.flush()
            returncode = worker.wait(timeout=60)
            if returncode != 0:
                raise RuntimeError(f"{model_name}: worker exited {returncode}")

        actual = load_input_bundle(last_output)
        case_dir = release / "testdata" / "c35" / model_name
        golden = load_input_bundle(case_dir / "golden")
        max_abs_diff = max(
            float(np.max(np.abs(actual[name] - expected)))
            for name, expected in golden.items()
        )
        precision_pass = all(
            np.allclose(actual[name], expected, rtol=1e-3, atol=1e-3)
            for name, expected in golden.items()
        )
        accuracy = None
        accuracy_pass = True
        if model_name in {"mlp_v1", "resnet_v1"}:
            labels = np.load(case_dir / "labels.npy")
            accuracy = float(np.mean(np.argmax(actual["logits"], axis=-1) == labels))
            accuracy_pass = accuracy >= (0.98 if model_name == "mlp_v1" else 0.85)
        passed = bool(precision_pass and accuracy_pass)
        report["all_passed"] = report["all_passed"] and passed
        report["models"][model_name] = {
            "batch_size": args.batch_size,
            "warmups": args.warmups,
            "repeats": args.repeats,
            "timings_s": timings,
            "median_s": statistics.median(timings),
            "mean_s": statistics.mean(timings),
            "max_abs_diff": max_abs_diff,
            "top1_accuracy": accuracy,
            "passed": passed,
        }

    rendered = json.dumps(report, indent=2)
    print(rendered)
    (output_root / "worker_protocol_report.json").write_text(
        rendered + "\n", encoding="utf-8"
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

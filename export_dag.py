#!/usr/bin/env python3
"""C3.1 CLI: parse an ONNX model and export its DAG as JSON.

Usage:
    python export_dag.py --onnx {onnx} --output {output}
"""

import argparse
import sys

from c3.dag_export import export_dag
from c3.importer import import_onnx


def main() -> int:
    parser = argparse.ArgumentParser(description="Export ONNX computation graph as DAG JSON")
    parser.add_argument("--onnx", required=True, help="Input ONNX model path")
    parser.add_argument("--output", required=True, help="Output DAG JSON path")
    args = parser.parse_args()

    graph = import_onnx(args.onnx)
    export_dag(graph, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())

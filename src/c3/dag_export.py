"""C3.1 : export the parsed computation graph as a DAG JSON file."""

from __future__ import annotations

import json
from typing import Any, Dict

from .ir import Graph


def graph_to_dag(graph: Graph) -> Dict[str, Any]:
    def value_info_entry(vi):
        return {
            "name": vi.name,
            "dtype": vi.dtype_name,
            "shape": vi.shape_repr(),
        }

    nodes = [
        {
            "name": node.name,
            "op_type": node.op_type,
            "inputs": list(node.inputs),
            "outputs": list(node.outputs),
        }
        for node in graph.nodes
    ]

    return {
        "format_version": "1.0",
        "graph_inputs": [value_info_entry(vi) for vi in graph.inputs],
        "graph_outputs": [value_info_entry(vi) for vi in graph.outputs],
        "nodes": nodes,
        "edges": graph.edges(),
    }


def export_dag(graph: Graph, output_path: str) -> None:
    dag = graph_to_dag(graph)
    with open(output_path, "w") as fh:
        json.dump(dag, fh, indent=2)

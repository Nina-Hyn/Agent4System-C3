"""Import an ONNX model into the unified Graph IR.

Key responsibilities:
  * decode the ONNX protobuf (via the zero-dependency reader);
  * separate *initializers* (constant weights) from *graph inputs* (data the
    caller must feed) -- some ONNX exporters list initializers in ``graph.input``
    as well, so we filter those out;
  * assign stable names to any unnamed nodes so the DAG export and executor can
    reference them unambiguously.
"""

from __future__ import annotations

from typing import Optional

from . import onnx_proto
from .ir import Graph, Node, ValueInfo


def _ensure_node_names(nodes) -> None:
    """Give every node a unique, stable name (ONNX allows empty node names)."""
    seen = set()
    counter = 0
    for node in nodes:
        name = node["name"]
        if not name:
            base = node["op_type"] or "node"
            name = f"__{base}_{counter}"
            counter += 1
        # De-duplicate if two nodes share a name.
        unique = name
        dup = 1
        while unique in seen:
            unique = f"{name}_{dup}"
            dup += 1
        seen.add(unique)
        node["name"] = unique


def import_onnx(path: str) -> Graph:
    model = onnx_proto.load_model(path)
    _ensure_node_names(model.nodes)

    graph = Graph()
    graph.opset = model.opset

    # Initializers become IR constants (materialised numpy arrays).
    for name, tensor in model.initializers.items():
        graph.initializers[name] = tensor.array

    initializer_names = set(model.initializers.keys())

    # Real inputs = declared graph inputs that are NOT initializers.
    for vi in model.graph_inputs:
        if vi["name"] in initializer_names:
            continue
        graph.inputs.append(ValueInfo(vi["name"], vi["elem_type"], vi["shape"]))

    for vi in model.graph_outputs:
        graph.outputs.append(ValueInfo(vi["name"], vi["elem_type"], vi["shape"]))

    for n in model.nodes:
        graph.nodes.append(
            Node(
                name=n["name"],
                op_type=n["op_type"],
                inputs=n["inputs"],
                outputs=n["outputs"],
                attrs=n["attrs"],
                domain=n.get("domain", ""),
            )
        )

    return graph


def import_onnx_graph(path: str) -> Graph:
    """Public alias matching the C3.2/C3.3 benchmark hook name."""
    return import_onnx(path)

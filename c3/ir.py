"""Unified Graph IR shared by every C3 sub-task.

The IR is deliberately backend-agnostic: it captures the data-flow graph
(nodes + tensors) plus the separation between *graph inputs* (data the caller
must provide) and *initializers* (constant weights baked into the model). All
C3 stages (DAG export, decomposition, fusion, execution) operate on this IR.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .onnx_proto import ONNX_DTYPE_TO_NAME


class ValueInfo:
    """Metadata for a graph-level tensor (input or output)."""

    __slots__ = ("name", "elem_type", "shape")

    def __init__(self, name: str, elem_type: int, shape: Optional[List[Any]]):
        self.name = name
        self.elem_type = elem_type          # ONNX dtype enum
        self.shape = shape                  # list of int | str | None

    @property
    def dtype_name(self) -> str:
        return ONNX_DTYPE_TO_NAME.get(self.elem_type, "UNDEFINED")

    def shape_repr(self) -> List[Any]:
        """JSON-friendly shape: ints stay ints, dynamic dims become strings."""
        if self.shape is None:
            return []
        out: List[Any] = []
        for d in self.shape:
            if isinstance(d, str):
                out.append(d)
            elif d is None:
                out.append("?")
            else:
                out.append(int(d))
        return out


class Node:
    """A single operator instance in the graph."""

    __slots__ = ("name", "op_type", "inputs", "outputs", "attrs", "domain")

    def __init__(self, name, op_type, inputs, outputs, attrs=None, domain=""):
        self.name = name
        self.op_type = op_type
        self.inputs: List[str] = list(inputs)
        self.outputs: List[str] = list(outputs)
        self.attrs: Dict[str, Any] = dict(attrs or {})
        self.domain = domain

    def attr(self, key: str, default=None):
        return self.attrs.get(key, default)

    def __repr__(self):
        return f"Node({self.op_type} {self.name!r} in={self.inputs} out={self.outputs})"


class Graph:
    """The unified computation graph."""

    def __init__(self):
        self.inputs: List[ValueInfo] = []          # real inputs (no initializers)
        self.outputs: List[ValueInfo] = []
        self.nodes: List[Node] = []
        self.initializers: Dict[str, np.ndarray] = {}
        self.value_info: Dict[str, ValueInfo] = {}  # optional intermediate info
        self.opset: List = []

    # -- convenience lookups ------------------------------------------------
    def producer_of(self, tensor: str) -> Optional[Node]:
        for node in self.nodes:
            if tensor in node.outputs:
                return node
        return None

    def build_producer_map(self) -> Dict[str, Node]:
        producers: Dict[str, Node] = {}
        for node in self.nodes:
            for out in node.outputs:
                if out:
                    producers[out] = node
        return producers

    def topological_order(self) -> List[Node]:
        """Return nodes in a dependency-respecting order.

        The ONNX spec already stores nodes topologically, but we recompute it
        so the executor is robust to arbitrary node orderings.
        """
        producers = self.build_producer_map()
        available = set(self.initializers.keys())
        available.update(vi.name for vi in self.inputs)

        remaining = list(self.nodes)
        ordered: List[Node] = []
        # Iterative Kahn-style scheduling using tensor availability.
        progress = True
        while remaining and progress:
            progress = False
            still: List[Node] = []
            for node in remaining:
                deps_ready = all(
                    (inp == "" or inp in available or inp not in producers)
                    for inp in node.inputs
                )
                if deps_ready:
                    ordered.append(node)
                    for out in node.outputs:
                        if out:
                            available.add(out)
                    progress = True
                else:
                    still.append(node)
            remaining = still
        if remaining:
            # Cycle or missing producer; fall back to original order for the rest.
            ordered.extend(remaining)
        return ordered

    def edges(self) -> List[Dict[str, str]]:
        """Data-dependency edges between nodes (for DAG export)."""
        producers = self.build_producer_map()
        edges: List[Dict[str, str]] = []
        seen = set()
        for node in self.nodes:
            for inp in node.inputs:
                if not inp:
                    continue
                src = producers.get(inp)
                if src is None:
                    continue  # initializer or graph input, not a node-to-node edge
                key = (src.name, node.name, inp)
                if key in seen:
                    continue
                seen.add(key)
                edges.append({
                    "src_node": src.name,
                    "dst_node": node.name,
                    "tensor": inp,
                })
        return edges

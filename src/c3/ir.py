"""Unified Graph IR shared by every C3 sub-task.

The IR is deliberately backend-agnostic: it captures the data-flow graph
(nodes + tensors) plus the separation between *graph inputs* (data the caller
must provide) and *initializers* (constant weights baked into the model). All
C3 stages (DAG export, decomposition, fusion, execution) operate on this IR.
"""

from __future__ import annotations

import copy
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

    def clone(self):
        return Node(
            self.name,
            self.op_type,
            list(self.inputs),
            list(self.outputs),
            copy.deepcopy(self.attrs),
            self.domain,
        )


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
        return self.build_producer_map().get(tensor)

    def build_producer_map(self) -> Dict[str, Node]:
        producers: Dict[str, Node] = {}
        for node in self.nodes:
            for out in node.outputs:
                if out:
                    producers[out] = node
        return producers

    def build_consumer_map(self) -> Dict[str, List[Node]]:
        consumers: Dict[str, List[Node]] = {}
        for node in self.nodes:
            for name in node.inputs:
                if name:
                    consumers.setdefault(name, []).append(node)
        return consumers

    def consumers_of(self, tensor: str) -> List[Node]:
        return list(self.build_consumer_map().get(tensor, []))

    @property
    def input_names(self):
        return {value.name for value in self.inputs}

    @property
    def output_names(self):
        return {value.name for value in self.outputs}

    def clone(self):
        graph = Graph()
        graph.inputs = [ValueInfo(v.name, v.elem_type, copy.deepcopy(v.shape)) for v in self.inputs]
        graph.outputs = [ValueInfo(v.name, v.elem_type, copy.deepcopy(v.shape)) for v in self.outputs]
        graph.nodes = [node.clone() for node in self.nodes]
        # Initializers are immutable model constants; sharing their NumPy storage
        # avoids duplicating hundreds of MB during graph-pass exploration.
        graph.initializers = dict(self.initializers)
        graph.value_info = {
            name: ValueInfo(v.name, v.elem_type, copy.deepcopy(v.shape))
            for name, v in self.value_info.items()
        }
        graph.opset = copy.deepcopy(self.opset)
        return graph

    def topological_order(self, strict: bool = True) -> List[Node]:
        """Return nodes in a dependency-respecting order.

        The ONNX spec already stores nodes topologically, but we recompute it
        so the executor is robust to arbitrary node orderings.
        """
        producers = self.build_producer_map()
        external = set(self.initializers) | self.input_names
        missing = sorted({
            name for node in self.nodes for name in node.inputs
            if name and name not in producers and name not in external
        })
        if missing and strict:
            raise ValueError(f"graph contains unresolved tensor inputs: {missing[:8]}")

        node_index = {id(node): index for index, node in enumerate(self.nodes)}
        indegree = {id(node): 0 for node in self.nodes}
        downstream: Dict[int, List[Node]] = {id(node): [] for node in self.nodes}
        for node in self.nodes:
            dependencies = set()
            for name in node.inputs:
                producer = producers.get(name)
                if producer is not None and producer is not node:
                    dependencies.add(id(producer))
            indegree[id(node)] = len(dependencies)
            for producer_id in dependencies:
                downstream[producer_id].append(node)

        ready = [node for node in self.nodes if indegree[id(node)] == 0]
        ready.sort(key=lambda item: node_index[id(item)])
        ordered: List[Node] = []
        while ready:
            node = ready.pop(0)
            ordered.append(node)
            for consumer in downstream[id(node)]:
                indegree[id(consumer)] -= 1
                if indegree[id(consumer)] == 0:
                    ready.append(consumer)
            ready.sort(key=lambda item: node_index[id(item)])
        if len(ordered) != len(self.nodes):
            if strict:
                raise ValueError("graph is cyclic or has inconsistent tensor dependencies")
            ordered.extend(node for node in self.nodes if node not in ordered)
        return ordered

    def validate(self) -> bool:
        names = [node.name for node in self.nodes]
        if any(not name for name in names):
            raise ValueError("every graph node must have a non-empty name")
        if len(names) != len(set(names)):
            raise ValueError("graph node names must be unique")

        producers: Dict[str, Node] = {}
        for node in self.nodes:
            if not node.outputs:
                raise ValueError(f"node {node.name!r} has no outputs")
            for output in node.outputs:
                if not output:
                    continue
                if output in producers:
                    raise ValueError(f"tensor {output!r} has multiple producers")
                producers[output] = node

        available = self.input_names | set(self.initializers) | set(producers)
        for node in self.nodes:
            for name in node.inputs:
                if name and name not in available:
                    raise ValueError(f"node {node.name!r} references unknown tensor {name!r}")
        for name in self.output_names:
            if name not in available:
                raise ValueError(f"graph output {name!r} is not resolvable")
        self.topological_order(strict=True)
        return True

    def replace_subgraph(self, old_nodes: List[Node], new_node: Node) -> None:
        if not old_nodes:
            raise ValueError("replace_subgraph requires at least one old node")
        old_ids = {id(node) for node in old_nodes}
        positions = [index for index, node in enumerate(self.nodes) if id(node) in old_ids]
        if len(positions) != len(old_nodes):
            raise ValueError("replace_subgraph received nodes not present in graph")
        first = min(positions)
        rewritten = [node for node in self.nodes if id(node) not in old_ids]
        rewritten.insert(first, new_node)
        self.nodes = rewritten
        self.nodes = self.topological_order(strict=True)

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

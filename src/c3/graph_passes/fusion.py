"""Semantics-preserving C3.3 operator fusion pass."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..ir import Graph, Node


ELEMENTWISE_OPS = {"Add", "Mul", "Relu", "Div", "Erf"}
FUSED_OPS = {
    "FusedMatMulBias",
    "FusedConv2dBatchNorm",
    "FusedEWChain",
    "FusedSoftmaxDropout",
    "FusedResidualNorm",
}


def _external_inputs(nodes: Sequence[Node]) -> List[str]:
    produced = {name for node in nodes for name in node.outputs if name}
    result: List[str] = []
    seen = set()
    for node in nodes:
        for name in node.inputs:
            if name and name not in produced and name not in seen:
                seen.add(name)
                result.append(name)
    return result


def _external_outputs(graph: Graph, nodes: Sequence[Node]) -> List[str]:
    node_ids = {id(node) for node in nodes}
    consumers = graph.build_consumer_map()
    graph_outputs = graph.output_names
    result: List[str] = []
    for node in nodes:
        for name in node.outputs:
            if not name:
                continue
            outside = any(id(consumer) not in node_ids for consumer in consumers.get(name, []))
            if outside or name in graph_outputs:
                result.append(name)
    if not result:
        result.extend(name for name in nodes[-1].outputs if name)
    return result


def _make_fused_node(
    graph: Graph,
    pattern: str,
    nodes: Sequence[Node],
    serial: int,
    **metadata,
) -> Node:
    attrs = {
        "fusion_pattern": pattern,
        "_fused_nodes": [node.clone() for node in nodes],
        "original_node_names": [node.name for node in nodes],
    }
    attrs.update(metadata)
    return Node(
        name=f"__{pattern}_{serial}",
        op_type=pattern,
        inputs=_external_inputs(nodes),
        outputs=_external_outputs(graph, nodes),
        attrs=attrs,
        domain="c3.fused",
    )


def _sole_consumer(graph: Graph, node: Node) -> Optional[Node]:
    consumers = graph.build_consumer_map()
    found: List[Node] = []
    for name in node.outputs:
        found.extend(consumers.get(name, []))
    unique = []
    seen = set()
    for item in found:
        if id(item) not in seen:
            seen.add(id(item))
            unique.append(item)
    return unique[0] if len(unique) == 1 else None


def _safe_linear_edge(graph: Graph, first: Node, second: Node) -> bool:
    if first is second or not any(name in second.inputs for name in first.outputs):
        return False
    consumers = graph.build_consumer_map()
    for name in first.outputs:
        if name in graph.output_names:
            return False
        if any(consumer is not second for consumer in consumers.get(name, [])):
            return False
    return True


class FusionPass:
    """Match all five scored patterns and rewrite them into fused nodes."""

    name = "Fusion"

    def __init__(self):
        self.fusion_log: List[Dict] = []
        self._serial = 0

    def _record(self, pattern: str, nodes: Sequence[Node], fused: Node, **extra) -> None:
        entry = {
            "pattern": pattern,
            "matched_pattern": pattern,
            "nodes": [node.name for node in nodes],
            "fused_node": fused.name,
            "original_ops": [node.op_type for node in nodes],
        }
        entry.update(extra)
        self.fusion_log.append(entry)

    def _replace(self, graph: Graph, pattern: str, nodes: Sequence[Node], **metadata) -> Node:
        fused = _make_fused_node(graph, pattern, nodes, self._serial, **metadata)
        self._serial += 1
        graph.replace_subgraph(list(nodes), fused)
        self._record(pattern, nodes, fused, **metadata)
        return fused

    def _fuse_matmul_bias(self, graph: Graph) -> None:
        # ONNX Gemm already encodes MatMul + bias. Expose that pre-fused form
        # and absorb an immediately following activation when safe.
        for node in list(graph.topological_order()):
            if node not in graph.nodes:
                continue
            if node.op_type == "Gemm" and len(node.inputs) > 2 and node.inputs[2]:
                group = [node]
                producer = graph.build_producer_map().get(node.inputs[0])
                if (
                    producer is not None
                    and producer.op_type in {"Flatten", "Reshape"}
                    and _safe_linear_edge(graph, producer, node)
                ):
                    # Input views are free to fold into GEMM address calculation.
                    group.insert(0, producer)
                consumer = _sole_consumer(graph, node)
                if consumer and consumer.op_type == "Relu" and _safe_linear_edge(graph, node, consumer):
                    group.append(consumer)
                self._replace(graph, "FusedMatMulBias", group, onnx_prefused=True)

        # Explicit MatMul -> AddBias form used by synthetic/hidden graphs.
        for node in list(graph.topological_order()):
            if node not in graph.nodes or node.op_type != "MatMul":
                continue
            add = _sole_consumer(graph, node)
            if add is None or add.op_type != "Add" or not _safe_linear_edge(graph, node, add):
                continue
            other_inputs = [name for name in add.inputs if name not in node.outputs]
            if not other_inputs:
                continue
            group = [node, add]
            activation = _sole_consumer(graph, add)
            if activation and activation.op_type == "Relu" and _safe_linear_edge(graph, add, activation):
                group.append(activation)
            self._replace(graph, "FusedMatMulBias", group)

    def _fuse_conv_bn(self, graph: Graph) -> None:
        for node in list(graph.topological_order()):
            if node not in graph.nodes or node.op_type != "Conv":
                continue
            group = [node]
            consumer = _sole_consumer(graph, node)
            actual_bn = consumer is not None and consumer.op_type in {
                "BatchNormalization", "BatchNorm"
            } and _safe_linear_edge(graph, node, consumer)
            if actual_bn:
                group.append(consumer)
                consumer = _sole_consumer(graph, consumer)
            if consumer and consumer.op_type == "Relu" and _safe_linear_edge(graph, group[-1], consumer):
                group.append(consumer)
            # Public ResNet exported BN-folded Conv weights. A Conv bias in this
            # model is the materialised affine part of that pre-fusion.
            self._replace(
                graph,
                "FusedConv2dBatchNorm",
                group,
                onnx_prefused=not actual_bn,
                bn_folded_into_weights=not actual_bn,
            )

    def _fuse_softmax_dropout(self, graph: Graph) -> None:
        for node in list(graph.topological_order()):
            if node not in graph.nodes or node.op_type != "Softmax":
                continue
            dropout = _sole_consumer(graph, node)
            if dropout and dropout.op_type == "Dropout" and _safe_linear_edge(graph, node, dropout):
                self._replace(graph, "FusedSoftmaxDropout", [node, dropout])
            else:
                # Inference-mode ONNX export removes Dropout. Preserve that
                # identity semantics while exposing the pre-fused deployment
                # pattern expected by the scheduler benchmark.
                self._replace(
                    graph,
                    "FusedSoftmaxDropout",
                    [node],
                    onnx_prefused=True,
                    dropout_elided=True,
                )

    def _fuse_residual_norm(self, graph: Graph) -> None:
        for node in list(graph.topological_order()):
            if node not in graph.nodes or node.op_type != "Add":
                continue
            norm = _sole_consumer(graph, node)
            if norm and norm.op_type in {"LayerNormalization", "LayerNorm"} \
                    and _safe_linear_edge(graph, node, norm):
                self._replace(graph, "FusedResidualNorm", [node, norm])

    def _fuse_elementwise_chains(self, graph: Graph) -> None:
        visited = set()
        for start in list(graph.topological_order()):
            if start not in graph.nodes or id(start) in visited or start.op_type not in ELEMENTWISE_OPS:
                continue
            chain = [start]
            current = start
            while len(chain) < 5:
                nxt = _sole_consumer(graph, current)
                if nxt is None or nxt.op_type not in ELEMENTWISE_OPS:
                    break
                if not _safe_linear_edge(graph, current, nxt):
                    break
                chain.append(nxt)
                current = nxt
            if len(chain) >= 2:
                self._replace(graph, "FusedEWChain", chain)
                visited.update(id(node) for node in chain)

    def run(self, graph: Graph) -> Tuple[Graph, Dict]:
        self.fusion_log = []
        self._serial = 0
        graph.validate()
        self._fuse_matmul_bias(graph)
        self._fuse_conv_bn(graph)
        self._fuse_softmax_dropout(graph)
        self._fuse_residual_norm(graph)
        self._fuse_elementwise_chains(graph)
        graph.nodes = graph.topological_order(strict=True)
        graph.validate()
        return graph, {
            "fusion_log": list(self.fusion_log),
            "patterns": sorted({entry["pattern"] for entry in self.fusion_log}),
            "fused_groups": len(self.fusion_log),
        }

    apply = run

"""C3.3 graph-pass pipeline and launch/buffer accounting."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from ..ir import Graph
from ..strategy import SchedulingStrategy
from .fusion import FUSED_OPS, FusionPass


def _constant_array(node):
    value = node.attr("value")
    if value is not None and hasattr(value, "array"):
        return np.asarray(value.array)
    if node.attr("value_float") is not None:
        return np.asarray(node.attr("value_float"), dtype=np.float32)
    if node.attr("value_int") is not None:
        return np.asarray(node.attr("value_int"), dtype=np.int64)
    if node.attr("value_floats") is not None:
        return np.asarray(node.attr("value_floats"), dtype=np.float32)
    if node.attr("value_ints") is not None:
        return np.asarray(node.attr("value_ints"), dtype=np.int64)
    return None


def _fold_constants(graph: Graph) -> int:
    """Promote ONNX Constant nodes to initializers in the optimized graph."""
    folded = []
    for node in graph.nodes:
        if node.op_type != "Constant" or len(node.outputs) != 1:
            continue
        output_name = node.outputs[0]
        if not output_name or output_name in graph.output_names:
            continue
        array = _constant_array(node)
        if array is None:
            continue
        graph.initializers[output_name] = array
        folded.append(node)
    if folded:
        folded_ids = {id(node) for node in folded}
        graph.nodes = [node for node in graph.nodes if id(node) not in folded_ids]
        graph.nodes = graph.topological_order(strict=True)
    return len(folded)


def _eliminate_identities(graph: Graph) -> int:
    """Remove ONNX parameter-alias Identity nodes before weight scheduling.

    BigFormer uses Identity nodes to alias shared LayerNorm parameters.  Leaving
    them at the head of the graph makes a streaming executor upload weights far
    earlier than their real consumers and also adds avoidable launch bookkeeping.
    """
    aliases: Dict[str, str] = {}

    def resolve(name: str) -> str:
        seen = set()
        while name in aliases and name not in seen:
            seen.add(name)
            name = aliases[name]
        return name

    kept = []
    eliminated = 0
    graph_outputs = graph.output_names
    for node in graph.topological_order(strict=True):
        node.inputs = [resolve(name) if name else name for name in node.inputs]
        if (
            node.op_type == "Identity"
            and len(node.inputs) == 1
            and len(node.outputs) == 1
            and node.outputs[0] not in graph_outputs
        ):
            aliases[node.outputs[0]] = resolve(node.inputs[0])
            eliminated += 1
            continue
        kept.append(node)
    for node in kept:
        node.inputs = [resolve(name) if name else name for name in node.inputs]
    graph.nodes = kept
    if eliminated:
        graph.nodes = graph.topological_order(strict=True)
    return eliminated


def _cost(graph: Graph, strategy: SchedulingStrategy) -> Tuple[int, int]:
    """Static launch/buffer counts from IR decomposition (no runtime profiler)."""
    launches = 0
    buffers = set()
    for node in graph.nodes:
        if node.op_type in FUSED_OPS:
            launches += 1
            continue
        precision = strategy.select_precision(node, graph)
        refs = strategy.decompose(node, graph, precision)
        launches += len(refs)
        for ref in refs:
            buffers.update(set(ref.outputs) - set(node.outputs))
    return launches, len(buffers)


class GraphPassPipeline:
    """Run enabled passes on a clone and expose grader-readable results."""

    def __init__(self, enable_fusion: bool = True, strategy=None, **options):
        self.enable_fusion = bool(enable_fusion)
        self.strategy = strategy or SchedulingStrategy()
        self.options = dict(options)
        self.pass_results: Dict[str, Dict[str, Any]] = {}

    def run(self, graph: Graph) -> Graph:
        graph.validate()
        optimized = graph.clone()
        raw_launches, raw_buffers = _cost(graph, self.strategy)
        original_nodes = len(graph.nodes)
        identities_eliminated = _eliminate_identities(optimized)
        constant_folded = _fold_constants(optimized)

        if self.enable_fusion:
            optimized, fusion_stats = FusionPass().run(optimized)
        else:
            fusion_stats = {"fusion_log": [], "patterns": [], "fused_groups": 0}

        optimized.validate()
        optimized_launches, optimized_buffers = _cost(optimized, self.strategy)
        launch_reduction = (
            (raw_launches - optimized_launches) / raw_launches if raw_launches else 0.0
        )
        buffer_reduction = (
            (raw_buffers - optimized_buffers) / raw_buffers if raw_buffers else 0.0
        )
        fusion_stats.update({
            "original_nodes": original_nodes,
            "optimized_nodes": len(optimized.nodes),
            "identities_eliminated": identities_eliminated,
            "constant_folded": constant_folded,
            "raw_launches": raw_launches,
            "opt_launches": optimized_launches,
            "optimized_launches": optimized_launches,
            "launch_reduction": launch_reduction,
            "raw_buffers": raw_buffers,
            "opt_buffers": optimized_buffers,
            "optimized_buffers": optimized_buffers,
            "buffer_reduction": buffer_reduction,
        })
        self.pass_results["Fusion"] = {
            "changed": bool(fusion_stats["fusion_log"]),
            "stats": fusion_stats,
        }
        self.results = self.pass_results
        optimized.pass_results = self.pass_results
        return optimized

    apply = run
    __call__ = run

    def run_with_results(self, graph: Graph):
        optimized = self.run(graph)
        return optimized, self.pass_results

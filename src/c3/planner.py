"""Lifetime, prefetch and multi-stream execution planning for C3.4."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .ir import Graph, Node
from .shape_infer import infer_shapes_and_dtypes, tensor_nbytes


@dataclass(frozen=True)
class TensorLifetime:
    tensor: str
    first_use: int
    last_use: int
    size_bytes: int = 0


@dataclass
class MemorySlot:
    slot_id: int
    size_bytes: int
    tensors: List[str] = field(default_factory=list)


@dataclass
class PlanStep:
    kind: str
    index: int
    stream_id: int
    node_name: Optional[str] = None
    tensors: List[str] = field(default_factory=list)


@dataclass
class ExecutionPlan:
    nodes: List[Node]
    stream_for_node: Dict[str, int]
    stream_count: int
    tensor_lifetimes: Dict[str, TensorLifetime]
    tensor_slots: Dict[str, int]
    memory_slots: Dict[int, MemorySlot]
    release_after: Dict[int, List[str]]
    prefetch_at: Dict[int, List[str]]
    steps: List[PlanStep]

    def to_dict(self):
        return {
            "stream_count": self.stream_count,
            "stream_for_node": dict(self.stream_for_node),
            "tensor_slots": dict(self.tensor_slots),
            "prefetch_at": {str(k): list(v) for k, v in self.prefetch_at.items()},
            "release_after": {str(k): list(v) for k, v in self.release_after.items()},
            "steps": [step.__dict__.copy() for step in self.steps],
        }


class LifetimeMemoryPlanner:
    """Linear-scan logical slot allocation using first/last tensor use."""

    def __init__(self, graph: Graph, order: List[Node]):
        self.graph = graph
        self.order = order

    def analyze(
        self,
        shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
        dtypes: Optional[Dict] = None,
        default_batch: int = 1,
    ) -> Dict[str, TensorLifetime]:
        if shapes is None or dtypes is None:
            shapes, dtypes = infer_shapes_and_dtypes(self.graph, default_batch=default_batch)
        producer_index = {
            output: index
            for index, node in enumerate(self.order)
            for output in node.outputs if output
        }
        consumers: Dict[str, List[int]] = {}
        for index, node in enumerate(self.order):
            for name in node.inputs:
                if name:
                    consumers.setdefault(name, []).append(index)
        lifetimes: Dict[str, TensorLifetime] = {}
        for tensor, first in producer_index.items():
            uses = consumers.get(tensor, [])
            last = max(uses) if uses else first
            if tensor in self.graph.output_names:
                last = max(last, len(self.order))
            lifetimes[tensor] = TensorLifetime(
                tensor,
                first,
                last,
                tensor_nbytes(tensor, shapes, dtypes),
            )
        return lifetimes

    def allocate(self, lifetimes: Dict[str, TensorLifetime]):
        slots: Dict[int, MemorySlot] = {}
        slot_last_use: Dict[int, int] = {}
        tensor_slots: Dict[str, int] = {}
        next_slot = 0
        ordered = sorted(lifetimes.values(), key=lambda item: (item.first_use, item.last_use))
        for lifetime in ordered:
            reusable = [
                slot_id for slot_id, last_use in slot_last_use.items()
                if last_use < lifetime.first_use
                and slots[slot_id].size_bytes >= lifetime.size_bytes
            ]
            if reusable:
                slot_id = min(reusable, key=lambda item: slots[item].size_bytes)
            else:
                slot_id = next_slot
                next_slot += 1
                slots[slot_id] = MemorySlot(slot_id, lifetime.size_bytes)
            slots[slot_id].size_bytes = max(slots[slot_id].size_bytes, lifetime.size_bytes)
            slots[slot_id].tensors.append(lifetime.tensor)
            slot_last_use[slot_id] = lifetime.last_use
            tensor_slots[lifetime.tensor] = slot_id
        return tensor_slots, slots


class ExecutionPlanner:
    def __init__(
        self,
        graph: Graph,
        max_compute_streams: int = 2,
        prefetch_distance: int = 1,
    ):
        self.graph = graph
        self.max_compute_streams = max(1, int(max_compute_streams))
        self.prefetch_distance = max(0, int(prefetch_distance))

    def _stream_assignment(self, order: List[Node]) -> Dict[str, int]:
        producers = self.graph.build_producer_map()
        levels: Dict[str, int] = {}
        by_level: Dict[int, List[Node]] = {}
        for node in order:
            parents = [producers[name] for name in node.inputs if name in producers]
            level = 0 if not parents else 1 + max(levels[parent.name] for parent in parents)
            levels[node.name] = level
            by_level.setdefault(level, []).append(node)
        assignment: Dict[str, int] = {}
        for nodes in by_level.values():
            for index, node in enumerate(nodes):
                assignment[node.name] = index % self.max_compute_streams
        return assignment

    def _prefetch_schedule(self, order: List[Node]) -> Dict[int, List[str]]:
        schedule: Dict[int, List[str]] = {}
        scheduled = set()
        for consumer_index, node in enumerate(order):
            weights = [name for name in node.inputs if name in self.graph.initializers]
            for name in weights:
                if name in scheduled:
                    continue
                step = max(0, consumer_index - self.prefetch_distance)
                schedule.setdefault(step, []).append(name)
                scheduled.add(name)
        return schedule

    def build(
        self,
        feeds: Optional[Dict] = None,
        default_batch: int = 1,
    ) -> ExecutionPlan:
        self.graph.validate()
        order = self.graph.topological_order(strict=True)
        shapes, dtypes = infer_shapes_and_dtypes(
            self.graph,
            feeds=feeds,
            default_batch=default_batch,
        )
        lifetime_planner = LifetimeMemoryPlanner(self.graph, order)
        lifetimes = lifetime_planner.analyze(shapes, dtypes, default_batch=default_batch)
        tensor_slots, slots = lifetime_planner.allocate(lifetimes)
        release_after: Dict[int, List[str]] = {}
        for lifetime in lifetimes.values():
            if lifetime.tensor not in self.graph.output_names:
                release_after.setdefault(lifetime.last_use, []).append(lifetime.tensor)

        stream_for_node = self._stream_assignment(order)
        stream_count = max(stream_for_node.values(), default=0) + 1
        prefetch_at = self._prefetch_schedule(order)
        steps: List[PlanStep] = []
        for index, node in enumerate(order):
            if prefetch_at.get(index):
                steps.append(PlanStep("weight_prefetch", index, -1,
                                      tensors=list(prefetch_at[index])))
            steps.append(PlanStep("compute", index, stream_for_node[node.name],
                                  node_name=node.name))
        return ExecutionPlan(
            nodes=order,
            stream_for_node=stream_for_node,
            stream_count=stream_count,
            tensor_lifetimes=lifetimes,
            tensor_slots=tensor_slots,
            memory_slots=slots,
            release_after=release_after,
            prefetch_at=prefetch_at,
            steps=steps,
        )

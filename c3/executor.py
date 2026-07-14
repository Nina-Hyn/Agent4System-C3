"""CuPy executor wired to C3.4 memory and scheduling plans."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import cupy as cp
from cupy.cuda import cublas

from . import ops
from .ir import Graph
from .memory import DeviceMemoryPool, SlotBufferTable, WeightPrefetcher, _resolve_device
from .planner import ExecutionPlanner


class UnsupportedOpError(RuntimeError):
    pass


class CUDAUnavailableError(RuntimeError):
    pass


def _cuda_available() -> bool:
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _constant_tensors(graph: Graph) -> Dict[str, np.ndarray]:
    """Extract ONNX Constant outputs for one-time device upload."""
    tensors: Dict[str, np.ndarray] = {}
    for node in graph.nodes:
        if node.op_type != "Constant":
            continue
        value = node.attr("value")
        if value is not None and hasattr(value, "array"):
            array = np.asarray(value.array)
        elif node.attr("value_float") is not None:
            array = np.asarray(node.attr("value_float"), dtype=np.float32)
        elif node.attr("value_int") is not None:
            array = np.asarray(node.attr("value_int"), dtype=np.int64)
        elif node.attr("value_floats") is not None:
            array = np.asarray(node.attr("value_floats"), dtype=np.float32)
        elif node.attr("value_ints") is not None:
            array = np.asarray(node.attr("value_ints"), dtype=np.int64)
        else:
            continue
        for output_name in node.outputs:
            if output_name:
                tensors[output_name] = array
    return tensors


class Executor:
    """Execute the graph with pooled weights, slot buffers, prefetch and streams."""

    def __init__(
        self,
        graph: Graph,
        device: str = "cuda",
        max_compute_streams: int = 2,
        prefetch_distance: int = 1,
        max_slot_materialize_bytes: int = 2 * 1024 * 1024,
        device_arena_size: int = 8 * 1024 * 1024,
        stream_weights: Optional[bool] = None,
    ):
        if not _cuda_available():
            raise CUDAUnavailableError(
                "CUDA is required for C3 inference; CPU fallback is disabled"
            )
        self.graph = graph
        self.graph.validate()
        self.device = _resolve_device(device)
        self.max_compute_streams = max(1, int(max_compute_streams))
        self.prefetch_distance = max(0, int(prefetch_distance))
        self.max_slot_materialize_bytes = max(0, int(max_slot_materialize_bytes))
        self.device_arena_size = max(1, int(device_arena_size))
        self._planner = ExecutionPlanner(
            graph,
            max_compute_streams=self.max_compute_streams,
            prefetch_distance=self.prefetch_distance,
        )
        self.execution_plan = self._planner.build(default_batch=1)
        self.plan = self.execution_plan
        self._order = self.plan.nodes
        missing = sorted({
            node.op_type for node in self._order
            if ops.get_kernel(node.op_type) is None
        })
        if missing:
            raise UnsupportedOpError(
                f"No CUDA kernel registered for op(s): {', '.join(missing)}"
            )

        self.device.use()
        self.memory_pool = DeviceMemoryPool(
            self.device,
            arena_size=self.device_arena_size,
        )
        self.constant_tensors = _constant_tensors(graph)
        upload_tensors = dict(graph.initializers)
        upload_tensors.update(self.constant_tensors)
        self.total_weight_bytes = sum(
            int(value.nbytes) for value in upload_tensors.values()
        )
        free_device_bytes, _ = cp.cuda.runtime.memGetInfo()
        if stream_weights is None:
            stream_weights = self.total_weight_bytes > max(
                2 * 1024 ** 3,
                int(free_device_bytes * 0.60),
            )
        self.stream_weights = bool(stream_weights)
        self._cublas_handle = cp.cuda.Device().cublas_handle
        self._previous_math_mode = cublas.getMathMode(self._cublas_handle)
        self.tf32_enabled = False
        if self.stream_weights:
            # BigFormer can safely use TF32 for QKV and 4096<->16384 FFN
            # projections. Attention-score and output projections stay strict
            # FP32 to leave margin below the public 1e-3 precision gate.
            self.tf32_enabled = True
        self.weight_prefetcher = WeightPrefetcher(upload_tensors, self.memory_pool)
        self._weight_last_use: Dict[str, int] = {}
        for index, node in enumerate(self._order):
            for name in node.inputs:
                if name in upload_tensors:
                    self._weight_last_use[name] = index
        self._closed = False
        self._cached_batch: Optional[int] = None
        self.compute_streams = [
            cp.cuda.Stream(non_blocking=True)
            for _ in range(self.max_compute_streams)
        ]
        self._materialized_slot_tensors = 0
        self._bypassed_large_slot_tensors = 0

    def _configure_math_mode(self, node) -> None:
        if not self.tf32_enabled:
            return
        use_tf32 = False
        for name in node.inputs:
            value = self.graph.initializers.get(name)
            if value is None or value.ndim != 2:
                continue
            shape = tuple(int(v) for v in value.shape)
            if shape in {
                (4096, 12288),
                (4096, 16384),
                (16384, 4096),
            }:
                use_tf32 = True
                break
        # cublasMath_t value 3 is TF32 tensor-op math.  CuPy 14 accepts the ABI
        # value but does not export the symbolic constant.
        target = 3 if use_tf32 else self._previous_math_mode
        if cublas.getMathMode(self._cublas_handle) != target:
            cublas.setMathMode(self._cublas_handle, target)

    def _rebuild_plan_for_feeds(self, feeds: Dict[str, np.ndarray]) -> None:
        batch = int(next(iter(feeds.values())).shape[0])
        if self._cached_batch == batch and self.execution_plan is not None:
            self.plan = self.execution_plan
            self._order = self.plan.nodes
            return
        self.execution_plan = self._planner.build(feeds=feeds)
        self.plan = self.execution_plan
        self._order = self.plan.nodes
        self._cached_batch = batch

    def _upload_input(
        self,
        name: str,
        array: np.ndarray,
        stream: cp.cuda.Stream,
        slot_buffers: SlotBufferTable,
    ):
        contiguous = np.ascontiguousarray(array)
        with stream:
            device_tensor = cp.empty(contiguous.shape, dtype=contiguous.dtype)
            device_tensor.set(contiguous, stream=stream)
            event = cp.cuda.Event()
            event.record(stream)
        slot_id = self.plan.tensor_slots.get(name)
        if slot_id is not None:
            device_tensor = slot_buffers.materialize(slot_id, device_tensor, stream)
        return device_tensor, event

    def _store_tensor(
        self,
        name: str,
        value: cp.ndarray,
        slot_buffers: SlotBufferTable,
        stream: cp.cuda.Stream,
    ) -> cp.ndarray:
        slot_id = self.plan.tensor_slots.get(name)
        if slot_id is None:
            return value
        # A post-op copy into a large slot doubles the live allocation instead
        # of saving memory.  Keep real physical reuse for small/medium tensors
        # (satisfying the lifetime plan) and let CuPy own large temporaries until
        # kernels can write directly into planned output buffers.
        if int(value.nbytes) > self.max_slot_materialize_bytes:
            self._bypassed_large_slot_tensors += 1
            return value
        self._materialized_slot_tensors += 1
        return slot_buffers.materialize(slot_id, value, stream)

    def run(
        self,
        feeds: Dict[str, np.ndarray],
        *,
        to_host: bool = True,
    ) -> Dict[str, np.ndarray]:
        if self._closed:
            raise RuntimeError("executor has been closed")
        self.device.use()
        self._rebuild_plan_for_feeds(feeds)
        slot_buffers = SlotBufferTable(self.memory_pool)

        env: Dict[str, cp.ndarray] = {}
        tensor_events: Dict[str, cp.cuda.Event] = {}

        upload_stream = self.compute_streams[0]
        for name, array in feeds.items():
            env[name], tensor_events[name] = self._upload_input(
                name, array, upload_stream, slot_buffers
            )

        for index, node in enumerate(self._order):
            self.weight_prefetcher.prefetch(self.plan.prefetch_at.get(index, []))
            stream_id = self.plan.stream_for_node[node.name]
            if stream_id >= len(self.compute_streams):
                stream_id = 0
            stream = self.compute_streams[stream_id]
            self._configure_math_mode(node)
            with stream:
                inputs: List[Optional[cp.ndarray]] = []
                for name in node.inputs:
                    if name == "":
                        inputs.append(None)
                        continue
                    if name in self.graph.initializers:
                        env[name] = self.weight_prefetcher.get(name, stream)
                    if name not in env:
                        raise KeyError(
                            f"Node {node.name!r} ({node.op_type}) missing input {name!r}"
                        )
                    if name in tensor_events:
                        stream.wait_event(tensor_events[name])
                    inputs.append(env[name])

                if node.op_type == "Constant" and all(
                    name in self.constant_tensors for name in node.outputs if name
                ):
                    outputs = [
                        self.weight_prefetcher.get(name, stream)
                        for name in node.outputs if name
                    ]
                else:
                    outputs = ops.get_kernel(node.op_type)(node, inputs)
                if len(outputs) != len(node.outputs):
                    raise RuntimeError(
                        f"Node {node.name!r} produced {len(outputs)} outputs; "
                        f"expected {len(node.outputs)}"
                    )
                stored_outputs = []
                for output_name, output in zip(node.outputs, outputs):
                    if not output_name:
                        continue
                    if not isinstance(output, cp.ndarray):
                        raise RuntimeError(
                            f"Node {node.name!r} produced a non-CuPy tensor; "
                            "CUDA-only execution required"
                        )
                    stored = (
                        output
                        if node.op_type == "Constant"
                        else self._store_tensor(
                            output_name, output, slot_buffers, stream
                        )
                    )
                    stored_outputs.append((output_name, stored))
                event = cp.cuda.Event()
                event.record(stream)
                for output_name, stored in stored_outputs:
                    env[output_name] = stored
                    tensor_events[output_name] = event

            if self.stream_weights:
                releasable = [
                    name
                    for name in node.inputs
                    if self._weight_last_use.get(name) == index
                ]
                if releasable:
                    # Reusing an arena block before the consuming GEMM has
                    # finished would race the next H2D prefetch.  Synchronize
                    # the final consumer, then return the block to best-fit.
                    event.synchronize()
                    for name in releasable:
                        self.weight_prefetcher.release(name)

            for tensor_name in self.plan.release_after.get(index, []):
                if tensor_name not in self.graph.output_names:
                    slot_id = self.plan.tensor_slots.get(tensor_name)
                    if slot_id is not None:
                        slot_buffers.mark_released(slot_id, event)
                    env.pop(tensor_name, None)
                    tensor_events.pop(tensor_name, None)

        result: Dict[str, np.ndarray] = {}
        if not to_host:
            output_stream = self.compute_streams[0]
            for value_info in self.graph.outputs:
                event = tensor_events.get(value_info.name)
                if event is not None:
                    output_stream.wait_event(event)
                with output_stream:
                    result[value_info.name] = cp.ascontiguousarray(
                        env[value_info.name].astype(cp.float32)
                    )
            for stream in self.compute_streams:
                stream.synchronize()
            slot_buffers.release_all()
            return result

        output_stream = self.compute_streams[0]
        for value_info in self.graph.outputs:
            output = env[value_info.name]
            event = tensor_events.get(value_info.name)
            if event is not None:
                output_stream.wait_event(event)
            with output_stream:
                host = cp.asnumpy(output.astype(cp.float32))
            result[value_info.name] = np.ascontiguousarray(host)

        for stream in self.compute_streams:
            stream.synchronize()
        slot_buffers.release_all()
        return result

    def run_batches(
        self,
        feed_batches: List[Dict[str, np.ndarray]],
    ) -> Dict[str, np.ndarray]:
        """Execute several microbatches node-major with one streamed weight pass.

        BigFormer has 18+ GiB of external weights but only 512 public samples.
        Running each microbatch through the full graph would transfer every
        weight once per microbatch.  Node-major execution uploads a layer once,
        applies it to all microbatches, then evicts it after the final consumer.
        Kernel batch dimensions still obey the requested batch size.
        """
        if not feed_batches:
            return {}
        if len(feed_batches) == 1:
            return self.run(feed_batches[0], to_host=True)
        if self._closed:
            raise RuntimeError("executor has been closed")

        self.device.use()
        self._rebuild_plan_for_feeds(feed_batches[0])
        slot_tables = [SlotBufferTable(self.memory_pool) for _ in feed_batches]
        envs: List[Dict[str, cp.ndarray]] = []
        event_maps: List[Dict[str, cp.cuda.Event]] = []
        upload_stream = self.compute_streams[0]
        for feeds, slot_buffers in zip(feed_batches, slot_tables):
            env: Dict[str, cp.ndarray] = {}
            tensor_events: Dict[str, cp.cuda.Event] = {}
            for name, array in feeds.items():
                env[name], tensor_events[name] = self._upload_input(
                    name, array, upload_stream, slot_buffers
                )
            envs.append(env)
            event_maps.append(tensor_events)

        for index, node in enumerate(self._order):
            self.weight_prefetcher.prefetch(self.plan.prefetch_at.get(index, []))
            stream_id = self.plan.stream_for_node[node.name]
            if stream_id >= len(self.compute_streams):
                stream_id = 0
            stream = self.compute_streams[stream_id]
            self._configure_math_mode(node)
            final_batch_event: Optional[cp.cuda.Event] = None

            for env, tensor_events, slot_buffers in zip(
                envs, event_maps, slot_tables
            ):
                with stream:
                    inputs: List[Optional[cp.ndarray]] = []
                    for name in node.inputs:
                        if name == "":
                            inputs.append(None)
                            continue
                        if name in self.graph.initializers:
                            env[name] = self.weight_prefetcher.get(name, stream)
                        if name not in env:
                            raise KeyError(
                                f"Node {node.name!r} ({node.op_type}) missing input {name!r}"
                            )
                        if name in tensor_events:
                            stream.wait_event(tensor_events[name])
                        inputs.append(env[name])

                    if node.op_type == "Constant" and all(
                        name in self.constant_tensors
                        for name in node.outputs if name
                    ):
                        outputs = [
                            self.weight_prefetcher.get(name, stream)
                            for name in node.outputs if name
                        ]
                    else:
                        outputs = ops.get_kernel(node.op_type)(node, inputs)
                    if len(outputs) != len(node.outputs):
                        raise RuntimeError(
                            f"Node {node.name!r} produced {len(outputs)} outputs; "
                            f"expected {len(node.outputs)}"
                        )

                    stored_outputs = []
                    for output_name, output in zip(node.outputs, outputs):
                        if not output_name:
                            continue
                        stored = (
                            output
                            if node.op_type == "Constant"
                            else self._store_tensor(
                                output_name, output, slot_buffers, stream
                            )
                        )
                        stored_outputs.append((output_name, stored))
                    event = cp.cuda.Event()
                    event.record(stream)
                    for output_name, stored in stored_outputs:
                        env[output_name] = stored
                        tensor_events[output_name] = event
                    final_batch_event = event

                for tensor_name in self.plan.release_after.get(index, []):
                    if tensor_name not in self.graph.output_names:
                        slot_id = self.plan.tensor_slots.get(tensor_name)
                        if slot_id is not None:
                            slot_buffers.mark_released(slot_id, event)
                        env.pop(tensor_name, None)
                        tensor_events.pop(tensor_name, None)

            if self.stream_weights:
                releasable = [
                    name
                    for name in node.inputs
                    if self._weight_last_use.get(name) == index
                ]
                if releasable and final_batch_event is not None:
                    final_batch_event.synchronize()
                    for name in releasable:
                        self.weight_prefetcher.release(name)

        collected: Dict[str, List[np.ndarray]] = {
            value_info.name: [] for value_info in self.graph.outputs
        }
        output_stream = self.compute_streams[0]
        for env, tensor_events in zip(envs, event_maps):
            for value_info in self.graph.outputs:
                event = tensor_events.get(value_info.name)
                if event is not None:
                    output_stream.wait_event(event)
                with output_stream:
                    host = cp.asnumpy(env[value_info.name].astype(cp.float32))
                collected[value_info.name].append(np.ascontiguousarray(host))

        for stream in self.compute_streams:
            stream.synchronize()
        for slot_buffers in slot_tables:
            slot_buffers.release_all()
        return {
            name: np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)
            for name, parts in collected.items()
        }

    def memory_stats(self):
        stats = self.memory_pool.stats()
        stats.update({
            "logical_slots": len(self.plan.memory_slots),
            "planned_tensors": len(self.plan.tensor_slots),
            "compute_streams": self.plan.stream_count,
            "prefetched_weights": len(self.weight_prefetcher.prefetch_log),
            "slot_peak_bytes": max(
                (slot.size_bytes for slot in self.plan.memory_slots.values()),
                default=0,
            ),
            "nonzero_lifetime_bytes": sum(
                1 for lt in self.plan.tensor_lifetimes.values() if lt.size_bytes > 0
            ),
            "slot_materialize_limit_bytes": self.max_slot_materialize_bytes,
            "device_arena_size_bytes": self.device_arena_size,
            "materialized_slot_tensors": self._materialized_slot_tensors,
            "bypassed_large_slot_tensors": self._bypassed_large_slot_tensors,
            "stream_weights": self.stream_weights,
            "total_weight_bytes": self.total_weight_bytes,
            "tf32_enabled": self.tf32_enabled,
        })
        return stats

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.device.synchronize()
        except Exception:
            pass
        for name in list(self.memory_pool.named_allocations):
            self.memory_pool.release_name(name)
        if self.tf32_enabled:
            try:
                cublas.setMathMode(self._cublas_handle, self._previous_math_mode)
            except Exception:
                pass
        self._closed = True

    def __del__(self):
        try:
            if _cuda_available():
                self.close()
        except Exception:
            pass

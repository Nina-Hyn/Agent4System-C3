"""Device memory pool and asynchronous weight prefetch for C3.4.

All device storage and transfers go through CuPy: a single byte arena is
allocated with CuPy and sub-buffers are handed out as typed CuPy views, so no
PyTorch dependency is required anywhere in the numerical path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import cupy as cp


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


@dataclass
class MemoryBlock:
    arena_id: int
    offset: int
    size: int


class DeviceAllocation:
    def __init__(self, pool, block: MemoryBlock, buffer: cp.ndarray):
        self.pool = pool
        self.block = block
        self.buffer = buffer  # uint8 CuPy view into the arena
        self.freed = False

    @property
    def size(self) -> int:
        return self.block.size

    @property
    def ptr(self) -> int:
        return int(self.buffer.data.ptr)

    def free(self) -> None:
        self.pool.free(self)


class DeviceMemoryPool:
    """Best-fit CuPy arena allocator with split and adjacent-block coalescing."""

    def __init__(
        self,
        device: "int | cp.cuda.Device | str" = 0,
        arena_size: int = 64 * 1024 * 1024,
        alignment: int = 256,
    ):
        self.device = _resolve_device(device)
        self.arena_size = int(arena_size)
        self.alignment = int(alignment)
        self._arenas: List[cp.ndarray] = []
        self._free_blocks: List[MemoryBlock] = []
        self._active: Dict[int, DeviceAllocation] = {}
        self.named_allocations: Dict[str, DeviceAllocation] = {}
        self.named_tensors: Dict[str, cp.ndarray] = {}
        self.total_requested = 0
        self.peak_active_bytes = 0
        self.active_bytes = 0
        self.reuse_hits = 0

    def _new_arena(self, minimum_size: int) -> None:
        size = _align_up(max(self.arena_size, minimum_size), self.alignment)
        with self.device:
            arena = cp.empty(size, dtype=cp.uint8)
        arena_id = len(self._arenas)
        self._arenas.append(arena)
        self._free_blocks.append(MemoryBlock(arena_id, 0, size))

    def malloc(self, size_bytes: int) -> DeviceAllocation:
        requested = max(1, int(size_bytes))
        size = _align_up(requested, self.alignment)
        candidates = [
            (block.size, index, block)
            for index, block in enumerate(self._free_blocks)
            if block.size >= size
        ]
        if not candidates:
            self._new_arena(size)
            candidates = [
                (block.size, index, block)
                for index, block in enumerate(self._free_blocks)
                if block.size >= size
            ]
        _, index, block = min(candidates, key=lambda item: item[0])
        if len(self._arenas) > 1 or block.offset != 0 or block.size != self._arenas[block.arena_id].size:
            self.reuse_hits += 1
        self._free_blocks.pop(index)
        allocated = MemoryBlock(block.arena_id, block.offset, size)
        remainder = block.size - size
        if remainder:
            self._free_blocks.append(
                MemoryBlock(block.arena_id, block.offset + size, remainder)
            )
        raw = self._arenas[allocated.arena_id][allocated.offset:allocated.offset + allocated.size]
        allocation = DeviceAllocation(self, allocated, raw)
        self._active[id(allocation)] = allocation
        self.total_requested += requested
        self.active_bytes += size
        self.peak_active_bytes = max(self.peak_active_bytes, self.active_bytes)
        return allocation

    def free(self, allocation: DeviceAllocation) -> None:
        if allocation.freed:
            raise ValueError("device allocation was already freed")
        if id(allocation) not in self._active:
            raise ValueError("allocation does not belong to this pool")
        allocation.freed = True
        self._active.pop(id(allocation))
        self.active_bytes -= allocation.block.size
        self._free_blocks.append(allocation.block)
        self._coalesce()

    def _coalesce(self) -> None:
        merged: List[MemoryBlock] = []
        for block in sorted(self._free_blocks, key=lambda item: (item.arena_id, item.offset)):
            if (
                merged
                and merged[-1].arena_id == block.arena_id
                and merged[-1].offset + merged[-1].size == block.offset
            ):
                merged[-1].size += block.size
            else:
                merged.append(MemoryBlock(block.arena_id, block.offset, block.size))
        self._free_blocks = merged

    def upload_numpy(
        self,
        name: str,
        value: np.ndarray,
        stream: Optional[cp.cuda.Stream] = None,
    ) -> cp.ndarray:
        if name in self.named_tensors:
            return self.named_tensors[name]
        array = np.ascontiguousarray(value)
        allocation = self.malloc(array.nbytes)
        target = allocation.buffer[:array.nbytes].view(array.dtype).reshape(array.shape)
        if stream is None:
            target.set(array)
        else:
            with stream:
                target.set(array, stream=stream)
        self.named_allocations[name] = allocation
        self.named_tensors[name] = target
        return target

    def release_name(self, name: str) -> None:
        allocation = self.named_allocations.pop(name, None)
        self.named_tensors.pop(name, None)
        if allocation is not None and not allocation.freed:
            self.free(allocation)

    def stats(self) -> Dict[str, int]:
        return {
            "arena_count": len(self._arenas),
            "reserved_bytes": sum(int(arena.size) for arena in self._arenas),
            "active_bytes": self.active_bytes,
            "peak_active_bytes": self.peak_active_bytes,
            "free_blocks": len(self._free_blocks),
            "reuse_hits": self.reuse_hits,
            "named_allocations": len(self.named_allocations),
        }


def view_allocation(allocation: DeviceAllocation, shape, dtype) -> cp.ndarray:
    """Return a typed CuPy view backed by a pool allocation."""
    itemsize = int(np.dtype(dtype).itemsize)
    nbytes = int(np.prod(shape)) * itemsize
    if nbytes > allocation.size:
        raise ValueError(
            f"allocation of {allocation.size} bytes is too small for "
            f"shape={tuple(shape)} dtype={dtype} ({nbytes} bytes)"
        )
    return allocation.buffer[:nbytes].view(dtype).reshape(tuple(int(v) for v in shape))


class SlotBufferTable:
    """Physical slot buffers backed by the device memory pool."""

    def __init__(self, pool: DeviceMemoryPool):
        self.pool = pool
        self._slots: Dict[int, DeviceAllocation] = {}
        self._capacity: Dict[int, int] = {}
        self._slot_events: Dict[int, cp.cuda.Event] = {}
        self._slot_release_events: Dict[int, cp.cuda.Event] = {}

    def materialize(
        self,
        slot_id: int,
        array: cp.ndarray,
        stream: cp.cuda.Stream,
    ) -> cp.ndarray:
        pending = self._slot_release_events.get(slot_id)
        if pending is not None:
            stream.wait_event(pending)
        pending = self._slot_events.get(slot_id)
        if pending is not None:
            stream.wait_event(pending)
        nbytes = int(array.nbytes)
        allocation = self._slots.get(slot_id)
        if allocation is None or allocation.freed or self._capacity.get(slot_id, 0) < nbytes:
            if allocation is not None and not allocation.freed:
                allocation.free()
            allocation = self.pool.malloc(nbytes)
            self._slots[slot_id] = allocation
            self._capacity[slot_id] = allocation.size
        view = view_allocation(allocation, array.shape, array.dtype)
        with stream:
            view[...] = array
            event = cp.cuda.Event()
            event.record(stream)
        self._slot_events[slot_id] = event
        return view

    def mark_released(self, slot_id: int, event: cp.cuda.Event) -> None:
        self._slot_release_events[slot_id] = event

    def release_all(self) -> None:
        for allocation in self._slots.values():
            if not allocation.freed:
                allocation.free()
        self._slots.clear()
        self._capacity.clear()
        self._slot_events.clear()
        self._slot_release_events.clear()

    def stats(self) -> Dict[str, int]:
        return {
            "active_slots": len(self._slots),
            "slot_bytes_reserved": sum(self._capacity.values()),
        }


class WeightPrefetcher:
    """Upload upcoming weights on a dedicated CuPy copy stream."""

    def __init__(self, weights: Dict[str, np.ndarray], pool: DeviceMemoryPool):
        self.weights = weights
        self.pool = pool
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.events: Dict[str, cp.cuda.Event] = {}
        self.prefetch_log: List[str] = []

    def prefetch(self, names: Iterable[str]) -> None:
        for name in names:
            if name in self.pool.named_tensors or name in self.events:
                continue
            if name not in self.weights:
                continue
            with self.stream:
                self.pool.upload_numpy(name, self.weights[name], self.stream)
                event = cp.cuda.Event()
                event.record(self.stream)
            self.events[name] = event
            self.prefetch_log.append(name)

    def get(self, name: str, consumer_stream: cp.cuda.Stream) -> cp.ndarray:
        if name not in self.pool.named_tensors:
            self.prefetch([name])
        event = self.events.get(name)
        if event is not None:
            consumer_stream.wait_event(event)
        return self.pool.named_tensors[name]

    def release(self, name: str, consumer_done: Optional[cp.cuda.Event] = None) -> None:
        """Evict a streamed weight after its final consumer has completed."""
        if consumer_done is not None:
            consumer_done.synchronize()
        self.pool.release_name(name)
        self.events.pop(name, None)


def _resolve_device(device) -> cp.cuda.Device:
    if isinstance(device, cp.cuda.Device):
        return device
    if isinstance(device, str):
        # Accept "cuda" / "cuda:N" device strings for interface compatibility.
        if device in ("cuda", "gpu", ""):
            return cp.cuda.Device(0)
        if ":" in device:
            return cp.cuda.Device(int(device.split(":", 1)[1]))
        try:
            return cp.cuda.Device(int(device))
        except ValueError:
            return cp.cuda.Device(0)
    return cp.cuda.Device(int(device))

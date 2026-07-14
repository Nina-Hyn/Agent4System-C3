"""Reusable device workspace for im2col convolution (C3.5 memory + perf)."""

from __future__ import annotations

from typing import Optional

import cupy as cp


class ConvWorkspacePool:
    """Grow-only arena with bump-pointer allocation per conv layer."""

    def __init__(self):
        self._arena: Optional[cp.ndarray] = None
        self._capacity = 0
        self._offset = 0
        self.peak_bytes = 0

    def reset_layer(self) -> None:
        self._offset = 0

    def reserve(self, nbytes: int) -> None:
        """Pre-grow arena from :mod:`c3.perf_model` workspace estimate."""
        nbytes = max(0, int(nbytes))
        if nbytes > self._capacity:
            self._capacity = nbytes
            self._arena = cp.empty(nbytes, dtype=cp.uint8)
            self._offset = 0
            self.peak_bytes = max(self.peak_bytes, nbytes)

    def acquire_f32(self, rows: int, cols: int) -> cp.ndarray:
        nbytes = int(rows) * int(cols) * 4
        end = self._offset + nbytes
        if self._arena is None or self._capacity < end:
            self._capacity = max(self._capacity, end)
            self._arena = cp.empty(self._capacity, dtype=cp.uint8)
        view = self._arena[self._offset:end].view(cp.float32).reshape(rows, cols)
        self._offset = end
        self.peak_bytes = max(self.peak_bytes, self._offset)
        return view

    def trim(self) -> None:
        self._arena = None
        self._capacity = 0
        self._offset = 0


_GLOBAL_POOL = ConvWorkspacePool()


def global_pool() -> ConvWorkspacePool:
    return _GLOBAL_POOL

"""Hardware capability model used by the C3.2 scheduling strategy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class HardwareSpec:
    """Portable subset of accelerator properties consumed by the scheduler.

    Defaults describe the competition GPGPU contract rather than a particular
    CUDA card.  A benchmark may pass a different object with equivalent
    attributes; :mod:`c3.strategy` deliberately supports duck typing.
    """

    name: str = "aec-gpgpu"
    precisions: Tuple[str, ...] = ("fp32", "fp16", "fp8", "fp4")
    max_threads_per_block: int = 1024
    smem_bytes: int = 64 * 1024
    supports_winograd: bool = True
    supports_im2col: bool = True

    def supported_precisions(self) -> List[str]:
        return list(self.precisions)

    @property
    def shared_memory_bytes(self) -> int:
        return self.smem_bytes

    @property
    def shared_memory_per_block(self) -> int:
        return self.smem_bytes


HardwareCapabilities = HardwareSpec
DEFAULT_HARDWARE = HardwareSpec()

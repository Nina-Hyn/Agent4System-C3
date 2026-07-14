"""Public C3.2 scheduling data structures.

The aliases intentionally cover common benchmark naming conventions while the
canonical fields follow the competition specification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


_PRECISION_ALIASES = {
    "float32": "fp32", "f32": "fp32", "fp32": "fp32",
    "float16": "fp16", "f16": "fp16", "half": "fp16", "fp16": "fp16",
    "float8": "fp8", "f8": "fp8", "fp8": "fp8",
    "float4": "fp4", "f4": "fp4", "fp4": "fp4",
}


def normalize_precision(value: Any) -> str:
    if isinstance(value, PrecisionProfile):
        return value.precision
    if hasattr(value, "precision"):
        value = value.precision
    elif hasattr(value, "compute"):
        value = value.compute
    key = str(value).lower()
    return _PRECISION_ALIASES.get(key, key)


@dataclass(frozen=True, eq=False)
class PrecisionProfile:
    precision: str
    accumulation: str = "fp32"
    output: str = "fp32"

    def __post_init__(self):
        object.__setattr__(self, "precision", normalize_precision(self.precision))
        object.__setattr__(self, "accumulation", normalize_precision(self.accumulation))
        object.__setattr__(self, "output", normalize_precision(self.output))

    @property
    def compute(self) -> str:
        return self.precision

    @property
    def compute_precision(self) -> str:
        return self.precision

    @property
    def accumulator(self) -> str:
        return self.accumulation

    @property
    def accumulator_precision(self) -> str:
        return self.accumulation

    @property
    def output_precision(self) -> str:
        return self.output

    @property
    def value(self) -> str:
        return self.precision

    @property
    def dtype(self) -> str:
        return self.precision

    def __str__(self) -> str:
        return self.precision

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, PrecisionProfile):
            return (
                self.precision == other.precision
                and self.accumulation == other.accumulation
                and self.output == other.output
            )
        try:
            return self.precision == normalize_precision(other)
        except Exception:
            return False

    def __hash__(self) -> int:
        return hash((self.precision, self.accumulation, self.output))

    def __getitem__(self, key: str) -> str:
        return self.to_dict()[key]

    def get(self, key: str, default=None):
        return self.to_dict().get(key, default)

    def to_dict(self) -> Dict[str, str]:
        return {
            "precision": self.precision,
            "compute": self.precision,
            "accumulation": self.accumulation,
            "output": self.output,
        }


@dataclass
class KernelSpecRef:
    name: str
    inputs: List[str]
    outputs: List[str]
    attrs: Dict[str, Any] = field(default_factory=dict)

    @property
    def kernel_name(self) -> str:
        return self.name

    @property
    def op_type(self) -> str:
        return self.name

    @property
    def spec_name(self) -> str:
        return self.name

    @property
    def attributes(self) -> Dict[str, Any]:
        return self.attrs

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kernel_name": self.name,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "attrs": dict(self.attrs),
        }

    def __getitem__(self, key: str):
        return self.to_dict()[key]

    def get(self, key: str, default=None):
        return self.to_dict().get(key, default)


@dataclass(frozen=True)
class KernelTuningParams:
    block_x: int
    grid_x: int
    smem_bytes: int = 0
    block_y: int = 1
    block_z: int = 1
    grid_y: int = 1
    grid_z: int = 1

    @property
    def threads_per_block(self) -> int:
        return self.block_x

    @property
    def blocks(self) -> int:
        return self.grid_x

    @property
    def shared_memory_bytes(self) -> int:
        return self.smem_bytes

    def to_dict(self) -> Dict[str, int]:
        return {
            "block_x": self.block_x,
            "block_y": self.block_y,
            "block_z": self.block_z,
            "grid_x": self.grid_x,
            "grid_y": self.grid_y,
            "grid_z": self.grid_z,
            "smem_bytes": self.smem_bytes,
        }

    def __getitem__(self, key: str) -> int:
        return self.to_dict()[key]

    def get(self, key: str, default=None):
        return self.to_dict().get(key, default)


FULL_FP32 = PrecisionProfile("fp32")

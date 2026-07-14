"""Convenience facade for all public C3.2 APIs."""

from .hardware import DEFAULT_HARDWARE, HardwareCapabilities, HardwareSpec
from .kernel_ir import KernelSpecRef, KernelTuningParams, PrecisionProfile
from .strategy import (
    OperatorSchedulingStrategy,
    SchedulingStrategy,
    Strategy,
    decompose,
    default_strategy,
    hardware,
    select_precision,
    strategy,
    tune_kernel,
)

__all__ = [
    "DEFAULT_HARDWARE", "HardwareCapabilities", "HardwareSpec",
    "KernelSpecRef", "KernelTuningParams", "PrecisionProfile",
    "OperatorSchedulingStrategy", "SchedulingStrategy", "Strategy",
    "default_strategy", "strategy", "hardware",
    "select_precision", "decompose", "tune_kernel",
]

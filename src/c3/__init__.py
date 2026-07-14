"""C3: unified-IR ONNX scheduler and FP32 reference runtime."""

from .importer import import_onnx, import_onnx_graph
from .ir import Graph, Node, ValueInfo
from .executor import Executor
from .hardware import DEFAULT_HARDWARE, HardwareSpec
from .kernel_ir import KernelSpecRef, KernelTuningParams, PrecisionProfile
from .strategy import SchedulingStrategy, default_strategy
from .graph_passes import FusionPass, GraphPassPipeline
from .memory import DeviceMemoryPool, WeightPrefetcher
from .planner import ExecutionPlan, ExecutionPlanner, LifetimeMemoryPlanner

__all__ = [
    "import_onnx",
    "import_onnx_graph",
    "Graph",
    "Node",
    "ValueInfo",
    "Executor",
    "DEFAULT_HARDWARE",
    "HardwareSpec",
    "KernelSpecRef",
    "KernelTuningParams",
    "PrecisionProfile",
    "SchedulingStrategy",
    "default_strategy",
    "FusionPass",
    "GraphPassPipeline",
    "DeviceMemoryPool",
    "WeightPrefetcher",
    "ExecutionPlan",
    "ExecutionPlanner",
    "LifetimeMemoryPlanner",
]

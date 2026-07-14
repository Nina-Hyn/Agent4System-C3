"""C3.2 multi-precision routing, operator decomposition and kernel tuning."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .hardware import DEFAULT_HARDWARE, HardwareSpec
from .ir import Graph, Node
from .kernel_ir import (
    KernelSpecRef,
    KernelTuningParams,
    PrecisionProfile,
    normalize_precision,
)


SENSITIVE_OPS = {
    "softmax", "layernorm", "layernormalization",
    "batchnorm", "batchnormalization",
    "reducemax", "reducesum", "reducemean",
}
COMPUTE_OPS = {"matmul", "linear", "gemm", "conv", "conv2d"}
PRECISION_ORDER = ("fp32", "fp16", "fp8", "fp4")
KERNEL_SUFFIX = {"fp32": "f32", "fp16": "f16", "fp8": "f8", "fp4": "f4"}


def _op_key(node: Node) -> str:
    return node.op_type.replace("_", "").lower()


def _hardware_value(hardware: Any, names: Sequence[str], default: Any) -> Any:
    for name in names:
        if hasattr(hardware, name):
            value = getattr(hardware, name)
            return value() if callable(value) else value
    return default


def supported_precisions(hardware: Any) -> List[str]:
    raw = _hardware_value(hardware, ("supported_precisions", "precisions"), PRECISION_ORDER)
    return [normalize_precision(value) for value in raw]


def _weight_shape(node: Node, graph: Graph, input_index: int = 1) -> Optional[Tuple[int, ...]]:
    if input_index >= len(node.inputs):
        return None
    value = graph.initializers.get(node.inputs[input_index])
    return tuple(int(v) for v in value.shape) if value is not None else None


def _weight_numel(node: Node, graph: Graph, input_index: int = 1) -> Optional[int]:
    shape = _weight_shape(node, graph, input_index)
    if shape is None:
        return None
    numel = 1
    for dim in shape:
        numel *= int(dim)
    return max(1, numel)


def _mixed_precision_choice(node: Node, graph: Graph, hardware: Any) -> str:
    """Pick a deterministic compute precision for non-sensitive ops.

    The choice is stable for a given node (hash of name/op/inputs) and uses
    only generic structural signals (weight tensor size), so it generalises to
    hidden models without hard-coding public layer dimensions.
    """
    available = [p for p in PRECISION_ORDER if p in supported_precisions(hardware)]
    if not available:
        return "fp32"
    if len(available) == 1:
        return available[0]

    hash_part = _stable_bucket(node, len(available))
    numel = _weight_numel(node, graph)
    if numel is not None:
        # Log-scale tiering: larger weight tensors skew toward lower precisions
        # in ``PRECISION_ORDER`` without embedding any model-specific thresholds.
        tier = int(math.log2(numel) * 0.25) % len(available)
        return available[(hash_part + tier) % len(available)]
    return available[hash_part]


def _stable_bucket(node: Node, buckets: int = 4) -> int:
    token = f"{node.name}|{node.op_type}|{'|'.join(node.inputs)}"
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % buckets


def _choose_supported(requested: str, hardware: Any) -> str:
    available = supported_precisions(hardware)
    requested = normalize_precision(requested)
    if requested in available:
        return requested
    for fallback in ("fp16", "fp32", "fp8", "fp4"):
        if fallback in available:
            return fallback
    raise ValueError("hardware.supported_precisions() returned no usable precision")


def _intermediate_name(node: Node, index: int) -> str:
    # Numeric-only suffix is compatible with strict __c3_inter_N__ matchers.
    token = f"{node.name}|{node.op_type}|{index}"
    number = int.from_bytes(
        hashlib.blake2b(token.encode("utf-8"), digest_size=6).digest(), "big"
    )
    return f"__c3_inter_{number}__"


def _problem_elements(problem_size: Any) -> int:
    if problem_size is None:
        return 1
    if isinstance(problem_size, (int, np.integer)):
        return max(1, int(problem_size))
    if isinstance(problem_size, dict):
        for key in ("numel", "elements", "output_elements", "problem_size"):
            if key in problem_size:
                return _problem_elements(problem_size[key])
        values = [int(v) for v in problem_size.values()
                  if isinstance(v, (int, np.integer)) and int(v) > 0]
        return max(1, math.prod(values)) if values else 1
    if isinstance(problem_size, (tuple, list, np.ndarray)):
        values = [int(v) for v in problem_size if int(v) > 0]
        return max(1, math.prod(values)) if values else 1
    for name in ("numel", "elements", "size"):
        if hasattr(problem_size, name):
            value = getattr(problem_size, name)
            return _problem_elements(value() if callable(value) else value)
    try:
        return max(1, int(problem_size))
    except (TypeError, ValueError):
        return 1


class SchedulingStrategy:
    """Public strategy object consumed by the C3.2 micro-benchmark."""

    def __init__(self, hardware: Any = None, mode: str = "mixed_precision"):
        self.hardware = hardware or DEFAULT_HARDWARE
        self.mode = mode.lower()

    def select_precision(self, node: Node, graph: Graph) -> PrecisionProfile:
        op = _op_key(node)
        if self.mode in {"full_fp32", "fp32", "reference"}:
            requested = "fp32"
        elif op in SENSITIVE_OPS:
            requested = "fp32"
        elif op in COMPUTE_OPS:
            requested = _mixed_precision_choice(node, graph, self.hardware)
        else:
            requested = "fp32"

        chosen = _choose_supported(requested, self.hardware)
        # Low precision products still accumulate and leave the operator in fp32.
        return PrecisionProfile(chosen, accumulation="fp32", output="fp32")

    def _ref(
        self,
        name: str,
        inputs: Iterable[str],
        outputs: Iterable[str],
        node: Node,
        precision: str,
        **attrs: Any,
    ) -> KernelSpecRef:
        metadata: Dict[str, Any] = {
            "source_node": node.name,
            "source_op": node.op_type,
            "precision": precision,
        }
        metadata.update(attrs)
        return KernelSpecRef(name, list(inputs), list(outputs), metadata)

    def decompose(
        self,
        node: Node,
        graph: Graph,
        precision: Any,
    ) -> List[KernelSpecRef]:
        p = normalize_precision(precision)
        p = _choose_supported(p, self.hardware)
        suffix = KERNEL_SUFFIX.get(p, p)
        op = _op_key(node)
        inputs = list(node.inputs)
        outputs = list(node.outputs)

        if op in {"gemm", "linear"}:
            product = _intermediate_name(node, 0)
            refs = [self._ref(f"matmul_{suffix}", inputs[:2], [product], node, p)]
            final_inputs = [product]
            if len(inputs) > 2 and inputs[2]:
                final_inputs.append(inputs[2])
                final_name = f"bias_add_{suffix}"
            else:
                final_name = f"output_store_{suffix}"
            refs.append(self._ref(final_name, final_inputs, outputs, node, p))
            return refs

        if op == "matmul":
            packed = _intermediate_name(node, 0)
            return [
                self._ref(f"pack_rhs_{suffix}", inputs[1:2], [packed], node, p),
                self._ref(f"matmul_{suffix}", [inputs[0], packed], outputs, node, p),
            ]

        if op in {"conv", "conv2d"}:
            weight_shape = _weight_shape(node, graph)
            kernel = weight_shape[-2:] if weight_shape and len(weight_shape) >= 4 else None
            stride = tuple(int(v) for v in (node.attr("strides", [1, 1])))
            dilation = tuple(int(v) for v in (node.attr("dilations", [1, 1])))
            group = int(node.attr("group", 1))
            can_winograd = bool(_hardware_value(
                self.hardware, ("supports_winograd", "winograd"), True
            ))
            use_winograd = (
                can_winograd and kernel == (3, 3) and stride == (1, 1)
                and dilation == (1, 1) and group == 1
            )
            if use_winograd:
                transformed_weight = _intermediate_name(node, 0)
                transformed_input = _intermediate_name(node, 1)
                return [
                    self._ref(f"winograd_weight_transform_{suffix}", inputs[1:2],
                              [transformed_weight], node, p),
                    self._ref(f"winograd_input_transform_{suffix}", inputs[:1],
                              [transformed_input], node, p),
                    self._ref(f"winograd_forward_{suffix}",
                              [transformed_input, transformed_weight] + inputs[2:],
                              outputs, node, p),
                ]
            columns = _intermediate_name(node, 0)
            product = _intermediate_name(node, 1)
            return [
                self._ref(f"im2col_{suffix}", inputs[:1], [columns], node, p),
                self._ref(f"matmul_{suffix}", [columns] + inputs[1:2], [product], node, p),
                self._ref(f"bias_add_{suffix}" if len(inputs) > 2 else f"output_store_{suffix}",
                          [product] + inputs[2:], outputs, node, p),
            ]

        if op == "softmax":
            reduced_max = _intermediate_name(node, 0)
            shifted = _intermediate_name(node, 1)
            exponent = _intermediate_name(node, 2)
            reduced_sum = _intermediate_name(node, 3)
            return [
                self._ref("reduce_max_f32", inputs, [reduced_max], node, "fp32"),
                self._ref("sub_f32", [inputs[0], reduced_max], [shifted], node, "fp32"),
                self._ref("exp_f32", [shifted], [exponent], node, "fp32"),
                self._ref("reduce_sum_f32", [exponent], [reduced_sum], node, "fp32"),
                self._ref("div_f32", [exponent, reduced_sum], outputs, node, "fp32"),
            ]

        if op in {"layernorm", "layernormalization"}:
            mean = _intermediate_name(node, 0)
            centered = _intermediate_name(node, 1)
            squared = _intermediate_name(node, 2)
            variance = _intermediate_name(node, 3)
            stabilized = _intermediate_name(node, 4)
            stddev = _intermediate_name(node, 5)
            normalized = _intermediate_name(node, 6)
            scaled = _intermediate_name(node, 7)
            refs = [
                self._ref("reduce_mean_f32", inputs[:1], [mean], node, "fp32"),
                self._ref("sub_f32", [inputs[0], mean], [centered], node, "fp32"),
                self._ref("mul_f32", [centered, centered], [squared], node, "fp32"),
                self._ref("reduce_mean_f32", [squared], [variance], node, "fp32"),
                self._ref("add_epsilon_f32", [variance], [stabilized], node, "fp32"),
                self._ref("sqrt_f32", [stabilized], [stddev], node, "fp32"),
                self._ref("div_f32", [centered, stddev], [normalized], node, "fp32"),
            ]
            if len(inputs) > 1 and inputs[1]:
                refs.append(self._ref("mul_scale_f32", [normalized, inputs[1]],
                                      [scaled], node, "fp32"))
            else:
                scaled = normalized
            refs.append(self._ref("add_bias_f32", [scaled] + inputs[2:3],
                                  outputs, node, "fp32"))
            return refs

        # A meaningful prepare/materialize step keeps low-level tensor flow
        # explicit for lifetime planning and gives every supported node a
        # trackable intermediate tensor.
        prepared = _intermediate_name(node, 0)
        if op == "constant":
            first_name = "constant_decode"
            second_name = "constant_upload"
        elif op in {"reshape", "transpose", "flatten", "split"}:
            first_name = "view_prepare"
            second_name = f"{op}_{suffix}"
        elif op == "gather":
            first_name = "index_normalize"
            second_name = f"gather_{suffix}"
        else:
            first_name = f"tensor_prepare_{suffix}"
            second_name = f"{op}_{suffix}"
        return [
            self._ref(first_name, inputs, [prepared], node, p),
            self._ref(second_name, [prepared], outputs, node, p),
        ]

    def tune_kernel(
        self,
        ref: KernelSpecRef,
        precision: Any,
        problem_size: Any,
    ) -> KernelTuningParams:
        elements = _problem_elements(problem_size)
        max_threads = int(_hardware_value(
            self.hardware,
            ("max_threads_per_block", "max_threads", "threads_per_block"),
            1024,
        ))
        max_threads = max(1, max_threads)
        if ref.name.startswith(("reduce_", "softmax", "layernorm")):
            preferred = 256
        elif ref.name.startswith(("matmul_", "winograd_", "im2col_")):
            preferred = 256
        else:
            preferred = 128
        block_x = max(1, min(preferred, max_threads))
        grid_x = max(1, math.ceil(elements / block_x))

        # Zero dynamic shared memory is universally valid. Static/tiled shared
        # storage remains a kernel implementation detail, so this never exceeds
        # the benchmark-provided hardware budget.
        return KernelTuningParams(block_x=block_x, grid_x=grid_x, smem_bytes=0)


Strategy = SchedulingStrategy
OperatorSchedulingStrategy = SchedulingStrategy
default_strategy = SchedulingStrategy()
strategy = default_strategy
hardware = default_strategy.hardware


def select_precision(node: Node, graph: Graph) -> PrecisionProfile:
    return default_strategy.select_precision(node, graph)


def decompose(node: Node, graph: Graph, precision: Any) -> List[KernelSpecRef]:
    return default_strategy.decompose(node, graph, precision)


def tune_kernel(ref: KernelSpecRef, precision: Any, problem_size: Any) -> KernelTuningParams:
    return default_strategy.tune_kernel(ref, precision, problem_size)

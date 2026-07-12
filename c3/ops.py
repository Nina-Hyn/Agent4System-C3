"""FP32 reference implementations of the supported ONNX operators.

Phase 1 (MLP) registers ``Flatten``, ``Gemm`` and ``Relu``.
Phase 2 (ResNet-18) adds ``Conv``, ``Add`` and ``GlobalAveragePool``.
Phase 3 (Transformer) adds ``Gather``, ``LayerNormalization``, ``MatMul``,
``Constant``, ``Split``, ``Reshape``, ``Transpose``, ``Div``, ``Softmax``,
``Erf`` and ``Mul``.

Each kernel takes the resolved input arrays plus the IR node (for attributes)
and returns a list of output arrays. All math is performed in float32 to match
the PyTorch fp32 reference used for grading.
"""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from .ir import Node

# op_type -> kernel(node, inputs) -> list of outputs
_REGISTRY: Dict[str, Callable[[Node, List[np.ndarray]], List[np.ndarray]]] = {}


def register(op_type: str):
    def deco(fn):
        _REGISTRY[op_type] = fn
        return fn
    return deco


def get_kernel(op_type: str):
    return _REGISTRY.get(op_type)


def supported_ops() -> List[str]:
    return sorted(_REGISTRY.keys())


def _as_f32(x: np.ndarray) -> np.ndarray:
    if x.dtype != np.float32:
        return x.astype(np.float32)
    return x


# ---------------------------------------------------------------------------
# Flatten
# ---------------------------------------------------------------------------
@register("Flatten")
def _flatten(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    x = inputs[0]
    axis = int(node.attr("axis", 1))
    rank = x.ndim
    if axis < 0:
        axis += rank
    # Everything before `axis` collapses to dim 0, the rest to dim 1.
    if axis == 0:
        outer = 1
    else:
        outer = 1
        for d in x.shape[:axis]:
            outer *= d
    inner = 1
    for d in x.shape[axis:]:
        inner *= d
    return [x.reshape(outer, inner)]


# ---------------------------------------------------------------------------
# Gemm : Y = alpha * (A' @ B') + beta * C
#   A' = A^T if transA else A ; B' = B^T if transB else B
# ---------------------------------------------------------------------------
@register("Gemm")
def _gemm(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    a = _as_f32(inputs[0])
    b = _as_f32(inputs[1])
    c = _as_f32(inputs[2]) if len(inputs) > 2 and inputs[2] is not None else None

    alpha = float(node.attr("alpha", 1.0))
    beta = float(node.attr("beta", 1.0))
    trans_a = int(node.attr("transA", 0))
    trans_b = int(node.attr("transB", 0))

    if trans_a:
        a = a.T
    if trans_b:
        b = b.T

    y = a @ b
    if alpha != 1.0:
        y = y * np.float32(alpha)
    if c is not None:
        if beta != 1.0:
            y = y + np.float32(beta) * c
        else:
            y = y + c
    return [_as_f32(y)]


# ---------------------------------------------------------------------------
# Relu
# ---------------------------------------------------------------------------
@register("Relu")
def _relu(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    x = _as_f32(inputs[0])
    return [np.maximum(x, np.float32(0.0))]


# ---------------------------------------------------------------------------
# Add (with numpy broadcasting)
# ---------------------------------------------------------------------------
@register("Add")
def _add(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    a = _as_f32(inputs[0])
    b = _as_f32(inputs[1])
    return [_as_f32(a + b)]


# ---------------------------------------------------------------------------
# GlobalAveragePool : mean over spatial dims, keeping rank (NCHW -> NC11)
# ---------------------------------------------------------------------------
@register("GlobalAveragePool")
def _global_avg_pool(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    x = _as_f32(inputs[0])
    spatial_axes = tuple(range(2, x.ndim))
    return [_as_f32(x.mean(axis=spatial_axes, keepdims=True))]


# ---------------------------------------------------------------------------
# Conv (naive-but-correct FP32, NCHW, via im2col + matmul)
#   supports stride / padding / dilation / group
# ---------------------------------------------------------------------------
def _pair(val, default):
    """Normalise a 2D attribute into (h, w)."""
    if val is None:
        return default, default
    if isinstance(val, (list, tuple)):
        if len(val) == 1:
            return int(val[0]), int(val[0])
        return int(val[0]), int(val[1])
    return int(val), int(val)


def _im2col(xp, kH, kW, sH, sW, dH, dW, outH, outW):
    """Extract sliding patches: [N, C, kH, kW, outH, outW]."""
    N, C, Hp, Wp = xp.shape
    cols = np.empty((N, C, kH, kW, outH, outW), dtype=xp.dtype)
    for kh in range(kH):
        h0 = kh * dH
        h1 = h0 + sH * outH
        for kw in range(kW):
            w0 = kw * dW
            w1 = w0 + sW * outW
            cols[:, :, kh, kw, :, :] = xp[:, :, h0:h1:sH, w0:w1:sW]
    return cols


@register("Conv")
def _conv(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    x = _as_f32(inputs[0])          # [N, C, H, W]
    w = _as_f32(inputs[1])          # [M, C/group, kH, kW]
    bias = _as_f32(inputs[2]) if len(inputs) > 2 and inputs[2] is not None else None

    N, C, H, W = x.shape
    M = w.shape[0]
    kH, kW = w.shape[2], w.shape[3]

    sH, sW = _pair(node.attr("strides"), 1)
    dH, dW = _pair(node.attr("dilations"), 1)
    group = int(node.attr("group", 1))

    pads = node.attr("pads")
    if pads is None:
        pt = pl = pb = pr = 0
    else:
        pads = [int(p) for p in pads]
        # ONNX order: [x1_begin, x2_begin, x1_end, x2_end] = [top, left, bottom, right]
        pt, pl, pb, pr = pads[0], pads[1], pads[2], pads[3]

    if pt or pl or pb or pr:
        xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="constant")
    else:
        xp = x

    Hp, Wp = xp.shape[2], xp.shape[3]
    outH = (Hp - (dH * (kH - 1) + 1)) // sH + 1
    outW = (Wp - (dW * (kW - 1) + 1)) // sW + 1

    cols = _im2col(xp, kH, kW, sH, sW, dH, dW, outH, outW)  # [N,C,kH,kW,outH,outW]

    Cg = C // group
    Mg = M // group
    out = np.empty((N, M, outH, outW), dtype=np.float32)
    for g in range(group):
        c0, c1 = g * Cg, (g + 1) * Cg
        m0, m1 = g * Mg, (g + 1) * Mg
        cols_g = cols[:, c0:c1].reshape(N, Cg * kH * kW, outH * outW)
        w_g = w[m0:m1].reshape(Mg, Cg * kH * kW)
        # [Mg, K] x [N, K, P] -> [N, Mg, P]
        out_g = np.einsum("mk,nkp->nmp", w_g, cols_g, optimize=True)
        out[:, m0:m1] = out_g.reshape(N, Mg, outH, outW)

    if bias is not None:
        out += bias.reshape(1, M, 1, 1)
    return [out]


# ===========================================================================
# Phase 3 : Transformer operators
# ===========================================================================

# ---------------------------------------------------------------------------
# Constant : emit the embedded constant tensor (dtype preserved, NOT cast)
# ---------------------------------------------------------------------------
@register("Constant")
def _constant(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    v = node.attr("value")
    if v is not None and hasattr(v, "array"):
        return [v.array]
    if node.attr("value_float") is not None:
        return [np.asarray(node.attr("value_float"), dtype=np.float32)]
    if node.attr("value_int") is not None:
        return [np.asarray(node.attr("value_int"), dtype=np.int64)]
    if node.attr("value_floats") is not None:
        return [np.asarray(node.attr("value_floats"), dtype=np.float32)]
    if node.attr("value_ints") is not None:
        return [np.asarray(node.attr("value_ints"), dtype=np.int64)]
    raise ValueError(f"Constant node {node.name!r} has no supported value attribute")


# ---------------------------------------------------------------------------
# Gather : word-embedding lookup. indices stay int (never cast to float).
# ---------------------------------------------------------------------------
@register("Gather")
def _gather(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    data = inputs[0]
    indices = inputs[1]
    axis = int(node.attr("axis", 0))
    idx = indices.astype(np.int64) if indices.dtype != np.int64 else indices
    return [np.take(data, idx, axis=axis)]


# ---------------------------------------------------------------------------
# MatMul : batched matrix multiply with numpy broadcasting semantics
# ---------------------------------------------------------------------------
@register("MatMul")
def _matmul(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    a = _as_f32(inputs[0])
    b = _as_f32(inputs[1])
    return [_as_f32(np.matmul(a, b))]


# ---------------------------------------------------------------------------
# Mul / Div : elementwise with ONNX (numpy) broadcasting
# ---------------------------------------------------------------------------
@register("Mul")
def _mul(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    return [_as_f32(_as_f32(inputs[0]) * _as_f32(inputs[1]))]


@register("Div")
def _div(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    return [_as_f32(_as_f32(inputs[0]) / _as_f32(inputs[1]))]


# ---------------------------------------------------------------------------
# Reshape : supports 0 (copy input dim unless allowzero) and -1 (infer)
#   Returns a view whenever numpy can (no data copy for contiguous inputs).
# ---------------------------------------------------------------------------
@register("Reshape")
def _reshape(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    data = inputs[0]
    shape = [int(s) for s in np.asarray(inputs[1]).reshape(-1).tolist()]
    allowzero = int(node.attr("allowzero", 0))

    target: List[int] = []
    for i, dim in enumerate(shape):
        if dim == 0 and allowzero == 0:
            target.append(data.shape[i])       # copy the corresponding input dim
        else:
            target.append(dim)                 # includes -1 (numpy infers) and explicit 0
    return [data.reshape(target)]


# ---------------------------------------------------------------------------
# Transpose : permute axes (view, no copy)
# ---------------------------------------------------------------------------
@register("Transpose")
def _transpose(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    x = inputs[0]
    perm = node.attr("perm")
    if perm is None:
        return [np.transpose(x)]
    return [np.transpose(x, axes=[int(p) for p in perm])]


# ---------------------------------------------------------------------------
# Split : split along `axis` into sections (from input tensor or attribute)
# ---------------------------------------------------------------------------
@register("Split")
def _split(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    x = inputs[0]
    axis = int(node.attr("axis", 0))
    rank = x.ndim
    if axis < 0:
        axis += rank

    sizes = None
    if len(inputs) > 1 and inputs[1] is not None:      # opset 13+: split as input
        sizes = [int(s) for s in np.asarray(inputs[1]).reshape(-1).tolist()]
    elif node.attr("split") is not None:               # older: split as attribute
        sizes = [int(s) for s in node.attr("split")]

    num_outputs = len(node.outputs)
    if sizes is None:
        # Equal split into num_outputs pieces.
        return list(np.split(x, num_outputs, axis=axis))

    # numpy split wants cumulative boundaries.
    boundaries = np.cumsum(sizes)[:-1]
    return list(np.split(x, boundaries, axis=axis))


# ---------------------------------------------------------------------------
# Softmax : numerically stable, along `axis` (default -1 for opset 13+)
# ---------------------------------------------------------------------------
@register("Softmax")
def _softmax(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    x = _as_f32(inputs[0])
    axis = int(node.attr("axis", -1))
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    s = np.sum(e, axis=axis, keepdims=True)
    return [_as_f32(e / s)]


# ---------------------------------------------------------------------------
# Erf : Abramowitz & Stegun 7.1.26 vectorised approximation (max err 1.5e-7)
# ---------------------------------------------------------------------------
def _erf_np(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    sign = np.sign(x64)
    ax = np.abs(x64)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t
    y = 1.0 - poly * np.exp(-ax * ax)
    return (sign * y).astype(np.float32)


@register("Erf")
def _erf(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    return [_erf_np(_as_f32(inputs[0]))]


# ---------------------------------------------------------------------------
# LayerNormalization : normalise over axes [axis .. rank-1]
#   Y = (X - mean) / sqrt(var + eps) * scale + bias   (population variance)
# ---------------------------------------------------------------------------
@register("LayerNormalization")
def _layer_norm(node: Node, inputs: List[np.ndarray]) -> List[np.ndarray]:
    x = _as_f32(inputs[0])
    scale = _as_f32(inputs[1]) if len(inputs) > 1 and inputs[1] is not None else None
    bias = _as_f32(inputs[2]) if len(inputs) > 2 and inputs[2] is not None else None

    axis = int(node.attr("axis", -1))
    eps = float(node.attr("epsilon", 1e-5))
    rank = x.ndim
    if axis < 0:
        axis += rank
    norm_axes = tuple(range(axis, rank))

    # Compute in float32 to match the PyTorch fp32 reference.
    mean = x.mean(axis=norm_axes, keepdims=True)
    xc = x - mean
    var = np.mean(xc * xc, axis=norm_axes, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + np.float32(eps))
    y = xc * inv_std
    if scale is not None:
        y = y * scale
    if bias is not None:
        y = y + bias
    return [_as_f32(y)]

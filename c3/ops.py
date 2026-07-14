"""CuPy implementations of the ONNX operators used by the C3 models.

Every numerical kernel in this module operates on ``cupy.ndarray`` objects
resident on CUDA.  There is intentionally no CPU fallback: the executor
rejects systems without a CUDA device so benchmark runs cannot silently use
a host NumPy path.  The competition requires all numerical computation to go
through CuPy.
"""

from __future__ import annotations

import hashlib
from typing import Callable, Dict, List, Optional

import numpy as np
import cupy as cp

try:  # erf lives in cupyx and is required by the transformer GELU chain.
    from cupyx.scipy.special import erf as _cp_erf
except Exception:  # pragma: no cover - environment without cupyx special
    _cp_erf = None

from .ir import Node
from .conv_workspace import global_pool
from .winograd import (
    can_winograd,
    direct_conv3x3_s1,
    should_use_direct_kernel,
    should_use_winograd_execution,
    winograd_conv2d_3x3_s1,
)

Tensor = cp.ndarray
Kernel = Callable[[Node, List[Optional[Tensor]]], List[Tensor]]
_REGISTRY: Dict[str, Kernel] = {}
_FUSED_EW_KERNELS: Dict[str, cp.ElementwiseKernel] = {}
_BIAS_RELU = cp.ElementwiseKernel(
    "float32 x, float32 bias",
    "float32 y",
    "y = fmaxf(x + bias, 0.0f);",
    "c3_bias_relu",
)


_SOFTMAX_LASTDIM = cp.RawKernel(
    r"""
extern "C" __global__
void c3_softmax_lastdim(
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;
    extern __shared__ float scratch[];
    const int base = row * cols;

    float local_max = -3.402823466e+38F;
    for (int col = tid; col < cols; col += blockDim.x) {
        local_max = fmaxf(local_max, x[base + col]);
    }
    scratch[tid] = local_max;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
        __syncthreads();
    }
    const float row_max = scratch[0];

    float local_sum = 0.0f;
    for (int col = tid; col < cols; col += blockDim.x) {
        local_sum += expf(x[base + col] - row_max);
    }
    scratch[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    const float inv_sum = 1.0f / scratch[0];
    for (int col = tid; col < cols; col += blockDim.x) {
        y[base + col] = expf(x[base + col] - row_max) * inv_sum;
    }
}
""",
    "c3_softmax_lastdim",
)


_LAYERNORM_LASTDIM = cp.RawKernel(
    r"""
extern "C" __global__
void c3_layernorm_lastdim(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int rows,
    int cols,
    float epsilon
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;
    extern __shared__ float scratch[];
    const int base = row * cols;

    float local_sum = 0.0f;
    for (int col = tid; col < cols; col += blockDim.x) local_sum += x[base + col];
    scratch[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    const float mean = scratch[0] / (float)cols;

    float local_var = 0.0f;
    for (int col = tid; col < cols; col += blockDim.x) {
        const float centered = x[base + col] - mean;
        local_var += centered * centered;
    }
    scratch[tid] = local_var;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    const float inv_std = rsqrtf(scratch[0] / (float)cols + epsilon);
    for (int col = tid; col < cols; col += blockDim.x) {
        y[base + col] = (x[base + col] - mean) * inv_std * scale[col] + bias[col];
    }
}
""",
    "c3_layernorm_lastdim",
)


_RESIDUAL_LAYERNORM_LASTDIM = cp.RawKernel(
    r"""
extern "C" __global__
void c3_residual_layernorm_lastdim(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int rows,
    int cols,
    float epsilon
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;
    extern __shared__ float scratch[];
    const int base = row * cols;

    float local_sum = 0.0f;
    for (int col = tid; col < cols; col += blockDim.x) {
        local_sum += x[base + col] + residual[base + col];
    }
    scratch[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    const float mean = scratch[0] / (float)cols;

    float local_var = 0.0f;
    for (int col = tid; col < cols; col += blockDim.x) {
        const float value = x[base + col] + residual[base + col];
        const float centered = value - mean;
        local_var += centered * centered;
    }
    scratch[tid] = local_var;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    const float inv_std = rsqrtf(scratch[0] / (float)cols + epsilon);
    for (int col = tid; col < cols; col += blockDim.x) {
        const float value = x[base + col] + residual[base + col];
        y[base + col] = (value - mean) * inv_std * scale[col] + bias[col];
    }
}
""",
    "c3_residual_layernorm_lastdim",
)


_IM2COL_KP = cp.RawKernel(
    r"""
extern "C" __global__
void c3_im2col_kp(
    const float* __restrict__ x,
    float* __restrict__ columns,
    int N,
    int C,
    int H,
    int W,
    int out_h,
    int out_w,
    int kh_size,
    int kw_size,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w,
    int pad_top,
    int pad_left
) {
    const int spatial = out_h * out_w;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= spatial) return;
    const int k = blockIdx.y;
    const int n = blockIdx.z;
    const int oh = p / out_w;
    const int ow = p - oh * out_w;

    int q = k;
    const int kw = q % kw_size;
    q /= kw_size;
    const int kh = q % kh_size;
    const int c = q / kh_size;

    const int ih = oh * stride_h - pad_top + kh * dilation_h;
    const int iw = ow * stride_w - pad_left + kw * dilation_w;
    float value = 0.0f;
    if ((unsigned)ih < (unsigned)H && (unsigned)iw < (unsigned)W) {
        value = x[((n * C + c) * H + ih) * W + iw];
    }
    const int rows = N * spatial;
    columns[k * rows + n * spatial + p] = value;
}
""",
    "c3_im2col_kp",
)


_IM2COL_3X3_P1_KP = cp.RawKernel(
    r"""
extern "C" __global__
void c3_im2col_3x3_p1_kp(
    const float* __restrict__ x,
    float* __restrict__ columns,
    int N,
    int C,
    int H,
    int W,
    int out_w,
    int spatial,
    int rows,
    int stride,
    int out_w_shift
) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= spatial) return;
    const int k = blockIdx.y;
    const int n = blockIdx.z;

    // ResNet feature-map widths are powers of two.  Replacing p/out_w and
    // p%out_w by a shift/mask removes the hottest dynamic integer division
    // from im2col.  The 3x3 decomposition is constant-divisor arithmetic.
    const int oh = p >> out_w_shift;
    const int ow = p & (out_w - 1);
    const int c = k / 9;
    const int rem = k - c * 9;
    const int kh = rem / 3;
    const int kw = rem - kh * 3;
    const int ih = oh * stride - 1 + kh;
    const int iw = ow * stride - 1 + kw;

    float value = 0.0f;
    if ((unsigned)ih < (unsigned)H && (unsigned)iw < (unsigned)W) {
        value = x[((n * C + c) * H + ih) * W + iw];
    }
    columns[k * rows + n * spatial + p] = value;
}
""",
    "c3_im2col_3x3_p1_kp",
)


def register(op_type: str):
    def deco(fn: Kernel) -> Kernel:
        _REGISTRY[op_type] = fn
        return fn
    return deco


def get_kernel(op_type: str):
    return _REGISTRY.get(op_type)


def supported_ops() -> List[str]:
    return sorted(_REGISTRY.keys())


def _as_f32(x: Tensor) -> Tensor:
    return x if x.dtype == cp.float32 else x.astype(cp.float32)


def _metadata_list(x: Tensor) -> List[int]:
    """Read a tiny shape/split tensor as host-side execution metadata."""
    return [int(v) for v in cp.asnumpy(x).reshape(-1).tolist()]


def _reduction_threads(width: int) -> int:
    threads = 1
    while threads < int(width) and threads < 256:
        threads <<= 1
    return threads


def _softmax_lastdim(x: Tensor) -> Tensor:
    x = cp.ascontiguousarray(_as_f32(x))
    cols = int(x.shape[-1])
    rows = int(x.size) // cols
    threads = _reduction_threads(cols)
    out = cp.empty_like(x)
    _SOFTMAX_LASTDIM(
        (rows,),
        (threads,),
        (x, out, rows, cols),
        shared_mem=threads * 4,
    )
    return out


def _layernorm_lastdim(
    x: Tensor,
    scale: Tensor,
    bias: Tensor,
    epsilon: float,
) -> Tensor:
    x = cp.ascontiguousarray(_as_f32(x))
    scale = cp.ascontiguousarray(_as_f32(scale))
    bias = cp.ascontiguousarray(_as_f32(bias))
    cols = int(x.shape[-1])
    rows = int(x.size) // cols
    threads = _reduction_threads(cols)
    out = cp.empty_like(x)
    _LAYERNORM_LASTDIM(
        (rows,),
        (threads,),
        (x, scale, bias, out, rows, cols, cp.float32(epsilon)),
        shared_mem=threads * 4,
    )
    return out


def _pair(value, default: int):
    if value is None:
        return default, default
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return int(value[0]), int(value[0])
        return int(value[0]), int(value[1])
    return int(value), int(value)


@register("Flatten")
def _flatten(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    x = inputs[0]
    axis = int(node.attr("axis", 1))
    if axis < 0:
        axis += x.ndim
    outer = int(np.prod(x.shape[:axis])) if axis else 1
    inner = int(np.prod(x.shape[axis:]))
    return [x.reshape(outer, inner)]


@register("Identity")
def _identity(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    return [inputs[0]]


@register("Gemm")
def _gemm(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    a = _as_f32(inputs[0])
    b = _as_f32(inputs[1])
    c = _as_f32(inputs[2]) if len(inputs) > 2 and inputs[2] is not None else None

    if int(node.attr("transA", 0)):
        a = cp.swapaxes(a, -2, -1)
    if int(node.attr("transB", 0)):
        b = cp.swapaxes(b, -2, -1)

    y = cp.matmul(a, b)
    alpha = float(node.attr("alpha", 1.0))
    beta = float(node.attr("beta", 1.0))
    if alpha != 1.0:
        y = y * alpha
    if c is not None:
        y = y + (c if beta == 1.0 else c * beta)
    return [y]


@register("Relu")
def _relu(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    return [cp.maximum(_as_f32(inputs[0]), cp.float32(0))]


@register("Add")
def _add(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    return [_as_f32(inputs[0]) + _as_f32(inputs[1])]


@register("Mul")
def _mul(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    return [_as_f32(inputs[0]) * _as_f32(inputs[1])]


@register("Div")
def _div(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    return [_as_f32(inputs[0]) / _as_f32(inputs[1])]


@register("GlobalAveragePool")
def _global_avg_pool(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    x = _as_f32(inputs[0])
    return [x.mean(axis=tuple(range(2, x.ndim)), keepdims=True)]


def _im2col(x: Tensor, kh: int, kw: int, sh: int, sw: int,
            dh: int, dw: int) -> Tensor:
    """Return windows of shape (N, Cin, out_h, out_w, kh, kw) as a view."""
    n, c, h, w = x.shape
    out_h = (h - (dh * (kh - 1) + 1)) // sh + 1
    out_w = (w - (dw * (kw - 1) + 1)) // sw + 1
    sn, sc, shb, swb = x.strides
    shape = (n, c, out_h, out_w, kh, kw)
    strides = (sn, sc, shb * sh, swb * sw, shb * dh, swb * dw)
    return cp.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)


@register("Conv")
def _conv(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    return _conv_impl(node, inputs, fuse_relu=False)


def _conv_impl(
    node: Node,
    inputs: List[Optional[Tensor]],
    *,
    fuse_relu: bool,
) -> List[Tensor]:
    x = cp.ascontiguousarray(_as_f32(inputs[0]))
    weight = _as_f32(inputs[1])
    bias = _as_f32(inputs[2]) if len(inputs) > 2 and inputs[2] is not None else None
    sh, sw = _pair(node.attr("strides"), 1)
    dh, dw = _pair(node.attr("dilations"), 1)
    group = int(node.attr("group", 1))

    pads = node.attr("pads") or [0, 0, 0, 0]
    pt, pl, pb, pr = [int(v) for v in pads]

    n, cin, in_h, in_w = x.shape
    cout, cin_g, kh, kw = weight.shape

    if can_winograd(kh, kw, sh, sw, dh, dw, group):
        padded_h, padded_w = in_h + pt + pb, in_w + pl + pr
        use_winograd = should_use_winograd_execution(
            n, cin_g, cout, padded_h, padded_w
        )
        use_direct = should_use_direct_kernel(cin_g, cout)
        if use_winograd or use_direct:
            padded = (
                cp.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
                if pt or pl or pb or pr else x
            )
        if use_winograd:
            out = winograd_conv2d_3x3_s1(padded, weight, bias=bias)
            return [cp.maximum(out, cp.float32(0)) if fuse_relu else out]
        if use_direct:
            out = direct_conv3x3_s1(padded, weight, bias=bias)
            return [cp.maximum(out, cp.float32(0)) if fuse_relu else out]

    out_h = (in_h + pt + pb - (dh * (kh - 1) + 1)) // sh + 1
    out_w = (in_w + pl + pr - (dw * (kw - 1) + 1)) // sw + 1

    if group == 1:
        rows = n * out_h * out_w
        kcols = cin_g * kh * kw
        pool = global_pool()
        pool.reset_layer()
        # KxP keeps the spatial/sample dimension contiguous for cuBLAS and
        # avoids its slower transposed-output path on the target GPU.
        workspace = pool.acquire_f32(kcols, rows)
        spatial = out_h * out_w
        threads = min(256, _reduction_threads(spatial))
        grid = ((spatial + threads - 1) // threads, kcols, n)
        if (
            kh == kw == 3
            and dh == dw == 1
            and pt == pl == pb == pr == 1
            and sh == sw
            and sh in (1, 2)
            and out_w > 0
            and out_w & (out_w - 1) == 0
        ):
            _IM2COL_3X3_P1_KP(
                grid,
                (threads,),
                (
                    x,
                    workspace,
                    n,
                    cin,
                    in_h,
                    in_w,
                    out_w,
                    spatial,
                    rows,
                    sh,
                    out_w.bit_length() - 1,
                ),
            )
        else:
            _IM2COL_KP(
                grid,
                (threads,),
                (
                    x,
                    workspace,
                    n,
                    cin,
                    in_h,
                    in_w,
                    out_h,
                    out_w,
                    kh,
                    kw,
                    sh,
                    sw,
                    dh,
                    dw,
                    pt,
                    pl,
                ),
            )
        wmat = weight.reshape(cout, kcols)
        gemm_out = cp.empty((cout, rows), dtype=cp.float32)
        cp.matmul(wmat, workspace, out=gemm_out)
        out = gemm_out.reshape(cout, n, out_h, out_w).transpose(1, 0, 2, 3)
    else:
        padded = (
            cp.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
            if pt or pl or pb or pr else x
        )
        windows = _im2col(padded, kh, kw, sh, sw, dh, dw)
        cout_g = cout // group
        outs = []
        for g in range(group):
            wsub = windows[:, g * cin_g:(g + 1) * cin_g]
            rows = n * out_h * out_w
            kcols = cin_g * kh * kw
            pool = global_pool()
            pool.reset_layer()
            workspace = pool.acquire_f32(rows, kcols)
            workspace[...] = wsub.transpose(0, 2, 3, 1, 4, 5).reshape(rows, kcols)
            wmat = weight[g * cout_g:(g + 1) * cout_g].reshape(cout_g, kcols)
            gemm_out = cp.empty((rows, cout_g), dtype=cp.float32)
            cp.matmul(workspace, wmat.T, out=gemm_out)
            part = gemm_out.reshape(n, out_h, out_w, cout_g)
            outs.append(part)
        out = cp.concatenate(outs, axis=3).transpose(0, 3, 1, 2)

    if bias is not None:
        shaped_bias = bias.reshape(1, cout, 1, 1)
        out = _BIAS_RELU(out, shaped_bias) if fuse_relu else out + shaped_bias
    elif fuse_relu:
        out = cp.maximum(out, cp.float32(0))
    return [out]


@register("Constant")
def _constant(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    value = node.attr("value")
    if value is not None and hasattr(value, "array"):
        return [cp.asarray(value.array)]
    if node.attr("value_float") is not None:
        return [cp.asarray(node.attr("value_float"), dtype=cp.float32)]
    if node.attr("value_int") is not None:
        return [cp.asarray(node.attr("value_int"), dtype=cp.int64)]
    if node.attr("value_floats") is not None:
        return [cp.asarray(node.attr("value_floats"), dtype=cp.float32)]
    if node.attr("value_ints") is not None:
        return [cp.asarray(node.attr("value_ints"), dtype=cp.int64)]
    raise ValueError(f"Constant node {node.name!r} has no supported value attribute")


@register("Gather")
def _gather(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    data = inputs[0]
    indices = inputs[1].astype(cp.int64)
    axis = int(node.attr("axis", 0))
    if axis < 0:
        axis += data.ndim
    indices = cp.remainder(indices, data.shape[axis])
    return [cp.take(data, indices, axis=axis)]


@register("MatMul")
def _matmul(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    return [cp.matmul(_as_f32(inputs[0]), _as_f32(inputs[1]))]


@register("Reshape")
def _reshape(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    data = inputs[0]
    requested = node.attr("_static_shape")
    if requested is None:
        requested = _metadata_list(inputs[1])
    allowzero = int(node.attr("allowzero", 0))
    target = [
        int(data.shape[i]) if dim == 0 and not allowzero else int(dim)
        for i, dim in enumerate(requested)
    ]
    if any(dim == -1 for dim in target):
        known = int(np.prod([dim for dim in target if dim != -1] or [1]))
        fill = int(data.size) // known
        target = [fill if dim == -1 else dim for dim in target]
    return [data.reshape(tuple(target))]


@register("Transpose")
def _transpose(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    x = inputs[0]
    perm = node.attr("perm")
    if perm is None:
        perm = list(reversed(range(x.ndim)))
    return [cp.transpose(x, [int(p) for p in perm])]


@register("Split")
def _split(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    x = inputs[0]
    axis = int(node.attr("axis", 0))
    if node.attr("_static_split") is not None:
        sizes = [int(v) for v in node.attr("_static_split")]
    elif len(inputs) > 1 and inputs[1] is not None:
        sizes = _metadata_list(inputs[1])
    elif node.attr("split") is not None:
        sizes = [int(v) for v in node.attr("split")]
    else:
        if x.shape[axis] % len(node.outputs) != 0:
            raise ValueError(f"Split node {node.name!r} cannot split dimension equally")
        sizes = [x.shape[axis] // len(node.outputs)] * len(node.outputs)
    # cupy.split expects section *boundaries*, not sizes.
    boundaries = np.cumsum(sizes)[:-1].tolist()
    # Return views; the execution planner materialises them only when a
    # downstream contiguous buffer is actually useful.
    return list(cp.split(x, boundaries, axis=axis))


@register("Softmax")
def _softmax(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    x = _as_f32(inputs[0])
    axis = int(node.attr("axis", -1))
    if axis in (-1, x.ndim - 1):
        return [_softmax_lastdim(x)]
    shifted = x - x.max(axis=axis, keepdims=True)
    exp = cp.exp(shifted)
    return [exp / exp.sum(axis=axis, keepdims=True)]


@register("Erf")
def _erf(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    x = _as_f32(inputs[0])
    if _cp_erf is None:
        raise RuntimeError("cupyx.scipy.special.erf is unavailable")
    return [_cp_erf(x)]


@register("LayerNormalization")
def _layer_norm(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    x = _as_f32(inputs[0])
    scale = _as_f32(inputs[1]) if len(inputs) > 1 and inputs[1] is not None else None
    bias = _as_f32(inputs[2]) if len(inputs) > 2 and inputs[2] is not None else None
    axis = int(node.attr("axis", -1))
    if axis < 0:
        axis += x.ndim
    if axis == x.ndim - 1 and scale is not None and bias is not None:
        return [_layernorm_lastdim(x, scale, bias, float(node.attr("epsilon", 1e-5)))]
    axes = tuple(range(axis, x.ndim))
    eps = float(node.attr("epsilon", 1e-5))
    mean = x.mean(axis=axes, keepdims=True)
    centered = x - mean
    var = (centered * centered).mean(axis=axes, keepdims=True)
    normalized = centered / cp.sqrt(var + eps)
    if scale is not None:
        normalized = normalized * scale
    if bias is not None:
        normalized = normalized + bias
    return [normalized]


@register("BatchNormalization")
@register("BatchNorm")
def _batch_norm(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    x = _as_f32(inputs[0])
    scale = _as_f32(inputs[1])
    bias = _as_f32(inputs[2])
    mean = _as_f32(inputs[3])
    variance = _as_f32(inputs[4])
    shape = [1, x.shape[1]] + [1] * (x.ndim - 2)
    eps = float(node.attr("epsilon", 1e-5))
    y = (x - mean.reshape(shape)) / cp.sqrt(variance.reshape(shape) + eps)
    y = y * scale.reshape(shape) + bias.reshape(shape)
    return [y]


@register("Dropout")
def _dropout(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    # Deployment graphs run in inference mode, where Dropout is identity.
    x = inputs[0]
    outputs = [x]
    if len(node.outputs) > 1:
        outputs.append(cp.ones_like(x, dtype=cp.bool_))
    return outputs


def _execute_fused_elementwise(
    node: Node,
    inputs: List[Optional[Tensor]],
) -> List[Tensor]:
    """Compile a matched elementwise chain into one broadcasting CUDA kernel."""
    subnodes = node.attr("_fused_nodes", [])
    supported = {"Add", "Mul", "Div", "Relu", "Erf"}
    if not subnodes or any(subnode.op_type not in supported for subnode in subnodes):
        return _execute_fused(node, inputs)

    expr = {name: f"x{index}" for index, name in enumerate(node.inputs)}
    statements = []
    signature_parts = []
    for index, subnode in enumerate(subnodes):
        args = [expr.get(name) for name in subnode.inputs if name]
        if any(value is None for value in args):
            return _execute_fused(node, inputs)
        if subnode.op_type == "Add":
            value = f"({args[0]} + {args[1]})"
        elif subnode.op_type == "Mul":
            value = f"({args[0]} * {args[1]})"
        elif subnode.op_type == "Div":
            value = f"({args[0]} / {args[1]})"
        elif subnode.op_type == "Relu":
            value = f"fmaxf({args[0]}, 0.0f)"
        else:
            value = f"erff({args[0]})"
        local = f"v{index}"
        statements.append(f"const float {local} = {value};")
        signature_parts.append(subnode.op_type)
        for output_name in subnode.outputs:
            if output_name:
                expr[output_name] = local

    if any(name not in expr for name in node.outputs):
        return _execute_fused(node, inputs)
    statements.extend(
        f"y{index} = {expr[name]};" for index, name in enumerate(node.outputs)
    )
    signature = "_".join(signature_parts) + f"_{len(node.inputs)}_{len(node.outputs)}"
    key = hashlib.blake2b(signature.encode("utf-8"), digest_size=8).hexdigest()
    kernel = _FUSED_EW_KERNELS.get(key)
    if kernel is None:
        in_params = ", ".join(
            f"float32 x{index}" for index in range(len(node.inputs))
        )
        out_params = ", ".join(
            f"float32 y{index}" for index in range(len(node.outputs))
        )
        kernel = cp.ElementwiseKernel(
            in_params,
            out_params,
            "\n".join(statements),
            f"c3_fused_ew_{key}",
        )
        _FUSED_EW_KERNELS[key] = kernel

    values = [_as_f32(value) for value in inputs]
    produced = kernel(*values)
    if len(node.outputs) == 1:
        return [produced]
    return list(produced)


def _execute_fused_softmax(
    node: Node,
    inputs: List[Optional[Tensor]],
) -> List[Tensor]:
    subnodes = node.attr("_fused_nodes", [])
    softmax = next((item for item in subnodes if item.op_type == "Softmax"), None)
    if softmax is None or len(node.outputs) != 1:
        return _execute_fused(node, inputs)
    axis = int(softmax.attr("axis", -1))
    x = inputs[0]
    if axis not in (-1, x.ndim - 1):
        return _execute_fused(node, inputs)
    return [_softmax_lastdim(x)]


def _execute_fused_residual_norm(
    node: Node,
    inputs: List[Optional[Tensor]],
) -> List[Tensor]:
    subnodes = node.attr("_fused_nodes", [])
    if len(subnodes) != 2 or subnodes[0].op_type != "Add" or subnodes[1].op_type not in {
        "LayerNormalization", "LayerNorm"
    }:
        return _execute_fused(node, inputs)
    add, norm = subnodes
    axis = int(norm.attr("axis", -1))
    values = {name: value for name, value in zip(node.inputs, inputs)}
    if axis not in (-1, values[add.inputs[0]].ndim - 1) or len(norm.inputs) < 3:
        return _execute_fused(node, inputs)
    x = cp.ascontiguousarray(_as_f32(values[add.inputs[0]]))
    residual = cp.ascontiguousarray(_as_f32(values[add.inputs[1]]))
    scale = cp.ascontiguousarray(_as_f32(values[norm.inputs[1]]))
    bias = cp.ascontiguousarray(_as_f32(values[norm.inputs[2]]))
    cols = int(x.shape[-1])
    rows = int(x.size) // cols
    threads = _reduction_threads(cols)
    out = cp.empty_like(x)
    _RESIDUAL_LAYERNORM_LASTDIM(
        (rows,),
        (threads,),
        (
            x,
            residual,
            scale,
            bias,
            out,
            rows,
            cols,
            cp.float32(norm.attr("epsilon", 1e-5)),
        ),
        shared_mem=threads * 4,
    )
    return [out]


def _execute_fused_matmul_bias(
    node: Node,
    inputs: List[Optional[Tensor]],
) -> List[Tensor]:
    subnodes = node.attr("_fused_nodes", [])
    if len(subnodes) == 2 and subnodes[0].op_type == "MatMul" and subnodes[1].op_type == "Add":
        matmul, add = subnodes
        values = {name: value for name, value in zip(node.inputs, inputs)}
        out = cp.matmul(_as_f32(values[matmul.inputs[0]]), _as_f32(values[matmul.inputs[1]]))
        other = next((name for name in add.inputs if name not in matmul.outputs), None)
        if other is not None and other in values:
            cp.add(out, _as_f32(values[other]), out=out)
            return [out]
    return _execute_fused(node, inputs)


def _execute_fused_conv(
    node: Node,
    inputs: List[Optional[Tensor]],
) -> List[Tensor]:
    """Execute BN-folded Conv(+ReLU) with a fused output epilogue."""
    subnodes = node.attr("_fused_nodes", [])
    if not subnodes or subnodes[0].op_type != "Conv":
        return _execute_fused(node, inputs)
    # A real BatchNormalization node still needs the general semantic path.
    if any(item.op_type in {"BatchNormalization", "BatchNorm"} for item in subnodes[1:]):
        return _execute_fused(node, inputs)
    if any(item.op_type != "Relu" for item in subnodes[1:]):
        return _execute_fused(node, inputs)
    values = {name: value for name, value in zip(node.inputs, inputs)}
    conv_inputs = [None if name == "" else values[name] for name in subnodes[0].inputs]
    return _conv_impl(
        subnodes[0],
        conv_inputs,
        fuse_relu=any(item.op_type == "Relu" for item in subnodes[1:]),
    )


def _execute_fused(node: Node, inputs: List[Optional[Tensor]]) -> List[Tensor]:
    env = {name: value for name, value in zip(node.inputs, inputs) if name}
    subnodes = node.attr("_fused_nodes", [])
    if not subnodes:
        raise ValueError(f"fused node {node.name!r} does not contain original nodes")
    for subnode in subnodes:
        kernel = get_kernel(subnode.op_type)
        if kernel is None:
            raise ValueError(
                f"fused node {node.name!r} contains unsupported op {subnode.op_type!r}"
            )
        resolved = [None if name == "" else env[name] for name in subnode.inputs]
        produced = kernel(subnode, resolved)
        for name, value in zip(subnode.outputs, produced):
            if name:
                env[name] = value
    return [env[name] for name in node.outputs]


register("FusedMatMulBias")(_execute_fused_matmul_bias)
register("FusedConv2dBatchNorm")(_execute_fused_conv)
register("FusedEWChain")(_execute_fused_elementwise)
register("FusedSoftmaxDropout")(_execute_fused_softmax)
register("FusedResidualNorm")(_execute_fused_residual_norm)

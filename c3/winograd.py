"""3x3 stride-1 convolution helpers for C3.5 execution and C3.2 planning.

* **C3.5 execution** — thin layers use a fused direct CUDA kernel; wide layers
  use im2col + cuBLAS GEMM (faster than our CuPy Winograd einsum path on H200).
* **C3.2 planning** — ``can_winograd`` / ``winograd_conv2d_3x3_s1`` expose the
  correct F(2,3) Cook-Toom transforms (TVM matrices) for strategy decomposition.
"""

from __future__ import annotations

import cupy as cp

# F(2,3) Cook-Toom matrices (TVM winograd_util, verified vs direct conv).
_A = cp.asarray(
    [[1.0, 0.0], [1.0, -1.0], [1.0, 1.0], [0.0, 1.0]],
    dtype=cp.float32,
)
_B = cp.asarray(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=cp.float32,
)
_G = cp.asarray(
    [
        [1.0, 0.0, 0.0],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=cp.float32,
)
_BT = _B.T
_AT = _A.T

_WEIGHT_CACHE: dict[int, cp.ndarray] = {}

_DIRECT3X3 = cp.RawKernel(
    r"""
extern "C" __global__
void direct_conv3x3_s1_fwd(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C_in, int C_out, int H, int W, int has_bias, int tile_offset
) {
    const int out_w = W - 2;
    const int out_h = H - 2;
    const int ow = blockIdx.x * blockDim.x + threadIdx.x;
    const int oh = blockIdx.y * blockDim.y + threadIdx.y;
    if (ow >= out_w || oh >= out_h) return;

    const int idx = blockIdx.z + tile_offset;
    const int oc = idx % C_out;
    const int n = idx / C_out;
    if (n >= N) return;
    const int out_hw = out_h * out_w;
    const int in_hw = H * W;
    const int in_plane = C_in * in_hw;
    const int out_plane = C_out * out_hw;

    float acc = 0.f;
    const int base_in = n * in_plane;
    const int base_w = oc * C_in * 9;

    for (int ic = 0; ic < C_in; ++ic) {
        const int in_c = base_in + ic * in_hw;
        const int w_c = base_w + ic * 9;
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = oh + kh;
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const int iw = ow + kw;
                acc += input[in_c + ih * W + iw] * weight[w_c + kh * 3 + kw];
            }
        }
    }
    if (has_bias) {
        acc += bias[oc];
    }
    output[n * out_plane + oc * out_hw + oh * out_w + ow] = acc;
}
""",
    "direct_conv3x3_s1_fwd",
)


def clear_weight_cache() -> None:
    _WEIGHT_CACHE.clear()


def can_winograd(
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    dh: int,
    dw: int,
    group: int,
) -> bool:
    """Whether F(2,3) Winograd applies (C3.2 planning and optional execution)."""
    return (
        group == 1
        and kh == 3
        and kw == 3
        and sh == 1
        and sw == 1
        and dh == 1
        and dw == 1
    )


def should_use_direct_kernel(cin: int, cout: int) -> bool:
    """Direct kernel wins on thin layers; wide layers should use im2col GEMM."""
    return cin * cout <= 1024


def should_use_winograd_execution(
    batch: int,
    cin: int,
    cout: int,
    height: int,
    width: int,
) -> bool:
    """CuPy Winograd einsum is slower than cuBLAS and OOMs on large feature maps."""
    del batch, cin, cout, height, width
    return False


def _transform_weights(weight: cp.ndarray) -> cp.ndarray:
    key = int(weight.data.ptr)
    cached = _WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached

    cout, cin, _, _ = weight.shape
    w = weight.reshape(cout, cin, 3, 3)
    u = cp.einsum("ij,ocjk,kl->ocil", _G, w, _G.T)
    _WEIGHT_CACHE[key] = u
    return u


def _extract_tiles(x: cp.ndarray) -> tuple[cp.ndarray, int, int, int, int]:
    n, c, h, w = x.shape
    out_h, out_w = h - 2, w - 2
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"input too small for 3x3 conv: {x.shape}")

    pad_h = (2 - out_h % 2) % 2
    pad_w = (2 - out_w % 2) % 2
    if pad_h or pad_w:
        x = cp.pad(x, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)))
        h, w = x.shape[2], x.shape[3]
        out_h, out_w = h - 2, w - 2

    tiles_h = (out_h + 1) // 2
    tiles_w = (out_w + 1) // 2
    sn, sc, shb, swb = x.strides
    patches = cp.lib.stride_tricks.as_strided(
        x,
        shape=(n, c, tiles_h, tiles_w, 4, 4),
        strides=(sn, sc, shb * 2, swb * 2, shb, swb),
    )
    return patches, out_h, out_w, tiles_h, tiles_w


def winograd_conv2d_3x3_s1(
    x: cp.ndarray,
    weight: cp.ndarray,
    *,
    bias: cp.ndarray | None = None,
) -> cp.ndarray:
    """NCHW FP32 Winograd F(2,3); *x* must already include ONNX padding."""
    if x.dtype != cp.float32:
        x = x.astype(cp.float32)
    if weight.dtype != cp.float32:
        weight = weight.astype(cp.float32)

    n = x.shape[0]
    cout, cin, _, _ = weight.shape
    u = _transform_weights(weight)

    patches, out_h, out_w, tiles_h, tiles_w = _extract_tiles(x)
    n_tiles = n * tiles_h * tiles_w

    flat = patches.transpose(0, 2, 3, 1, 4, 5).reshape(n_tiles, cin, 4, 4)
    v = cp.einsum("ij,bcjk,km->bcim", _BT, flat, _B)
    m = cp.einsum("ocf,bcf->obf", u.reshape(cout, cin, 16), v.reshape(n_tiles, cin, 16))
    m = m.reshape(cout, n_tiles, 4, 4)

    tile_out = cp.einsum("ij,objk,kl->obil", _AT, m, _A)
    tile_out = tile_out.transpose(1, 0, 2, 3).reshape(n, tiles_h, tiles_w, cout, 2, 2)
    tile_out = tile_out.transpose(0, 3, 1, 4, 2, 5)

    out = tile_out.reshape(n, cout, tiles_h * 2, tiles_w * 2)
    out = out[:, :, :out_h, :out_w]

    if bias is not None:
        out = out + bias.reshape(1, cout, 1, 1)
    return cp.ascontiguousarray(out)


def direct_conv3x3_s1(
    x: cp.ndarray,
    weight: cp.ndarray,
    *,
    bias: cp.ndarray | None = None,
) -> cp.ndarray:
    """Fused direct 3x3 / stride-1 kernel for thin channel layers."""
    if x.dtype != cp.float32:
        x = x.astype(cp.float32)
    if weight.dtype != cp.float32:
        weight = weight.astype(cp.float32)

    n, _, h, w = x.shape
    cout, cin, _, _ = weight.shape
    out_h, out_w = h - 2, w - 2
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"input too small for 3x3 conv: {x.shape}")

    out = cp.empty((n, cout, out_h, out_w), dtype=cp.float32)
    bias_ptr = bias if bias is not None else cp.empty(1, dtype=cp.float32)
    has_bias = 1 if bias is not None else 0

    threads = (16, 16, 1)
    grid_x = (out_w + threads[0] - 1) // threads[0]
    grid_y = (out_h + threads[1] - 1) // threads[1]
    total_tiles = n * cout
    max_z = 65535
    for tile_offset in range(0, total_tiles, max_z):
        z_count = min(max_z, total_tiles - tile_offset)
        blocks = (grid_x, grid_y, z_count)
        _DIRECT3X3(
            blocks,
            threads,
            (
                x,
                weight,
                bias_ptr,
                out,
                n,
                cin,
                cout,
                h,
                w,
                has_bias,
                tile_offset,
            ),
        )
    return out

"""Fused Triton kernels for inference-path model operations (RMSNorm, RoPE).

During eager decode of a 27-layer model, PyTorch's unfused ``RMSNorm`` (8 kernel
launches per call, 82 calls/step) and ``apply_rope`` (~8 launches per call, 54
calls/step) account for over half of all CUDA kernel launches.  The two kernels
below collapse each operation into a single launch while preserving DeepSeek-V2's
exact rounding semantics:

* :func:`fused_rms_norm` accumulates the mean square in float32, casts the
  normalised vector back to the input dtype *before* multiplying by the learned
  gain (matching ``DeepseekV2RMSNorm``).
* :func:`fused_apply_rope` de-interleaves ``(x_0, y_0, x_1, y_1, ...)`` and
  rotates each plane with ``cos``/``sin`` in one pass without intermediate
  transposes or concatenations.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
    x_f32 = x.to(tl.float32)
    var = tl.sum(x_f32 * x_f32, axis=0) / N
    rstd = tl.math.rsqrt(var + eps)
    # Cast back before applying the gain, matching DeepseekV2RMSNorm exactly.
    normed = (x_f32 * rstd).to(x.dtype)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    tl.store(y_ptr + row * stride_y + cols, normed * w, mask=mask)


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused RMSNorm for CUDA inference tensors (``bfloat16`` / ``float16``)."""
    shape = x.shape
    N = shape[-1]
    x2 = x.contiguous().view(-1, N)
    y = torch.empty_like(x2)
    block_n = triton.next_power_of_2(N)
    warps = 8 if block_n >= 4096 else (4 if block_n >= 1024 else 2)
    _rms_norm_kernel[(x2.shape[0],)](
        x2, weight, y, x2.stride(0), y.stride(0), N, eps, BLOCK_N=block_n, num_warps=warps
    )
    return y.view(shape)


@triton.jit
def _apply_rope_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    y_ptr,
    stride_xr,
    stride_cr,
    stride_sr,
    stride_yr,
    N_HEADS,
    HALF: tl.constexpr,
):
    """De-interleave and rotate ``x[..., 2 * HALF]`` in one coalesced pass.

    ``cos`` and ``sin`` are indexed by ``row // N_HEADS`` so one ``[B, T, D]``
    table broadcasts over all ``H`` heads without expanding or copying.
    """
    row = tl.program_id(0)
    cs_row = row // N_HEADS
    offs = tl.arange(0, HALF)
    xb = x_ptr + row * stride_xr
    # De-interleave (x0, y0, x1, y1, ...) -> x_even = x_i, x_odd = y_i.
    x_even = tl.load(xb + offs * 2)
    x_odd = tl.load(xb + offs * 2 + 1)
    c_lo = tl.load(cos_ptr + cs_row * stride_cr + offs)
    c_hi = tl.load(cos_ptr + cs_row * stride_cr + HALF + offs)
    s_lo = tl.load(sin_ptr + cs_row * stride_sr + offs)
    s_hi = tl.load(sin_ptr + cs_row * stride_sr + HALF + offs)
    dt = x_even.dtype
    xe, xo = x_even.to(tl.float32), x_odd.to(tl.float32)
    out_lo = (xe * c_lo.to(tl.float32) - xo * s_lo.to(tl.float32)).to(dt)
    out_hi = (xo * c_hi.to(tl.float32) + xe * s_hi.to(tl.float32)).to(dt)
    yb = y_ptr + row * stride_yr
    tl.store(yb + offs, out_lo)
    tl.store(yb + HALF + offs, out_hi)


def fused_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Fused de-interleave + RoPE rotation on CUDA for power-of-two ``d_r``.

    Supports both key layout ``x [..., d_r]`` with ``cos/sin [..., d_r]``
    (``n_heads = 1``) and query layout ``x [..., H, d_r]`` with
    ``cos/sin [..., 1, d_r]`` (``n_heads = H``).
    """
    shape = x.shape
    d = shape[-1]
    half = d // 2
    if cos.ndim == x.ndim and cos.shape[-2] == 1 and x.ndim >= 2 and x.shape[-2] > 1:
        n_heads = x.shape[-2]
    else:
        n_heads = 1
    x2 = x.contiguous().view(-1, d)
    cos2 = cos.contiguous().view(-1, d)
    sin2 = sin.contiguous().view(-1, d)
    y = torch.empty_like(x2)
    _apply_rope_kernel[(x2.shape[0],)](
        x2, cos2, sin2, y,
        x2.stride(0), cos2.stride(0), sin2.stride(0), y.stride(0),
        n_heads, HALF=half, num_warps=1,
    )
    return y.view(shape)

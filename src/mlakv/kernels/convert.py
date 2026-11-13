"""Triton kernels that lower the precision of cached pages in place of the host.

Two conversions exist, mirroring :mod:`mlakv.quant.codecs`:

``encode``  bfloat16 page -> nested integer codes of ``BITS`` bits + float16 scales
    Per token and group of ``G`` coordinates: ``s = max|x|`` (stored as float16),
    ``u = clamp(floor((x / s + 1) * 2^(BITS-1)), 0, 2^BITS - 1)``.

``truncate``  integer page of ``FROM`` bits -> integer page of ``TO`` bits
    ``u_to = u_from >> (FROM - TO)``.  Integer-only: the scales are not touched
    and stay where they are.  Because the codes are nested, the result is
    bit-identical to encoding the original bfloat16 values at ``TO`` bits.

Both kernels process one page per GPU program (work list of source and
destination offsets) and only ever see *full* pages: the page that is still
being filled is always kept exact.

The byte layout of sub-byte codes is the one documented in
:func:`mlakv.quant.codecs.pack_codes`.  The kernels build a destination byte
from ``8 / BITS`` source coordinates that are read with strided loads, which
avoids any in-register re-ordering.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Triton kernels may only read module-level values that are wrapped as constexpr.
_TINY = tl.constexpr(1e-6)  # must equal mlakv.quant.codecs._TINY
_FP16_MAX = tl.constexpr(65504.0)


@triton.jit
def _encode_kernel(
    arena_bf16_ptr,
    arena_u8_ptr,
    arena_f16_ptr,
    wl_ptr,  # [W, 4] int32: source page, destination page, scale page (units), unused
    D: tl.constexpr,  # width of the path (d_c or d_r)
    G: tl.constexpr,  # coordinates per scale group
    BITS: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,  # tokens processed at once
    UNIT: tl.constexpr,
):
    w = tl.program_id(0)
    src = tl.load(wl_ptr + 4 * w + 0).to(tl.int64)
    dst = tl.load(wl_ptr + 4 * w + 1).to(tl.int64)
    sdst = tl.load(wl_ptr + 4 * w + 2).to(tl.int64)
    PER_BYTE: tl.constexpr = 8 // BITS  # codes per destination byte
    GB: tl.constexpr = G // PER_BYTE  # destination bytes per group
    NBYTES: tl.constexpr = D * BITS // 8  # destination bytes per token
    NG: tl.constexpr = D // G
    offs_k = tl.arange(0, GB)

    for t0 in tl.static_range(0, PAGE, BLOCK):
        offs_t = t0 + tl.arange(0, BLOCK)
        for g in tl.static_range(NG):
            src_base = arena_bf16_ptr + src * (UNIT // 2) + offs_t[:, None] * D + g * G
            # Pass 1: group range s = max|x| over all G coordinates.  Coordinates
            # are read in PER_BYTE strided slices (j, j + 1, ... modulo PER_BYTE),
            # the same slices that are packed into the destination bytes below.
            s = tl.zeros([BLOCK], dtype=tl.float32)
            for f in tl.static_range(PER_BYTE):
                x = tl.load(src_base + offs_k[None, :] * PER_BYTE + f).to(tl.float32)
                s = tl.maximum(s, tl.max(tl.abs(x), axis=1))
            s = tl.minimum(tl.maximum(s, _TINY), _FP16_MAX).to(tl.float16)
            tl.store(arena_f16_ptr + sdst * (UNIT // 2) + offs_t * NG + g, s)
            s32 = s.to(tl.float32)  # encode with the *stored* (rounded) scale

            # Pass 2: codes, packed PER_BYTE to a byte (little-endian fields).
            packed = tl.zeros([BLOCK, GB], dtype=tl.int32)
            for f in tl.static_range(PER_BYTE):
                x = tl.load(src_base + offs_k[None, :] * PER_BYTE + f).to(tl.float32)
                # ``/`` compiles to a fast, not correctly rounded division on the
                # GPU; div_rn is the IEEE division, which makes the codes
                # bit-identical to those of the host codec.
                t = tl.div_rn(x, tl.broadcast_to(s32[:, None], [BLOCK, GB])) + 1.0
                u = tl.floor(t * (1 << (BITS - 1)))
                u = tl.minimum(tl.maximum(u, 0.0), (1 << BITS) - 1).to(tl.int32)
                packed = packed | (u << (f * BITS))
            dptr = arena_u8_ptr + dst * UNIT + offs_t[:, None] * NBYTES + g * GB + offs_k[None, :]
            tl.store(dptr, packed.to(tl.uint8))


@triton.jit
def _truncate_kernel(
    arena_u8_ptr,
    wl_ptr,  # [W, 4] int32: source page, destination page (units), 2 unused
    D: tl.constexpr,
    FROM: tl.constexpr,
    TO: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
    UNIT: tl.constexpr,
):
    w = tl.program_id(0)
    src = tl.load(wl_ptr + 4 * w + 0).to(tl.int64)
    dst = tl.load(wl_ptr + 4 * w + 1).to(tl.int64)
    SRC_BYTES: tl.constexpr = D * FROM // 8
    DST_BYTES: tl.constexpr = D * TO // 8
    RATIO: tl.constexpr = FROM // TO  # source bytes merged into one destination byte
    SRC_FIELDS: tl.constexpr = 8 // FROM  # codes per source byte
    SHIFT: tl.constexpr = FROM - TO
    SRC_MASK: tl.constexpr = (1 << FROM) - 1
    offs_k = tl.arange(0, DST_BYTES)

    for t0 in tl.static_range(0, PAGE, BLOCK):
        offs_t = t0 + tl.arange(0, BLOCK)
        out = tl.zeros([BLOCK, DST_BYTES], dtype=tl.int32)
        # Destination byte k collects the codes of coordinates
        # k * (8 / TO) ... + (8 / TO) - 1, which sit in source bytes
        # k * RATIO ... k * RATIO + RATIO - 1, SRC_FIELDS codes per byte.
        for j in tl.static_range(RATIO):
            sptr = arena_u8_ptr + src * UNIT + offs_t[:, None] * SRC_BYTES + offs_k[None, :] * RATIO + j
            raw = tl.load(sptr).to(tl.int32)
            for f in tl.static_range(SRC_FIELDS):
                code = ((raw >> (f * FROM)) & SRC_MASK) >> SHIFT
                out = out | (code << ((j * SRC_FIELDS + f) * TO))
        tl.store(arena_u8_ptr + dst * UNIT + offs_t[:, None] * DST_BYTES + offs_k[None, :], out.to(tl.uint8))


# ----------------------------------------------------------------------
# Host-side wrappers
# ----------------------------------------------------------------------
def _block_for(page: int) -> int:
    return 16 if page % 16 == 0 else page


def encode_pages(
    arena: torch.Tensor,
    arena_bf16: torch.Tensor,
    arena_f16: torch.Tensor,
    worklist: torch.Tensor,
    *,
    dim: int,
    group: int,
    bits: int,
    page: int,
    unit: int,
) -> None:
    """Quantise bfloat16 pages to ``bits``-bit nested codes (one program per page)."""
    _encode_kernel[(worklist.shape[0],)](
        arena_bf16, arena, arena_f16, worklist,
        D=dim, G=group, BITS=bits, PAGE=page, BLOCK=_block_for(page), UNIT=unit,
        num_warps=4,
    )


def truncate_pages(
    arena: torch.Tensor,
    worklist: torch.Tensor,
    *,
    dim: int,
    from_bits: int,
    to_bits: int,
    page: int,
    unit: int,
) -> None:
    """Drop the low bits of integer pages (``from_bits`` -> ``to_bits``)."""
    _truncate_kernel[(worklist.shape[0],)](
        arena, worklist,
        D=dim, FROM=from_bits, TO=to_bits, PAGE=page, BLOCK=_block_for(page), UNIT=unit,
        num_warps=4,
    )

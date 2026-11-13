"""Triton kernels that lower the precision of cached pages *in place*.

Two conversions exist, mirroring :mod:`mlakv.quant.codecs`:

``encode``  bfloat16 page -> nested integer codes of ``BITS`` bits + float16 scales
    Per token and group of ``G`` coordinates: ``s = max|x|`` (stored as float16),
    then the code of the rounding rule: mid-rise
    ``u = clamp(floor((x / s + 1) * 2^(BITS-1)), 0, 2^BITS - 1)`` or mid-tread
    ``u = (clamp(floor(x / (s / 127) + 1/2), -127, 127) + 127) // w`` with
    ``w = 1, 17, 85`` for 8, 4, 2 bits.

``truncate``  integer page of ``FROM`` bits -> integer page of ``TO`` bits
    ``u_to = u_from >> (FROM - TO)`` (mid-rise) or ``u_to = u_from // 17, 5, 85``
    (mid-tread).  Integer-only: the scales are not touched and stay where they
    are.  Because the codes are nested, the result is bit-identical to
    encoding the original bfloat16 values at ``TO`` bits.

In place
--------
Both conversions write the smaller representation over the *beginning of the
same arena block*; afterwards the host returns the unused tail of the block to
the allocator (:meth:`mlakv.cache.allocator.BuddyAllocator.shrink`).  A page
therefore keeps its address, a demotion needs no free memory, and no page-table
entry changes.  Overwriting the source is safe because of the order of work:

* a GPU program handles one page with a **single warp** and walks over its
  tokens **in order**;
* within one iteration all loads of a token precede its stores (the 32 lanes of
  a warp execute each instruction together);
* the destination of token ``t`` ends at byte ``(t + 1) * dst_bytes``, which is
  not beyond the start ``(t + 1) * src_bytes`` of the next source token.

So a token is never overwritten before it has been read (the classic
forward-compaction argument).

The byte layout of sub-byte codes is the one documented in
:func:`mlakv.quant.codecs.pack_codes`.  A destination byte is built from
``8 / BITS`` source coordinates that are read with strided loads.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from mlakv.quant.codecs import TREAD_WEIGHT

# Triton kernels may only read module-level values that are wrapped as constexpr.
_TINY = tl.constexpr(1e-6)  # must equal mlakv.quant.codecs._TINY
_FP16_MAX = tl.constexpr(65504.0)


@triton.jit
def _encode_kernel(
    arena_bf16_ptr,
    arena_u8_ptr,
    arena_f16_ptr,
    wl_ptr,  # [W, 2] int32: page block (source and destination), scale page; in units
    D: tl.constexpr,  # width of the path (d_c or d_r)
    G: tl.constexpr,  # coordinates per scale group
    BITS: tl.constexpr,
    PAGE: tl.constexpr,
    UNIT: tl.constexpr,
    TREAD: tl.constexpr,  # rounding rule: mid-tread (True) or mid-rise (False)
    WEIGHT: tl.constexpr,  # mid-tread only: 8-bit steps per step of this bit width (1, 17, 85)
):
    w = tl.program_id(0)
    blk = tl.load(wl_ptr + 2 * w + 0).to(tl.int64)
    sblk = tl.load(wl_ptr + 2 * w + 1).to(tl.int64)
    PER_BYTE: tl.constexpr = 8 // BITS  # codes per destination byte
    NB: tl.constexpr = D // PER_BYTE  # destination bytes per token
    NG: tl.constexpr = D // G
    GB: tl.constexpr = G // PER_BYTE  # destination bytes per group
    offs_b = tl.arange(0, NB)
    src_page = arena_bf16_ptr + blk * (UNIT // 2)
    dst_page = arena_u8_ptr + blk * UNIT
    scale_page = arena_f16_ptr + sblk * (UNIT // 2)

    for t in range(PAGE):  # tokens strictly in order (see module docstring)
        src = src_page + t * D
        # Pass 1: range of every group, s = max|x| over its G coordinates.  The
        # coordinates are read as PER_BYTE strided slices, each [NB] wide; slice
        # f holds coordinate f of every destination byte.
        s = tl.zeros([NG], dtype=tl.float32)
        for f in tl.static_range(PER_BYTE):
            x = tl.load(src + offs_b * PER_BYTE + f).to(tl.float32)
            s = tl.maximum(s, tl.max(tl.reshape(tl.abs(x), [NG, GB]), axis=1))
        s16 = tl.minimum(tl.maximum(s, _TINY), _FP16_MAX).to(tl.float16)
        # Encode with the *stored* (rounded) scale, broadcast to every byte of its group.
        s_wide = tl.reshape(tl.broadcast_to(s16.to(tl.float32)[:, None], [NG, GB]), [NB])

        # Pass 2: codes, PER_BYTE of them packed into a byte (little-endian fields).
        packed = tl.zeros([NB], dtype=tl.int32)
        for f in tl.static_range(PER_BYTE):
            x = tl.load(src + offs_b * PER_BYTE + f).to(tl.float32)
            # ``/`` compiles to a fast, not correctly rounded division on the
            # GPU; div_rn is the IEEE division, which makes the codes
            # bit-identical to those of the host codec.
            if TREAD:
                # 8-bit code first (nearest integer, half up), then its quotient:
                # the same two steps as mlakv.quant.codecs.nested_encode.
                u = tl.floor(tl.div_rn(x, s_wide * (1.0 / 127.0)) + 0.5)
                u = (tl.minimum(tl.maximum(u, -127.0), 127.0).to(tl.int32) + 127) // WEIGHT
            else:
                u = tl.floor((tl.div_rn(x, s_wide) + 1.0) * (1 << (BITS - 1)))
                u = tl.minimum(tl.maximum(u, 0.0), (1 << BITS) - 1).to(tl.int32)
            packed = packed | (u << (f * BITS))

        # All loads of this token are done; now it may be overwritten.
        tl.store(dst_page + t * NB + offs_b, packed.to(tl.uint8))
        tl.store(scale_page + t * NG + tl.arange(0, NG), s16)


@triton.jit
def _truncate_kernel(
    arena_u8_ptr,
    wl_ptr,  # [W, 2] int32: page block (units), unused
    D: tl.constexpr,
    FROM: tl.constexpr,
    TO: tl.constexpr,
    PAGE: tl.constexpr,
    UNIT: tl.constexpr,
    DIVISOR: tl.constexpr,  # 0: mid-rise (shift); otherwise mid-tread, u_to = u_from // DIVISOR
):
    w = tl.program_id(0)
    page = arena_u8_ptr + tl.load(wl_ptr + 2 * w).to(tl.int64) * UNIT
    SRC_BYTES: tl.constexpr = D * FROM // 8
    DST_BYTES: tl.constexpr = D * TO // 8
    RATIO: tl.constexpr = FROM // TO  # source bytes merged into one destination byte
    SRC_FIELDS: tl.constexpr = 8 // FROM  # codes per source byte
    SHIFT: tl.constexpr = FROM - TO
    SRC_MASK: tl.constexpr = (1 << FROM) - 1
    offs_k = tl.arange(0, DST_BYTES)

    for t in range(PAGE):  # tokens strictly in order (see module docstring)
        out = tl.zeros([DST_BYTES], dtype=tl.int32)
        # Destination byte k collects the codes of coordinates
        # k * (8 / TO) ... + (8 / TO) - 1, which sit in source bytes
        # k * RATIO ... k * RATIO + RATIO - 1, SRC_FIELDS codes per byte.
        for j in tl.static_range(RATIO):
            raw = tl.load(page + t * SRC_BYTES + offs_k * RATIO + j).to(tl.int32)
            for f in tl.static_range(SRC_FIELDS):
                code = (raw >> (f * FROM)) & SRC_MASK
                if DIVISOR:
                    code = code // DIVISOR
                else:
                    code = code >> SHIFT
                out = out | (code << ((j * SRC_FIELDS + f) * TO))
        tl.store(page + t * DST_BYTES + offs_k, out.to(tl.uint8))


# ----------------------------------------------------------------------
# Host-side wrappers
# ----------------------------------------------------------------------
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
    tread: bool = False,
) -> None:
    """Quantise bfloat16 pages to ``bits``-bit nested codes in place.

    ``worklist [W, 2]`` holds, per page, the arena offset of its block and of
    its (new) scale page.  One GPU program with a single warp per page.
    """
    _encode_kernel[(worklist.shape[0],)](
        arena_bf16, arena, arena_f16, worklist,
        D=dim, G=group, BITS=bits, PAGE=page, UNIT=unit,
        TREAD=tread, WEIGHT=TREAD_WEIGHT[bits],
        num_warps=1,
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
    tread: bool = False,
) -> None:
    """Lower integer pages from ``from_bits`` to ``to_bits`` in place."""
    divisor = TREAD_WEIGHT[to_bits] // TREAD_WEIGHT[from_bits] if tread else 0
    _truncate_kernel[(worklist.shape[0],)](
        arena, worklist,
        D=dim, FROM=from_bits, TO=to_bits, PAGE=page, UNIT=unit, DIVISOR=divisor,
        num_warps=1,
    )

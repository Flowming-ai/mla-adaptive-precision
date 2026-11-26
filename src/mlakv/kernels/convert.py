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
the allocator (:meth:`mlakv.cache.allocator.BuddyAllocator.shrink_many`).  A
page therefore keeps its address, a demotion needs no free memory, and no
page-table entry changes.  Overwriting the source is safe because of the order
of work:

* a GPU program handles one page in contiguous chunks of ``T_BLK`` tokens
  (coalesced global loads, single pass into registers);
* ``tl.debug_barrier()`` synchronises all warps of the block after loading and
  encoding a chunk before any lane writes to the page;
* chunk ``k`` writes bytes up to ``(k + 1) * T_BLK * dst_bytes``, while chunk
  ``k + 1`` starts reading at ``(k + 1) * T_BLK * src_bytes``; since
  ``dst_bytes <= src_bytes / 2``, a token is never overwritten before it has
  been read (forward compaction).

The byte layout of sub-byte codes is the one documented in
:func:`mlakv.quant.codecs.pack_codes`.  Sub-byte packing is performed in
registers via ``tl.split`` after a single contiguous coalesced load.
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
    T_BLK: tl.constexpr,  # tokens processed per coalesced chunk
):
    w = tl.program_id(0)
    blk = tl.load(wl_ptr + 2 * w + 0).to(tl.int64)
    sblk = tl.load(wl_ptr + 2 * w + 1).to(tl.int64)
    PER_BYTE: tl.constexpr = 8 // BITS  # codes per destination byte
    NB: tl.constexpr = D // PER_BYTE  # destination bytes per token
    NG: tl.constexpr = D // G
    src_page = arena_bf16_ptr + blk * (UNIT // 2)
    dst_page = arena_u8_ptr + blk * UNIT
    scale_page = arena_f16_ptr + sblk * (UNIT // 2)

    offs_t_local = tl.arange(0, T_BLK)
    offs_d = tl.arange(0, D)
    offs_b = tl.arange(0, NB)
    offs_g = tl.arange(0, NG)

    for t0 in tl.static_range(0, PAGE, T_BLK):
        offs_t = t0 + offs_t_local
        # Single coalesced global load of [T_BLK, D] bfloat16 values into registers.
        x = tl.load(src_page + offs_t[:, None] * D + offs_d[None, :]).to(tl.float32)

        # Range of every group, s = max|x| over its G coordinates, rounded to float16.
        s = tl.max(tl.reshape(tl.abs(x), [T_BLK, NG, G]), axis=2)  # [T_BLK, NG]
        s16 = tl.minimum(tl.maximum(s, _TINY), _FP16_MAX).to(tl.float16)
        s_wide = tl.reshape(
            tl.broadcast_to(s16.to(tl.float32)[:, :, None], [T_BLK, NG, G]), [T_BLK, D]
        )

        # ``div_rn`` is the IEEE correctly-rounded division, matching the host codec bit for bit.
        if TREAD:
            u = tl.floor(tl.div_rn(x, s_wide * (1.0 / 127.0)) + 0.5)
            u = (tl.minimum(tl.maximum(u, -127.0), 127.0).to(tl.int32) + 127) // WEIGHT
        else:
            u = tl.floor((tl.div_rn(x, s_wide) + 1.0) * (1 << (BITS - 1)))
            u = tl.minimum(tl.maximum(u, 0.0), (1 << BITS) - 1).to(tl.int32)

        # Pack PER_BYTE neighbouring codes into one byte in registers (little-endian fields).
        if PER_BYTE == 1:
            packed = u
        elif PER_BYTE == 2:
            u0, u1 = tl.split(tl.reshape(u, [T_BLK, NB, 2]))
            packed = u0 | (u1 << BITS)
        else:  # PER_BYTE == 4 (2-bit)
            u_even, u_odd = tl.split(tl.reshape(u, [T_BLK, NB * 2, 2]))
            u0, u2 = tl.split(tl.reshape(u_even, [T_BLK, NB, 2]))
            u1, u3 = tl.split(tl.reshape(u_odd, [T_BLK, NB, 2]))
            packed = u0 | (u1 << 2) | (u2 << 4) | (u3 << 6)

        # Every warp has finished loading this chunk; now it may be overwritten in place.
        tl.debug_barrier()
        tl.store(dst_page + offs_t[:, None] * NB + offs_b[None, :], packed.to(tl.uint8))
        tl.store(scale_page + offs_t[:, None] * NG + offs_g[None, :], s16)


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
    T_BLK: tl.constexpr,
):
    w = tl.program_id(0)
    page = arena_u8_ptr + tl.load(wl_ptr + 2 * w).to(tl.int64) * UNIT
    SRC_BYTES: tl.constexpr = D * FROM // 8
    DST_BYTES: tl.constexpr = D * TO // 8
    RATIO: tl.constexpr = FROM // TO  # source bytes merged into one destination byte
    SRC_FIELDS: tl.constexpr = 8 // FROM  # codes per source byte
    SHIFT: tl.constexpr = FROM - TO
    SRC_MASK: tl.constexpr = (1 << FROM) - 1

    offs_t_local = tl.arange(0, T_BLK)
    offs_s = tl.arange(0, SRC_BYTES)
    offs_d = tl.arange(0, DST_BYTES)

    for t0 in tl.static_range(0, PAGE, T_BLK):
        offs_t = t0 + offs_t_local
        raw = tl.load(page + offs_t[:, None] * SRC_BYTES + offs_s[None, :]).to(tl.int32)
        if RATIO == 2:
            b0, b1 = tl.split(tl.reshape(raw, [T_BLK, DST_BYTES, 2]))
            out = tl.zeros([T_BLK, DST_BYTES], dtype=tl.int32)
            for f in tl.static_range(SRC_FIELDS):
                c0 = (b0 >> (f * FROM)) & SRC_MASK
                c1 = (b1 >> (f * FROM)) & SRC_MASK
                if DIVISOR:
                    c0 = c0 // DIVISOR
                    c1 = c1 // DIVISOR
                else:
                    c0 = c0 >> SHIFT
                    c1 = c1 >> SHIFT
                out = out | (c0 << (f * TO)) | (c1 << ((SRC_FIELDS + f) * TO))
        else:  # RATIO == 4 (8 -> 2, SRC_FIELDS == 1)
            be, bo = tl.split(tl.reshape(raw, [T_BLK, DST_BYTES * 2, 2]))
            b0, b2 = tl.split(tl.reshape(be, [T_BLK, DST_BYTES, 2]))
            b1, b3 = tl.split(tl.reshape(bo, [T_BLK, DST_BYTES, 2]))
            if DIVISOR:
                c0, c1, c2, c3 = b0 // DIVISOR, b1 // DIVISOR, b2 // DIVISOR, b3 // DIVISOR
            else:
                c0, c1, c2, c3 = b0 >> SHIFT, b1 >> SHIFT, b2 >> SHIFT, b3 >> SHIFT
            out = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)
        tl.debug_barrier()
        tl.store(page + offs_t[:, None] * DST_BYTES + offs_d[None, :], out.to(tl.uint8))


def _pick_chunk(page: int, row_elems: int, max_elems: int) -> tuple[int, int]:
    """Choose power-of-two ``(T_BLK, num_warps)`` keeping tile elements <= ``max_elems``."""
    t_blk = page
    while t_blk > 1 and t_blk * row_elems > max_elems:
        t_blk //= 2
    tile = t_blk * row_elems
    warps = 4 if tile >= 2048 else (2 if tile >= 1024 else 1)
    return t_blk, warps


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
    its (new) scale page.
    """
    t_blk, warps = _pick_chunk(page, dim, max_elems=2048)
    _encode_kernel[(worklist.shape[0],)](
        arena_bf16, arena, arena_f16, worklist,
        D=dim, G=group, BITS=bits, PAGE=page, UNIT=unit,
        TREAD=tread, WEIGHT=TREAD_WEIGHT[bits], T_BLK=t_blk,
        num_warps=warps,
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
    src_bytes = dim * from_bits // 8
    t_blk, warps = _pick_chunk(page, src_bytes, max_elems=4096)
    _truncate_kernel[(worklist.shape[0],)](
        arena, worklist,
        D=dim, FROM=from_bits, TO=to_bits, PAGE=page, UNIT=unit,
        DIVISOR=divisor, T_BLK=t_blk,
        num_warps=warps,
    )

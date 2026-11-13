"""Triton kernels for MLA decode attention over a paged, mixed-precision latent cache.

Problem
-------
At a decode step every sequence in the batch has one query per head and must
attend over all its cached tokens.  In the absorbed MLA form the cached tokens
are shared by the ``H`` heads, so the work per sequence is two matrix products
with ``H`` rows::

    S = Qc . C^T + Qr . R^T        [H, N]      (scores; Qc [H, d_c], Qr [H, d_r])
    O = softmax(S) . C             [H, d_c]    (latent-space output)

``C`` (content latents) and ``R`` (RoPE keys) live in *pages* of ``PAGE``
tokens inside one byte arena.  Each page is stored at its own precision:
bfloat16, or nested integer codes of 8, 4 or 2 bits with per-group float16
scales (:mod:`mlakv.quant.codecs`).  The two paths of a page can have different
precisions.

Design
------
* **One specialised kernel per precision pair** ``(C_BITS, R_BITS)``.  The bit
  widths are compile-time constants, so each variant contains exactly the load,
  unpack and de-quantise instructions it needs and no run-time branching.
* **Work lists.**  The host groups the pages of every sequence into runs of
  equal precision pair, cuts the runs into *splits* of a few pages, and launches
  each kernel variant on the list of splits it is responsible for (one GPU
  program per split).  Many programs per sequence keep all SMs busy even for a
  batch of one.
* **Split-and-merge softmax.**  A program cannot know the global maximum of
  the scores, so it runs an online softmax over its own tokens and emits the
  unnormalised output together with its running maximum ``m`` and sum ``l``.
  :func:`merge_partials` combines the splits of a sequence exactly::

      M = max_k m_k,   w_k = exp(m_k - M),   O = sum_k w_k o_k / sum_k w_k l_k

* **De-quantisation in registers.**  Codes are loaded as bytes, unpacked with
  shifts and masks, converted to float16 and multiplied by their group scale
  right before the tensor-core products.  No de-quantised copy of the cache is
  ever written to memory, so a low-precision page costs proportionally less
  memory traffic.

Numerics: operands are float16 (integer pages) or bfloat16 (exact pages),
products are accumulated in float32, the softmax runs in float32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

#: int32 fields per work-list entry: slot, row, first page, pages, output index, 3 unused.
WORKLIST_FIELDS = 8
# Triton kernels may only read module-level values that are wrapped as constexpr.
WL_STRIDE = tl.constexpr(WORKLIST_FIELDS)
NEG_BIG = tl.constexpr(-1.0e30)  # stands in for -infinity (keeps exp(m - m_new) free of inf - inf)


@triton.jit
def _unpack(raw, BITS: tl.constexpr):
    """Byte tile ``[n, D * BITS / 8]`` -> integer codes ``[n, D]`` in natural order."""
    if BITS == 8:
        u = raw.to(tl.int32)
    elif BITS == 4:
        lo = (raw & 0xF).to(tl.int32)
        hi = ((raw >> 4) & 0xF).to(tl.int32)
        u = tl.interleave(lo, hi)  # (lo_0, hi_0, lo_1, hi_1, ...)
    else:  # 2 bits: four codes per byte
        f0 = (raw & 3).to(tl.int32)
        f1 = ((raw >> 2) & 3).to(tl.int32)
        f2 = ((raw >> 4) & 3).to(tl.int32)
        f3 = ((raw >> 6) & 3).to(tl.int32)
        u = tl.interleave(tl.interleave(f0, f2), tl.interleave(f1, f3))
    return u


@triton.jit
def _load_tile(
    arena_u8_ptr,
    arena_bf16_ptr,
    arena_f16_ptr,
    off,  # arena offset of the page payload, in units
    soff,  # arena offset of the page's scales, in units (ignored for BITS == 16)
    offs_i,  # [BLOCK] token indices inside the page
    valid,  # [BLOCK] mask of tokens that exist
    D: tl.constexpr,
    G: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK: tl.constexpr,
    UNIT: tl.constexpr,
):
    """Load ``[BLOCK, D]`` tokens of one path as tensor-core operands.

    Returns bfloat16 values for exact pages and de-quantised float16 values for
    integer pages.  Masked-out tokens are returned as zeros.
    """
    if BITS == 16:
        ptr = arena_bf16_ptr + off * (UNIT // 2) + offs_i[:, None] * D + tl.arange(0, D)[None, :]
        tile = tl.load(ptr, mask=valid[:, None], other=0.0)
    else:
        NBYTES: tl.constexpr = D * BITS // 8
        NG: tl.constexpr = D // G
        ptr = arena_u8_ptr + off * UNIT + offs_i[:, None] * NBYTES + tl.arange(0, NBYTES)[None, :]
        raw = tl.load(ptr, mask=valid[:, None], other=0)
        integer = (2 * _unpack(raw, BITS) + 1 - (1 << BITS)).to(tl.float16)  # odd, exact
        sptr = arena_f16_ptr + soff * (UNIT // 2) + offs_i[:, None] * NG + tl.arange(0, NG)[None, :]
        # Masked tokens get scale 0, which turns their (meaningless) codes into zeros.
        step = tl.load(sptr, mask=valid[:, None], other=0.0) * (1.0 / (1 << BITS))  # [BLOCK, NG]
        step = tl.reshape(tl.broadcast_to(step[:, :, None], [BLOCK, NG, G]), [BLOCK, D])
        tile = integer * step  # float16 product, rounded once: same as codecs.nested_decode
    return tile


@triton.jit
def _decode_partial_kernel(
    q_bf16_ptr,  # [B, H, DC + DR] queries as bfloat16
    q_f16_ptr,  # the same queries as float16 (operands for integer pages)
    arena_u8_ptr,
    arena_bf16_ptr,
    arena_f16_ptr,  # three typed views of the same arena
    c_off_ptr,
    c_soff_ptr,
    r_off_ptr,
    r_soff_ptr,  # page tables of this layer, each [S, PMAX] int32
    ntok_ptr,  # [S] int32: number of cached tokens per slot
    wl_ptr,  # [W, WL_STRIDE] int32 work list
    out_ptr,  # [*, H, DC] float32 unnormalised partial outputs
    m_ptr,
    l_ptr,  # [*, H] float32 running maximum and sum of exp
    PMAX,  # row stride of the page tables
    H: tl.constexpr,
    DC: tl.constexpr,
    DR: tl.constexpr,
    GC: tl.constexpr,
    GR: tl.constexpr,
    C_BITS: tl.constexpr,
    R_BITS: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
    UNIT: tl.constexpr,
):
    w = tl.program_id(0)
    slot = tl.load(wl_ptr + w * WL_STRIDE + 0)
    row = tl.load(wl_ptr + w * WL_STRIDE + 1)
    page0 = tl.load(wl_ptr + w * WL_STRIDE + 2)
    npages = tl.load(wl_ptr + w * WL_STRIDE + 3)
    oidx = tl.load(wl_ptr + w * WL_STRIDE + 4)
    n = tl.load(ntok_ptr + slot)

    DQ: tl.constexpr = DC + DR
    offs_h = tl.arange(0, H)
    offs_dc = tl.arange(0, DC)
    offs_dr = tl.arange(0, DR)
    q_row = row * (H * DQ) + offs_h[:, None] * DQ
    # The query operand must have the dtype of the tile it is multiplied with.
    if C_BITS == 16:
        qc = tl.load(q_bf16_ptr + q_row + offs_dc[None, :])
    else:
        qc = tl.load(q_f16_ptr + q_row + offs_dc[None, :])
    if R_BITS == 16:
        qr = tl.load(q_bf16_ptr + q_row + DC + offs_dr[None, :])
    else:
        qr = tl.load(q_f16_ptr + q_row + DC + offs_dr[None, :])

    acc = tl.zeros([H, DC], dtype=tl.float32)
    m = tl.full([H], NEG_BIG, dtype=tl.float32)
    l = tl.zeros([H], dtype=tl.float32)

    for p in range(page0, page0 + npages):
        row_p = slot * PMAX + p
        c_off = tl.load(c_off_ptr + row_p).to(tl.int64)
        c_soff = tl.load(c_soff_ptr + row_p).to(tl.int64)
        r_off = tl.load(r_off_ptr + row_p).to(tl.int64)
        r_soff = tl.load(r_soff_ptr + row_p).to(tl.int64)
        for t0 in tl.static_range(0, PAGE, BLOCK):
            offs_i = t0 + tl.arange(0, BLOCK)
            valid = (p * PAGE + offs_i) < n
            c = _load_tile(
                arena_u8_ptr, arena_bf16_ptr, arena_f16_ptr,
                c_off, c_soff, offs_i, valid, DC, GC, C_BITS, BLOCK, UNIT,
            )  # [BLOCK, DC]
            r = _load_tile(
                arena_u8_ptr, arena_bf16_ptr, arena_f16_ptr,
                r_off, r_soff, offs_i, valid, DR, GR, R_BITS, BLOCK, UNIT,
            )  # [BLOCK, DR]

            # Scores of all heads against this tile, accumulated in float32.
            s = tl.dot(qc, tl.trans(c)) + tl.dot(qr, tl.trans(r))  # [H, BLOCK]
            s = tl.where(valid[None, :], s, NEG_BIG)

            # Online softmax (Milakov & Gimelshein): rescale what was accumulated
            # under the old maximum, then add this tile.
            m_new = tl.maximum(m, tl.max(s, axis=1))
            alpha = tl.exp(m - m_new)
            prob = tl.where(valid[None, :], tl.exp(s - m_new[:, None]), 0.0)
            l = l * alpha + tl.sum(prob, axis=1)
            acc = acc * alpha[:, None] + tl.dot(prob.to(c.dtype), c)
            m = m_new

    tl.store(out_ptr + oidx * (H * DC) + offs_h[:, None] * DC + offs_dc[None, :], acc)
    tl.store(m_ptr + oidx * H + offs_h, m)
    tl.store(l_ptr + oidx * H + offs_h, l)


@triton.jit
def _merge_kernel(
    part_ptr,  # [*, H, DC] float32 partial outputs
    m_ptr,
    l_ptr,  # [*, H] float32
    span_ptr,  # [B, 2] int32: first partial and number of partials of every batch row
    out_ptr,  # [B, H, DC] float32
    H: tl.constexpr,
    DC: tl.constexpr,
):
    b = tl.program_id(0)
    first = tl.load(span_ptr + 2 * b)
    count = tl.load(span_ptr + 2 * b + 1)
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, DC)

    m_all = tl.full([H], NEG_BIG, dtype=tl.float32)
    for k in range(first, first + count):
        m_all = tl.maximum(m_all, tl.load(m_ptr + k * H + offs_h))

    acc = tl.zeros([H, DC], dtype=tl.float32)
    total = tl.zeros([H], dtype=tl.float32)
    for k in range(first, first + count):
        weight = tl.exp(tl.load(m_ptr + k * H + offs_h) - m_all)
        total += weight * tl.load(l_ptr + k * H + offs_h)
        part = tl.load(part_ptr + k * (H * DC) + offs_h[:, None] * DC + offs_d[None, :])
        acc += weight[:, None] * part
    tl.store(out_ptr + b * (H * DC) + offs_h[:, None] * DC + offs_d[None, :], acc / total[:, None])


@triton.jit
def _append_kernel(
    c_ptr,  # [B, DC] bfloat16 new content latents
    r_ptr,  # [B, DR] bfloat16 new RoPE keys
    arena_bf16_ptr,
    c_off_ptr,
    r_off_ptr,  # page tables of this layer
    ntok_ptr,  # [S] int32 lengths *including* the token being appended
    slot_ptr,  # [B] int32 slot of every batch row
    PMAX,
    DC: tl.constexpr,
    DR: tl.constexpr,
    PAGE: tl.constexpr,
    UNIT: tl.constexpr,
):
    """Write the newest token of every sequence into its (bfloat16) tail page."""
    b = tl.program_id(0)
    slot = tl.load(slot_ptr + b)
    t = tl.load(ntok_ptr + slot) - 1  # position of the new token
    page = t // PAGE
    i = t % PAGE
    c_off = tl.load(c_off_ptr + slot * PMAX + page).to(tl.int64)
    r_off = tl.load(r_off_ptr + slot * PMAX + page).to(tl.int64)
    offs_c = tl.arange(0, DC)
    offs_r = tl.arange(0, DR)
    tl.store(arena_bf16_ptr + c_off * (UNIT // 2) + i * DC + offs_c, tl.load(c_ptr + b * DC + offs_c))
    tl.store(arena_bf16_ptr + r_off * (UNIT // 2) + i * DR + offs_r, tl.load(r_ptr + b * DR + offs_r))


# ----------------------------------------------------------------------
# Host-side wrappers
# ----------------------------------------------------------------------
def pick_block(page: int, dc: int) -> int:
    """Tokens per tile: the largest of 64/32/16 that divides the page and keeps
    the content tile at or below 16K operands (a tile lives in registers)."""
    for block in (64, 32, 16):
        if page % block == 0 and block * dc <= 16384:
            return block
    if page % 16 == 0:
        return 16
    raise ValueError("page size must be a multiple of 16 (tensor-core tile height)")


def decode_partial(
    *,
    q_bf16: torch.Tensor,
    q_f16: torch.Tensor,
    arena: torch.Tensor,
    arena_bf16: torch.Tensor,
    arena_f16: torch.Tensor,
    c_off: torch.Tensor,
    c_soff: torch.Tensor,
    r_off: torch.Tensor,
    r_soff: torch.Tensor,
    ntok: torch.Tensor,
    worklist: torch.Tensor,
    count: int,
    out: torch.Tensor,
    m: torch.Tensor,
    l: torch.Tensor,
    H: int,
    dc: int,
    dr: int,
    gc: int,
    gr: int,
    c_bits: int,
    r_bits: int,
    page: int,
    unit: int,
    block: int | None = None,
    num_warps: int | None = None,
) -> None:
    """Launch the ``(c_bits, r_bits)`` kernel variant on ``count`` work-list entries."""
    block = block or pick_block(page, dc)
    if num_warps is None:
        num_warps = 8 if block * dc >= 8192 else 4
    _decode_partial_kernel[(count,)](
        q_bf16, q_f16, arena, arena_bf16, arena_f16,
        c_off, c_soff, r_off, r_soff, ntok, worklist, out, m, l,
        c_off.shape[-1],
        H=H, DC=dc, DR=dr, GC=gc, GR=gr, C_BITS=c_bits, R_BITS=r_bits,
        PAGE=page, BLOCK=block, UNIT=unit,
        num_warps=num_warps,
    )


def merge_partials(
    part: torch.Tensor, m: torch.Tensor, l: torch.Tensor, spans: torch.Tensor, out: torch.Tensor
) -> None:
    """Combine the splits of every batch row; ``out`` is ``[B, H, DC]`` float32."""
    B, H, dc = out.shape
    _merge_kernel[(B,)](part, m, l, spans, out, H=H, DC=dc, num_warps=4)


def append_tokens(
    c_new: torch.Tensor,
    r_new: torch.Tensor,
    arena_bf16: torch.Tensor,
    c_off: torch.Tensor,
    r_off: torch.Tensor,
    ntok: torch.Tensor,
    slots: torch.Tensor,
    page: int,
    unit: int,
) -> None:
    """Store one new token per sequence (``c_new [B, DC]``, ``r_new [B, DR]``, bfloat16)."""
    B, dc = c_new.shape
    _append_kernel[(B,)](
        c_new, r_new, arena_bf16, c_off, r_off, ntok, slots, c_off.shape[-1],
        DC=dc, DR=r_new.shape[1], PAGE=page, UNIT=unit, num_warps=1,
    )

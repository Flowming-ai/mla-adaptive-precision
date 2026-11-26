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
  unpack and de-quantise instructions it needs and no run-time branching.  Full
  bfloat16 splits are further specialised with ``HAS_TAIL=False`` to remove the
  masked tail loop and eliminate register spilling.
* **Work lists.**  The host groups the pages of every sequence into runs of
  equal precision pair, cuts the runs into *splits* of a few pages, and launches
  each kernel variant on the list of splits it is responsible for (one GPU
  program per split).  Many programs per sequence keep all SMs busy even for a
  batch of one.
* **Split-and-merge softmax.**  A program cannot know the global maximum of
  the scores, so it runs an online softmax over its own tokens and emits the
  unnormalised output together with its running maximum ``m`` and sum ``l``.
  :func:`merge_partials` combines the splits of a sequence exactly across a 2-D
  ``(B, d_c / BLOCK_D)`` grid::

      M = max_k m_k,   w_k = exp(m_k - M),   O = sum_k w_k o_k / sum_k w_k l_k

* **Bit-exact FP16 magic-bias de-quantisation in registers, streams instead of
  re-ordering.**  Codes are loaded as bytes and never written back de-quantised,
  so a low-precision page costs proportionally less memory traffic.  A byte
  holds ``8 / bits`` codes of *neighbouring* coordinates; field ``f`` of all
  bytes forms a *stream* covering coordinates ``f, f + NS, ...`` against the
  matching strided slice of the query.  Converting an unsigned integer code to
  its signed float16 integer value uses an IEEE-754 float16 bitcast at exponent
  ``2^10`` (``0x6400``, ULP = 1.0) followed by a float16 subtraction::

      mid-rise:  fp16(0x6401 | (u << 1)) - (1024 + 2^bits) == 2u + 1 - 2^bits
      mid-tread: fp16(0x6400 | u)        - (1024 + M)      == u - M

  This is bit-identical to ``int32 -> float16`` conversion for all 8/4/2-bit
  codes while avoiding ``int32`` promotion and scalar ``cvt.rn.f16.s32``
  instructions (cutting PTX ``cvt`` instructions by 4--6x).  RoPE scores are
  evaluated before content tiles are unpacked so RoPE registers are freed before
  content tiles become live.
* **Scale folding.**  When a token has a *single* scale for a path, the
  multiplication is moved out of the ``[tokens, d]`` tile onto the
  ``[H, tokens]`` score tile::

      s[h, t] = step[t] * (q[h] . v[t]),      o[h] = sum_t (p[h, t] * step[t]) v[t]

  Queries ``q_c`` and ``q_r`` are passed directly (no host-side concatenation or
  pre-casting to float16) and cast once per program on entry.
* **Tile sizing.**  With 64-token pages and ``d_c <= 512``, both exact
  bfloat16 pages and folded integer pages process an entire 64-token page per
  tile (``BLOCK=64, num_warps=4, num_stages=2``).  This eliminates the inner
  sub-page loop, halves online-softmax overhead, fits inside consumer-GPU
  shared memory (~94 KiB), and runs two CTAs/SM on Hopper (228 KiB SMEM,
  reaching >85% of H200 HBM3e bandwidth on exact pages).

Numerics: operands are float16 (integer pages) or bfloat16 (exact pages),
products are accumulated in float32, the softmax runs in float32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from mlakv.quant.codecs import TREAD_MAX, tread_step_factor

#: int32 fields per work-list entry: slot, row, first page, number of full pages,
#: output index, tail flag (1 = the page after the full pages is the partly filled
#: tail page; only meaningful for the exact variant), 2 unused.
WORKLIST_FIELDS = 8
# Triton kernels may only read module-level values that are wrapped as constexpr.
WL_STRIDE = tl.constexpr(WORKLIST_FIELDS)
NEG_BIG = tl.constexpr(-1.0e30)  # stands in for -infinity (keeps exp(m - m_new) free of inf - inf)


@triton.jit
def _stream(
    raw,  # [BLOCK, NBYTES] code bytes of one path
    step,  # scale * FACTOR: [BLOCK] when FOLD else [BLOCK, NG]
    f: tl.constexpr,  # field (stream) index inside the byte
    BITS: tl.constexpr,
    FOLD: tl.constexpr,
    BLOCK: tl.constexpr,
    NG: tl.constexpr,  # scale groups per token
    GS: tl.constexpr,  # coordinates of one group that fall into one stream
    CENTRE: tl.constexpr,  # 0: mid-rise; otherwise mid-tread with this code for zero (M = 127, 7, 1)
):
    """Operand tile ``[BLOCK, NBYTES]`` of stream ``f`` as float16.

    With ``FOLD`` the tile holds the exact integers (``2u + 1 - 2^BITS`` for
    mid-rise, ``u - M`` for mid-tread) via bit-exact IEEE-754 float16 bitcast
    and subtraction, and the caller applies ``step`` to the scores; otherwise
    the tile holds the de-quantised values.
    """
    # IEEE-754 binary16 magic-bias conversion (exact, zero scalar cvt.f16.s32):
    # exponent bits 0x6400 = biased exponent 25 -> 2^(25 - 15) = 1024, where
    # the 10-bit mantissa has ULP = 1.0.  Thus bitcasting (0x6400 | n) yields
    # exact float16(1024.0 + n) for any integer 0 <= n < 1024.
    raw16 = raw.to(tl.uint16)
    if CENTRE:
        # Mid-tread: u in [0, 2^BITS - 1] -> (1024 + u) - (1024 + M) == u - M.
        shift: tl.constexpr = f * BITS
        mask: tl.constexpr = (1 << BITS) - 1
        if shift > 0:
            code16 = (raw16 >> shift) & mask
        elif BITS < 8:
            code16 = raw16 & mask
        else:
            code16 = raw16
        bias: tl.constexpr = 1024.0 + CENTRE
        tile_int = (code16 | 0x6400).to(tl.float16, bitcast=True) - tl.full(
            (), bias, dtype=tl.float16
        )
    else:
        # Mid-rise: 2u + 1 in [1, 511] -> (1024 + 2u + 1) - (1024 + 2^BITS)
        # == 2u + 1 - 2^BITS.  Bit 0 is set by 0x6401; u is placed in bits 1..8.
        mask2: tl.constexpr = ((1 << BITS) - 1) << 1
        if f == 0:
            shifted = (raw16 << 1) if BITS == 8 else ((raw16 << 1) & mask2)
        else:
            shifted = (raw16 >> (f * BITS - 1)) & mask2
        bias: tl.constexpr = 1024.0 + (1 << BITS)
        tile_int = (shifted | 0x6401).to(tl.float16, bitcast=True) - tl.full(
            (), bias, dtype=tl.float16
        )
    if FOLD:
        tile = tile_int
    else:
        # Every integer in [-255, 255] is exact in float16 and float32; multiplying
        # in float32 and rounding once to float16 matches mlakv.quant.codecs.nested_decode.
        wide = tl.reshape(tl.broadcast_to(step[:, :, None], [BLOCK, NG, GS]), [BLOCK, NG * GS])
        tile = (tile_int.to(tl.float32) * wide).to(tl.float16)
    return tile


@triton.jit
def _qk(q, v, W: tl.constexpr):
    """Scores ``[H, BLOCK] = q [H, W] . v [BLOCK, W]^T`` in float32.

    Tensor-core products need an inner dimension of at least 16.  Streams of
    very narrow paths (for example a 16-wide RoPE key at 4 bits has two streams
    of 8 columns; only the small test and demo models have such widths) are
    multiplied element-wise instead.
    """
    if W >= 16:
        s = tl.dot(q, tl.trans(v))
    else:
        s = tl.sum(q[:, None, :].to(tl.float32) * v[None, :, :].to(tl.float32), axis=2)
    return s


@triton.jit
def _decode_partial_kernel(
    qc_ptr,  # [B, H, DC] content queries as bfloat16 (contiguous)
    qr_ptr,  # [B, H, DR] RoPE queries as bfloat16 (contiguous)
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
    # Rounding rule of the integer codes of each path: step = scale * FACTOR, and
    # CENTRE is the code of zero for mid-tread codes, 0 for mid-rise codes.
    C_FACTOR: tl.constexpr,
    R_FACTOR: tl.constexpr,
    C_CENTRE: tl.constexpr,
    R_CENTRE: tl.constexpr,
    HAS_TAIL: tl.constexpr,  # only True for exact (16, 16) launches that may hold a tail page
):
    w = tl.program_id(0)
    slot = tl.load(wl_ptr + w * WL_STRIDE + 0)
    row = tl.load(wl_ptr + w * WL_STRIDE + 1)
    page0 = tl.load(wl_ptr + w * WL_STRIDE + 2)
    npages = tl.load(wl_ptr + w * WL_STRIDE + 3)
    oidx = tl.load(wl_ptr + w * WL_STRIDE + 4)
    n = tl.load(ntok_ptr + slot)

    # Streams per path (1 for bfloat16 and 8-bit pages, 2 for 4-bit, 4 for 2-bit)
    # and the width of one stream.
    CB: tl.constexpr = DC * C_BITS // 8  # bytes per token of an integer content page
    RB: tl.constexpr = DR * R_BITS // 8
    NSC: tl.constexpr = 1 if C_BITS == 16 else 8 // C_BITS
    NSR: tl.constexpr = 1 if R_BITS == 16 else 8 // R_BITS
    WC: tl.constexpr = DC // NSC  # columns of one content stream / accumulator
    WR: tl.constexpr = DR // NSR
    NGC: tl.constexpr = DC // GC
    NGR: tl.constexpr = DR // GR
    FOLD_C: tl.constexpr = NGC == 1
    FOLD_R: tl.constexpr = NGR == 1
    offs_h = tl.arange(0, H)
    offs_wc = tl.arange(0, WC)
    offs_wr = tl.arange(0, WR)
    offs_blk = tl.arange(0, BLOCK)

    # Queries, one strided slice per stream, cast once to float16 for integer paths.
    qc_base = qc_ptr + row * (H * DC) + offs_h[:, None] * DC
    qr_base = qr_ptr + row * (H * DR) + offs_h[:, None] * DR
    if C_BITS == 16:
        qc0 = tl.load(qc_base + offs_wc[None, :])
    else:
        qc0 = tl.load(qc_base + (offs_wc * NSC)[None, :]).to(tl.float16)
        if NSC > 1:
            qc1 = tl.load(qc_base + (offs_wc * NSC + 1)[None, :]).to(tl.float16)
        if NSC > 2:
            qc2 = tl.load(qc_base + (offs_wc * NSC + 2)[None, :]).to(tl.float16)
            qc3 = tl.load(qc_base + (offs_wc * NSC + 3)[None, :]).to(tl.float16)
    if R_BITS == 16:
        qr0 = tl.load(qr_base + offs_wr[None, :])
    else:
        qr0 = tl.load(qr_base + (offs_wr * NSR)[None, :]).to(tl.float16)
        if NSR > 1:
            qr1 = tl.load(qr_base + (offs_wr * NSR + 1)[None, :]).to(tl.float16)
        if NSR > 2:
            qr2 = tl.load(qr_base + (offs_wr * NSR + 2)[None, :]).to(tl.float16)
            qr3 = tl.load(qr_base + (offs_wr * NSR + 3)[None, :]).to(tl.float16)

    # One output accumulator per content stream.
    acc0 = tl.zeros([H, WC], dtype=tl.float32)
    if NSC > 1:
        acc1 = tl.zeros([H, WC], dtype=tl.float32)
    if NSC > 2:
        acc2 = tl.zeros([H, WC], dtype=tl.float32)
        acc3 = tl.zeros([H, WC], dtype=tl.float32)
    m = tl.full([H], NEG_BIG, dtype=tl.float32)
    l = tl.zeros([H], dtype=tl.float32)

    # ---- full pages: every token is valid, so nothing is masked ----------------
    for p in range(page0, page0 + npages):
        row_p = slot * PMAX + p
        c_off = tl.load(c_off_ptr + row_p).to(tl.int64)
        c_soff = tl.load(c_soff_ptr + row_p).to(tl.int64)
        r_off = tl.load(r_off_ptr + row_p).to(tl.int64)
        r_soff = tl.load(r_soff_ptr + row_p).to(tl.int64)
        for t0 in tl.static_range(0, PAGE, BLOCK):
            offs_i = t0 + offs_blk  # token index inside the page
            # Always true on a full page; retained on the 1-D scale load because
            # Triton emits faster code for the masked 1-D load (see docs/DESIGN.md).
            full = (p * PAGE + offs_i) < n

            # ---- RoPE tile(s) FIRST so their registers are freed before content ----
            if R_BITS == 16:
                r0 = tl.load(
                    arena_bf16_ptr + r_off * (UNIT // 2) + offs_i[:, None] * DR + offs_wr[None, :]
                )
                s = tl.dot(qr0, tl.trans(r0))
            else:
                raw_r = tl.load(
                    arena_u8_ptr + r_off * UNIT + offs_i[:, None] * RB + tl.arange(0, RB)[None, :]
                )
                sr_ptr = arena_f16_ptr + r_soff * (UNIT // 2)
                if FOLD_R:
                    step_r = tl.load(sr_ptr + offs_i, mask=full, other=0.0).to(tl.float32) * R_FACTOR
                else:
                    step_r = tl.load(
                        sr_ptr + offs_i[:, None] * NGR + tl.arange(0, NGR)[None, :]
                    ).to(tl.float32) * R_FACTOR
                r0 = _stream(raw_r, step_r, 0, R_BITS, FOLD_R, BLOCK, NGR, GR // NSR, R_CENTRE)
                s = _qk(qr0, r0, WR)
                if NSR > 1:
                    r1 = _stream(raw_r, step_r, 1, R_BITS, FOLD_R, BLOCK, NGR, GR // NSR, R_CENTRE)
                    s += _qk(qr1, r1, WR)
                if NSR > 2:
                    r2 = _stream(raw_r, step_r, 2, R_BITS, FOLD_R, BLOCK, NGR, GR // NSR, R_CENTRE)
                    r3 = _stream(raw_r, step_r, 3, R_BITS, FOLD_R, BLOCK, NGR, GR // NSR, R_CENTRE)
                    s += _qk(qr2, r2, WR) + _qk(qr3, r3, WR)
                if FOLD_R:
                    s = s * step_r[None, :]

            # ---- content tile(s) and their scores -------------------------------
            if C_BITS == 16:
                c0 = tl.load(
                    arena_bf16_ptr + c_off * (UNIT // 2) + offs_i[:, None] * DC + offs_wc[None, :]
                )
                s += tl.dot(qc0, tl.trans(c0))
            else:
                raw_c = tl.load(
                    arena_u8_ptr + c_off * UNIT + offs_i[:, None] * CB + tl.arange(0, CB)[None, :]
                )
                sc_ptr = arena_f16_ptr + c_soff * (UNIT // 2)
                if FOLD_C:  # one scale per token
                    step_c = tl.load(sc_ptr + offs_i, mask=full, other=0.0).to(tl.float32) * C_FACTOR
                else:  # NGC scales per token
                    step_c = tl.load(
                        sc_ptr + offs_i[:, None] * NGC + tl.arange(0, NGC)[None, :]
                    ).to(tl.float32) * C_FACTOR
                c0 = _stream(raw_c, step_c, 0, C_BITS, FOLD_C, BLOCK, NGC, GC // NSC, C_CENTRE)
                sc = _qk(qc0, c0, WC)
                if NSC > 1:
                    c1 = _stream(raw_c, step_c, 1, C_BITS, FOLD_C, BLOCK, NGC, GC // NSC, C_CENTRE)
                    sc += _qk(qc1, c1, WC)
                if NSC > 2:
                    c2 = _stream(raw_c, step_c, 2, C_BITS, FOLD_C, BLOCK, NGC, GC // NSC, C_CENTRE)
                    c3 = _stream(raw_c, step_c, 3, C_BITS, FOLD_C, BLOCK, NGC, GC // NSC, C_CENTRE)
                    sc += _qk(qc2, c2, WC) + _qk(qc3, c3, WC)
                if FOLD_C:
                    s += sc * step_c[None, :]
                else:
                    s += sc

            # ---- online softmax (Milakov & Gimelshein) --------------------------
            m_new = tl.maximum(m, tl.max(s, axis=1))
            alpha = tl.exp(m - m_new)
            prob = tl.exp(s - m_new[:, None])
            l = l * alpha + tl.sum(prob, axis=1)
            m = m_new

            # ---- values: accumulate every content stream ------------------------
            if C_BITS == 16:
                acc0 = acc0 * alpha[:, None] + tl.dot(prob.to(tl.bfloat16), c0)
            else:
                if FOLD_C:
                    pv = (prob * step_c[None, :]).to(tl.float16)  # scale moved onto the weights
                else:
                    pv = prob.to(tl.float16)
                acc0 = acc0 * alpha[:, None] + tl.dot(pv, c0)
                if NSC > 1:
                    acc1 = acc1 * alpha[:, None] + tl.dot(pv, c1)
                if NSC > 2:
                    acc2 = acc2 * alpha[:, None] + tl.dot(pv, c2)
                    acc3 = acc3 * alpha[:, None] + tl.dot(pv, c3)

    # ---- tail page: only compiled into HAS_TAIL=True exact launches ------------
    if HAS_TAIL and C_BITS == 16 and R_BITS == 16:
        tail = tl.load(wl_ptr + w * WL_STRIDE + 5)
        for p in range(page0 + npages, page0 + npages + tail):
            row_p = slot * PMAX + p
            c_off = tl.load(c_off_ptr + row_p).to(tl.int64)
            r_off = tl.load(r_off_ptr + row_p).to(tl.int64)
            for t0 in tl.static_range(0, PAGE, BLOCK):
                offs_i = t0 + offs_blk
                valid = (p * PAGE + offs_i) < n
                r0 = tl.load(
                    arena_bf16_ptr + r_off * (UNIT // 2) + offs_i[:, None] * DR + offs_wr[None, :],
                    mask=valid[:, None], other=0.0,
                )
                c0 = tl.load(
                    arena_bf16_ptr + c_off * (UNIT // 2) + offs_i[:, None] * DC + offs_wc[None, :],
                    mask=valid[:, None], other=0.0,
                )
                s = tl.dot(qr0, tl.trans(r0)) + tl.dot(qc0, tl.trans(c0))
                s = tl.where(valid[None, :], s, NEG_BIG)
                m_new = tl.maximum(m, tl.max(s, axis=1))
                alpha = tl.exp(m - m_new)
                prob = tl.where(valid[None, :], tl.exp(s - m_new[:, None]), 0.0)
                l = l * alpha + tl.sum(prob, axis=1)
                m = m_new
                acc0 = acc0 * alpha[:, None] + tl.dot(prob.to(tl.bfloat16), c0)

    # Stream f holds the output coordinates f, f + NSC, f + 2 NSC, ...
    obase = out_ptr + oidx * (H * DC) + offs_h[:, None] * DC
    tl.store(obase + (offs_wc * NSC)[None, :], acc0)
    if NSC > 1:
        tl.store(obase + (offs_wc * NSC + 1)[None, :], acc1)
    if NSC > 2:
        tl.store(obase + (offs_wc * NSC + 2)[None, :], acc2)
        tl.store(obase + (offs_wc * NSC + 3)[None, :], acc3)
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
    BLOCK_D: tl.constexpr,
):
    """Combine split-KV partial outputs across a 2-D ``(B, DC // BLOCK_D)`` grid.

    Splitting along ``DC`` keeps SMs occupied at small batch sizes (e.g. B=1..8
    on a 132-SM H200), and computing one reciprocal ``inv_total = 1.0 / total``
    replaces ``BLOCK_D`` scalar float32 divisions per head.
    """
    b = tl.program_id(0)
    db = tl.program_id(1)
    first = tl.load(span_ptr + 2 * b)
    count = tl.load(span_ptr + 2 * b + 1)
    offs_h = tl.arange(0, H)
    offs_d = db * BLOCK_D + tl.arange(0, BLOCK_D)

    if count == 1:
        inv_l = 1.0 / tl.load(l_ptr + first * H + offs_h)
        part = tl.load(part_ptr + first * (H * DC) + offs_h[:, None] * DC + offs_d[None, :])
        tl.store(
            out_ptr + b * (H * DC) + offs_h[:, None] * DC + offs_d[None, :],
            part * inv_l[:, None],
        )
        return

    m_all = tl.full([H], NEG_BIG, dtype=tl.float32)
    for k in range(first, first + count):
        m_all = tl.maximum(m_all, tl.load(m_ptr + k * H + offs_h))

    acc = tl.zeros([H, BLOCK_D], dtype=tl.float32)
    total = tl.zeros([H], dtype=tl.float32)
    for k in range(first, first + count):
        weight = tl.exp(tl.load(m_ptr + k * H + offs_h) - m_all)
        total += weight * tl.load(l_ptr + k * H + offs_h)
        part = tl.load(part_ptr + k * (H * DC) + offs_h[:, None] * DC + offs_d[None, :])
        acc += weight[:, None] * part
    inv_total = 1.0 / total
    tl.store(
        out_ptr + b * (H * DC) + offs_h[:, None] * DC + offs_d[None, :],
        acc * inv_total[:, None],
    )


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
def pick_block(page: int, dc: int, c_bits: int = 16, fold_c: bool = True) -> int:
    """Tokens per tile.

    For 64-token pages with ``dc <= 512``, both exact bfloat16 pages and folded
    integer pages process one full page per tile (``BLOCK = 64``): this removes
    the inner sub-page loop, halves online-softmax overhead, fits inside
    consumer-GPU shared memory (~94 KiB), and runs two CTAs/SM on Hopper.
    Unfolded multi-group pages (``not fold_c``, e.g. ``g = 64``) and wider
    latents stay at 32 tokens (or 16 for 16-token test pages).
    """
    if page % 64 == 0 and (
        (c_bits == 16 and 64 * dc <= 32768)
        or (c_bits <= 8 and fold_c and 64 * (dc * c_bits // 8) <= 32768)
    ):
        return 64
    for block in (32, 16):
        if page % block == 0 and block * dc <= 16384:
            return block
    if page % 16 == 0:
        return 16
    raise ValueError("page size must be a multiple of 16 (tensor-core tile height)")


def pick_launch(
    page: int, dc: int, gc: int, c_bits: int, block: int | None = None, num_warps: int | None = None
) -> tuple[int, int, int]:
    """Select ``(block, num_warps, num_stages)`` for a decode variant.

    ``num_warps = 4`` (128 threads) keeps register footprint per CTA low enough
    to fit two resident CTAs/SM on Hopper (136 regs/thread -> 34.8K of 64K
    registers on exact pages) while saturating both HBM3e on H200 and GDDR7 on
    RTX 5060 Ti.
    """
    fold_c = dc == gc
    blk = block or pick_block(page, dc, c_bits=c_bits, fold_c=fold_c)
    warps = num_warps or 4
    return blk, warps, 2


def decode_partial(
    *,
    q_c: torch.Tensor,
    q_r: torch.Tensor,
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
    tread: bool = False,
    has_tail: bool = True,
) -> None:
    """Launch the ``(c_bits, r_bits)`` kernel variant on ``count`` work-list entries.

    ``tread`` selects the rounding rule of the integer codes (mid-tread or
    mid-rise, see :mod:`mlakv.quant.codecs`); it is a compile-time constant of
    the kernel like the bit widths.
    """
    blk, warps, stages = pick_launch(page, dc, gc, c_bits, block, num_warps)

    def rule(bits: int) -> tuple[float, int]:  # (step / scale, code of zero or 0)
        if bits == 16:
            return 1.0, 0
        if tread:
            return tread_step_factor(bits), TREAD_MAX[bits]
        return 1.0 / (1 << bits), 0

    (c_factor, c_centre), (r_factor, r_centre) = rule(c_bits), rule(r_bits)
    tail_flag = bool(has_tail and c_bits == 16 and r_bits == 16)
    _decode_partial_kernel[(count,)](
        q_c, q_r, arena, arena_bf16, arena_f16,
        c_off, c_soff, r_off, r_soff, ntok, worklist, out, m, l,
        c_off.shape[-1],
        H=H, DC=dc, DR=dr, GC=gc, GR=gr, C_BITS=c_bits, R_BITS=r_bits,
        PAGE=page, BLOCK=blk, UNIT=unit,
        C_FACTOR=c_factor, R_FACTOR=r_factor, C_CENTRE=c_centre, R_CENTRE=r_centre,
        HAS_TAIL=tail_flag,
        num_warps=warps, num_stages=stages,
    )


def merge_partials(
    part: torch.Tensor, m: torch.Tensor, l: torch.Tensor, spans: torch.Tensor, out: torch.Tensor
) -> None:
    """Combine the splits of every batch row; ``out`` is ``[B, H, DC]`` float32."""
    B, H, dc = out.shape
    block_d = min(64, dc)
    _merge_kernel[(B, dc // block_d)](
        part, m, l, spans, out, H=H, DC=dc, BLOCK_D=block_d, num_warps=2
    )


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

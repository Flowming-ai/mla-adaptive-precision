"""Multi-head Latent Attention (MLA) with a true latent KV cache.

Background
----------
For a token with hidden state ``h`` MLA computes (DeepSeek-V2, Sec. 2.1)::

    c    = RMSNorm(W_DKV h)            # content latent, d_c numbers   (cached)
    k^R  = RoPE(W_KR h)                # RoPE key, d_r numbers         (cached)
    k^C_i = W_UK,i c ,  v_i = W_UV,i c # per-head content key / value  (never stored)

and the attention score of head ``i`` between a query at step ``t`` and a
cached token ``j`` is ``s_ij = tau * (q^C_i . k^C_i,j + q^R_i . k^R_j)``.

The reference implementation (``DeepseekV2Attention.forward``) *decompresses*
``k^C`` and ``v`` for every head and hands those to its cache, i.e. it stores
``H * (d_n + d_r + d_v) = 5,120`` numbers per token and layer.  The point of MLA
is that only ``c`` and ``k^R`` (576 numbers) have to be kept, because the
up-projections can be *absorbed* into the query and output sides::

    q^C_i . (W_UK,i c_j) = (W_UK,i^T q^C_i) . c_j            (absorbed query)
    sum_j a_ij (W_UV,i c_j) = W_UV,i (sum_j a_ij c_j)        (absorbed output)

This module implements both forms:

* :meth:`MLAAttention.forward_reference` - decompressed keys/values, the same
  sequence of operations as the reference code.  Used only as an oracle.
* :meth:`MLAAttention.project` / :func:`latent_attention` /
  :meth:`MLAAttention.output` - the absorbed form, which reads nothing but the
  latent cache.  Everything else in this repository (quantised caches, Triton
  kernels, the serving engine) builds on this form.

What we changed relative to the reference, and why
--------------------------------------------------
* The cache holds ``(c, k^R)`` instead of per-head keys and values (9x fewer
  numbers).  This is the object the project quantises.
* Attention scores are accumulated in float32 from the cached operands.  The
  reference multiplies bfloat16 matrices and rounds the *scores* to bfloat16
  before the softmax; a latent-cache kernel (FlashMLA, ours) accumulates in
  float32, so the reference numerics are slightly coarser, not different in
  kind.  Agreement is tested with a tolerance instead of bit equality.
* The softmax temperature ``tau`` is folded into the query, so cache backends
  and kernels never need to know it.
* Optionally the cache entries are kept in another basis
  (:mod:`mlakv.model.basis`): the content latent as ``T c`` with ``T^-1`` folded
  into ``W_UK`` and ``W_UV``, the rotated RoPE key as ``T_r k`` with the rotated
  query multiplied by ``T_r^-1``.  Attention scores and outputs are the same;
  only the numbers a quantiser sees change.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from mlakv.config import MLAConfig
from mlakv.model.basis import LayerBasis
from mlakv.model.layers import RMSNorm
from mlakv.model.rope import RotaryTable, apply_rope, softmax_scale

# A "version selector" tells :func:`latent_attention` which stored version of a
# cached token a given query reads.  It receives the absolute positions of the
# queries ``[Tq]`` and of the keys ``[N]`` and returns an integer tensor
# ``[Tq, N]`` with a version index per (query, key) pair.
VersionSelector = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class MLAProjections:
    """Everything one attention layer derives from the hidden states of some tokens.

    Shapes use ``[...]`` for arbitrary leading dimensions (batch, time).
    """

    q_c: torch.Tensor  # [..., H, d_c]  absorbed content query, already multiplied by tau
    q_r: torch.Tensor  # [..., H, d_r]  RoPE query (rotated), already multiplied by tau
    c: torch.Tensor  # [..., d_c]     content latent  -> goes into the cache
    k_r: torch.Tensor  # [..., d_r]     RoPE key (rotated) -> goes into the cache


def _float_work_dtype(dtype: torch.dtype) -> torch.dtype:
    """Accumulation dtype for attention scores: float32, or float64 in the tests."""
    return torch.float64 if dtype == torch.float64 else torch.float32


class MLAAttention(nn.Module):
    """One MLA layer.  Parameter names equal those of the reference checkpoint."""

    def __init__(self, config: MLAConfig, device=None, dtype=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.num_heads = config.num_attention_heads
        self.d_c = config.kv_lora_rank
        self.d_r = config.qk_rope_head_dim
        self.d_n = config.qk_nope_head_dim
        self.d_v = config.v_head_dim
        self.q_head_dim = config.q_head_dim
        self.q_lora_rank = config.q_lora_rank
        D, H = config.hidden_size, self.num_heads

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(D, H * self.q_head_dim, bias=False, **kw)
        else:
            self.q_a_proj = nn.Linear(D, self.q_lora_rank, bias=config.attention_bias, **kw)
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, **kw)
            self.q_b_proj = nn.Linear(self.q_lora_rank, H * self.q_head_dim, bias=False, **kw)

        # One projection produces the un-normalised latent (d_c) and the RoPE key
        # before rotation (d_r); "mqa" = the RoPE key is shared by all heads.
        self.kv_a_proj_with_mqa = nn.Linear(
            D, self.d_c + self.d_r, bias=config.attention_bias, **kw
        )
        self.kv_a_layernorm = RMSNorm(self.d_c, **kw)
        # Up-projection from the latent to per-head content keys (first d_n rows of
        # every head block) and values (remaining d_v rows).
        self.kv_b_proj = nn.Linear(self.d_c, H * (self.d_n + self.d_v), bias=False, **kw)
        self.o_proj = nn.Linear(H * self.d_v, D, bias=config.attention_bias, **kw)

        self.tau = softmax_scale(self.q_head_dim, config.rope_scaling)
        # Change of basis of the cache entries (set_basis); None = the reference basis.
        # Plain attributes, not buffers: they are derived from the weights and
        # from the basis file and must not end up in a checkpoint.
        self._basis_t: torch.Tensor | None = None  # T, [d_c, d_c]
        self._basis_t_t: torch.Tensor | None = None  # T^T contiguous, [d_c, d_c]
        self._w_uk_basis: torch.Tensor | None = None  # W_UK T^-1, [H, d_n, d_c]
        self._w_uk_basis_tau: torch.Tensor | None = None  # tau * W_UK T^-1, [H, d_n, d_c]
        self._w_uv_basis: torch.Tensor | None = None  # W_UV T^-1, [H, d_v, d_c]
        self._w_uv_basis_t: torch.Tensor | None = None  # (W_UV T^-1)^T, [H, d_c, d_v]
        self._rope_t: torch.Tensor | None = None  # T_r, [d_r, d_r]
        self._rope_t_t: torch.Tensor | None = None  # T_r^T contiguous, [d_r, d_r]
        self._rope_t_inv: torch.Tensor | None = None  # T_r^-1, [d_r, d_r]
        self._rope_t_inv_tau: torch.Tensor | None = None  # tau * T_r^-1, [d_r, d_r]

    # ------------------------------------------------------------------
    # Views of the up-projection used by the absorbed form
    # ------------------------------------------------------------------
    @property
    def w_uk(self) -> torch.Tensor:
        """``[H, d_n, d_c]``: content-key up-projection of every head."""
        return self.kv_b_proj.weight.view(self.num_heads, self.d_n + self.d_v, self.d_c)[
            :, : self.d_n
        ]

    @property
    def w_uv(self) -> torch.Tensor:
        """``[H, d_v, d_c]``: value up-projection of every head."""
        return self.kv_b_proj.weight.view(self.num_heads, self.d_n + self.d_v, self.d_c)[
            :, self.d_n :
        ]

    def set_basis(self, basis: LayerBasis | None) -> None:
        """Keep the cache entries of this layer in ``basis`` (``None``: the reference basis).

        The folded matrices are held in float32 (float64 for a float64 model)
        whatever the dtype of the weights: ``W T^-1`` is not representable in
        bfloat16 without rounding every entry, which would change the model.
        Call again after the weights have changed or moved to another device.
        """
        self._basis_t = self._basis_t_t = None
        self._w_uk_basis = self._w_uk_basis_tau = None
        self._w_uv_basis = self._w_uv_basis_t = None
        self._rope_t = self._rope_t_t = self._rope_t_inv = self._rope_t_inv_tau = None
        if basis is None:
            return
        weight = self.kv_b_proj.weight
        work = _float_work_dtype(weight.dtype)
        if basis.content is not None:
            t_inv = basis.content_inv.to(weight.device, work)
            self._basis_t = basis.content.to(weight.device, work)
            self._basis_t_t = self._basis_t.T.contiguous()
            self._w_uk_basis = (self.w_uk.to(work) @ t_inv).contiguous()
            self._w_uk_basis_tau = (self._w_uk_basis * self.tau).contiguous()
            self._w_uv_basis = (self.w_uv.to(work) @ t_inv).contiguous()
            self._w_uv_basis_t = self._w_uv_basis.transpose(1, 2).contiguous()
        if basis.rope is not None:
            self._rope_t = basis.rope.to(weight.device, work)
            self._rope_t_t = self._rope_t.T.contiguous()
            self._rope_t_inv = basis.rope_inv.to(weight.device, work).contiguous()
            self._rope_t_inv_tau = (self._rope_t_inv * self.tau).contiguous()

    # ------------------------------------------------------------------
    # Shared front end: hidden states -> queries and cache entries
    # ------------------------------------------------------------------
    def _queries(self, x: torch.Tensor) -> torch.Tensor:
        if self.q_lora_rank is None:
            q = self.q_proj(x)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        return q.view(*x.shape[:-1], self.num_heads, self.q_head_dim)

    def _raw(
        self, x: torch.Tensor, positions: torch.Tensor, rope: RotaryTable, max_pos: int | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(q_nope, q_rope, c, k_rope)`` without absorption or scaling."""
        q = self._queries(x)
        q_nope, q_rope = q.split([self.d_n, self.d_r], dim=-1)
        ckv = self.kv_a_proj_with_mqa(x)
        c_raw, k_rope = ckv.split([self.d_c, self.d_r], dim=-1)
        c = self.kv_a_layernorm(c_raw)
        cos, sin = rope.lookup(positions, x.dtype, max_pos)  # [..., d_r]
        k_rope = apply_rope(k_rope, cos, sin)
        q_rope = apply_rope(q_rope, cos.unsqueeze(-2), sin.unsqueeze(-2))  # broadcast over heads
        return q_nope, q_rope, c, k_rope

    def project(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        rope: RotaryTable,
        max_pos: int | None = None,
    ) -> MLAProjections:
        """Compute absorbed queries and the cache entries for tokens ``x [..., D]``.

        ``positions`` holds the absolute position of every token and must have
        the shape ``x.shape[:-1]``.
        """
        q_nope, q_rope, c, k_rope = self._raw(x, positions, rope, max_pos)
        lead = q_nope.shape[:-2]
        n_tok = q_nope.numel() // (self.num_heads * self.d_n)
        # Absorb W_UK into the query via direct bmm: q_c[h] = W_UK[h]^T q_nope[h].
        if self._w_uk_basis is None:
            q_h = q_nope.reshape(n_tok, self.num_heads, self.d_n).transpose(0, 1)
            q_c = torch.bmm(q_h, self.w_uk).transpose(0, 1).reshape(*lead, self.num_heads, self.d_c)
            q_c = (q_c * self.tau).to(x.dtype)
        else:
            # Cache entry T c, query (tau * W_UK T^-1)^T q: same score in another basis.
            work = self._w_uk_basis.dtype
            q_h = q_nope.to(work).reshape(n_tok, self.num_heads, self.d_n).transpose(0, 1)
            q_c = (
                torch.bmm(q_h, self._w_uk_basis_tau)
                .transpose(0, 1)
                .reshape(*lead, self.num_heads, self.d_c)
                .to(x.dtype)
            )
            c = (c.to(work) @ self._basis_t_t).to(x.dtype)
        if self._rope_t is not None:
            # Both are already rotated by the position encoding: the key becomes
            # T_r k and the query q (tau * T_r^-1), which leaves tau * q k^T unchanged.
            work = self._rope_t.dtype
            k_rope = (k_rope.to(work) @ self._rope_t_t).to(x.dtype)
            q_rope = (q_rope.to(work) @ self._rope_t_inv_tau).to(x.dtype)
        else:
            q_rope = (q_rope * self.tau).to(x.dtype)
        return MLAProjections(q_c=q_c, q_r=q_rope, c=c, k_r=k_rope)

    def output(self, o_latent: torch.Tensor) -> torch.Tensor:
        """Map latent-space attention outputs ``[..., H, d_c]`` to the residual stream.

        Applies the absorbed value up-projection ``W_UV`` per head and then the
        output projection.
        """
        lead = o_latent.shape[:-2]
        n_tok = o_latent.numel() // (self.num_heads * self.d_c)
        if self._w_uv_basis is None:
            o_h = (
                o_latent.to(self.kv_b_proj.weight.dtype)
                .reshape(n_tok, self.num_heads, self.d_c)
                .transpose(0, 1)
            )
            v = torch.bmm(o_h, self.w_uv.transpose(1, 2)).transpose(0, 1)
        else:
            # The outputs are sums of cache entries T c: apply W_UV T^-1.
            o_h = (
                o_latent.to(self._w_uv_basis.dtype)
                .reshape(n_tok, self.num_heads, self.d_c)
                .transpose(0, 1)
            )
            v = torch.bmm(o_h, self._w_uv_basis_t).transpose(0, 1).to(self.o_proj.weight.dtype)
        return self.o_proj(v.reshape(*lead, self.num_heads * self.d_v))

    # ------------------------------------------------------------------
    # Oracle: decompressed attention, operation order of the reference code
    # ------------------------------------------------------------------
    def forward_reference(
        self, x: torch.Tensor, positions: torch.Tensor, rope: RotaryTable
    ) -> torch.Tensor:
        """Full causal self-attention over ``x [B, T, D]`` with decompressed K/V."""
        B, T, _ = x.shape
        q_nope, q_rope, c, k_rope = self._raw(x, positions, rope, None)
        kv = self.kv_b_proj(c).view(B, T, self.num_heads, self.d_n + self.d_v)
        k_nope, v = kv.split([self.d_n, self.d_v], dim=-1)
        q = torch.cat([q_nope, q_rope], dim=-1).transpose(1, 2)  # [B, H, T, d_n + d_r]
        k = torch.cat([k_nope, k_rope.unsqueeze(2).expand(B, T, self.num_heads, self.d_r)], dim=-1)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)  # [B, H, T, d_v]
        scores = torch.matmul(q, k.transpose(2, 3)) * self.tau
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
        work = _float_work_dtype(x.dtype)
        probs = torch.softmax(scores.to(work), dim=-1).to(x.dtype)
        out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, self.num_heads * self.d_v)
        return self.o_proj(out)


def latent_attention(
    q_c: torch.Tensor,
    q_r: torch.Tensor,
    versions: Sequence[tuple[torch.Tensor, torch.Tensor]],
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    select: VersionSelector | None = None,
    query_block: int = 512,
) -> torch.Tensor:
    """Attention that reads only the latent cache (absorbed form), in plain PyTorch.

    This function is the *semantic definition* of a latent-cache read in this
    repository: the Triton kernels are tested against it.

    Args:
        q_c: ``[B, Tq, H, d_c]`` absorbed content queries (already scaled by tau).
        q_r: ``[B, Tq, H, d_r]`` RoPE queries (already scaled by tau).
        versions: one or more alternative reads ``(C_k [B, N, d_c], R_k [B, N, d_r])``
            of the same ``N`` cached tokens, e.g. the exact values and their
            de-quantised 4-bit codes.  A single entry is the ordinary case.
        q_pos: ``[Tq]`` absolute positions of the queries.
        k_pos: ``[N]`` absolute positions of the cached tokens.  Query ``t`` sees
            key ``j`` iff ``k_pos[j] <= q_pos[t]`` (causal attention).
        select: maps ``(q_pos, k_pos)`` to the version index each query uses for
            each key; required when more than one version is given.
        query_block: queries are processed in blocks of this size to bound the
            ``[B, H, block, N]`` score tensor.

    Returns:
        ``[B, Tq, H, d_c]`` latent-space outputs ``sum_j a_ij * c_j`` in the
        accumulation dtype (float32, or float64 for float64 inputs).
    """
    if len(versions) > 1 and select is None:
        raise ValueError("a version selector is required when several versions are given")
    work = _float_work_dtype(q_c.dtype)
    if work == torch.float32 and q_c.is_cuda and q_c.dtype in (torch.bfloat16, torch.float16):
        # Float32 matrix products on tensor cores ("TF32") round their *inputs*
        # to 11 significant bits and accumulate in float32.  Queries are
        # bfloat16 values (8 bits) and cache operands are bfloat16 or float16
        # values (at most 11 bits), so the score product is unaffected; in the
        # value product the softmax weights are rounded to 11 bits, which is
        # precisely what the GPU kernels do (float16 weights).  The mode is
        # several times faster and is switched on for this function only.
        #
        # It is used only when the queries are half-precision values, which is
        # the case in every experiment (the model runs in bfloat16).  A model
        # run in float32 has float32 queries and operands; rounding those to
        # 11 bits would be an approximation (with the released weights it put
        # a mean logit difference of 8e-3 between this function and the
        # reference implementation), so it gets ordinary float32 products.
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            return _latent_attention(q_c, q_r, versions, q_pos, k_pos, select, query_block, work)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
    return _latent_attention(q_c, q_r, versions, q_pos, k_pos, select, query_block, work)


def _latent_attention(
    q_c: torch.Tensor,
    q_r: torch.Tensor,
    versions: Sequence[tuple[torch.Tensor, torch.Tensor]],
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    select: VersionSelector | None,
    query_block: int,
    work: torch.dtype,
) -> torch.Tensor:
    """Implementation of :func:`latent_attention` (see there)."""
    B, Tq, H, d_c = q_c.shape
    cs = [c.to(work) for c, _ in versions]
    rs = [r.to(work) for _, r in versions]
    out = torch.empty(B, Tq, H, d_c, dtype=work, device=q_c.device)
    neg_inf = torch.finfo(work).min

    for start in range(0, Tq, query_block):
        stop = min(start + query_block, Tq)
        n = stop - start
        # [B, n*H, d] so that one matmul per version yields all heads at once.
        qc = q_c[:, start:stop].to(work).reshape(B, n * H, d_c)
        qr = q_r[:, start:stop].to(work).reshape(B, n * H, -1)
        visible = k_pos.unsqueeze(0) <= q_pos[start:stop].unsqueeze(1)  # [n, N]
        which = select(q_pos[start:stop], k_pos) if len(versions) > 1 else None

        scores = None
        for k, (c_k, r_k) in enumerate(zip(cs, rs)):
            s_k = (qc @ c_k.transpose(1, 2) + qr @ r_k.transpose(1, 2)).view(B, n, H, -1)
            if which is None:
                scores = s_k
            else:
                use = (which == k).view(1, n, 1, -1)
                scores = torch.where(use, s_k, scores) if scores is not None else s_k * use
        scores = scores.masked_fill(~visible.view(1, n, 1, -1), neg_inf)
        probs = torch.softmax(scores, dim=-1)  # [B, n, H, N]

        acc = None
        for k, c_k in enumerate(cs):
            p_k = probs if which is None else probs * (which == k).view(1, n, 1, -1)
            o_k = (p_k.reshape(B, n * H, -1) @ c_k).view(B, n, H, d_c)
            acc = o_k if acc is None else acc + o_k
        out[:, start:stop] = acc
    return out

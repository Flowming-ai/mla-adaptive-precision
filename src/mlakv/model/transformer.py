"""Decoder-only transformer with MLA attention (DeepSeek-V2 architecture).

The model can be run in three ways; all of them share the same weights and the
same non-attention code, they only differ in how a layer reads the past:

``forward(..., attn="reference")``
    Full-sequence forward with decompressed per-head keys and values, the same
    operation order as the Hugging Face reference.  Oracle for the tests.

``forward(..., attn="latent", read_spec=...)``
    Full-sequence, teacher-forced forward in the absorbed form.  ``read_spec``
    can replace what a query reads from the cache by a degraded version
    (quantise-dequantise of the content latent and/or the RoPE key, optionally
    keeping a recent window exact).  One pass yields the logits that a
    token-by-token decode through a quantised cache would produce, which makes
    perplexity sweeps and calibration cheap.

``step(...)``
    Incremental execution against a cache backend (prefill chunks and decode
    steps).  The backend owns the stored representation; the model only hands
    it queries and new cache entries.  This is the path the serving engine and
    the GPU kernels use.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import torch
from torch import nn

from mlakv.config import MLAConfig
from mlakv.model.layers import MLP, MoE, RMSNorm
from mlakv.model.mla import MLAAttention, VersionSelector, latent_attention
from mlakv.model.rope import RotaryTable


class LayerReadSpec(Protocol):
    """How queries of one layer read the cache in a teacher-forced forward.

    ``versions(c, k_r)`` receives the exact cache entries of the whole sequence
    (``[B, T, d_c]`` and ``[B, T, d_r]``) and returns the list of stored versions;
    ``select`` chooses a version per (query position, key position) pair, or is
    ``None`` when there is a single version.
    """

    select: VersionSelector | None

    def versions(
        self, c: torch.Tensor, k_r: torch.Tensor
    ) -> Sequence[tuple[torch.Tensor, torch.Tensor]]: ...


class LatentCacheBackend(Protocol):
    """Storage and read path of the latent KV cache used by :meth:`MLATransformer.step`."""

    def attend_and_append(
        self,
        layer: int,
        q_c: torch.Tensor,
        q_r: torch.Tensor,
        c_new: torch.Tensor,
        k_r_new: torch.Tensor,
    ) -> torch.Tensor:
        """Append ``n`` new tokens per sequence and return their attention outputs.

        Args:
            layer: index of the attention layer.
            q_c: ``[B, n, H, d_c]`` absorbed content queries of the new tokens.
            q_r: ``[B, n, H, d_r]`` RoPE queries of the new tokens.
            c_new: ``[B, n, d_c]`` content latents of the new tokens.
            k_r_new: ``[B, n, d_r]`` RoPE keys of the new tokens.

        Returns:
            ``[B, n, H, d_c]``: for every new token the latent-space attention
            output over all previously cached tokens of its sequence plus the
            new tokens up to and including itself.
        """
        ...


class DecoderLayer(nn.Module):
    """Pre-norm block: ``x += attn(norm(x)); x += ffn(norm(x))``."""

    def __init__(self, config: MLAConfig, layer_idx: int, device=None, dtype=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.self_attn = MLAAttention(config, **kw)
        if config.is_moe_layer(layer_idx):
            self.mlp: nn.Module = MoE(config, **kw)
        else:
            self.mlp = MLP(config.hidden_size, config.intermediate_size, **kw)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, **kw)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, **kw
        )

    def feed_forward(self, x: torch.Tensor, moe_mode: str) -> torch.Tensor:
        h = self.post_attention_layernorm(x)
        if isinstance(self.mlp, MoE):
            return x + self.mlp(h, mode=moe_mode)
        return x + self.mlp(h)


class MLATransformer(nn.Module):
    """The language model: embedding, ``num_hidden_layers`` blocks, norm, LM head."""

    def __init__(self, config: MLAConfig, device=None, dtype=None) -> None:
        """Create the model with randomly initialised weights.

        ``device``/``dtype`` are forwarded to every parameter so that a large
        checkpoint can be allocated directly on the GPU in bfloat16; see
        :func:`mlakv.model.loader.load_checkpoint`.
        """
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, **kw)
        self.layers = nn.ModuleList(
            [DecoderLayer(config, i, **kw) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, **kw)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, **kw)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        # All layers use the same RoPE width and schedule, so one table serves them all.
        self.rope = RotaryTable(
            config.qk_rope_head_dim, config.rope_theta, config.rope_scaling
        )
        if device is not None:
            self.rope.to(device)
        self.latent_basis: list | None = None  # per-layer LayerBasis, see set_latent_basis
        self.latent_basis_meta: dict | None = None

    def set_latent_basis(self, bases: Sequence | None, meta: dict | None = None) -> None:
        """Keep the cache entries of every layer in the given basis (``None``: reference basis).

        See :mod:`mlakv.model.basis`.  The function the model computes does not
        change; the latents handed to a cache backend and to a read
        specification do.  ``meta`` describes how the bases were made and is
        copied into the metadata of result files.
        """
        if bases is not None and len(bases) != len(self.layers):
            raise ValueError("one basis per layer is required")
        for i, layer in enumerate(self.layers):
            layer.self_attn.set_basis(None if bases is None else bases[i])
        self.latent_basis = None if bases is None else list(bases)
        self.latent_basis_meta = None if bases is None else dict(meta or {})

    @property
    def dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    # ------------------------------------------------------------------
    # Full-sequence (teacher-forced) execution
    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attn: str = "latent",
        read_spec: Sequence[LayerReadSpec | None] | None = None,
        moe_mode: str = "auto",
        query_block: int = 512,
        return_hidden: bool = False,
        layer_inputs: list[torch.Tensor] | None = None,
        resume: tuple[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Logits ``[B, T, vocab]`` for ``input_ids [B, T]`` (all sequences same length).

        Args:
            attn: ``"reference"`` (decompressed oracle) or ``"latent"`` (absorbed form).
            read_spec: per-layer cache read specification for the latent form;
                ``None`` or a ``None`` entry means an exact read.
            moe_mode: forwarded to :class:`~mlakv.model.layers.MoE`.
            query_block: query block size of :func:`latent_attention`.
            return_hidden: return the final normalised hidden states instead of logits.
            layer_inputs: if a list is given, the residual stream entering every
                layer is appended to it (``num_hidden_layers`` tensors).
            resume: ``(layer, x)`` restarts the forward at ``layer`` from the
                residual stream ``x`` recorded by an earlier call.  A read
                specification that only changes layer ``l`` leaves the inputs
                of layers ``0..l`` untouched, so the sensitivity calibration
                recomputes only layers ``l..L-1``.
        """
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device)
        pos_bt = positions.unsqueeze(0).expand(B, T)
        if resume is None:
            first, x = 0, self.embed_tokens(input_ids)
        else:
            first, x = resume
        for i in range(first, len(self.layers)):
            layer = self.layers[i]
            if layer_inputs is not None:
                layer_inputs.append(x)
            h = layer.input_layernorm(x)
            if attn == "reference":
                a = layer.self_attn.forward_reference(h, pos_bt, self.rope)
            elif attn == "latent":
                proj = layer.self_attn.project(h, pos_bt, self.rope, max_pos=T - 1)
                spec = read_spec[i] if read_spec is not None else None
                if spec is None:
                    versions, select = [(proj.c, proj.k_r)], None
                else:
                    versions, select = spec.versions(proj.c, proj.k_r), spec.select
                o = latent_attention(
                    proj.q_c, proj.q_r, versions, positions, positions, select, query_block
                )
                a = layer.self_attn.output(o)
            else:
                raise ValueError(f"unknown attention mode {attn!r}")
            x = x + a
            x = layer.feed_forward(x, moe_mode)
        x = self.norm(x)
        return x if return_hidden else self.lm_head(x)

    # ------------------------------------------------------------------
    # Incremental execution against a cache backend
    # ------------------------------------------------------------------
    @torch.no_grad()
    def step(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: LatentCacheBackend,
        *,
        max_pos: int | None = None,
        moe_mode: str = "auto",
        last_only: bool = False,
    ) -> torch.Tensor:
        """Process ``n`` new tokens per sequence and append them to ``cache``.

        Args:
            input_ids: ``[B, n]`` new tokens (``n == 1`` for a decode step, larger
                for a prefill chunk).
            positions: ``[B, n]`` their absolute positions.
            cache: backend that already knows which ``B`` sequences are stepped.
            max_pos: largest value in ``positions`` if known (avoids a GPU sync).
            last_only: compute logits only for the last new token of each sequence.

        Returns:
            Logits ``[B, n, vocab]`` (``[B, 1, vocab]`` with ``last_only``).
        """
        x = self.embed_tokens(input_ids)
        for i, layer in enumerate(self.layers):
            h = layer.input_layernorm(x)
            proj = layer.self_attn.project(h, positions, self.rope, max_pos=max_pos)
            o = cache.attend_and_append(i, proj.q_c, proj.q_r, proj.c, proj.k_r)
            x = x + layer.self_attn.output(o)
            x = layer.feed_forward(x, moe_mode)
        if last_only:
            x = x[:, -1:]
        return self.lm_head(self.norm(x))

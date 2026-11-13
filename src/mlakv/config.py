"""Model configuration for transformers that use Multi-head Latent Attention (MLA).

The field names follow the Hugging Face ``DeepseekV2Config`` so that the
``config.json`` shipped with DeepSeek-V2-Lite can be read without a mapping
table.  Only the fields that influence inference are kept; training-only
fields of the original config (auxiliary-loss weights, expert-parallel
settings, ...) are ignored when a config is loaded from disk.

Notation used throughout the code base (same symbols as the DeepSeek-V2 paper):

=========  ==========================  =============================================
symbol     config field                meaning
=========  ==========================  =============================================
``d``      ``hidden_size``             width of the residual stream
``H``      ``num_attention_heads``     number of attention heads
``d_c``    ``kv_lora_rank``            width of the cached *content latent* c
``d_r``    ``qk_rope_head_dim``        width of the cached *RoPE key* k^R
``d_n``    ``qk_nope_head_dim``        per-head width of the content part of q/k
``d_v``    ``v_head_dim``              per-head width of the values
=========  ==========================  =============================================

MLA caches ``d_c + d_r`` numbers per token and layer (576 for DeepSeek-V2-Lite)
instead of the ``H * (d_n + d_r + d_v)`` numbers (5,120) of the decompressed
per-head keys and values.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class MLAConfig:
    """Hyper-parameters of an MLA decoder-only transformer."""

    # ---- sizes -----------------------------------------------------------
    vocab_size: int = 102400
    hidden_size: int = 2048
    num_hidden_layers: int = 27
    num_attention_heads: int = 16

    # ---- MLA attention ---------------------------------------------------
    kv_lora_rank: int = 512  # d_c: content latent that is cached
    qk_rope_head_dim: int = 64  # d_r: RoPE key that is cached (shared by all heads)
    qk_nope_head_dim: int = 128  # d_n: per-head content dimension of q and k
    v_head_dim: int = 128  # d_v: per-head value dimension
    q_lora_rank: int | None = None  # low-rank query projection (None = dense, as in V2-Lite)
    attention_bias: bool = False

    # ---- feed-forward / mixture of experts -------------------------------
    intermediate_size: int = 10944  # dense MLP (used by the first_k_dense_replace layers)
    moe_intermediate_size: int = 1408  # width of every routed expert
    n_routed_experts: int | None = 64  # None = no MoE at all (plain dense transformer)
    n_shared_experts: int | None = 2  # always-on experts, summed with the routed ones
    num_experts_per_tok: int = 6  # top-k of the router
    first_k_dense_replace: int = 1  # the first k layers use a dense MLP instead of MoE
    moe_layer_freq: int = 1
    norm_topk_prob: bool = False
    routed_scaling_factor: float = 1.0
    scoring_func: str = "softmax"
    topk_method: str = "greedy"
    hidden_act: str = "silu"

    # ---- positions -------------------------------------------------------
    max_position_embeddings: int = 163840
    rope_theta: float = 10000.0
    # YaRN settings exactly as stored in the Hugging Face config, or None for plain RoPE.
    rope_scaling: dict[str, Any] | None = field(
        default_factory=lambda: {
            "type": "yarn",
            "factor": 40,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
        }
    )

    # ---- misc --------------------------------------------------------------
    rms_norm_eps: float = 1e-6
    bos_token_id: int | None = 100000
    eos_token_id: int | None = 100001
    tie_word_embeddings: bool = False

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------
    @property
    def q_head_dim(self) -> int:
        """Per-head query/key width ``d_n + d_r`` (192 for DeepSeek-V2-Lite)."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def latent_dim(self) -> int:
        """Numbers cached per token and layer by MLA: ``d_c + d_r``."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def decompressed_dim(self) -> int:
        """Numbers per token and layer if per-head K and V were cached instead."""
        return self.num_attention_heads * (self.q_head_dim + self.v_head_dim)

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Same rule as ``DeepseekV2DecoderLayer.__init__`` in the reference code."""
        return (
            self.n_routed_experts is not None
            and layer_idx >= self.first_k_dense_replace
            and layer_idx % self.moe_layer_freq == 0
        )

    # ------------------------------------------------------------------
    # (De)serialisation
    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MLAConfig":
        """Build a config from a Hugging Face style dict, ignoring unknown keys."""
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    @classmethod
    def from_json(cls, path: str | Path) -> "MLAConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")


# ----------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------
def deepseek_v2_lite() -> MLAConfig:
    """DeepSeek-V2-Lite (15.7 B parameters, 27 layers, 16 heads, d_c=512, d_r=64).

    The defaults of :class:`MLAConfig` are this model; the function exists so
    that call sites read ``deepseek_v2_lite()`` rather than ``MLAConfig()``.
    """
    return MLAConfig()


def tiny_test_config(*, moe: bool = True, yarn: bool = True) -> MLAConfig:
    """A few-thousand-parameter model with the full DeepSeek-V2 structure.

    Used by the unit tests: every code path of the real model (YaRN RoPE, MoE
    routing with shared experts, a dense first layer, MLA with separate content
    and RoPE parts) is exercised, but a forward pass takes milliseconds on CPU
    in float64.  The number of heads is 16 because the Triton kernels issue
    matrix products whose row dimension is the head count, and tensor-core
    tiles need at least 16 rows.
    """
    return MLAConfig(
        vocab_size=199,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=16,
        kv_lora_rank=64,
        qk_rope_head_dim=16,
        qk_nope_head_dim=8,
        v_head_dim=8,
        intermediate_size=96,
        moe_intermediate_size=24,
        n_routed_experts=8 if moe else None,
        n_shared_experts=2 if moe else None,
        num_experts_per_tok=3,
        first_k_dense_replace=1,
        max_position_embeddings=4096,
        rope_scaling=(
            {
                "type": "yarn",
                "factor": 40,
                "original_max_position_embeddings": 64,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 0.707,
                "mscale_all_dim": 0.707,
            }
            if yarn
            else None
        ),
        bos_token_id=0,
        eos_token_id=1,
    )


def small_mla_config(vocab_size: int = 32000) -> MLAConfig:
    """A ~60 M parameter dense MLA language model that trains on one 16 GB GPU.

    This is the "small transformer that implements MLA" of the project brief:
    it has the same cache structure as DeepSeek-V2-Lite (content latent plus a
    separate RoPE key) at one quarter of the width, so the whole pipeline
    (calibration, allocation, serving experiment) can be reproduced on a
    16-24 GB card.  No mixture of experts: the feed-forward block is a plain
    SwiGLU MLP, which keeps the decode step dominated by attention.
    """
    return MLAConfig(
        vocab_size=vocab_size,
        hidden_size=512,
        num_hidden_layers=12,
        num_attention_heads=16,
        kv_lora_rank=128,
        qk_rope_head_dim=32,
        qk_nope_head_dim=32,
        v_head_dim=32,
        intermediate_size=1408,
        moe_intermediate_size=0,
        n_routed_experts=None,
        n_shared_experts=None,
        num_experts_per_tok=0,
        first_k_dense_replace=0,
        max_position_embeddings=16384,
        rope_scaling=None,
        bos_token_id=None,
        eos_token_id=None,
        tie_word_embeddings=True,
    )

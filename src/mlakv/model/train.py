"""Training forward for small MLA language models.

Inference code in this package is written for clarity and for an explicit
latent cache; training needs gradients and speed instead.  The loss below runs
the *same modules* with exact causal attention computed by
``torch.nn.functional.scaled_dot_product_attention`` on the decompressed keys
and values (mathematically the ``forward_reference`` path, see
``tests/test_training_forward.py``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mlakv.model.transformer import MLATransformer


def training_logits(model: MLATransformer, input_ids: torch.Tensor) -> torch.Tensor:
    """Logits ``[B, T, vocab]`` with gradients; exact attention, no cache."""
    B, T = input_ids.shape
    positions = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
    x = model.embed_tokens(input_ids)
    for layer in model.layers:
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        q_nope, q_rope, c, k_rope = attn._raw(h, positions, model.rope, T - 1)
        kv = attn.kv_b_proj(c).view(B, T, attn.num_heads, attn.d_n + attn.d_v)
        k_nope, v = kv.split([attn.d_n, attn.d_v], dim=-1)
        q = torch.cat([q_nope, q_rope], dim=-1).transpose(1, 2)
        k = torch.cat([k_nope, k_rope.unsqueeze(2).expand(-1, -1, attn.num_heads, -1)], dim=-1).transpose(1, 2)
        # SDPA uses 1/sqrt(d) as temperature; ``scale`` passes the model's own tau.
        out = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), is_causal=True, scale=attn.tau)
        x = x + attn.o_proj(out.transpose(1, 2).reshape(B, T, attn.num_heads * attn.d_v))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.lm_head(model.norm(x))


def lm_loss(model: MLATransformer, input_ids: torch.Tensor) -> torch.Tensor:
    """Mean next-token cross-entropy of a batch ``[B, T]``."""
    logits = training_logits(model, input_ids)
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), input_ids[:, 1:].reshape(-1))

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


def training_hidden(model: MLATransformer, input_ids: torch.Tensor) -> torch.Tensor:
    """Final normalised hidden states ``[B, T, D]`` with gradients; exact attention, no cache."""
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
    return model.norm(x)


def _for_loss(logits: torch.Tensor) -> torch.Tensor:
    """Logits in the precision the loss is computed in: float32, or float64 if they already are."""
    return logits if logits.dtype == torch.float64 else logits.float()


def training_logits(model: MLATransformer, input_ids: torch.Tensor) -> torch.Tensor:
    """Logits ``[B, T, vocab]`` with gradients."""
    return model.lm_head(training_hidden(model, input_ids))


def lm_loss(model: MLATransformer, input_ids: torch.Tensor) -> torch.Tensor:
    """Mean next-token cross-entropy of a batch ``[B, T]`` (all logits in memory at once)."""
    logits = training_logits(model, input_ids)
    return F.cross_entropy(_for_loss(logits[:, :-1].reshape(-1, logits.shape[-1])), input_ids[:, 1:].reshape(-1))


def lm_loss_backward(model: MLATransformer, input_ids: torch.Tensor, chunk_tokens: int = 2048) -> float:
    """Compute the loss of :func:`lm_loss` and back-propagate it with bounded memory.

    With a vocabulary of 100,000 entries the logits of one batch (for example
    24 x 1024 positions in float32) take about 10 GB, and the softmax gradient
    as much again.  This function never holds them all: it cuts the graph at
    the final hidden states, pushes the positions through the output layer and
    the loss ``chunk_tokens`` at a time - back-propagating each chunk
    immediately, which accumulates the gradient of the output layer and of the
    hidden states - and then back-propagates the collected hidden-state gradient
    through the transformer once.  The gradients equal those of ``lm_loss``
    (tested); returns the loss value.
    """
    hidden = training_hidden(model, input_ids)[:, :-1]  # positions that predict a next token
    targets = input_ids[:, 1:].reshape(-1)
    flat = hidden.reshape(-1, hidden.shape[-1])
    leaf = flat.detach().requires_grad_(True)
    count = targets.numel()
    total = 0.0
    for start in range(0, count, chunk_tokens):
        logits = _for_loss(model.lm_head(leaf[start : start + chunk_tokens]))
        loss = F.cross_entropy(logits, targets[start : start + chunk_tokens], reduction="sum") / count
        loss.backward()  # frees this chunk's logits
        total += loss.item()
    flat.backward(leaf.grad)
    return total

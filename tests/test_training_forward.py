"""The training forward computes the same function as the inference paths."""

from __future__ import annotations

import torch

from mlakv.config import small_mla_config
from mlakv.model.loader import load_checkpoint, save_checkpoint
from mlakv.model.train import lm_loss, lm_loss_backward, training_logits
from mlakv.model.transformer import MLATransformer


def _small(seed=0):
    cfg = small_mla_config(vocab_size=97)
    cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size = 2, 64, 96
    cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.qk_nope_head_dim, cfg.v_head_dim = 32, 16, 4, 4
    torch.manual_seed(seed)
    model = MLATransformer(cfg).double()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.3)
    return model


def test_training_logits_equal_inference_logits():
    model = _small()
    ids = torch.randint(0, 97, (2, 33), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        train = training_logits(model, ids)
    assert torch.allclose(train, model(ids, attn="reference"), atol=1e-9)
    assert torch.allclose(train, model(ids, attn="latent"), atol=1e-9)


def test_loss_has_gradients_and_tied_embeddings():
    model = _small(seed=2)
    ids = torch.randint(0, 97, (2, 20), generator=torch.Generator().manual_seed(3))
    loss = lm_loss(model, ids)
    loss.backward()
    assert model.lm_head.weight is model.embed_tokens.weight
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_checkpoint_round_trip(tmp_path):
    model = _small(seed=4).float()
    save_checkpoint(model, tmp_path / "m")
    again = load_checkpoint(tmp_path / "m", device="cpu", dtype=torch.float32)
    ids = torch.randint(0, 97, (1, 16), generator=torch.Generator().manual_seed(5))
    assert torch.equal(model(ids), again(ids))
    assert again.lm_head.weight is again.embed_tokens.weight


def test_chunked_backward_gives_the_same_gradients():
    """The memory-bounded loss/backward equals the plain one (value and all gradients)."""
    model = _small(seed=6)
    ids = torch.randint(0, 97, (3, 25), generator=torch.Generator().manual_seed(7))
    loss = lm_loss(model, ids)
    loss.backward()
    reference = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()
    value = lm_loss_backward(model, ids, chunk_tokens=7)  # 72 positions in chunks of 7
    assert abs(value - loss.item()) < 1e-12
    for name, p in model.named_parameters():
        assert torch.allclose(p.grad, reference[name], rtol=1e-9, atol=1e-12), name

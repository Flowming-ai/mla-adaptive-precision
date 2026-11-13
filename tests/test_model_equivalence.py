"""Our model versus the unmodified Hugging Face reference implementation.

These tests are the foundation of the project: every later result is a
comparison between cache representations, which only means something if the
unquantised latent-cache path computes the same function as the released model.
"""

from __future__ import annotations

import pytest
import torch

from mlakv.config import tiny_test_config
from mlakv.model.loader import reference_state_dict
from tests.conftest import build_reference_pair, reference_logits

# Our two attention forms are compared with each other in float64, where they
# must agree to round-off.  The Hugging Face reference cannot be held to that
# standard even when it is cast to float64: it computes every RMSNorm and the
# MoE router in float32 and returns ``logits.float()``, so its own output is
# only accurate to float32 round-off.  The comparison with it therefore uses a
# relative tolerance of 1e-5 on the logit scale.
TOL = 1e-9
HF_REL_TOL = 1e-5


def assert_matches_reference(got: torch.Tensor, expected: torch.Tensor) -> None:
    expected = expected.to(got.dtype)
    scale = expected.abs().max().item()
    err = (got - expected).abs().max().item()
    assert err <= HF_REL_TOL * scale, f"max abs error {err:.3e} on logits of scale {scale:.3e}"


def _ids(config, batch=2, length=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, config.vocab_size, (batch, length), generator=g)


def test_reference_path_matches_huggingface(reference_pair):
    """Decompressed attention (our oracle path) reproduces the reference logits."""
    reference, ours = reference_pair
    ids = _ids(ours.config)
    expected = reference_logits(reference, ids)
    got = ours(ids, attn="reference", moe_mode="grouped")
    assert_matches_reference(got, expected)


def test_latent_path_matches_huggingface(reference_pair):
    """The absorbed form, which reads only (c, k^R), gives the same logits."""
    reference, ours = reference_pair
    ids = _ids(ours.config, seed=1)
    expected = reference_logits(reference, ids)
    got = ours(ids, attn="latent", moe_mode="grouped")
    assert_matches_reference(got, expected)
    # ... and the two forms agree with each other to float64 round-off.
    oracle = ours(ids, attn="reference", moe_mode="grouped")
    assert torch.allclose(got, oracle, rtol=TOL, atol=TOL), (got - oracle).abs().max()


def test_query_blocking_does_not_change_results(tiny_model):
    ids = _ids(tiny_model.config, length=37, seed=2)
    a = tiny_model(ids, attn="latent", query_block=512)
    b = tiny_model(ids, attn="latent", query_block=5)
    assert torch.allclose(a, b, rtol=TOL, atol=TOL)


def test_dense_and_grouped_moe_agree(tiny_model):
    """The three-matmul MoE path equals the per-expert loop of the reference."""
    ids = _ids(tiny_model.config, seed=3)
    a = tiny_model(ids, attn="latent", moe_mode="grouped")
    b = tiny_model(ids, attn="latent", moe_mode="dense")
    assert torch.allclose(a, b, rtol=TOL, atol=TOL), (a - b).abs().max()


@pytest.mark.parametrize("moe,yarn", [(False, True), (True, False), (False, False)])
def test_other_architecture_variants(moe, yarn):
    """Dense-only models and plain RoPE go through different branches."""
    reference, ours = build_reference_pair(tiny_test_config(moe=moe, yarn=yarn), seed=7)
    ids = _ids(ours.config, seed=4)
    expected = reference_logits(reference, ids)
    outputs = {attn: ours(ids, attn=attn) for attn in ("reference", "latent")}
    for got in outputs.values():
        assert_matches_reference(got, expected)
    assert torch.allclose(outputs["latent"], outputs["reference"], rtol=TOL, atol=TOL)


def test_low_rank_query_projection():
    """DeepSeek-V2 (non-Lite) factorises the query projection; cover that branch."""
    config = tiny_test_config()
    config.q_lora_rank = 24
    reference, ours = build_reference_pair(config, seed=11)
    ids = _ids(config, seed=5)
    expected = reference_logits(reference, ids)
    got = ours(ids, attn="latent")
    assert_matches_reference(got, expected)
    assert torch.allclose(got, ours(ids, attn="reference"), rtol=TOL, atol=TOL)


def test_state_dict_round_trip(reference_pair):
    """Exporting our weights under the reference names loads back into the reference."""
    reference, ours = reference_pair
    exported = reference_state_dict(ours)
    ref_state = reference.state_dict()
    assert set(exported) == set(ref_state)
    for name, tensor in exported.items():
        assert torch.equal(tensor, ref_state[name]), name


def test_cache_size_accounting(tiny_model):
    """The latent cache holds d_c + d_r numbers per token, not H * (d_n + d_r + d_v)."""
    config = tiny_model.config
    assert config.latent_dim == config.kv_lora_rank + config.qk_rope_head_dim
    from mlakv.config import deepseek_v2_lite

    lite = deepseek_v2_lite()
    assert lite.latent_dim == 576
    assert lite.decompressed_dim == 5120


def test_bit_exact_when_reference_float32_steps_are_emulated(reference_pair, monkeypatch):
    """The whole difference to the reference comes from its float32 intermediate steps.

    When our model is made to repeat them (RMSNorm statistics, router scores
    and attention softmax in float32, logits returned as float32), the logits
    are *bit-identical* to the Hugging Face reference.  This pins down that the
    two implementations perform the same arithmetic in the same order.
    """
    import torch.nn.functional as F

    from mlakv.model import layers, mla

    def rmsnorm_float32(self, x):
        work = x.to(torch.float32)
        work = work * torch.rsqrt(work.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * work.to(x.dtype)

    def route_float32(self, x):
        logits = F.linear(x.float(), self.gate_weight.float())
        scores = logits.softmax(-1, dtype=torch.float32)
        weight, idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        return idx, weight * self.routed_scaling_factor

    monkeypatch.setattr(layers.RMSNorm, "forward", rmsnorm_float32)
    monkeypatch.setattr(layers.MoE, "route", route_float32)
    monkeypatch.setattr(mla, "_float_work_dtype", lambda dtype: torch.float32)

    reference, ours = reference_pair
    ids = _ids(ours.config, seed=6)
    expected = reference_logits(reference, ids)
    got = ours(ids, attn="reference", moe_mode="grouped").float()
    assert torch.equal(got, expected)

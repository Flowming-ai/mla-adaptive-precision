"""Change of basis of the cache entries: the model computes the same function.

The basis only changes which numbers are stored (and therefore quantised).
These tests establish, in float64, that

1. with any invertible transform of the content latent and of the rotated RoPE
   key the latent path still equals the decompressed reference path;
2. decoding token by token through a cache gives the same logits as before,
   while the cache really holds the transformed entries;
3. a codec wrapped with :class:`~mlakv.quant.codecs.InBasis` applied to the
   transformed entries equals the bare codec applied in the reference basis,
   which is how the baselines are evaluated on a model that uses a basis;
4. a basis survives the round trip through its file.
"""

from __future__ import annotations

import pytest
import torch

from mlakv.cache.reference import ReferenceCache
from mlakv.model.basis import (
    LayerBasis,
    hadamard_rotation,
    latent_moments,
    load_basis,
    make_basis,
    save_basis,
)
from mlakv.quant.codecs import I4, AffineInt, InBasis
from mlakv.quant.readspec import StaticReadSpec

TOL = 1e-9


def _ids(config, length=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, config.vocab_size, (2, length), generator=g)


def _random_bases(config, seed=0):
    """Well-conditioned random transforms (not orthogonal) for both paths."""
    g = torch.Generator().manual_seed(seed)
    d_c, d_r = config.kv_lora_rank, config.qk_rope_head_dim
    bases = []
    for _ in range(config.num_hidden_layers):
        t = torch.eye(d_c, dtype=torch.float64) + 0.3 * torch.randn(d_c, d_c, generator=g, dtype=torch.float64)
        r = torch.eye(d_r, dtype=torch.float64) + 0.3 * torch.randn(d_r, d_r, generator=g, dtype=torch.float64)
        bases.append(LayerBasis(t, torch.linalg.inv(t), r, torch.linalg.inv(r)))
    return bases


@pytest.fixture
def with_basis(tiny_model):
    """The session's tiny model with a random basis; the basis is removed afterwards."""
    bases = _random_bases(tiny_model.config)
    tiny_model.set_latent_basis(bases, {"content": "random", "rope": "random"})
    yield tiny_model, bases
    tiny_model.set_latent_basis(None)


@pytest.mark.parametrize("n", [64, 48])
def test_rotation_is_orthogonal(n):
    q = hadamard_rotation(n, seed=3)
    assert torch.allclose(q @ q.T, torch.eye(n, dtype=torch.float64), atol=1e-12)
    assert not torch.equal(q, hadamard_rotation(n, seed=4))
    if n == 64:  # a Hadamard matrix: every entry has the same magnitude
        assert torch.allclose(q.abs(), torch.full_like(q, n**-0.5))


def test_model_is_unchanged_in_any_basis(tiny_model):
    ids = _ids(tiny_model.config)
    reference = tiny_model(ids, attn="reference")
    plain = tiny_model(ids, attn="latent")
    try:
        tiny_model.set_latent_basis(_random_bases(tiny_model.config))
        assert torch.allclose(tiny_model(ids, attn="latent"), reference, rtol=TOL, atol=TOL)
        # the oracle path ignores the basis
        assert torch.equal(tiny_model(ids, attn="reference"), reference)
    finally:
        tiny_model.set_latent_basis(None)
    assert torch.equal(tiny_model(ids, attn="latent"), plain)  # and removing it restores the model


def test_cache_holds_transformed_entries_and_decodes_the_same(with_basis):
    model, bases = with_basis
    ids = _ids(model.config)[:1]
    T = ids.shape[1]
    full = model(ids, attn="reference")
    cache = ReferenceCache(model.config, page_size=8, dtype=torch.float64)
    cache.add_sequence(0, 64)
    cache.set_active([0])
    pos = torch.arange(T).unsqueeze(0)
    pieces = [model.step(ids[:, :20], pos[:, :20], cache)]
    for t in range(20, T):
        pieces.append(model.step(ids[:, t : t + 1], pos[:, t : t + 1], cache))
    assert torch.allclose(torch.cat(pieces, dim=1), full, rtol=TOL, atol=TOL)

    # What the cache stores is T c and T_r k of the reference latents.
    model.set_latent_basis(None)
    try:
        x = model.layers[0].input_layernorm(model.embed_tokens(ids))
        raw = model.layers[0].self_attn.project(x, pos, model.rope)
    finally:
        model.set_latent_basis(bases)
    stored = cache._seqs[0].layers[0].exact
    assert torch.allclose(stored["c"][:T], raw.c[0] @ bases[0].content.T, rtol=TOL, atol=TOL)
    assert torch.allclose(stored["r"][:T], raw.k_r[0] @ bases[0].rope.T, rtol=TOL, atol=TOL)


def test_codec_in_the_reference_basis(with_basis):
    """A baseline codec wrapped for a transformed model equals the bare codec on the plain model."""
    model, bases = with_basis
    ids = _ids(model.config)
    wrapped = [
        StaticReadSpec(
            content=InBasis.undoing(AffineInt("a4", 4), b.content, b.content_inv),
            rope=InBasis.undoing(I4, b.rope, b.rope_inv),
            window=4,
        )
        for b in bases
    ]
    got = model(ids, read_spec=wrapped)
    model.set_latent_basis(None)
    try:
        bare = [StaticReadSpec(content=AffineInt("a4", 4), rope=I4, window=4) for _ in bases]
        want = model(ids, read_spec=bare)
        exact = model(ids)
    finally:
        model.set_latent_basis(bases)
    assert torch.allclose(got, want, rtol=1e-6, atol=1e-6), (got - want).abs().max()
    assert (want - exact).abs().max() > 1e-3  # the codec does change the logits


def test_fitted_basis_and_file_round_trip(tiny_model, tmp_path):
    ids = _ids(tiny_model.config)
    windows = [ids[0], ids[1]]
    moments = latent_moments(tiny_model, windows)
    assert len(moments) == tiny_model.config.num_hidden_layers
    bases, meta = make_basis(tiny_model, windows, content="eqhad", rope="eq", seed=1)
    d_c = tiny_model.config.kv_lora_rank
    for (c2, r2), basis in zip(moments, bases):
        assert torch.allclose(basis.content @ basis.content_inv, torch.eye(d_c, dtype=torch.float64), atol=1e-9)
        half = r2.numel() // 2
        scale = torch.diag(basis.rope_inv)  # rope="eq": T_r = diag(1 / s) with one factor per plane
        assert torch.allclose(scale[:half], scale[half:])
        assert torch.allclose(scale[:half] ** 2, (r2[:half] + r2[half:]) / 2)
    assert meta["content"] == "eqhad" and meta["tokens"] == ids.numel()
    save_basis(tmp_path, bases, meta)
    loaded, loaded_meta = load_basis(tmp_path)
    assert loaded_meta == meta
    assert all(torch.equal(a.content, b.content) and torch.equal(a.rope, b.rope)
               for a, b in zip(bases, loaded))
    assert load_basis(tmp_path / "missing") is None
    # equalised channels have unit mean square in the new basis (before the rotation)
    eq, _ = make_basis(tiny_model, windows, content="eq")
    assert torch.allclose(torch.diag(eq[0].content) ** 2 * moments[0][0], torch.ones(d_c, dtype=torch.float64))
    with pytest.raises(ValueError):
        make_basis(tiny_model, None, content="eq")
    # the data-free default: rotations of both paths, and the gain-free variant of the content rotation
    for content in ("hadamard", "nhad"):
        free, _ = make_basis(tiny_model, content=content, rope="hadamard", seed=2)
        d_r = tiny_model.config.qk_rope_head_dim
        assert torch.allclose(free[0].rope @ free[0].rope.T, torch.eye(d_r, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(free[0].content @ free[0].content_inv, torch.eye(d_c, dtype=torch.float64), atol=1e-9)
        assert not torch.equal(free[0].rope, free[1].rope)  # every layer has its own rotation

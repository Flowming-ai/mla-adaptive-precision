"""The reference cache backend: incremental execution equals the full forward.

Three things are established here:

1. prefill + token-by-token decode through :class:`ReferenceCache` reproduces
   the logits of the full-sequence forward (exact cache);
2. after pages are demoted, decode through the cache equals the *teacher-forced
   simulated* forward with the matching read specification, so both evaluation
   routes of the project measure the same thing;
3. the byte accounting matches hand-computed page sizes.
"""

from __future__ import annotations

import pytest
import torch

from mlakv.cache.reference import ReferenceCache
from mlakv.quant.codecs import BF16, I2, I4, I8, AffineInt
from mlakv.quant.readspec import StaticReadSpec, uniform_spec

TOL = 1e-9
PAGE = 8  # small pages so that a 60-token test sequence spans several of them


def _ids(config, batch=1, length=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, config.vocab_size, (batch, length), generator=g)


def _new_cache(model, seq_ids, capacity=128):
    cache = ReferenceCache(model.config, page_size=PAGE, dtype=torch.float64)
    for s in seq_ids:
        cache.add_sequence(s, capacity)
    cache.set_active(seq_ids)
    return cache


@pytest.mark.parametrize("prefill", [1, 7, 23, 60])
def test_incremental_equals_full_forward(tiny_model, prefill):
    """Chunked prefill followed by single-token steps gives the full-forward logits."""
    ids = _ids(tiny_model.config)
    T = ids.shape[1]
    full = tiny_model(ids, attn="latent")
    cache = _new_cache(tiny_model, [0])
    pos = torch.arange(T).unsqueeze(0)
    pieces = [tiny_model.step(ids[:, :prefill], pos[:, :prefill], cache)]
    for t in range(prefill, T):
        pieces.append(tiny_model.step(ids[:, t : t + 1], pos[:, t : t + 1], cache))
    got = torch.cat(pieces, dim=1)
    assert torch.allclose(got, full, rtol=TOL, atol=TOL), (got - full).abs().max()
    assert cache.length(0) == T


def test_batched_sequences_of_different_length(tiny_model):
    """Two sequences decoded together equal each sequence decoded alone."""
    ids_a, ids_b = _ids(tiny_model.config, length=30, seed=1), _ids(tiny_model.config, length=45, seed=2)
    cache = _new_cache(tiny_model, [10, 20])
    # prefill separately (different lengths), then decode jointly
    cache.set_active([10])
    tiny_model.step(ids_a[:, :20], torch.arange(20).unsqueeze(0), cache)
    cache.set_active([20])
    tiny_model.step(ids_b[:, :35], torch.arange(35).unsqueeze(0), cache)
    cache.set_active([10, 20])
    outs = []
    for k in range(10):
        tok = torch.cat([ids_a[:, 20 + k : 21 + k], ids_b[:, 35 + k : 36 + k]], dim=0)
        pos = torch.tensor([[20 + k], [35 + k]])
        outs.append(tiny_model.step(tok, pos, cache))
    got = torch.cat(outs, dim=1)
    assert torch.allclose(got[0], tiny_model(ids_a, attn="latent")[0, 20:], rtol=TOL, atol=TOL)
    assert torch.allclose(got[1], tiny_model(ids_b, attn="latent")[0, 35:], rtol=TOL, atol=TOL)


@pytest.mark.parametrize(
    "content,rope",
    [(I8, BF16), (I4, I8), (I2, I4), (AffineInt("a4", 4), AffineInt("a4", 4))],
)
def test_decode_through_demoted_pages_equals_simulated_forward(tiny_model, content, rope):
    """Engine semantics == simulation semantics for the page-window rule.

    While decoding, every page that falls out of the protected window (the page
    being filled plus ``RECENT`` full pages) is demoted in all layers.  The same
    schedule is expressed as a ``StaticReadSpec`` for the one-pass forward.
    """
    RECENT = 1
    ids = _ids(tiny_model.config, seed=3)
    T = ids.shape[1]
    L = tiny_model.config.num_hidden_layers
    spec = uniform_spec(L, content=content, rope=rope, recent_pages=RECENT, page_size=PAGE)
    simulated = tiny_model(ids, attn="latent", read_spec=spec)

    cache = _new_cache(tiny_model, [0])
    outs = []
    for t in range(T):
        # Before token t is processed, pages older than the window are demoted.
        tail_page = t // PAGE
        for page in range(max(0, tail_page - RECENT)):
            if cache.page_codecs(0, 0, "c")[page].name == "bf16":
                for layer in range(L):
                    cache.set_page_codec(0, layer, "c", [page], content)
                    cache.set_page_codec(0, layer, "r", [page], rope)
        outs.append(tiny_model.step(ids[:, t : t + 1], torch.tensor([[t]]), cache))
    got = torch.cat(outs, dim=1)
    assert torch.allclose(got, simulated, rtol=TOL, atol=TOL), (got - simulated).abs().max()
    # Quantisation must actually change the result, otherwise the test is vacuous.
    exact = tiny_model(ids, attn="latent")
    assert (simulated - exact).abs().max() > 1e-6


def test_token_window_spec_reads_recent_tokens_exactly(tiny_model):
    """With a window covering the whole sequence the quantised spec is a no-op."""
    ids = _ids(tiny_model.config, seed=4)
    L = tiny_model.config.num_hidden_layers
    exact = tiny_model(ids, attn="latent")
    all_protected = uniform_spec(L, content=I2, rope=I2, window=ids.shape[1])
    assert torch.allclose(tiny_model(ids, attn="latent", read_spec=all_protected), exact, rtol=TOL, atol=TOL)
    # A shorter window leaves the first `window` positions untouched and changes later ones.
    w = 16
    part = tiny_model(ids, attn="latent", read_spec=uniform_spec(L, content=I2, rope=I2, window=w))
    assert torch.allclose(part[:, :w], exact[:, :w], rtol=TOL, atol=TOL)
    assert (part[:, w:] - exact[:, w:]).abs().max() > 1e-6
    # Sink protection: protecting every position as "sink" is again a no-op.
    sink_all = uniform_spec(L, content=I2, rope=I2, sink=ids.shape[1])
    assert torch.allclose(tiny_model(ids, attn="latent", read_spec=sink_all), exact, rtol=TOL, atol=TOL)


def test_demotion_history_does_not_matter(tiny_model):
    """8 -> 4 -> 2 bits in steps gives the same cache as going to 2 bits at once."""
    ids = _ids(tiny_model.config, length=40, seed=5)
    pos = torch.arange(40).unsqueeze(0)
    nxt, nxt_pos = torch.tensor([[5]]), torch.tensor([[40]])
    results = []
    for path_through in ([I8, I4, I2], [I2]):
        cache = _new_cache(tiny_model, [0])
        tiny_model.step(ids, pos, cache)
        for codec in path_through:
            for layer in range(tiny_model.config.num_hidden_layers):
                cache.set_page_codec(0, layer, "c", range(0, 4), codec)
                cache.set_page_codec(0, layer, "r", range(0, 4), codec)
        results.append(tiny_model.step(nxt, nxt_pos, cache))
    assert torch.equal(results[0], results[1])


def test_byte_accounting(tiny_model):
    config = tiny_model.config  # d_c = 64, d_r = 16, 3 layers
    ids = _ids(config, length=20, seed=6)
    cache = _new_cache(tiny_model, [0])
    tiny_model.step(ids, torch.arange(20).unsqueeze(0), cache)
    pages = 3  # ceil(20 / 8); the partially filled tail page is allocated in full
    bf16_page = PAGE * (64 * 2) + PAGE * (16 * 2)
    assert cache.num_pages(0) == pages
    assert cache.bytes_used() == config.num_hidden_layers * pages * bf16_page
    cache.set_page_codec(0, 1, "c", [0], I4)  # one content page of layer 1 -> 4 bit
    saved = PAGE * (64 * 2) - PAGE * (64 // 2 + 2)  # payload 32 B + one float16 scale
    assert cache.bytes_used() == config.num_hidden_layers * pages * bf16_page - saved
    cache.free_sequence(0)
    assert cache.bytes_used() == 0

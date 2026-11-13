"""Whole-model agreement on the GPU in bfloat16, the dtype of the released checkpoints.

Three independent routes must tell the same story for a sequence whose old
pages were demoted while it was being decoded:

1. the model stepping through the :class:`ArenaCache` (Triton kernels),
2. the model stepping through the :class:`ReferenceCache` (dense PyTorch),
3. the one-pass teacher-forced forward with the equivalent read specification.
"""

from __future__ import annotations

import pytest
import torch

from mlakv.cache.arena import ArenaCache
from mlakv.cache.reference import ReferenceCache
from mlakv.config import tiny_test_config
from mlakv.model.transformer import MLATransformer
from mlakv.quant.codecs import BF16, I2, I4, I8
from mlakv.quant.readspec import uniform_spec

pytestmark = pytest.mark.gpu
PAGE = 16
CODEC = {16: BF16, 8: I8, 4: I4, 2: I2}


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = MLATransformer(tiny_test_config(), device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            else:
                p.normal_(0.0, 0.2)
    return m


def _run(model, cache, ids, c_bits, r_bits, recent, on_demote):
    """Decode ``ids`` token by token, demoting pages that leave the protected window."""
    T = ids.shape[1]
    L = model.config.num_hidden_layers
    cache.add_sequence(0, 512)
    cache.set_active([0])
    logits = []
    demoted = 0
    for t in range(T):
        while demoted < t // PAGE - recent:  # page `demoted` left the window
            for layer in range(L):
                on_demote(cache, layer, demoted, c_bits, r_bits)
            demoted += 1
        tok = ids[:, t : t + 1]
        pos = torch.full((1, 1), t, device="cuda")
        logits.append(model.step(tok, pos, cache, max_pos=t))
    return torch.cat(logits, dim=1).float()


def _demote_arena(cache, layer, page, c_bits, r_bits):
    if c_bits != 16:
        cache.demote(layer, "c", [(0, page)], c_bits)
    if r_bits != 16:
        cache.demote(layer, "r", [(0, page)], r_bits)


def _demote_reference(cache, layer, page, c_bits, r_bits):
    cache.set_page_codec(0, layer, "c", [page], CODEC[c_bits])
    cache.set_page_codec(0, layer, "r", [page], CODEC[r_bits])


@pytest.mark.parametrize("c_bits,r_bits", [(16, 16), (8, 8), (4, 8), (2, 4)])
def test_three_routes_agree(model, c_bits, r_bits):
    cfg = model.config
    g = torch.Generator().manual_seed(c_bits * 100 + r_bits)
    ids = torch.randint(0, cfg.vocab_size, (1, 100), generator=g).cuda()
    recent = 1

    arena = ArenaCache(cfg, 1 << 24, max_slots=2, max_tokens=512, page_size=PAGE,
                       split_pages=2, unit_bytes=32)
    via_arena = _run(model, arena, ids, c_bits, r_bits, recent, _demote_arena)
    reference = ReferenceCache(cfg, page_size=PAGE, device="cuda", dtype=torch.bfloat16)
    via_reference = _run(model, reference, ids, c_bits, r_bits, recent, _demote_reference)
    spec = uniform_spec(
        cfg.num_hidden_layers, content=CODEC[c_bits], rope=CODEC[r_bits],
        recent_pages=recent, page_size=PAGE,
    )
    simulated = model(ids, attn="latent", read_spec=spec).float()
    exact = model(ids, attn="latent").float()

    scale = exact.abs().max().item()

    def med(a, b):
        return (a - b).abs().median().item() / scale

    def worst(a, b):
        return (a - b).abs().max().item() / scale

    # Why medians: this is a *random-weight* model run in bfloat16.  Mathematically
    # equivalent routes round differently (every bfloat16 operation carries a
    # relative error of 2^-9), and an untrained network amplifies such
    # perturbations at a few positions.  The strict equalities are established
    # elsewhere: float64 equality of reference backend and simulation
    # (test_reference_cache.py), bit-identical storage and attention-level
    # agreement of the kernels (test_arena_cache.py).  Here we check that the
    # integrated system behaves the same on the typical logit and that nothing
    # is grossly off anywhere.
    assert med(via_reference, simulated) < 0.01
    assert med(via_arena, via_reference) < 0.02
    assert worst(via_arena, via_reference) < 0.5
    if (c_bits, r_bits) in ((4, 8), (2, 4)):
        # The effect being measured (quantisation) clearly exceeds the route-to-route noise.
        assert med(simulated, exact) > 2 * med(via_arena, via_reference)
    # Same pages at the same precisions, hence the same number of bytes.  (The
    # stored *values* are not compared here: each backend caches the latents of
    # its own, slightly differently rounded, hidden states.)
    assert arena.bytes_used() == reference.bytes_used()
    for layer in range(cfg.num_hidden_layers):
        for path, bits in (("c", c_bits), ("r", r_bits)):
            assert arena.page_bits(0, layer, path).tolist() == [bits] * 5 + [16, 16]


def test_routes_agree_in_a_rotated_latent_basis(model):
    """With the cache entries kept in a rotated basis the model still computes the same
    logits in bfloat16 (up to rounding), and the three routes still agree on a demoted cache."""
    from mlakv.model.basis import make_basis

    cfg = model.config
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, cfg.vocab_size, (1, 100), generator=g).cuda()
    plain = model(ids, attn="latent").float()
    reference_path = model(ids, attn="reference").float()
    scale = plain.abs().max().item()
    rounding = (plain - reference_path).abs().median().item() / scale  # route-to-route noise in bfloat16
    model.set_latent_basis(*make_basis(model, content="hadamard", rope="hadamard", seed=3))
    try:
        rotated = model(ids, attn="latent").float()
        # Same function: the rotated model is as close to the oracle path as the plain one.
        assert (rotated - reference_path).abs().median().item() / scale < 3 * rounding + 1e-3
        arena = ArenaCache(cfg, 1 << 24, max_slots=2, max_tokens=512, page_size=PAGE,
                           split_pages=2, unit_bytes=32)
        via_arena = _run(model, arena, ids, 4, 8, 1, _demote_arena)
        reference = ReferenceCache(cfg, page_size=PAGE, device="cuda", dtype=torch.bfloat16)
        via_reference = _run(model, reference, ids, 4, 8, 1, _demote_reference)
        spec = uniform_spec(cfg.num_hidden_layers, content=I4, rope=I8, recent_pages=1, page_size=PAGE)
        simulated = model(ids, attn="latent", read_spec=spec).float()
        assert (via_reference - simulated).abs().median().item() / scale < 0.01
        assert (via_arena - via_reference).abs().median().item() / scale < 0.02
        assert arena.bytes_used() == reference.bytes_used()
    finally:
        model.set_latent_basis(None)


def test_serving_engine_on_the_arena_cache(model):
    """The engine runs on the GPU cache with real timing and agrees with the reference run.

    Same requests, same adaptive controller, once on the arena (Triton kernels,
    wall-clock) and once on the reference cache; the budget forces demotions.
    """
    from mlakv.policy.controller import ControllerConfig, PrecisionController
    from mlakv.policy.plan import CacheGeometry, Plan, uniform_ladder
    from mlakv.serve.engine import ServingEngine
    from mlakv.serve.metrics import summarize
    from mlakv.serve.workload import make_requests

    cfg = model.config
    geo = CacheGeometry(cfg.kv_lora_rank, cfg.qk_rope_head_dim, tread=I8.tread)
    ladder = uniform_ladder(cfg.num_hidden_layers, geo)
    g = torch.Generator().manual_seed(0)
    docs = [torch.randint(0, cfg.vocab_size, (400,), generator=g) for _ in range(4)]
    requests = make_requests(docs, [0.0, 0.0, 0.0], [96], 60, seed=1)
    budget = 2.2 * 156 * Plan.uniform(cfg.num_hidden_layers).bytes_per_token(geo)

    def run(cache, clock_fn):
        cache.set_budget(budget)
        controller = PrecisionController(cache, ladder, geo, ControllerConfig(recent_pages=1))
        engine = ServingEngine(model, cache, controller, max_batch=4, prefill_chunk=PAGE,
                               clock_fn=clock_fn)
        result = engine.run(requests)
        return result, controller

    arena = ArenaCache(cfg, 1 << 26, max_slots=4, max_tokens=512, page_size=PAGE,
                       split_pages=2, unit_bytes=32)
    res_a, ctl_a = run(arena, None)  # wall-clock
    reference = ReferenceCache(cfg, page_size=PAGE, device="cuda", dtype=torch.bfloat16)
    res_r, ctl_r = run(reference, lambda kind, n: {"decode": 1.0, "prefill": 0.0, "control": 0.0}[kind])

    sum_a, sum_r = summarize(res_a), summarize(res_r)
    assert sum_a["finished"] == sum_r["finished"] == 3 and sum_a["tokens"] == 180
    assert sum_a["preemptions"] == 0 and ctl_a.level > 0
    assert ctl_a.level == ctl_r.level  # the same control decisions on both caches
    assert arena.bytes_used() == 0 and arena.stats.pages > 0
    assert sum_a["tbt_p50"] > 0 and sum_a["makespan_s"] > 0
    # losses: the typical token agrees closely (random bfloat16 model, see above)
    nll_a = torch.tensor([x for r in res_a.records for x in r.nll])
    nll_r = torch.tensor([x for r in res_r.records for x in r.nll])
    assert (nll_a - nll_r).abs().median() < 0.05 * nll_r.abs().median()

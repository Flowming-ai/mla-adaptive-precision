"""Greedy generation through quantised caches (CPU, reference cache)."""

from __future__ import annotations

import torch

from mlakv.cache.reference import ReferenceCache
from mlakv.eval.generate import PlanRule, TokenWindowRule, greedy_generate, ladder_for_plan
from mlakv.eval.ppl import compare, position_buckets, window_losses
from mlakv.policy.plan import CacheGeometry, Plan, plan_after
from mlakv.quant.codecs import BF16, FP8, I2, I8, AffineInt
from mlakv.quant.readspec import uniform_spec

PAGE = 8


def _prompt(config, n=30, seed=0):
    return torch.randint(0, config.vocab_size, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def _manual_greedy(model, prompt, steps):
    ids = list(prompt)
    for _ in range(steps):
        logits = model(torch.tensor([ids]), attn="latent")
        ids.append(int(logits[0, -1].argmax()))
    return ids[len(prompt):]


def test_exact_generation_matches_repeated_full_forwards(tiny_model):
    cfg = tiny_model.config
    geo = CacheGeometry(cfg.kv_lora_rank, cfg.qk_rope_head_dim, tread=I8.tread)
    cache = ReferenceCache(cfg, page_size=PAGE, dtype=torch.float64)
    rule = PlanRule(cache, Plan.uniform(cfg.num_hidden_layers), geo, recent_pages=1)
    prompt = _prompt(cfg)
    got = greedy_generate(tiny_model, cache, rule, prompt, max_new_tokens=12)
    assert got == _manual_greedy(tiny_model, prompt, 12)
    assert cache.sequences() == []  # released


def test_plan_rule_quantises_old_pages_only(tiny_model):
    cfg = tiny_model.config
    geo = CacheGeometry(cfg.kv_lora_rank, cfg.qk_rope_head_dim, tread=I8.tread)
    plan = Plan.uniform(cfg.num_hidden_layers, 2, 4)
    assert plan_after(ladder_for_plan(plan, geo), cfg.num_hidden_layers, 2 * cfg.num_hidden_layers) == plan
    cache = ReferenceCache(cfg, page_size=PAGE, dtype=torch.float64)
    seen = {}

    class Spy(PlanRule):
        def apply(self, cache, seq_id):
            super().apply(cache, seq_id)
            seen[cache.length(seq_id)] = cache.page_bits(seq_id, 0, "c")

    rule = Spy(cache, plan, geo, recent_pages=1)
    out = greedy_generate(tiny_model, cache, rule, _prompt(cfg, 40), max_new_tokens=10)
    assert len(out) == 10
    assert seen[40] == [2, 2, 2, 2, 16]  # next token opens page 5: pages 4 (and 5) stay exact
    assert seen[48] == [2, 2, 2, 2, 2, 16]
    # with a harsh plan the continuation differs from the exact one at some point
    exact_cache = ReferenceCache(cfg, page_size=PAGE, dtype=torch.float64)
    exact = greedy_generate(tiny_model, exact_cache,
                            PlanRule(exact_cache, Plan.uniform(cfg.num_hidden_layers), geo), _prompt(cfg, 40), 10)
    assert out != exact


def test_token_window_rule_matches_the_simulated_forward(tiny_model):
    """Token-granular baseline: greedy decoding equals the token-window simulation.

    With a one-token prompt every later token is decoded through the cache, so
    the argmax of the one-pass simulation must reproduce the generated tokens.
    """
    cfg = tiny_model.config
    L = cfg.num_hidden_layers
    prompt = _prompt(cfg, 1)  # a one-token prompt: every later token is decoded
    content, rope = AffineInt("a4", 4), AffineInt("a4", 4)
    cache = ReferenceCache(cfg, page_size=PAGE, dtype=torch.float64)
    rule = TokenWindowRule(content, rope, window=6, sink=2)
    out = greedy_generate(tiny_model, cache, rule, prompt, max_new_tokens=40)
    ids = torch.tensor([prompt + out])
    spec = uniform_spec(L, content=content, rope=rope, window=6, sink=2)
    sim = tiny_model(ids, attn="latent", read_spec=spec)
    assert sim[0, :-1].argmax(-1).tolist() == out[: len(out)]
    # and a rule without any protection quantises everything at once
    all_q = TokenWindowRule(FP8, BF16)
    cache2 = ReferenceCache(cfg, page_size=PAGE, dtype=torch.float64)
    out2 = greedy_generate(tiny_model, cache2, all_q, prompt, max_new_tokens=5)
    assert len(out2) == 5


def test_generation_stops_at_eos(tiny_model):
    cfg = tiny_model.config
    geo = CacheGeometry(cfg.kv_lora_rank, cfg.qk_rope_head_dim, tread=I8.tread)
    cache = ReferenceCache(cfg, page_size=PAGE, dtype=torch.float64)
    rule = PlanRule(cache, Plan.uniform(cfg.num_hidden_layers), geo)
    prompt = _prompt(cfg, 20, seed=3)
    free = greedy_generate(tiny_model, cache, rule, prompt, 8)
    stopped = greedy_generate(tiny_model, cache, rule, prompt, 8, eos_token_id=free[3])
    assert stopped == free[: free.index(free[3])]


def test_perplexity_comparison(tiny_model):
    cfg = tiny_model.config
    g = torch.Generator().manual_seed(0)
    windows = [torch.randint(0, cfg.vocab_size, (64,), generator=g) for _ in range(3)]
    base = window_losses(tiny_model, windows)
    assert base.shape == (3, 63)
    spec = uniform_spec(cfg.num_hidden_layers, content=I2, rope=I2, recent_pages=1, page_size=PAGE)
    row = compare(base, window_losses(tiny_model, windows, spec), skip_first=16, bucket_edges=(32,))
    assert row["tokens"] == 3 * 47 and row["dnll_se"] > 0
    assert "dnll@0-32" in row and "dnll@32-63" in row
    # positions that read only exact pages are untouched
    assert compare(base, window_losses(tiny_model, windows, spec))["tokens"] == 189
    assert position_buckets(100, (10, 50, 500)) == [("0-10", slice(0, 10)), ("10-50", slice(10, 50)), ("50-100", slice(50, 100))]
    same = compare(base, base)
    assert same["dnll"] == 0.0 and same["ppl_ratio"] == 1.0
    assert same["changed"] == 0.0 and same["max_abs_dnll"] == 0.0
    assert 0.0 < row["changed"] <= 1.0 and row["max_abs_dnll"] >= row["abs_dnll"] > 0.0



def test_resume_record_may_hold_more_than_the_arguments():
    """An interrupted experiment is continued when its arguments agree, whatever else was recorded."""
    from mlakv.utils.run import recorded_settings_agree

    arguments = {"model": "m", "trace": "dips", "requests": 200, "low": None}
    recorded = {**arguments, "latent_basis": {"content": "hadamard"}, "codes": "rise"}
    assert recorded_settings_agree(recorded, arguments)
    assert recorded_settings_agree(recorded, {"codes": "rise", "latent_basis": {"content": "hadamard"}})
    assert not recorded_settings_agree(recorded, {**arguments, "requests": 100})
    assert not recorded_settings_agree(recorded, {"sensitivity_table": None})  # not recorded at all
    assert not recorded_settings_agree({"trace": "dips"}, arguments)

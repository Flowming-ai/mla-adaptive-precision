"""Precision controller and serving engine, exercised with the reference cache on the CPU.

The engine runs with a deterministic clock (one second per decode step, one
millisecond per prefilled token), which makes every scheduling decision
reproducible and lets the tests assert exact behaviour.
"""

from __future__ import annotations

import math

import pytest
import torch

from mlakv.cache.reference import ReferenceCache
from mlakv.calib.sensitivity import (
    check_additivity,
    measure_sensitivity,
    plan_loss,
    random_plans,
    read_spec_for_plan,
    token_nll,
)
from mlakv.policy.controller import ControllerConfig, PrecisionController
from mlakv.policy.plan import CacheGeometry, Plan, demotion_ladder, plan_after
from mlakv.quant.codecs import I8
from mlakv.serve.engine import ServingEngine
from mlakv.serve.metrics import percentile, summarize
from mlakv.serve.workload import BudgetTrace, Request, make_requests, poisson_arrivals

PAGE = 8


def _geometry(config):
    return CacheGeometry(config.kv_lora_rank, config.qk_rope_head_dim, tread=I8.tread)


def _docs(config, count=6, length=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, config.vocab_size, (length,), generator=g) for _ in range(count)]


def _clock(kind: str, tokens: int) -> float:
    return {"decode": 1.0, "prefill": 0.001 * tokens, "control": 0.0}[kind]


def _engine(model, ladder, budget=float("inf"), trace=None, level=0, adaptive=True, floor=None,
            max_batch=4, recent=1, admission="prompt", **cfg):
    cache = ReferenceCache(model.config, page_size=PAGE, dtype=torch.float64)
    cache.set_budget(budget)
    controller = PrecisionController(
        cache, ladder, _geometry(model.config),
        ControllerConfig(recent_pages=recent, adaptive=adaptive, floor=floor, **cfg),
        start_level=level,
    )
    engine = ServingEngine(model, cache, controller, max_batch=max_batch, prefill_chunk=64,
                           budget_trace=trace, clock_fn=_clock, admission=admission)
    return engine, cache, controller


@pytest.fixture(scope="module")
def calibrated(tiny_model):
    """Sensitivity table of the tiny model measured on random calibration tokens."""
    cfg = tiny_model.config
    g = torch.Generator().manual_seed(42)
    batches = [torch.randint(0, cfg.vocab_size, (2, 96), generator=g) for _ in range(2)]
    table = measure_sensitivity(tiny_model, batches, _geometry(cfg), recent_pages=1,
                                page_size=PAGE, skip_first=2 * PAGE)
    return table, batches


# ----------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------
def test_sensitivity_table_is_complete_and_sane(tiny_model, calibrated):
    table, _ = calibrated
    L = tiny_model.config.num_hidden_layers
    assert len(table.delta) == L * 2 * 3
    assert set(table.level) == {(path, bits) for path in ("c", "r") for bits in (8, 4, 2)}
    assert all(math.isfinite(v) for v in table.level.values())
    # the null read changes no value: in float64 it does not move the loss
    null = table.meta["null_read"]
    assert abs(null["all"][0]) < 1e-9 and len(null["layers"]) == L
    assert all(math.isfinite(v) for v in table.delta.values())
    assert all(math.isfinite(v) and v >= 0 for v in table.stderr.values())
    # The model has random weights and the tokens are random, so the *sign* of a
    # loss change means nothing here; what can be checked is that coarser codes
    # perturb the output more than finer ones.
    mean_abs = {b: sum(abs(table.delta[(l, p, b)]) for l in range(L) for p in ("c", "r")) for b in (8, 4, 2)}
    assert mean_abs[8] < mean_abs[4] < mean_abs[2]
    assert table.meta["tokens"] == 2 * 2 * (95 - 2 * PAGE)


def test_resumed_forward_equals_full_forward(tiny_model, calibrated):
    """The shortcut used by the calibration (restart at layer l) is exact."""
    _, batches = calibrated
    cfg = tiny_model.config
    geo = _geometry(cfg)
    inputs = []
    tiny_model(batches[0], layer_inputs=inputs)
    for layer in range(cfg.num_hidden_layers):
        plan = Plan.uniform(cfg.num_hidden_layers).with_bits(layer, "c", 4)
        spec = read_spec_for_plan(plan, geo, recent_pages=1, page_size=PAGE)
        full = tiny_model(batches[0], read_spec=spec)
        resumed = tiny_model(batches[0], read_spec=spec, resume=(layer, inputs[layer]))
        assert torch.equal(full, resumed)


def test_additivity_report(tiny_model, calibrated):
    from mlakv.policy.plan import allocation_table

    table, batches = calibrated
    cfg = tiny_model.config
    plans = random_plans(cfg.num_hidden_layers, 4, seed=1)
    rows = check_additivity(tiny_model, batches, table, _geometry(cfg), plans,
                            estimator="profile", recent_pages=1, page_size=PAGE, skip_first=2 * PAGE)
    assert len(rows) == 4 and all(math.isfinite(r["measured"]) for r in rows)
    expected_est = allocation_table(table, "profile")
    for plan, row in zip(plans, rows):
        assert row["predicted"] == pytest.approx(expected_est.predicted_loss(plan))
    # a single-item plan must reproduce its own table entry exactly
    single = Plan.uniform(cfg.num_hidden_layers).with_bits(1, "r", 4)
    measured, _, base = plan_loss(tiny_model, batches, single, _geometry(cfg),
                                  recent_pages=1, page_size=PAGE, skip_first=2 * PAGE)
    assert measured == pytest.approx(table.delta[(1, "r", 4)], rel=1e-9, abs=1e-12)
    assert base > 0


# ----------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------
def _fill(model, cache, seq_id, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, model.config.vocab_size, (1, n), generator=g)
    cache.add_sequence(seq_id, 512)
    cache.set_active([seq_id])
    model.step(ids, torch.arange(n).unsqueeze(0), cache)


def test_static_controller_ages_to_its_plan(tiny_model, calibrated):
    table, _ = calibrated
    geo = _geometry(tiny_model.config)
    ladder = demotion_ladder(table, geo)
    _, cache, controller = _engine(tiny_model, ladder, level=5, adaptive=False)
    _fill(tiny_model, cache, 0, 50)  # 7 pages: 0..6, tail = 6, recent = 5
    controller.age([0])
    plan = plan_after(ladder, tiny_model.config.num_hidden_layers, 5)
    for layer, path, bits in plan.items():
        assert cache.page_bits(0, layer, path) == [bits] * 5 + [16, 16]
    assert controller.level == 5 and controller.demotions == 0
    # a static controller never changes its level, whatever the pressure
    cache.set_budget(cache.bytes_used())
    assert controller.make_room(10**6) is False and controller.level == 5


def test_adaptive_controller_follows_the_ladder_under_pressure(tiny_model, calibrated):
    table, _ = calibrated
    cfg = tiny_model.config
    geo = _geometry(cfg)
    ladder = demotion_ladder(table, geo)
    _, cache, controller = _engine(tiny_model, ladder, high_water=1.0, low_water=1.0)
    _fill(tiny_model, cache, 0, 100)
    _fill(tiny_model, cache, 1, 60, seed=1)
    full = cache.bytes_used()
    assert controller.make_room(0) and controller.level == 0  # no budget, no demotion
    cache.set_budget(0.8 * full)
    assert controller.make_room(0)
    k = controller.level
    assert 0 < k < len(ladder) and cache.bytes_used() <= 0.8 * full
    # exactly the first k rungs were applied to all eligible pages of both sequences
    plan = plan_after(ladder, cfg.num_hidden_layers, k)
    for seq, pages in ((0, 13), (1, 8)):
        for layer, path, bits in plan.items():
            assert cache.page_bits(seq, layer, path) == [bits] * (pages - 2) + [16, 16]
    # one rung less would not have been enough
    undo = ladder[k - 1]
    regain = sum(
        (pages - 2) * PAGE * (geo.token_bytes(undo.path, undo.from_bits) - geo.token_bytes(undo.path, undo.to_bits))
        for pages in (13, 8)
    )
    assert cache.bytes_used() + regain > 0.8 * full
    # an impossible request drives the controller to its floor and is refused
    cache.set_budget(0.05 * full)
    assert controller.make_room(0) is False and controller.level == len(ladder)


def test_floor_limits_the_degradation(tiny_model, calibrated):
    table, _ = calibrated
    ladder = demotion_ladder(table, _geometry(tiny_model.config))
    _, cache, controller = _engine(tiny_model, ladder, floor=4)
    _fill(tiny_model, cache, 0, 100)
    cache.set_budget(1)
    assert controller.make_room(0) is False and controller.level == 4


def test_hysteresis_relaxes_only_after_sustained_headroom(tiny_model, calibrated):
    table, _ = calibrated
    ladder = demotion_ladder(table, _geometry(tiny_model.config))
    _, cache, controller = _engine(tiny_model, ladder, raise_patience=5, raise_below=0.75,
                                   relax_step=1)
    _fill(tiny_model, cache, 0, 100)
    cache.set_budget(0.7 * cache.bytes_used())
    controller.make_room(0)
    level = controller.level
    assert level > 0
    cache.set_budget(10 * cache.bytes_used())  # plenty of room again
    for _ in range(4):
        controller.relax()
    assert controller.level == level  # not yet
    controller.relax()
    assert controller.level == level - 1 and controller.relaxations == 1
    # a short dip resets the counter
    for _ in range(3):
        controller.relax()
    cache.set_budget(cache.bytes_used())
    controller.relax()
    cache.set_budget(10 * cache.bytes_used())
    for _ in range(4):
        controller.relax()
    assert controller.level == level - 1
    # stored pages keep the precision they were given; only new pages are better
    bits_before = cache.page_bits(0, ladder[level - 1].layer, ladder[level - 1].path)
    controller.age([0])
    assert cache.page_bits(0, ladder[level - 1].layer, ladder[level - 1].path) == bits_before
    # default behaviour: after sustained headroom the write plan is exact again at once
    controller.cfg.relax_step = None
    for _ in range(5):
        controller.relax()
    assert controller.level == 0


# ----------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------
def _requests(config, arrivals, prompt=40, out=20, seed=0):
    return make_requests(_docs(config, seed=seed), arrivals, [prompt], out, seed=seed)


def test_engine_reproduces_teacher_forced_losses(tiny_model, calibrated):
    """Without quantisation the engine's losses are those of the plain forward pass."""
    table, _ = calibrated
    ladder = demotion_ladder(table, _geometry(tiny_model.config))
    reqs = _requests(tiny_model.config, [0.0, 0.0, 3.5, 3.5, 3.5])
    engine, cache, _ = _engine(tiny_model, ladder, max_batch=3)
    result = engine.run(reqs)
    assert all(r.finished_at is not None for r in result.records)
    assert cache.bytes_used() == 0  # everything was released
    for req, rec in zip(reqs, result.records):
        ids = torch.cat([req.prompt, req.target]).unsqueeze(0)
        expected = token_nll(tiny_model(ids), ids)[0, req.prompt.numel() - 1 :]
        assert torch.allclose(torch.tensor(rec.nll, dtype=torch.float64), expected, atol=1e-9)
        assert len(rec.token_times) == 20 and rec.preemptions == 0
    summary = summarize(result)
    assert summary["finished"] == 5 and summary["tokens"] == 100
    # deterministic clock: decode steps take 1 s, a 40-token prefill 0.04 s
    first = result.records[0]
    assert first.ttft == pytest.approx(0.04)
    assert summary["tbt_p50"] == pytest.approx(1.0)
    # request 4 arrived while the batch of three was full and had to wait
    assert result.records[4].ttft > result.records[2].ttft


def test_engine_matches_simulated_forward_under_a_static_plan(tiny_model, calibrated):
    """Losses through the engine with a static plan equal the one-pass simulation."""
    table, _ = calibrated
    cfg = tiny_model.config
    geo = _geometry(cfg)
    ladder = demotion_ladder(table, geo)
    level = 7
    reqs = _requests(cfg, [0.0], prompt=8, out=80, seed=3)
    engine, _, _ = _engine(tiny_model, ladder, level=level, adaptive=False)
    # prefill in chunks of one page so that ageing follows the page-window rule exactly
    engine.prefill_chunk = PAGE
    result = engine.run(reqs)
    ids = torch.cat([reqs[0].prompt, reqs[0].target]).unsqueeze(0)
    spec = read_spec_for_plan(plan_after(ladder, cfg.num_hidden_layers, level), geo,
                              recent_pages=1, page_size=PAGE)
    expected = token_nll(tiny_model(ids, read_spec=spec), ids)[0, 7:]
    got = torch.tensor(result.records[0].nll, dtype=torch.float64)
    assert torch.allclose(got, expected, atol=1e-9), (got - expected).abs().max()


def test_bf16_cache_preempts_where_the_adaptive_cache_degrades(tiny_model, calibrated):
    """Under a tight budget the fixed-precision cache recomputes, the adaptive one adapts."""
    table, _ = calibrated
    cfg = tiny_model.config
    geo = _geometry(cfg)
    ladder = demotion_ladder(table, geo)
    reqs = _requests(cfg, [0.0, 0.0, 0.0], prompt=60, out=70, seed=5)
    per_token = Plan.uniform(cfg.num_hidden_layers).bytes_per_token(geo)
    budget = 2.4 * 90 * per_token  # three prompts fit, three complete sequences do not

    static, _, _c_static = _engine(tiny_model, ladder, budget=budget, level=0, adaptive=False)
    r_static = summarize(static.run(reqs))
    adaptive, _, c_adaptive = _engine(tiny_model, ladder, budget=budget)
    r_adaptive = summarize(adaptive.run(reqs))

    assert r_static["finished"] == r_adaptive["finished"] == 3
    assert r_static["preemptions"] > 0 and r_static["recomputed_tokens"] > 0
    assert r_adaptive["preemptions"] == 0 and c_adaptive.level > 0
    assert r_adaptive["makespan_s"] < r_static["makespan_s"]
    assert r_adaptive["tbt_max"] < r_static["tbt_max"]  # no recomputation stall
    assert r_adaptive["nll"] != r_static["nll"]  # ... paid for with a different loss


def test_reserve_admission_never_preempts(tiny_model, calibrated):
    table, _ = calibrated
    cfg = tiny_model.config
    geo = _geometry(cfg)
    ladder = demotion_ladder(table, geo)
    reqs = _requests(cfg, [0.0, 0.0, 0.0], prompt=60, out=70, seed=5)
    budget = 2.4 * 90 * Plan.uniform(cfg.num_hidden_layers).bytes_per_token(geo)
    engine, _, _ = _engine(tiny_model, ladder, budget=budget, level=0, adaptive=False,
                           admission="reserve")
    summary = summarize(engine.run(reqs))
    assert summary["finished"] == 3 and summary["preemptions"] == 0
    assert summary["ttft_p95"] > 60  # the third request waited for a whole sequence to finish


def test_budget_trace_and_percentiles():
    trace = BudgetTrace.dips(high=100, low=40, period=10, duty=0.3, horizon=25, start=5)
    assert [trace.at(t) for t in (0, 4.9, 5, 7.9, 8, 15, 18.1, 24, 26, 99)] == [
        100, 100, 40, 40, 100, 40, 100, 100, 100, 100]  # dips start at 5 and 15 (25 is the horizon)
    assert trace.next_change(5) == 8 and trace.next_change(1000) is None and trace.minimum == 40
    walk = BudgetTrace.random_walk(100, 20, interval=1.0, horizon=50, seed=3)
    assert all(20 <= b <= 100 for b in walk.budgets) and walk.at(0) == 100
    assert percentile([1, 2, 3, 4], 50) == 2.5 and percentile([5], 95) == 5
    arr = poisson_arrivals(1000, rate=2.0, seed=0)
    assert arr == sorted(arr) and 400 < arr[-1] < 600
    reqs = make_requests([torch.arange(500)], arr[:3], [100, 200], 50, seed=1)
    assert all(isinstance(r, Request) and r.target.numel() == 50 for r in reqs)
    assert all(int(r.target[0]) == int(r.prompt[-1]) + 1 for r in reqs)  # target continues the prompt

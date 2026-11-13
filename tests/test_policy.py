"""Plans, the static allocator and the demotion ladder (pure Python, no model)."""

from __future__ import annotations

import itertools
import random

import pytest

from mlakv.policy.plan import (
    CacheGeometry,
    Plan,
    SensitivityTable,
    demotion_ladder,
    ladder_profile,
    optimal_static_plan,
    plan_after,
    uniform_ladder,
)

GEO = CacheGeometry(d_c=512, d_r=64)


def _table(num_layers=4, seed=0, convex=True):
    """Synthetic sensitivities: loss grows as bits shrink, differently per item."""
    rng = random.Random(seed)
    t = SensitivityTable(num_layers)
    for layer in range(num_layers):
        for path in ("c", "r"):
            a = rng.uniform(0.2, 3.0) * (4.0 if path == "r" else 1.0)
            for bits, k in ((8, 1e-4), (4, 2e-2), (2, 1.0)):
                noise = 1.0 if convex else rng.uniform(0.2, 3.0)
                t.delta[(layer, path, bits)] = a * k * noise
    return t


def test_bytes_per_token_of_known_plans():
    lite = Plan.uniform(27)
    assert lite.bytes_per_token(GEO) == 27 * 1152  # 31,104 bytes: the bfloat16 latent cache
    assert Plan.uniform(27, 8, 16).bytes_per_token(GEO) == 27 * (512 + 16 + 128)
    assert Plan.uniform(27, 4, 4).bytes_per_token(GEO) == 27 * (256 + 16 + 32 + 2)
    one_scale = CacheGeometry(512, 64, content_group=512)
    assert Plan.uniform(27, 4, 4).bytes_per_token(one_scale) == 27 * (256 + 2 + 32 + 2)
    assert Plan.uniform(3, 4, 8).label() == "C4R8"
    p = Plan.uniform(2).with_bits(1, "r", 4)
    assert p.r_bits == (16, 4) and Plan.from_json(p.to_json()) == p


def test_static_plan_is_optimal_by_brute_force():
    """The dynamic programme equals exhaustive search on a model small enough to enumerate."""
    table = _table(num_layers=3, seed=1, convex=False)
    full = Plan.uniform(3).bytes_per_token(GEO)
    items = [(layer, path) for layer in range(3) for path in ("c", "r")]
    for fraction in (0.95, 0.7, 0.5, 0.33, 0.2, 0.145):
        budget = fraction * full
        best = None
        for choice in itertools.product((16, 8, 4, 2), repeat=len(items)):
            plan = Plan.uniform(3)
            for (layer, path), bits in zip(items, choice):
                plan = plan.with_bits(layer, path, bits)
            if plan.bytes_per_token(GEO) <= budget:
                loss = table.monotone().predicted_loss(plan)
                if best is None or loss < best - 1e-15:
                    best = loss
        got = optimal_static_plan(table, GEO, budget)
        assert got.bytes_per_token(GEO) <= budget
        assert table.monotone().predicted_loss(got) == pytest.approx(best, rel=1e-12, abs=1e-15)
    with pytest.raises(ValueError):
        optimal_static_plan(table, GEO, 10)  # below the smallest possible plan


def test_ladder_is_nested_and_monotone():
    table = _table(num_layers=6, seed=2)
    ladder = demotion_ladder(table, GEO)
    assert len(ladder) == 6 * 2 * 3  # every item goes 16 -> 8 -> 4 -> 2 on a convex curve
    profile = ladder_profile(ladder, 6, GEO)
    sizes = [size for _, size, _ in profile]
    losses = [loss for _, _, loss in profile]
    assert sizes == sorted(sizes, reverse=True) and losses == sorted(losses)
    assert sizes[0] == Plan.uniform(6).bytes_per_token(GEO)
    assert sizes[-1] == Plan.uniform(6, 2, 2).bytes_per_token(GEO)
    # nested: each plan is reached from the previous one by lowering exactly one item
    previous = Plan.uniform(6)
    seen_bits = {}
    for k, step in enumerate(ladder, start=1):
        plan = plan_after(ladder, 6, k)
        changed = [(l, p) for l, p, b in plan.items() if previous.bits(l, p) != b]
        assert changed == [(step.layer, step.path)]
        assert previous.bits(step.layer, step.path) == step.from_bits > step.to_bits
        assert seen_bits.get((step.layer, step.path), 16) == step.from_bits
        seen_bits[(step.layer, step.path)] = step.to_bits
        previous = plan
    # cheapest loss per byte first
    slopes = [s.slope for s in ladder]
    assert slopes == sorted(slopes)


def test_ladder_matches_the_optimum_on_convex_tables():
    """On convex curves the greedy ladder attains the dynamic-programming optimum."""
    table = _table(num_layers=5, seed=3)
    ladder = demotion_ladder(table, GEO)
    for k, size, loss in ladder_profile(ladder, 5, GEO)[::4]:
        best = optimal_static_plan(table, GEO, size)
        assert table.predicted_loss(best) <= loss + 1e-12
        assert table.predicted_loss(best) == pytest.approx(loss, rel=1e-9, abs=1e-12)


def test_ladder_skips_dominated_bit_widths():
    """If 8 bits cost almost as much loss as 4 bits, the ladder jumps 16 -> 4 directly."""
    t = SensitivityTable(1)
    t.delta.update({(0, "c", 8): 0.9, (0, "c", 4): 1.0, (0, "c", 2): 5.0,
                    (0, "r", 8): 0.01, (0, "r", 4): 0.5, (0, "r", 2): 9.0})
    steps = [(s.path, s.from_bits, s.to_bits) for s in demotion_ladder(t, GEO)]
    assert ("c", 16, 4) in steps and ("c", 16, 8) not in steps
    assert ("r", 16, 8) in steps and ("r", 8, 4) in steps


def test_min_bits_floor_and_noise_handling():
    table = _table(num_layers=2, seed=4)
    table.delta[(0, "c", 8)] = -3e-5  # measurement noise: slightly negative
    table.delta[(0, "c", 4)] = -1e-5
    ladder = demotion_ladder(table, GEO, min_bits={"r": 4})
    assert all(not (s.path == "r" and s.to_bits == 2) for s in ladder)
    assert all(s.dloss >= 0 for s in ladder)
    mono = table.monotone()
    assert mono.loss(0, "c", 8) == 0.0 and mono.loss(0, "c", 4) == 0.0
    assert mono.loss(0, "c", 2) == table.delta[(0, "c", 2)]


def test_uniform_ladders():
    seq = uniform_ladder(3, GEO)
    assert len(seq) == 18 and [s.path for s in seq[:6]] == ["c"] * 3 + ["r"] * 3
    joint = uniform_ladder(3, GEO, joint_paths=True)
    for k in range(0, 18, 2):  # after every pair both paths of a layer are equal
        plan = plan_after(joint, 3, k + 2)
        assert all(plan.c_bits[l] == plan.r_bits[l] for l in range(3))


def test_table_round_trip(tmp_path):
    table = _table(num_layers=2, seed=5)
    table.stderr[(0, "c", 4)] = 1e-4
    table.meta = {"tokens": 123}
    table.save(tmp_path / "t.json")
    again = SensitivityTable.load(tmp_path / "t.json")
    assert again.delta == table.delta and again.meta == table.meta
    assert again.stderr[(0, "c", 4)] == 1e-4


def test_conservative_table_charges_uncertainty():
    """Noise-level entries are not free: the allocators see mean + z * stderr."""
    t = SensitivityTable(2)
    for layer in range(2):
        for path in ("c", "r"):
            t.delta.update({(layer, path, 8): -1e-5, (layer, path, 4): 2e-5, (layer, path, 2): -3e-5})
            t.stderr.update({(layer, path, 8): 1e-4, (layer, path, 4): 2e-4, (layer, path, 2): 9e-4})
    t.delta[(1, "c", 2)], t.stderr[(1, "c", 2)] = 0.05, 1e-3  # one clearly harmful step
    cons = t.conservative(2.0)
    assert cons.loss(0, "c", 8) == pytest.approx(2e-4) and cons.loss(0, "c", 4) == pytest.approx(4.2e-4)
    assert cons.loss(0, "c", 2) == pytest.approx(1.8e-3)  # max(0, -3e-5) + 2 * 9e-4
    assert cons.meta["conservative_z"] == 2.0
    # With raw means the first steps look free, and the noisy items jump over the
    # 4-bit level straight to 2 bits (their noisy 2-bit estimate is not above the 4-bit one) ...
    raw = demotion_ladder(t, GEO)
    assert any(s.dloss == 0 for s in raw)
    assert any(s.from_bits == 8 and s.to_bits == 2 for s in raw)
    # ... with the conservative table every step costs something and no level is skipped.
    safe = demotion_ladder(t, GEO, z=2.0)
    assert all(s.dloss > 0 for s in safe)
    assert all((s.from_bits, s.to_bits) in ((16, 8), (8, 4), (4, 2)) for s in safe)
    # the clearly harmful step comes last either way
    assert (safe[-1].layer, safe[-1].path, safe[-1].to_bits) == (1, "c", 2)
    # at equal uncertainty the content path (more bytes saved) is lowered before the RoPE path
    first_c = next(i for i, s in enumerate(safe) if s.path == "c")
    first_r = next(i for i, s in enumerate(safe) if s.path == "r")
    assert first_c < first_r
    assert optimal_static_plan(t, GEO, 1200, z=2.0).bytes_per_token(GEO) <= 1200

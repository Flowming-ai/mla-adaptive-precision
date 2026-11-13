"""Plans, the static allocator and the demotion ladder (pure Python, no model)."""

from __future__ import annotations

import itertools
import random

import pytest

from mlakv.policy.plan import (
    CacheGeometry,
    Plan,
    SensitivityTable,
    allocation_table,
    chi_square_quantile,
    demotion_ladder,
    ladder_profile,
    optimal_static_plan,
    plan_after,
    random_effects,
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
    raw = demotion_ladder(t, GEO, estimator="raw")
    assert any(s.dloss == 0 for s in raw)
    assert any(s.from_bits == 8 and s.to_bits == 2 for s in raw)
    # ... with the conservative table every step costs something and no level is skipped.
    safe = demotion_ladder(t, GEO, estimator="ucb")
    assert all(s.dloss > 0 for s in safe)
    assert all((s.from_bits, s.to_bits) in ((16, 8), (8, 4), (4, 2)) for s in safe)
    # the clearly harmful step comes last either way
    assert (safe[-1].layer, safe[-1].path, safe[-1].to_bits) == (1, "c", 2)
    # at equal uncertainty the content path (more bytes saved) is lowered before the RoPE path
    first_c = next(i for i, s in enumerate(safe) if s.path == "c")
    first_r = next(i for i, s in enumerate(safe) if s.path == "r")
    assert first_c < first_r
    assert optimal_static_plan(t, GEO, 1200, estimator="ucb").bytes_per_token(GEO) <= 1200



# ----------------------------------------------------------------------
# Pooled estimates
# ----------------------------------------------------------------------
def _noisy_table(num_layers, truth, stderr, seed, spread=1.0):
    """Entries ``truth(layer, path, bits) + N(0, (spread * stderr)^2)`` with ``stderr`` recorded."""
    rng = random.Random(seed)
    t = SensitivityTable(num_layers)
    for layer in range(num_layers):
        for path in ("c", "r"):
            for bits in (8, 4, 2):
                t.delta[(layer, path, bits)] = truth(layer, path, bits) + rng.gauss(0.0, spread * stderr)
                t.stderr[(layer, path, bits)] = stderr
    return t


def test_random_effects_model():
    # Equal errors: tau^2 is the sample variance minus the error variance.
    x, var = [1.0, 2.0, 3.0, 4.0], [0.25] * 4
    mu, tau2 = random_effects(x, var)
    assert mu == pytest.approx(2.5) and tau2 == pytest.approx(5.0 / 3.0 - 0.25)
    # Differences no larger than the errors explain: no between-item variance.
    assert random_effects([1.0, 1.1, 0.9, 1.0], [1.0] * 4)[1] == 0.0
    # Unequal errors: the precise item dominates the mean when the items agree.
    mu, tau2 = random_effects([0.0, 1.0], [1e-6, 100.0])
    assert tau2 == 0.0 and mu == pytest.approx(0.0, abs=1e-6)
    # Without error information the plain moments are returned.
    assert random_effects([1.0, 3.0], [0.0, 0.0]) == (2.0, 2.0)
    # Cochran's test: a spread the errors could well have produced is not a difference ...
    x, var = [0.0, 1.0, 2.2, 0.9, 1.4, 0.2], [0.5] * 6
    assert random_effects(x, var)[1] > 0.0  # (the moment estimate alone says "some")
    assert random_effects(x, var, level=0.01)[1] == 0.0
    # ... a spread far beyond the errors is, and then the estimate is the same as without the test.
    x = [0.0, 5.0, 11.0, 4.5, 7.0, 1.0]
    assert random_effects(x, var, level=0.01) == random_effects(x, var)
    # Quantiles of the chi-square distribution (exact values: 45.642, 11.070, 37.566).
    assert chi_square_quantile(26, 0.01) == pytest.approx(45.642, rel=2e-3)
    assert chi_square_quantile(5, 0.05) == pytest.approx(11.070, rel=3e-3)
    assert chi_square_quantile(20, 0.01) == pytest.approx(37.566, rel=2e-3)


def test_pooling_removes_the_winners_curse():
    """Layers that do not differ are not told apart, whatever the noise says."""
    L, noise = 24, 1e-4
    truth = lambda layer, path, bits: {8: 0.0, 4: 2e-5, 2: 3e-4}[bits] * (8.0 if path == "r" else 1.0)
    t = _noisy_table(L, truth, noise, seed=3)
    # Entry by entry the smallest 2-bit estimates of the content path are well below the truth ...
    raw = sorted(t.delta[(layer, "c", 2)] for layer in range(L))
    assert raw[0] < 3e-4 - noise
    pooled = t.pooled()
    values = [pooled.delta[(layer, "c", 2)] for layer in range(L)]
    # ... the pooled estimates are close to the truth for every layer.
    assert max(values) - min(values) < 0.5 * noise
    assert sum(values) / L == pytest.approx(3e-4, abs=3 * noise / L**0.5)

    # A ladder built entry by entry gives 2 bits first to the layers whose errors
    # were negative: the entries it selects are below the truth on average.
    def first_two_bit_layers(estimator, count=6):
        steps = [s for s in demotion_ladder(t, GEO, estimator=estimator) if s.path == "c" and s.to_bits == 2]
        return [s.layer for s in steps[:count]]

    selected = first_two_bit_layers("ucb")
    assert sum(t.delta[(layer, "c", 2)] for layer in selected) / len(selected) < 3e-4 - 0.5 * noise
    # The pooled ladder selects on estimates that are right on average.
    selected = first_two_bit_layers("pooled")
    assert sum(pooled.delta[(layer, "c", 2)] for layer in selected) / len(selected) > 3e-4 - 0.5 * noise
    assert pooled.meta["estimator"] == "pooled" and set(pooled.meta["groups"]) == {"c8", "c4", "c2", "r8", "r4", "r2"}


def test_pooling_keeps_real_differences():
    L, noise = 12, 1e-4
    truth = lambda layer, path, bits: (0.0 if bits == 8 else 1e-4 if bits == 4 else 5e-3 * (1 + layer))
    t = _noisy_table(L, truth, noise, seed=5)
    pooled = t.pooled()
    for layer in range(L):  # differences fifty times the noise survive almost unchanged
        assert pooled.delta[(layer, "r", 2)] == pytest.approx(t.delta[(layer, "r", 2)], rel=0.02)
    order = [s.layer for s in demotion_ladder(t, GEO) if s.path == "r" and s.to_bits == 2]
    assert order == list(range(L))  # least sensitive layer first


def test_pooling_does_not_pull_in_a_clear_outlier():
    """One layer far from all others, measured with a large error of its own, stays apart.

    This is the 2-bit content path of the small model.  The between-layer
    variance of the random-effects model is set by the eleven precise entries,
    so the model alone would shrink the twelfth almost completely.
    """
    L = 12
    t = _noisy_table(L, lambda layer, path, bits: 2e-4, 2e-4, seed=11)
    t.delta[(9, "c", 2)], t.stderr[(9, "c", 2)] = 1.8e-2, 2e-3
    pooled = t.pooled()
    assert pooled.delta[(9, "c", 2)] == 1.8e-2  # as measured
    assert pooled.meta["groups"]["c2"]["apart"] == [9]
    # ... and the others are pooled as if it were not there: closer together than measured.
    others = [pooled.delta[(layer, "c", 2)] for layer in range(L) if layer != 9]
    raw = [t.delta[(layer, "c", 2)] for layer in range(L) if layer != 9]
    assert max(others) - min(others) < 0.75 * (max(raw) - min(raw))
    assert max(others) < 1e-3
    last = [s for s in demotion_ladder(t, GEO) if s.path == "c" and s.to_bits == 2][-1]
    assert last.layer == 9


def test_levels_fix_the_mean_of_a_group():
    L, noise = 16, 1e-4
    t = _noisy_table(L, lambda layer, path, bits: 2e-4, noise, seed=7)  # entries biased upwards by 2e-4
    t.level = {("c", 8): -1e-4, ("c", 4): 3.2e-4, ("c", 2): 1.6e-2,
               ("r", 8): 0.0, ("r", 4): 8e-4, ("r", 2): 0.4}
    pooled = t.pooled()
    mean = lambda path, bits: sum(pooled.delta[(layer, path, bits)] for layer in range(L)) / L
    # The mean of a group is its level divided by L, not the mean of its entries (2e-4 here).
    # (Up to what clipping at zero and the order of the widths add: a layer whose
    # shrunk deviation would make it negative is set to zero.)
    slack = 0.1 * noise
    assert 0.0 <= mean("c", 8) < slack  # a negative level means "free"
    assert mean("c", 4) == pytest.approx(3.2e-4 / L, abs=slack)
    assert mean("c", 2) == pytest.approx(1.6e-2 / L, abs=slack)
    assert mean("r", 2) == pytest.approx(0.4 / L, abs=slack)
    assert pooled.meta["groups"]["c4"]["level"] == 3.2e-4
    # When the entries of every group scatter less than their errors allow, no
    # difference between layers is detected (tau = 0) and all layers get the
    # same estimate.  The calibrated ladder is then the ladder that ignores
    # sensitivities, up to the order of the groups: within a group the layers
    # go down in their natural order.
    quiet = _noisy_table(L, lambda layer, path, bits: 2e-4, noise, seed=8, spread=0.3)
    quiet.level = dict(t.level)
    flat = quiet.pooled()
    assert all(g["tau"] == 0.0 for g in flat.meta["groups"].values())
    assert len({flat.delta[(layer, "c", 2)] for layer in range(L)}) == 1
    steps = demotion_ladder(quiet, GEO)
    for path in ("c", "r"):
        for to_bits in (8, 4, 2):
            layers = [s.layer for s in steps if s.path == path and s.to_bits == to_bits]
            assert layers in ([], list(range(L)))
    assert [s.layer for s in steps if s.path == "r" and s.to_bits == 2] == list(range(L))
    # ... and the estimator can be switched off.
    assert allocation_table(t, "raw").delta[(0, "c", 4)] == max(t.delta[(0, "c", 8)], t.delta[(0, "c", 4)], 0.0)
    with pytest.raises(ValueError):
        allocation_table(t, "something")


def test_table_without_errors_is_used_as_measured():
    t = _table(num_layers=3, seed=2)
    assert t.pooled().delta == t.monotone().delta


def test_levels_round_trip(tmp_path):
    t = _table(num_layers=2, seed=6)
    t.level[("c", 4)], t.level_stderr[("c", 4)] = 1.5e-3, 2e-4
    t.save(tmp_path / "t.json")
    again = SensitivityTable.load(tmp_path / "t.json")
    assert again.level == t.level and again.level_stderr == t.level_stderr



def test_shared_profile_distributes_the_levels():
    """With one profile per path the 4- and 8-bit estimates are shares of their levels."""
    L, noise = 12, 2e-4
    t = _noisy_table(L, lambda layer, path, bits: 2e-4, noise, seed=11)
    t.delta[(9, "c", 2)], t.stderr[(9, "c", 2)] = 1.8e-2, 2e-3  # one layer carries most of the 2-bit loss
    t.level = {("c", 8): 0.0, ("c", 4): 1.2e-3, ("c", 2): 2.1e-2, ("r", 8): -1e-4, ("r", 4): 6e-4, ("r", 2): 2.4e-3}
    p = t.pooled(share_profile=True)
    assert p.meta["share_profile"] is True
    two = [p.delta[(layer, "c", 2)] for layer in range(L)]
    four = [p.delta[(layer, "c", 4)] for layer in range(L)]
    assert sum(four) == pytest.approx(1.2e-3, rel=1e-9)
    for a, b in zip(two, four):
        assert b == pytest.approx(1.2e-3 * a / sum(two), rel=1e-9)
    assert four[9] > 0.5 * 1.2e-3  # the layer that dominates at 2 bits dominates at 4 bits
    assert all(p.delta[(layer, "c", 8)] == 0.0 for layer in range(L))  # a level of zero: free
    assert all(p.delta[(layer, "r", 8)] == 0.0 for layer in range(L))  # a negative level too
    # The ladder keeps that layer's content at 8 bits longer than any other layer's.
    steps = [s for s in demotion_ladder(t, GEO, estimator="profile") if s.path == "c" and s.to_bits == 4]
    assert steps[-1].layer == 9
    # Without levels there is nothing to distribute: the estimates are the pooled ones.
    t.level = {}
    assert t.pooled(share_profile=True).delta == t.pooled().delta

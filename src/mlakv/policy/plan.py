"""Precision plans, byte accounting and allocation under a byte budget.

Vocabulary
----------
*item*
    One (layer, path) pair, e.g. "content latent of layer 7".  A model with
    ``L`` layers has ``2 L`` items.
*plan*
    A bit width (16, 8, 4 or 2) for every item: the precision at which tokens
    outside the protected window are stored.
*sensitivity table*
    For every item and every bit width below 16 the measured increase of the
    loss (nats per token) when *only that item* is stored at that width, and
    for every path and width the increase when *all layers* are stored at that
    width (a *level*); filled by :mod:`mlakv.calib.sensitivity`.

The allocators assume that the loss increases of different items add up.  That
is a first-order approximation; :func:`mlakv.calib.sensitivity.check_additivity`
measures how well it holds, and the report states the result.

From measurements to the numbers the allocators use
---------------------------------------------------
Most single-item measurements are smaller than their own error.  Two things
follow.  The smallest of ``L`` noisy numbers is too small on average, so an
allocator that trusts every entry picks, of all layers, the ones whose errors
happened to be negative (the "winner's curse"), and its plans come out worse
than plans that ignore the table.  And a sum of ``L`` single-item entries
carries ``L`` errors, whereas one run with all layers lowered carries one.

The estimates therefore combine two kinds of measurement
(:func:`allocation_table`, estimator ``"profile"``):

* *How much a width costs* is taken from the levels: every path and width
  lowered in all layers at once.
* *Where it costs* is taken from the entries of the lowest width only, the one
  at which entries are large enough to be measured.  They are pooled
  (:meth:`SensitivityTable.pooled`): a layer departs from the mean of its group
  only as far as the data show that layers differ (the factor of a
  random-effects model, ``tau^2 / (tau^2 + s_l^2)`` with the between-layer
  variance ``tau^2`` and the error variance ``s_l^2`` of the entry; ``tau^2``
  is zero unless Cochran's test establishes a difference), a layer that stands
  clearly above its group is kept as measured (one layer of the small model
  costs sixty times the typical value), and the mean of the group is the level
  divided by ``L``.  The estimates of the lowest width give every layer its
  share of the loss of its path, and the levels of the other widths are
  distributed over the layers in those shares.

The reasoning behind one profile for all widths: while the quantisation error
is small, the loss a layer adds is its curvature times the error variance, so
two widths differ by a factor that is common to all layers.  Pooling every
width on its own (estimator ``"pooled"``) cannot see that the layer that is
costly at 2 bits is also the costly one at 4 bits, and needs three times the
measurements; reading every entry on its own (``"ucb"``) is the selection
effect described above.  ``experiments/estimator_check.py`` compares the
readings on held-out text.

References for the statistics: DerSimonian and Laird, "Meta-analysis in
clinical trials", Controlled Clinical Trials 7(3), 1986 (random-effects model,
moment estimate of ``tau^2``); Cochran, "The combination of estimates from
different experiments", Biometrics 10(1), 1954 (the test); Wilson and Hilferty,
"The distribution of chi-square", PNAS 17(12), 1931 (quantile approximation);
Smith and Winkler, "The optimizer's curse", Management Science 52(3), 2006.

Allocators
----------
:func:`optimal_static_plan`
    Exact minimiser of the summed loss increase subject to a bytes-per-token
    budget (multiple-choice knapsack solved by dynamic programming).  This is
    the "static sensitivity allocation" baseline: the best a method can do when
    it must fix the plan before serving.

:func:`demotion_ladder`
    A *sequence* of single demotion steps, ordered by loss increase per byte
    saved.  Applying the first ``k`` steps gives the plan for a budget that
    tight.  Unlike the dynamic-programming optima for different budgets, the
    ladder's plans are **nested**: every plan is reached from the previous one
    by lowering precision only.  This is what an online controller needs,
    because precision that was given up cannot be restored.
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from mlakv.quant.codecs import BF16, Codec, NestedInt

BITS = (16, 8, 4, 2)
PATHS = ("c", "r")


# ----------------------------------------------------------------------
# Sizes
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class CacheGeometry:
    """Widths and scale granularity of the cache; turns bit widths into bytes."""

    d_c: int
    d_r: int
    content_group: int = 64
    rope_group: int = 64
    tread: bool = False  # rounding rule of the nested codes (mid-tread instead of mid-rise)

    def codec(self, path: str, bits: int) -> Codec:
        """The storage codec of ``path`` at ``bits`` (nested integers below 16 bits)."""
        if bits == 16:
            return BF16
        group = self.content_group if path == "c" else self.rope_group
        return NestedInt(f"i{bits}", bits, group=group, tread=self.tread)

    def token_bytes(self, path: str, bits: int) -> int:
        """Bytes one token occupies on ``path`` at ``bits``, scales included."""
        return self.codec(path, bits).bytes_per_token(self.d_c if path == "c" else self.d_r)


@dataclass(frozen=True)
class Plan:
    """Bit width of every item: ``c_bits[l]`` and ``r_bits[l]`` for layer ``l``."""

    c_bits: tuple[int, ...]
    r_bits: tuple[int, ...]

    @classmethod
    def uniform(cls, num_layers: int, c_bits: int = 16, r_bits: int = 16) -> Plan:
        return cls((c_bits,) * num_layers, (r_bits,) * num_layers)

    @property
    def num_layers(self) -> int:
        return len(self.c_bits)

    def bits(self, layer: int, path: str) -> int:
        return (self.c_bits if path == "c" else self.r_bits)[layer]

    def with_bits(self, layer: int, path: str, bits: int) -> Plan:
        c, r = list(self.c_bits), list(self.r_bits)
        (c if path == "c" else r)[layer] = bits
        return Plan(tuple(c), tuple(r))

    def bytes_per_token(self, geometry: CacheGeometry) -> int:
        """Bytes a token occupies across all layers under this plan."""
        return sum(geometry.token_bytes("c", b) for b in self.c_bits) + sum(
            geometry.token_bytes("r", b) for b in self.r_bits
        )

    def items(self) -> Iterator[tuple[int, str, int]]:
        for layer in range(self.num_layers):
            yield layer, "c", self.c_bits[layer]
            yield layer, "r", self.r_bits[layer]

    def label(self) -> str:
        """``C8R16`` for uniform plans, otherwise a compact per-layer string."""
        if len(set(self.c_bits)) == 1 and len(set(self.r_bits)) == 1:
            return f"C{self.c_bits[0]}R{self.r_bits[0]}"
        return "C" + ",".join(map(str, self.c_bits)) + "|R" + ",".join(map(str, self.r_bits))

    def to_json(self) -> dict:
        return {"c_bits": list(self.c_bits), "r_bits": list(self.r_bits)}

    @classmethod
    def from_json(cls, raw: dict) -> Plan:
        return cls(tuple(raw["c_bits"]), tuple(raw["r_bits"]))


# ----------------------------------------------------------------------
# Sensitivity table
# ----------------------------------------------------------------------
@dataclass
class SensitivityTable:
    """Loss increase (nats per token) of storing one item at a reduced precision.

    ``delta[(layer, path, bits)]`` is defined for ``bits`` in {8, 4, 2}; 16 bits
    costs nothing by definition.  ``stderr`` holds the standard error of the
    paired per-token differences the mean was computed from.

    ``level[(path, bits)]`` is the loss increase of storing that path at that
    width in *all* layers at once, measured in one run (with ``level_stderr``).
    It is optional: a table without levels is used as it is.
    """

    num_layers: int
    delta: dict[tuple[int, str, int], float] = field(default_factory=dict)
    stderr: dict[tuple[int, str, int], float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    level: dict[tuple[str, int], float] = field(default_factory=dict)
    level_stderr: dict[tuple[str, int], float] = field(default_factory=dict)

    def loss(self, layer: int, path: str, bits: int) -> float:
        return 0.0 if bits == 16 else self.delta[(layer, path, bits)]

    def predicted_loss(self, plan: Plan) -> float:
        """Additive prediction of the loss increase of a whole plan."""
        return sum(self.loss(layer, path, bits) for layer, path, bits in plan.items())

    def monotone(self) -> SensitivityTable:
        """Copy in which fewer bits never cost less than more bits.

        Measured differences of nearly lossless settings are noisy and can come
        out slightly negative or out of order; the allocators need a loss that
        is non-negative and non-decreasing as bits are removed.
        """
        out = self._copy()
        for layer in range(self.num_layers):
            for path in PATHS:
                running = 0.0
                for bits in (8, 4, 2):
                    running = max(running, self.delta[(layer, path, bits)], 0.0)
                    out.delta[(layer, path, bits)] = running
        return out

    def _copy(self) -> SensitivityTable:
        return SensitivityTable(self.num_layers, dict(self.delta), dict(self.stderr), dict(self.meta),
                                dict(self.level), dict(self.level_stderr))

    def pooled(self, significance: float | None = 0.01, share_profile: bool = False) -> SensitivityTable:
        """The estimates the allocators use (see the module docstring).

        For every path and width, with the measured entries ``x_l`` and their
        standard errors ``s_l`` over the layers ``l``:

        1. fit the random-effects model ``x_l = mu + u_l + e_l`` with
           ``Var u_l = tau^2`` and ``Var e_l = s_l^2`` (:func:`random_effects`).
           ``tau^2`` is taken as zero unless the layers differ significantly
           (Cochran's test at the level ``significance``; ``None`` switches the
           test off): a group whose differences are not established is pooled
           completely.
           Entries more than ``LIMIT`` standard deviations
           ``sqrt(s_l^2 + tau^2)`` above ``mu`` are set apart and the model is
           fitted again without them, until none is left: the normal model has
           no place for a single layer far from all others, and with it such a
           layer would either be pulled into the group or, if it was measured
           precisely, keep the others from being pooled;
        2. shrink every entry of the fit towards the mean,
           ``mu + tau^2 / (tau^2 + s_l^2) * (x_l - mu)``; the entries set apart
           stay as measured;
        3. if the level of the group was measured, move the group so that its
           mean is ``max(level, 0) / L``: the level is one measurement of the
           whole group and carries one error where the sum of the entries
           carries ``L``.

        Finally the estimates are made non-negative and non-decreasing as bits
        are removed.  ``meta["groups"]`` records ``mu``, ``tau`` and the level
        of every group.  Entries without a standard error are taken as exact.

        ``share_profile`` (needs the levels) uses the entries of the lowest
        width only.  Their estimates, formed as above, give every layer its
        share of the loss of a path, and the levels of the other widths are
        distributed over the layers in those shares.  The reasoning: while the
        quantisation error is small, the loss a layer adds is its curvature
        times the error variance, so widths differ by a factor that is common
        to all layers; and the lowest width is where the entries are large
        enough to be measured.
        """
        out = self._copy()
        L = self.num_layers
        groups = {}
        for path in PATHS:
            for bits in (8, 4, 2):
                keys = [(layer, path, bits) for layer in range(L)]
                x = [self.delta[k] for k in keys]
                var = []
                for k in keys:
                    se = self.stderr.get(k, 0.0)
                    var.append(0.0 if se is None or math.isnan(se) else se * se)
                apart: set[int] = set()  # layers that are not described by the group
                while True:
                    inside = [i for i in range(L) if i not in apart]
                    mu, tau2 = random_effects([x[i] for i in inside], [var[i] for i in inside], significance)
                    # Only above the mean: a layer cannot cost less than nothing, and an
                    # entry far below its group is an error of measurement to be pooled.
                    far = {i for i in inside
                           if var[i] > 0.0 and x[i] - mu > LIMIT * math.sqrt(var[i] + tau2)}
                    if not far or len(apart) + len(far) > L // 2:  # (a "group" must stay a majority)
                        break
                    apart |= far
                # Weight of the entry itself; an entry without error is trusted completely.
                keep = [1.0 if (v == 0.0 or i in apart) else tau2 / (tau2 + v) for i, v in enumerate(var)]
                estimate = [xi if b == 1.0 else mu + b * (xi - mu) for xi, b in zip(x, keep)]
                level = self.level.get((path, bits))
                if level is not None:
                    shift = max(level, 0.0) / L - sum(estimate) / L
                    estimate = [e + shift for e in estimate]
                for k, e in zip(keys, estimate):
                    out.delta[k] = e
                groups[f"{path}{bits}"] = {"mean": mu, "tau": math.sqrt(tau2), "level": level,
                                           "sum_of_entries": sum(x), "apart": sorted(apart)}
        if share_profile and self.level:
            low = 2  # the lowest width
            for path in PATHS:
                shares = [max(out.delta[(layer, path, low)], 0.0) for layer in range(L)]
                total = sum(shares)
                shares = [v / total for v in shares] if total > 0.0 else [1.0 / L] * L
                for bits in (8, 4):
                    for layer in range(L):
                        out.delta[(layer, path, bits)] = max(self.level[(path, bits)], 0.0) * shares[layer]
        out = out.monotone()
        out.meta["estimator"] = "pooled"
        out.meta["significance"] = significance
        out.meta["share_profile"] = bool(share_profile and self.level)
        out.meta["groups"] = groups
        return out

    def conservative(self, z: float = 2.0) -> SensitivityTable:
        """Upper confidence bound ``max(delta, 0) + z * stderr``, made monotone in the bits.

        An alternative to :meth:`pooled` that treats every entry on its own
        (``estimator="ucb"`` of the allocators; kept as an ablation).  Many
        entries, the 8-bit ones in particular, are indistinguishable from zero;
        with raw means such an item would be lowered "for free" all the way
        down as soon as its noisy 2-bit estimate happened to be non-positive.
        Charging every entry its uncertainty makes a demotion that was not
        shown to be harmless cost something.  It does not remove the selection
        effect: of many equally uncertain entries the allocator still prefers
        those whose errors were negative.
        """
        out = self._copy()
        for layer in range(self.num_layers):
            for path in PATHS:
                running = 0.0
                for bits in (8, 4, 2):
                    key = (layer, path, bits)
                    se = self.stderr.get(key, 0.0)
                    se = 0.0 if math.isnan(se) else se  # NaN (single sample) counts as 0
                    running = max(running, max(self.delta[key], 0.0) + z * se)
                    out.delta[key] = running
        out.meta["conservative_z"] = z
        return out

    def save(self, path: str | Path) -> None:
        rows = [
            {"layer": l, "path": p, "bits": b, "delta": d, "stderr": self.stderr.get((l, p, b))}
            for (l, p, b), d in sorted(self.delta.items())
        ]
        levels = [
            {"path": p, "bits": b, "delta": d, "stderr": self.level_stderr.get((p, b))}
            for (p, b), d in sorted(self.level.items())
        ]
        # Written under a temporary name and renamed: a second job of the same
        # pipeline may start reading the table the moment the file exists.
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps({"num_layers": self.num_layers, "meta": self.meta, "levels": levels, "rows": rows},
                       indent=1)
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> SensitivityTable:
        raw = json.loads(Path(path).read_text())
        table = cls(raw["num_layers"], meta=raw.get("meta", {}))
        for row in raw["rows"]:
            key = (row["layer"], row["path"], row["bits"])
            table.delta[key] = row["delta"]
            if row.get("stderr") is not None:
                table.stderr[key] = row["stderr"]
        for row in raw.get("levels", []):
            table.level[(row["path"], row["bits"])] = row["delta"]
            if row.get("stderr") is not None:
                table.level_stderr[(row["path"], row["bits"])] = row["stderr"]
        return table


def random_effects(x: Sequence[float], var: Sequence[float], level: float | None = None) -> tuple[float, float]:
    """Mean ``mu`` and between-item variance ``tau^2`` of noisy measurements.

    Model: ``x_i = mu + u_i + e_i`` with ``Var u_i = tau^2`` (real differences
    between the items) and known ``Var e_i = var_i`` (measurement error).
    ``tau^2`` is the moment estimate of DerSimonian and Laird (1986): with the
    weights ``w_i = 1 / var_i`` and the weighted mean ``m``, the statistic
    ``Q = sum w_i (x_i - m)^2`` has the expectation ``n - 1`` when the items do
    not differ, and ``tau^2 = max(0, (Q - (n - 1)) / (sum w - sum w^2 / sum w))``.
    ``mu`` is the mean with the weights ``1 / (var_i + tau^2)``.

    With ``level`` (a significance level, e.g. 0.01) the items are first tested
    for any difference at all: under "no difference" ``Q`` is chi-square
    distributed with ``n - 1`` degrees of freedom (Cochran's test), and unless
    ``Q`` exceeds the upper ``level`` quantile, ``tau^2`` is zero.  The moment
    estimate alone is positive in almost half of all groups of identical items.

    Items without error information (``var_i == 0``) make the model
    meaningless; then the plain mean and the plain variance are returned.
    """
    n = len(x)
    if n < 2 or min(var) <= 0.0:
        mean = sum(x) / n
        return mean, (sum((xi - mean) ** 2 for xi in x) / (n - 1) if n > 1 else 0.0)
    w = [1.0 / v for v in var]
    sw = sum(w)
    m = sum(wi * xi for wi, xi in zip(w, x)) / sw
    q = sum(wi * (xi - m) ** 2 for wi, xi in zip(w, x))
    tau2 = max(0.0, (q - (n - 1)) / (sw - sum(wi * wi for wi in w) / sw))
    if level is not None and q <= chi_square_quantile(n - 1, level):
        tau2 = 0.0
    w = [1.0 / (v + tau2) for v in var]
    return sum(wi * xi for wi, xi in zip(w, x)) / sum(w), tau2


def chi_square_quantile(df: int, upper: float) -> float:
    """The value a chi-square variable with ``df`` degrees of freedom exceeds with probability ``upper``.

    Wilson-Hilferty approximation (the cube root of a chi-square variable is
    nearly normal); within 0.3% of the exact quantile for ``df >= 5``.  The
    normal quantile is computed from the standard library.
    """
    z = statistics.NormalDist().inv_cdf(1.0 - upper)
    a = 2.0 / (9.0 * df)
    return df * (1.0 - a + z * math.sqrt(a)) ** 3


#: How the allocators turn a measured table into the numbers they optimise.
ESTIMATORS = ("profile", "pooled", "ucb", "raw")

#: Pooling sets an entry apart from its group when it is more than this many
#: standard deviations (measurement error and spread of the group) above the mean.
LIMIT = 3.0


def allocation_table(table: SensitivityTable, estimator: str = "profile") -> SensitivityTable:
    """The table an allocator works with.

    ``"profile"`` pooled estimates of the 2-bit entries give every layer its
                  share of a path's loss, and the levels of the other widths
                  are distributed in those shares
                  (:meth:`SensitivityTable.pooled` with ``share_profile``; the
                  method of this project.  A table without levels is read as
                  with ``"pooled"``);
    ``"pooled"``  every width pooled on its own (:meth:`SensitivityTable.pooled`;
                  needs the single-item entries of all widths; ablation);
    ``"ucb"``     every entry on its own, charged two standard errors
                  (:meth:`SensitivityTable.conservative`; ablation);
    ``"raw"``     the measured means, made monotone (for tables without errors).
    """
    if estimator == "pooled":
        return table.pooled()
    if estimator == "profile":
        return table.pooled(share_profile=True)
    if estimator == "ucb":
        return table.conservative(2.0)
    if estimator == "raw":
        return table.monotone()
    raise ValueError(f"unknown estimator {estimator!r}; expected one of {ESTIMATORS}")


# ----------------------------------------------------------------------
# Static allocation: exact dynamic programme
# ----------------------------------------------------------------------
def optimal_static_plan(
    table: SensitivityTable,
    geometry: CacheGeometry,
    budget_bytes_per_token: float,
    allowed_bits: Sequence[int] = BITS,
    quantum: int = 2,
    estimator: str = "profile",
) -> Plan:
    """Plan with the smallest predicted loss whose size is within the budget.

    Multiple-choice knapsack: every item picks exactly one bit width.  Sizes
    are integers (bytes); ``quantum`` is a common divisor used to shrink the
    table of the dynamic programme (all sizes of the nested codecs are even).

    ``estimator`` selects how the measured table becomes the loss that is
    minimised (:func:`allocation_table`).

    Raises ``ValueError`` if even the smallest plan exceeds the budget.
    """
    table = allocation_table(table, estimator)
    items = [(layer, path) for layer in range(table.num_layers) for path in PATHS]
    choices = []
    for layer, path in items:
        opts = []
        for bits in allowed_bits:
            size = geometry.token_bytes(path, bits)
            if size % quantum:
                raise ValueError(f"size {size} is not a multiple of the quantum {quantum}")
            opts.append((size // quantum, table.loss(layer, path, bits), bits))
        choices.append(opts)
    capacity = int(budget_bytes_per_token // quantum)
    if sum(min(o[0] for o in opts) for opts in choices) > capacity:
        raise ValueError("budget is below the size of the smallest plan")
    capacity = min(capacity, sum(max(o[0] for o in opts) for opts in choices))

    inf = float("inf")
    best = [0.0] + [inf] * capacity  # best[w]: minimal loss with total size exactly w
    picks: list[list[int]] = []
    for opts in choices:
        nxt = [inf] * (capacity + 1)
        pick = [-1] * (capacity + 1)
        for w in range(capacity + 1):
            base = best[w]
            if base == inf:
                continue
            for k, (size, loss, _) in enumerate(opts):
                v = w + size
                if v <= capacity and base + loss < nxt[v]:
                    nxt[v] = base + loss
                    pick[v] = k
        best = nxt
        picks.append(pick)
    w = min(range(capacity + 1), key=lambda i: (best[i], i))
    plan = Plan.uniform(table.num_layers)
    for (layer, path), opts, pick in zip(reversed(items), reversed(choices), reversed(picks)):
        k = pick[w]
        plan = plan.with_bits(layer, path, opts[k][2])
        w -= opts[k][0]
    return plan


# ----------------------------------------------------------------------
# Online allocation: the demotion ladder
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Step:
    """One rung of the ladder: lower one item from ``from_bits`` to ``to_bits``."""

    layer: int
    path: str
    from_bits: int
    to_bits: int
    dloss: float  # predicted loss increase of this step (nats per token)
    dbytes: int  # bytes per token saved by this step

    @property
    def slope(self) -> float:
        return self.dloss / self.dbytes


def _hull_steps(points: list[tuple[int, float, int]]) -> list[tuple[int, int, float, int]]:
    """Lower convex hull of one item's (size, loss, bits) points, as demotion steps.

    Returns ``(from_bits, to_bits, dloss, dbytes)`` in order of decreasing size.
    A bit width that is not on the hull (it saves little memory for the loss it
    adds compared with skipping straight to the next width) is jumped over.
    """
    points = sorted(points, reverse=True)  # largest size (16 bit) first
    hull = [points[0]]
    for pt in points[1:]:
        while len(hull) >= 2:
            (s0, l0, _), (s1, l1, _) = hull[-2], hull[-1]
            # Slope from hull[-2] to hull[-1] must be smaller than to the new point.
            if (l1 - l0) * (s0 - pt[0]) >= (pt[1] - l0) * (s0 - s1):
                hull.pop()
            else:
                break
        hull.append(pt)
    return [
        (a[2], b[2], b[1] - a[1], a[0] - b[0]) for a, b in itertools.pairwise(hull)
    ]


def demotion_ladder(
    table: SensitivityTable,
    geometry: CacheGeometry,
    allowed_bits: Sequence[int] = BITS,
    min_bits: dict[str, int] | None = None,
    estimator: str = "profile",
) -> list[Step]:
    """All demotion steps of all items, cheapest (loss per byte) first.

    Within an item the steps keep their natural order (16 -> 8 before 8 -> 4)
    because the item's size/loss curve is replaced by its lower convex hull,
    on which slopes increase.  ``min_bits`` optionally stops the ladder of a
    path at a floor, e.g. ``{"r": 4}`` never stores RoPE keys with 2 bits.
    ``estimator`` as in :func:`optimal_static_plan`.

    Steps of equal cost per byte keep the order in which they are generated
    (layer by layer, content before RoPE key), so a group of entries that the
    estimator has made equal is lowered from the first layer to the last.
    """
    table = allocation_table(table, estimator)
    min_bits = min_bits or {}
    steps: list[Step] = []
    for layer in range(table.num_layers):
        for path in PATHS:
            floor = min_bits.get(path, min(allowed_bits))
            pts = [
                (geometry.token_bytes(path, b), table.loss(layer, path, b), b)
                for b in allowed_bits
                if b >= floor
            ]
            for from_bits, to_bits, dloss, dbytes in _hull_steps(pts):
                steps.append(Step(layer, path, from_bits, to_bits, dloss, dbytes))
    # Stable sort: ties keep the within-item order established above.
    steps.sort(key=lambda s: s.slope)
    return steps


def plan_after(ladder: Sequence[Step], num_layers: int, k: int) -> Plan:
    """The plan reached after the first ``k`` rungs of ``ladder``."""
    plan = Plan.uniform(num_layers)
    for step in ladder[:k]:
        plan = plan.with_bits(step.layer, step.path, step.to_bits)
    return plan


def ladder_profile(
    ladder: Sequence[Step], num_layers: int, geometry: CacheGeometry
) -> list[tuple[int, int, float]]:
    """``(k, bytes_per_token, predicted_loss)`` for ``k = 0 .. len(ladder)``."""
    size = Plan.uniform(num_layers).bytes_per_token(geometry)
    loss = 0.0
    out = [(0, size, 0.0)]
    for k, step in enumerate(ladder, start=1):
        size -= step.dbytes
        loss += step.dloss
        out.append((k, size, loss))
    return out


def uniform_ladder(num_layers: int, geometry: CacheGeometry, joint_paths: bool = False) -> list[Step]:
    """Ladder that ignores sensitivity: every layer is lowered together.

    Ablation baseline for the calibrated ladder.  The order is content
    16 -> 8, RoPE 16 -> 8, content 8 -> 4, RoPE 8 -> 4, content 4 -> 2,
    RoPE 4 -> 2, each applied layer by layer from the first to the last layer.
    With ``joint_paths`` the two paths of a layer are always lowered in the same
    rung pair, i.e. the RoPE key gets no separate budget.
    """
    steps = []
    for hi, lo in ((16, 8), (8, 4), (4, 2)):
        order = ("c", "r")
        if joint_paths:
            for layer in range(num_layers):
                for path in order:
                    d = geometry.token_bytes(path, hi) - geometry.token_bytes(path, lo)
                    steps.append(Step(layer, path, hi, lo, 0.0, d))
        else:
            for path in order:
                for layer in range(num_layers):
                    d = geometry.token_bytes(path, hi) - geometry.token_bytes(path, lo)
                    steps.append(Step(layer, path, hi, lo, 0.0, d))
    return steps

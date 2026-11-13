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
    loss (nats per token) when *only that item* is stored at that width; filled
    by :mod:`mlakv.calib.sensitivity`.

The allocators assume that the loss increases of different items add up.  That
is a first-order approximation; :func:`mlakv.calib.sensitivity.check_additivity`
measures how well it holds, and the report states the result.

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

import json
import math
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
    """

    num_layers: int
    delta: dict[tuple[int, str, int], float] = field(default_factory=dict)
    stderr: dict[tuple[int, str, int], float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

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
        out = SensitivityTable(self.num_layers, {}, dict(self.stderr), dict(self.meta))
        for layer in range(self.num_layers):
            for path in PATHS:
                running = 0.0
                for bits in (8, 4, 2):
                    running = max(running, self.delta[(layer, path, bits)], 0.0)
                    out.delta[(layer, path, bits)] = running
        return out

    def conservative(self, z: float = 2.0) -> SensitivityTable:
        """Upper confidence bound ``max(delta, 0) + z * stderr``, made monotone in the bits.

        The allocators use this table instead of the raw means.  Many entries,
        the 8-bit ones in particular, are indistinguishable from zero; with raw
        means such an item would be lowered "for free" all the way down as soon
        as its noisy 2-bit estimate happened to be non-positive.  Charging every
        entry its uncertainty makes a demotion that was not shown to be harmless
        cost something, and it orders equally uncertain steps by the bytes they
        save.  Reported loss predictions still use the raw means.
        """
        out = SensitivityTable(self.num_layers, {}, dict(self.stderr), dict(self.meta))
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
        # Written under a temporary name and renamed: a second job of the same
        # pipeline may start reading the table the moment the file exists.
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps({"num_layers": self.num_layers, "meta": self.meta, "rows": rows}, indent=1)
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
        return table


# ----------------------------------------------------------------------
# Static allocation: exact dynamic programme
# ----------------------------------------------------------------------
def optimal_static_plan(
    table: SensitivityTable,
    geometry: CacheGeometry,
    budget_bytes_per_token: float,
    allowed_bits: Sequence[int] = BITS,
    quantum: int = 2,
    z: float = 0.0,
) -> Plan:
    """Plan with the smallest predicted loss whose size is within the budget.

    Multiple-choice knapsack: every item picks exactly one bit width.  Sizes
    are integers (bytes); ``quantum`` is a common divisor used to shrink the
    table of the dynamic programme (all sizes of the nested codecs are even).

    ``z`` selects the table the loss is taken from: 0 uses the measured means,
    a positive value their upper confidence bounds (:meth:`SensitivityTable.conservative`).

    Raises ``ValueError`` if even the smallest plan exceeds the budget.
    """
    table = table.conservative(z) if z > 0 else table.monotone()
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
        (a[2], b[2], b[1] - a[1], a[0] - b[0]) for a, b in zip(hull, hull[1:])
    ]


def demotion_ladder(
    table: SensitivityTable,
    geometry: CacheGeometry,
    allowed_bits: Sequence[int] = BITS,
    min_bits: dict[str, int] | None = None,
    z: float = 0.0,
) -> list[Step]:
    """All demotion steps of all items, cheapest (loss per byte) first.

    Within an item the steps keep their natural order (16 -> 8 before 8 -> 4)
    because the item's size/loss curve is replaced by its lower convex hull,
    on which slopes increase.  ``min_bits`` optionally stops the ladder of a
    path at a floor, e.g. ``{"r": 4}`` never stores RoPE keys with 2 bits.
    ``z`` as in :func:`optimal_static_plan`.
    """
    table = table.conservative(z) if z > 0 else table.monotone()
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

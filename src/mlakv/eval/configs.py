"""Named cache configurations that the experiments compare.

Every configuration answers two questions: *what does a query read*
(a per-layer read specification for the simulated forward, or a storage rule
for generation) and *how many bytes does a cached token cost*.

Families
--------
``bf16``
    Exact latent cache.  Reference for quality, memory and latency.

``C<c>R<r>``  (ours, uniform)
    Nested integer codes with the same bit widths in every layer, page-window
    protection.  ``C8R16`` occupies the same bytes as an FP8-content /
    bfloat16-RoPE cache.

``null-read``
    The exact cache read through the path of a quantised one (two versions of
    every token with the same values).  Nothing is quantised; the row shows
    how far the loss moves when only the order of the float32 sums changes,
    i.e. the resolution of every other row.

``opt@<name>`` / ``ladder@<name>``  (ours, layer-wise)
    Static dynamic-programming optimum, respectively the demotion-ladder plan,
    at the byte budget of the uniform configuration ``<name>``; they need a
    sensitivity table.  ``ladder@f<nn>`` is the ladder plan at ``nn`` per cent
    of the bytes of the exact cache (budgets between the uniform ones).

``flat-ladder@...`` / ``joint-ladder@...`` / ``nopool-ladder@...``  (ablations)
    The ladder without sensitivities (all layers of a path together), the same
    with both paths of a layer always lowered together, and the calibrated
    ladder built from the single-item entries one by one (each charged two
    standard errors) instead of the estimates of the project.

``snapmla``  (baseline)
    The cache format of SnapMLA: content latent as per-token scaled FP8
    (E4M3), RoPE key in bfloat16, every token quantised on insertion.  Only the
    *format* is reproduced; SnapMLA's Hopper kernels are not part of this.

``quantmla-rtn-C4R4`` / ``-C2R4`` (+ ``-noprotect``)  (baseline)
    The quantiser and protection policy of QuantMLA (per-token asymmetric
    affine round-to-nearest, group size 64, four sink tokens and the 128 most
    recent tokens exact).  QuantMLA's *learned transformations* are not
    included (its code is unreleased); the paper's own "RTN" rows are the
    corresponding numbers.

``quarot-C4R4`` / ``-C2R4`` (+ ``-noprotect``)  (baseline)
    The QuaRot adaptation that QuantMLA compares with (its Appendix D.2): the
    same quantiser and protection policy, applied to the content latent after a
    fixed Hadamard rotation of its normalised form (before the gain of the
    RMSNorm, where the rotation can be fused into the weights offline) and to
    the RoPE key after a fixed Hadamard rotation of the rotated key.  Needs
    the gains of the model (``gains``).  QuantMLA uses the plain Hadamard
    matrix; ours carries random signs, which changes nothing in distribution.

The baselines are defined on the latents of the reference model.  When the
model caches its latents in another basis (:mod:`mlakv.model.basis`) their
codecs are applied in the reference basis all the same
(:class:`~mlakv.quant.codecs.InBasis`), so a baseline row means the same thing
with and without a basis.  ``quantmla-rtn-*-ourbasis`` are additional rows in
which QuantMLA's quantiser is applied to the transformed latents: its codec
with our preprocessing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from mlakv.calib.sensitivity import read_spec_for_plan
from mlakv.eval.generate import PlanRule, StorageRule, TokenWindowRule
from mlakv.model.basis import hadamard_rotation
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
from mlakv.quant.codecs import BF16, FP8, AffineInt, InBasis
from mlakv.quant.readspec import StaticReadSpec, null_read_spec

UNIFORM = [(8, 16), (8, 8), (4, 8), (4, 4), (2, 8), (2, 4), (2, 2)]

#: Budgets between the uniform configurations at which the ladders are also
#: evaluated, in per cent of the bytes of the exact cache.
BETWEEN = (40, 33, 22, 19, 16)


@dataclass
class CacheConfig:
    name: str
    family: str  # "exact", "uniform", "layerwise", "baseline", "ablation"
    bytes_per_token: float  # steady-state bytes of a token outside any protected region
    read_spec: list | None  # for the simulated forward (None = exact)
    make_rule: Callable[[object], StorageRule]  # cache -> storage rule for generation
    plan: Plan | None = None  # set for nested-plan configurations


def _plan_config(
    name: str, family: str, plan: Plan, geometry: CacheGeometry, recent_pages: int,
    sink_pages: int, page_size: int,
) -> CacheConfig:
    spec = read_spec_for_plan(
        plan, geometry, recent_pages=recent_pages, sink_pages=sink_pages, page_size=page_size
    )
    return CacheConfig(
        name=name, family=family, bytes_per_token=plan.bytes_per_token(geometry),
        read_spec=None if all(s is None for s in spec) else spec,
        make_rule=lambda cache: PlanRule(cache, plan, geometry, recent_pages, sink_pages),
        plan=plan,
    )


def _token_config(
    name: str, num_layers: int, content, rope, window: int, sink: int, d_c: int, d_r: int,
    bases: Sequence | None = None,
) -> CacheConfig:
    """A baseline with token-granular protection.

    ``content`` and ``rope`` are one codec for all layers or a list with one
    codec per layer; either way they are defined on the reference latents.
    """
    per_layer = lambda codec: list(codec) if isinstance(codec, (list, tuple)) else [codec] * num_layers
    contents, ropes = per_layer(content), per_layer(rope)
    content, rope = contents[0], ropes[0]  # for the byte accounting
    for i, basis in enumerate(bases or ()):
        if basis.content is not None:
            contents[i] = InBasis.undoing(contents[i], basis.content, basis.content_inv)
        if basis.rope is not None:
            ropes[i] = InBasis.undoing(ropes[i], basis.rope, basis.rope_inv)
    spec = [StaticReadSpec(content=contents[i], rope=ropes[i], window=window, sink=sink)
            for i in range(num_layers)]
    return CacheConfig(
        name=name, family="baseline",
        bytes_per_token=num_layers * (content.bytes_per_token(d_c) + rope.bytes_per_token(d_r)),
        read_spec=spec,
        make_rule=lambda cache: TokenWindowRule(contents, ropes, window=window, sink=sink),
    )


def ladder_plan_for_budget(ladder, num_layers: int, geometry: CacheGeometry, budget: float) -> Plan:
    """First plan on the ladder whose size is within ``budget`` bytes per token."""
    for k, size, _ in ladder_profile(ladder, num_layers, geometry):
        if size <= budget:
            return plan_after(ladder, num_layers, k)
    raise ValueError("budget below the end of the ladder")


def build_configs(
    num_layers: int,
    geometry: CacheGeometry,
    table: SensitivityTable | None = None,
    *,
    recent_pages: int = 2,
    sink_pages: int = 1,
    page_size: int = 64,
    names: Sequence[str] | None = None,
    estimator: str = "profile",
    bases: Sequence | None = None,
    gains: Sequence[torch.Tensor] | None = None,
    seed: int = 0,
) -> dict[str, CacheConfig]:
    """All configurations (or those listed in ``names``), keyed by name.

    ``bases`` is the latent basis of the model the configurations are for
    (``model.latent_basis``); it only matters for the baselines, see the module
    docstring.  ``gains`` are the weights of the RMSNorm that produces the
    content latent in every layer; with them the ``quarot-*`` baselines are
    added (``seed`` selects their rotations).

    ``recent_pages`` / ``sink_pages`` define the protected window of our cache
    (default: the page being written, the two pages before it and the first
    page of the sequence stay exact).  ``estimator`` selects how the layer-wise
    plans read the sensitivity table (:func:`mlakv.policy.plan.allocation_table`).
    """
    d_c, d_r = geometry.d_c, geometry.d_r
    kw = {"geometry": geometry, "recent_pages": recent_pages, "sink_pages": sink_pages, "page_size": page_size}
    configs: dict[str, CacheConfig] = {}

    def add(cfg: CacheConfig) -> None:
        configs[cfg.name] = cfg

    add(_plan_config("bf16", "exact", Plan.uniform(num_layers), **kw))
    exact = configs["bf16"]
    add(CacheConfig(
        name="null-read", family="exact", bytes_per_token=exact.bytes_per_token,
        read_spec=null_read_spec(num_layers, recent_pages=recent_pages, sink_pages=sink_pages,
                                 page_size=page_size),
        make_rule=exact.make_rule, plan=exact.plan,
    ))
    for c, r in UNIFORM:
        add(_plan_config(f"C{c}R{r}", "uniform", Plan.uniform(num_layers, c, r), **kw))
    # Ablations of the protected window on three representative precisions:
    # no window at all (only the page being written is exact), and no sink page.
    for c, r in ((8, 8), (4, 4), (2, 4)):
        plan = Plan.uniform(num_layers, c, r)
        add(_plan_config(f"C{c}R{r}-nowindow", "ablation", plan, **dict(kw, recent_pages=0, sink_pages=0)))
        add(_plan_config(f"C{c}R{r}-nosink", "ablation", plan, **dict(kw, sink_pages=0)))

    # ---- baselines with their own codecs and token-granular protection ----
    add(_token_config("snapmla", num_layers, FP8, BF16, window=1, sink=0, d_c=d_c, d_r=d_r, bases=bases))
    for c, r in ((4, 4), (2, 4)):
        content = AffineInt(f"a{c}", c)
        rope = AffineInt(f"a{r}", r, scale_storage=torch.float32)
        add(_token_config(f"quantmla-rtn-C{c}R{r}", num_layers, content, rope, 128, 4, d_c, d_r, bases))
        add(_token_config(f"quantmla-rtn-C{c}R{r}-noprotect", num_layers, content, rope, 1, 0, d_c, d_r, bases))
        if bases is not None:
            add(_token_config(f"quantmla-rtn-C{c}R{r}-ourbasis", num_layers, content, rope, 128, 4, d_c, d_r))
        if gains is not None:
            rotated = []
            for i, gain in enumerate(gains):
                q = hadamard_rotation(d_c, seed + i)
                g = gain.detach().double().cpu()
                rotated.append(InBasis.applying(content, q @ torch.diag(1.0 / g), torch.diag(g) @ q.T))
            # ... and of the rotated RoPE key (QuantMLA, Appendix D.2, Eq. 43).
            rotated_r = []
            for i in range(num_layers):
                q = hadamard_rotation(d_r, seed + 1000 + i)
                rotated_r.append(InBasis.applying(rope, q, q.T))
            add(_token_config(f"quarot-C{c}R{r}", num_layers, rotated, rotated_r, 128, 4, d_c, d_r, bases))
            add(_token_config(f"quarot-C{c}R{r}-noprotect", num_layers, rotated, rotated_r, 1, 0, d_c, d_r, bases))

    # ---- layer-wise plans at the byte budgets of the uniform configurations ----
    if table is not None:
        ladder = demotion_ladder(table, geometry, estimator=estimator)
        nopool = demotion_ladder(table, geometry, estimator="ucb")
        flat = uniform_ladder(num_layers, geometry)
        joint = uniform_ladder(num_layers, geometry, joint_paths=True)

        def on_ladder(steps, budget):
            return ladder_plan_for_budget(steps, num_layers, geometry, budget)

        for c, r in UNIFORM:
            ref = f"C{c}R{r}"
            budget = configs[ref].bytes_per_token
            add(_plan_config(f"opt@{ref}", "layerwise",
                             optimal_static_plan(table, geometry, budget, estimator=estimator), **kw))
            add(_plan_config(f"ladder@{ref}", "layerwise", on_ladder(ladder, budget), **kw))
            add(_plan_config(f"flat-ladder@{ref}", "ablation", on_ladder(flat, budget), **kw))
            add(_plan_config(f"joint-ladder@{ref}", "ablation", on_ladder(joint, budget), **kw))
            add(_plan_config(f"nopool-ladder@{ref}", "ablation", on_ladder(nopool, budget), **kw))
        for percent in BETWEEN:
            ref, budget = f"f{percent}", percent / 100 * exact.bytes_per_token
            add(_plan_config(f"ladder@{ref}", "layerwise", on_ladder(ladder, budget), **kw))
            add(_plan_config(f"flat-ladder@{ref}", "ablation", on_ladder(flat, budget), **kw))
            add(_plan_config(f"nopool-ladder@{ref}", "ablation", on_ladder(nopool, budget), **kw))
    if names is not None:
        missing = [n for n in names if n not in configs]
        if missing:
            raise KeyError(f"unknown configurations: {missing}")
        configs = {n: configs[n] for n in names}
    return configs

"""Calibration: how much does each (layer, path, bit width) hurt?

The measurement is direct.  For calibration sequences that the evaluation never
sees, run the teacher-forced forward once with an exact cache and once for
every single-item degradation ("content latent of layer 7 at 4 bits, everything
else exact"), and record the change of the next-token loss.  Positions inside
the protected recent window read exact values in both runs, exactly as they
will at serving time, so the number measures what the controller will pay.

Cost.  There are ``2 L`` items and three reduced bit widths each, i.e. ``6 L``
degraded forwards per calibration batch (162 for DeepSeek-V2-Lite).  A
degradation of layer ``l`` cannot change what enters layers ``0..l``, so each
degraded forward resumes from the residual stream that the exact forward
recorded at layer ``l`` and only recomputes layers ``l..L-1``; this halves the
work on average.

The per-token differences of two runs are *paired* (same tokens, same model),
which makes small effects measurable: the standard error reported with every
entry is that of the mean paired difference.

What a degraded run is compared with.  Not the plain exact run, but a *null
read* of the same layer: a run that takes the read path of a quantised cache
with unchanged values (:data:`mlakv.quant.readspec.SAME`).  The model computes
in bfloat16, and any change of the order in which the attention sums are formed
flips rounding decisions that propagate through the network; individual token
losses move by hundredths of a nat although nothing was quantised.  For a given
text the tokens that react are largely the same whatever the perturbation, so
against the plain run all entries of a table share an offset of either sign
(about 1e-4 nats per entry with DeepSeek-V2-Lite, as much as an 8-bit entry
itself).  Against the null read that offset cancels.

Levels.  In addition to the single-item entries the table records, for every
path and width, the loss increase of lowering *all* layers at once, again
against the null read of all layers.  One such run carries the numerical noise
once, the sum of ``L`` single-item entries ``L`` times; the allocators use the
levels to fix the mean of every group of entries
(:meth:`mlakv.policy.plan.SensitivityTable.pooled`).
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence

import torch
import torch.nn.functional as F

from mlakv.model.transformer import MLATransformer
from mlakv.policy.plan import BITS, PATHS, CacheGeometry, Plan, SensitivityTable, allocation_table
from mlakv.quant.readspec import StaticReadSpec, null_read_spec


def read_spec_for_plan(
    plan: Plan,
    geometry: CacheGeometry,
    *,
    recent_pages: int | None = 2,
    sink_pages: int = 0,
    page_size: int = 64,
    window: int = 0,
    sink: int = 0,
) -> list[StaticReadSpec | None]:
    """Per-layer read specifications that realise ``plan`` in the simulated forward.

    The default protection is the engine's page-window rule (the page being
    filled plus ``recent_pages`` full pages are exact).  Passing
    ``recent_pages=None`` selects the token-window rule with ``window``/``sink``.
    Layers whose two paths are both exact get ``None`` (plain exact attention).
    """
    specs: list[StaticReadSpec | None] = []
    for layer in range(plan.num_layers):
        c_bits, r_bits = plan.c_bits[layer], plan.r_bits[layer]
        if c_bits == 16 and r_bits == 16:
            specs.append(None)
            continue
        specs.append(
            StaticReadSpec(
                content=geometry.codec("c", c_bits),
                rope=geometry.codec("r", r_bits),
                recent_pages=recent_pages,
                sink_pages=sink_pages,
                page_size=page_size,
                window=window,
                sink=sink,
            )
        )
    return specs


@torch.no_grad()
def token_nll(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Next-token negative log-likelihood ``[B, T-1]`` in float64 (nats)."""
    logp = F.log_softmax(logits[:, :-1].double(), dim=-1)
    return -logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def _mean_and_stderr(diff: torch.Tensor) -> tuple[float, float]:
    n = diff.numel()
    mean = diff.mean().item()
    stderr = diff.std(unbiased=True).item() / math.sqrt(n) if n > 1 else float("nan")
    return mean, stderr


@torch.no_grad()
def measure_sensitivity(
    model: MLATransformer,
    batches: Iterable[torch.Tensor],
    geometry: CacheGeometry,
    *,
    bits: Sequence[int] = (8, 4, 2),
    recent_pages: int = 2,
    sink_pages: int = 0,
    page_size: int = 64,
    skip_first: int = 0,
    query_block: int = 512,
    progress: bool = False,
) -> SensitivityTable:
    """Fill a :class:`SensitivityTable` from calibration token batches.

    Args:
        batches: token tensors ``[B, T]``; all sequences of a batch have the
            same length (no padding).
        bits: reduced bit widths to measure for both paths.
        skip_first: ignore the loss of the first ``skip_first`` positions.  With
            page-window protection the first ``(recent_pages + 1) * page_size``
            positions read only exact pages and would dilute the averages;
            pass that number to measure the loss of affected positions only.
    """
    L = model.config.num_hidden_layers
    protection = {"recent_pages": recent_pages, "sink_pages": sink_pages, "page_size": page_size}
    diffs: dict[tuple[int, str, int], list[torch.Tensor]] = {}
    levels: dict[tuple[str, int], list[torch.Tensor]] = {}
    nulls: dict[int | str, list[torch.Tensor]] = {}  # null read against the plain exact run
    tokens = 0

    def losses(batch, spec, resume=None):
        logits = model(batch, read_spec=spec, query_block=query_block, resume=resume)
        return token_nll(logits, batch)[:, skip_first:].flatten().cpu()

    for batch in batches:
        batch = batch.to(model.device)
        inputs: list[torch.Tensor] = []
        base = token_nll(model(batch, query_block=query_block, layer_inputs=inputs), batch)
        base = base[:, skip_first:].flatten().cpu()
        tokens += base.numel()
        # Levels: one path at one width in all layers, against the null read of all layers.
        null = losses(batch, null_read_spec(L, **protection))
        nulls.setdefault("all", []).append(null - base)
        for path in PATHS:
            for b in bits:
                plan = Plan.uniform(L, b if path == "c" else 16, b if path == "r" else 16)
                spec = read_spec_for_plan(plan, geometry, **protection)
                levels.setdefault((path, b), []).append(losses(batch, spec) - null)
        # Entries: one item at one width, against the null read of its layer.
        for layer in range(L):
            resume = (layer, inputs[layer])
            null = losses(batch, null_read_spec(L, [layer], **protection), resume)
            nulls.setdefault(layer, []).append(null - base)
            for path in PATHS:
                for b in bits:
                    plan = Plan.uniform(L).with_bits(layer, path, b)
                    spec = read_spec_for_plan(plan, geometry, **protection)
                    diffs.setdefault((layer, path, b), []).append(losses(batch, spec, resume) - null)
            if progress:
                print(f"  calibrated layer {layer + 1}/{L}", flush=True)
        del inputs
    table = SensitivityTable(L)
    for key, parts in diffs.items():
        table.delta[key], table.stderr[key] = _mean_and_stderr(torch.cat(parts))
    for key, parts in levels.items():
        table.level[key], table.level_stderr[key] = _mean_and_stderr(torch.cat(parts))
    table.meta = {
        "tokens": tokens,
        "bits": list(bits),
        "recent_pages": recent_pages,
        "sink_pages": sink_pages,
        "page_size": page_size,
        "skip_first": skip_first,
        "content_group": geometry.content_group,
        "reference": "null read",
        # What the null read itself does to the loss of the plain exact run:
        # [mean, standard error] for all layers at once and for every single layer.
        "null_read": {
            "all": list(_mean_and_stderr(torch.cat(nulls["all"]))),
            "layers": [list(_mean_and_stderr(torch.cat(nulls[layer]))) for layer in range(L)],
        },
    }
    return table


@torch.no_grad()
def plan_loss(
    model: MLATransformer,
    batches: Iterable[torch.Tensor],
    plan: Plan,
    geometry: CacheGeometry,
    *,
    recent_pages: int = 2,
    sink_pages: int = 0,
    page_size: int = 64,
    skip_first: int = 0,
    query_block: int = 512,
    reference: Sequence[torch.Tensor] | None = None,
) -> tuple[float, float, float]:
    """Measured ``(loss increase, its standard error, reference loss)`` of a whole plan.

    The reference is the plain exact run, or the per-token losses passed as
    ``reference`` (one flat tensor per batch, e.g. from :func:`reference_losses`).
    """
    spec = read_spec_for_plan(
        plan, geometry, recent_pages=recent_pages, sink_pages=sink_pages, page_size=page_size
    )
    diffs, bases = [], []
    for i, batch in enumerate(batches):
        batch = batch.to(model.device)
        if reference is None:
            base = token_nll(model(batch, query_block=query_block), batch)[:, skip_first:].flatten().cpu()
        else:
            base = reference[i]
        got = token_nll(model(batch, read_spec=spec, query_block=query_block), batch)[:, skip_first:]
        diffs.append(got.flatten().cpu() - base)
        bases.append(base)
    mean, stderr = _mean_and_stderr(torch.cat(diffs))
    return mean, stderr, torch.cat(bases).mean().item()


@torch.no_grad()
def reference_losses(
    model: MLATransformer,
    batches: Iterable[torch.Tensor],
    *,
    null_read: bool = True,
    recent_pages: int = 2,
    sink_pages: int = 0,
    page_size: int = 64,
    skip_first: int = 0,
    query_block: int = 512,
) -> list[torch.Tensor]:
    """Per-token losses of the run that measurements are compared with, one flat tensor per batch.

    With ``null_read`` it is the null read of all layers (see the module
    docstring), otherwise the plain exact run.
    """
    spec = None
    if null_read:
        spec = null_read_spec(model.config.num_hidden_layers, recent_pages=recent_pages,
                              sink_pages=sink_pages, page_size=page_size)
    out = []
    for batch in batches:
        batch = batch.to(model.device)
        logits = model(batch, read_spec=spec, query_block=query_block)
        out.append(token_nll(logits, batch)[:, skip_first:].flatten().cpu())
    return out


def random_plans(num_layers: int, count: int, seed: int = 0, bits: Sequence[int] = BITS) -> list[Plan]:
    """Random mixed plans for the additivity check (every item drawn independently)."""
    rng = random.Random(seed)
    return [
        Plan(
            tuple(rng.choice(bits) for _ in range(num_layers)),
            tuple(rng.choice(bits) for _ in range(num_layers)),
        )
        for _ in range(count)
    ]


def check_additivity(
    model: MLATransformer,
    batches: Sequence[torch.Tensor],
    table: SensitivityTable,
    geometry: CacheGeometry,
    plans: Sequence[Plan],
    *,
    estimator: str = "profile",
    **kwargs,
) -> list[dict]:
    """Compare the additive prediction with the measured loss increase of mixed plans.

    Returns one row per plan with ``predicted`` (sum of the estimates the
    allocators use under ``estimator``), ``predicted_raw`` (sum of the
    single-item measurements), ``measured`` and ``stderr``.  Like the entries of
    the table, the measured increase is taken against the null read of all
    layers.  The allocators are only as good as this agreement, so the rows are
    part of the published results.
    """
    reference = reference_losses(model, batches, **kwargs)
    pooled = allocation_table(table, estimator)
    rows = []
    for plan in plans:
        measured, stderr, _ = plan_loss(model, batches, plan, geometry, reference=reference, **kwargs)
        rows.append(
            {
                "plan": plan.label(),
                "bytes_per_token": plan.bytes_per_token(geometry),
                "predicted": pooled.predicted_loss(plan),
                "predicted_raw": table.predicted_loss(plan),
                "measured": measured,
                "stderr": stderr,
            }
        )
    return rows

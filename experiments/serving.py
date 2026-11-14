"""Serving under a fluctuating memory budget: latency and quality of precision policies.

Every policy serves the *same* generated request stream under the *same*
budget trace on the real model and the GPU arena cache.  Requests are prompts
cut from WikiText-103 test text followed by their true continuation, which is
fed back token by token, so each generated token has a measured latency and a
measured loss.

Policies (all are instances of ``PrecisionController``):

``bf16``                exact cache; under pressure it can only queue and pre-empt
``static-<CxRy>``       every page outside the window is stored at a fixed uniform precision
``static-opt@<CxRy>``   static sensitivity allocation at the bytes of ``CxRy``
``adaptive@<CxRy>``     ours: calibrated ladder, starts exact, may go down to the bytes of ``CxRy``
``adaptive-flat@...``   ablation: ladder without sensitivities (layers in index order)
``adaptive-joint@...``  ablation: no separate budget for the RoPE path
``adaptive-nohyst@...`` ablation: no water-mark gap and no patience (reacts at every step)

Outputs under ``results/``:

* ``serving_<model>_<trace>.csv``           one row per policy and seed (summary metrics)
* ``serving_<model>_<trace>_timeline.csv``  memory, budget and level over time
* ``serving_<model>_<trace>_tokens.pt``     per-token latency and loss of every run
* ``serving_<model>_<trace>_state.pt``      everything above after each run (for resuming)

The three result files are rewritten after every run, and an interrupted
experiment continues with the runs that are missing (``--fresh`` starts over).
A resumed experiment re-uses the measured service time of the first start, so
that all runs see exactly the same workload.

Example::

    python experiments/serving.py --model models/DeepSeek-V2-Lite \
        --sensitivity results/sensitivity_deepseek-v2-lite_g512.json --trace dips
"""

from __future__ import annotations

import argparse
import csv
import math
import time
import traceback
from pathlib import Path

import torch

from mlakv.cache.arena import ArenaCache
from mlakv.eval.configs import ladder_plan_for_budget
from mlakv.eval.generate import ladder_for_plan
from mlakv.kernels.warmup import warm_kernels
from mlakv.policy.controller import ControllerConfig, PrecisionController
from mlakv.policy.plan import (
    ESTIMATORS,
    Plan,
    SensitivityTable,
    demotion_ladder,
    ladder_profile,
    optimal_static_plan,
    uniform_ladder,
)
from mlakv.serve.engine import ServingEngine
from mlakv.serve.metrics import summarize
from mlakv.serve.workload import BudgetTrace, make_requests, poisson_arrivals
from mlakv.utils.run import (
    RESULTS,
    check_same_basis,
    documents_for,
    file_digest,
    geometry_of,
    load_model,
    model_tag,
    recorded_settings_agree,
    save_atomic,
    write_rows,
)


def parse_bits(name: str) -> tuple[int, int]:
    """``C4R8`` -> ``(4, 8)``."""
    c, r = name[1:].split("R")
    return int(c), int(r)


def rung_for_bytes(ladder, num_layers, geometry, target_bytes: float) -> int:
    """First rung of ``ladder`` at which a token costs at most ``target_bytes``."""
    for k, size, _ in ladder_profile(ladder, num_layers, geometry):
        if size <= target_bytes:
            return k
    return len(ladder)


def uses_table(policy: str) -> bool:
    """Whether a policy allocates with the sensitivity table (and so changes when the table does)."""
    return policy.partition("@")[0] in ("static-opt", "static-ladder", "adaptive", "adaptive-nohyst")


def build_policy(name: str, cache, geometry, table, num_layers: int, base: ControllerConfig,
                 estimator: str = "profile"):
    """Return a controller implementing the policy ``name`` (see the module docstring).

    ``estimator`` selects how the sensitivity table is read wherever a policy
    needs sensitivities (static optimum, calibrated ladder); see
    :func:`mlakv.policy.plan.allocation_table`.
    """
    def cfg(**kw):
        return ControllerConfig(**{**base.__dict__, **kw})

    if name == "bf16":
        return PrecisionController(cache, [], geometry, cfg(adaptive=False))
    kind, _, ref = name.partition("@")
    if kind.startswith("static-") and not ref:  # static-C4R8
        plan = Plan.uniform(num_layers, *parse_bits(kind[len("static-"):]))
        ladder = ladder_for_plan(plan, geometry)
        return PrecisionController(cache, ladder, geometry, cfg(adaptive=False), start_level=len(ladder))
    target = Plan.uniform(num_layers, *parse_bits(ref)).bytes_per_token(geometry)
    if kind == "static-opt":
        ladder = ladder_for_plan(optimal_static_plan(table, geometry, target, estimator=estimator), geometry)
        return PrecisionController(cache, ladder, geometry, cfg(adaptive=False), start_level=len(ladder))
    if kind == "static-ladder":
        ladder = ladder_for_plan(
            ladder_plan_for_budget(demotion_ladder(table, geometry, estimator=estimator), num_layers, geometry, target), geometry)
        return PrecisionController(cache, ladder, geometry, cfg(adaptive=False), start_level=len(ladder))
    ladders = {
        "adaptive": lambda: demotion_ladder(table, geometry, estimator=estimator),
        "adaptive-nohyst": lambda: demotion_ladder(table, geometry, estimator=estimator),
        "adaptive-flat": lambda: uniform_ladder(num_layers, geometry),
        "adaptive-joint": lambda: uniform_ladder(num_layers, geometry, joint_paths=True),
    }
    if kind not in ladders:
        raise KeyError(f"unknown policy {name!r}")
    ladder = ladders[kind]()
    floor = rung_for_bytes(ladder, num_layers, geometry, target)
    extra = {"high_water": 1.0, "low_water": 1.0, "raise_patience": 1} if kind == "adaptive-nohyst" else {}
    return PrecisionController(cache, ladder, geometry, cfg(floor=floor, **extra))


def make_trace(kind: str, high: float, low: float, period: float, duty: float, horizon: float, seed: int):
    if kind == "constant":
        return BudgetTrace.constant(high)
    if kind == "tight":
        return BudgetTrace.constant(low)
    if kind == "dips":
        return BudgetTrace.dips(high, low, period, duty, horizon, start=period / 2)
    if kind == "walk":
        return BudgetTrace.random_walk(high, low, period / 4, horizon, seed=seed)
    raise KeyError(kind)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sensitivity", default=None)
    ap.add_argument("--policies", nargs="+", default=[
        "bf16", "static-C8R8", "static-C4R8", "static-C4R4", "static-C2R4",
        "static-opt@C4R4", "adaptive@C4R4", "adaptive@C2R4",
        "adaptive-flat@C2R4", "adaptive-joint@C2R4", "adaptive-nohyst@C2R4"])
    ap.add_argument("--trace", default="dips", choices=["constant", "tight", "dips", "walk"])
    ap.add_argument("--requests", type=int, default=120)
    ap.add_argument("--rate", type=float, default=0.0,
                    help="mean arrivals per second; 0 = derive from the measured service time and --load")
    ap.add_argument("--load", type=float, default=0.6,
                    help="offered load relative to the capacity of the unconstrained exact cache")
    ap.add_argument("--prompt-lengths", type=int, nargs="+", default=[2048, 4096, 8192])
    ap.add_argument("--output-length", type=int, default=128)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--prefill-chunk", type=int, default=2048)
    ap.add_argument("--high", type=float, default=1.0,
                    help="high budget, as a multiple of the bfloat16 bytes of max_batch mean-length sequences")
    ap.add_argument("--low", type=float, default=0.35, help="low budget, same unit")
    ap.add_argument("--arena", type=float, default=1.05,
                    help="size of the arena as a multiple of the high budget.  The cache never needs more\n"
                         "than its highest budget; the margin covers the scale pages allocated just before\n"
                         "a page shrinks and the fragmentation that compaction cannot remove (less than\n"
                         "one largest block)")
    ap.add_argument("--period", type=float, default=6.0,
                    help="period of the budget trace, in units of the measured service time of a request")
    ap.add_argument("--duty", type=float, default=0.4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--content-group", type=int, default=0,
                    help="content coordinates per scale; 0 = one scale per token (folded kernel)")
    ap.add_argument("--recent-pages", type=int, default=2)
    ap.add_argument("--sink-pages", type=int, default=1)
    ap.add_argument("--estimator", default="profile", choices=ESTIMATORS,
                    help="how the policies read the sensitivity table")
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--split-pages", type=int, default=8)
    ap.add_argument("--admission", default="prompt", choices=["prompt", "reserve"])
    ap.add_argument("--raise-patience", type=int, default=64)
    ap.add_argument("--tag", default="")
    ap.add_argument("--service-from", default=None,
                    help="results CSV of another serving experiment whose measured service time is "
                         "re-used, so that both experiments see the same arrivals and budget period")
    ap.add_argument("--fresh", action="store_true", help="ignore the runs of an interrupted experiment")
    args = ap.parse_args()

    # State of an interrupted experiment with the same settings, if there is one.
    tag = f"{model_tag(args.model)}_{args.trace}{args.tag}"
    state_path = RESULTS / f"serving_{tag}_state.pt"
    # Arguments that every run depends on.  The sensitivity table and the way it
    # is read concern only the policies that allocate with it (see below).
    settings = {k: v for k, v in sorted(vars(args).items())
                if k not in ("policies", "seeds", "fresh", "sensitivity", "estimator")}
    state = {"settings": settings, "service": None, "rows": {}, "timeline": {}, "tokens": {}}
    if state_path.exists() and not args.fresh:
        previous = torch.load(state_path, weights_only=False)
        # The saved settings also hold what is recorded about the cache further
        # down; here only the arguments have to agree.
        if recorded_settings_agree(previous["settings"], settings):
            state = previous
            print(f"resuming: {len(state['tokens'])} finished runs in {state_path.name}", flush=True)

    model, tokenizer = load_model(args.model)
    cfg = model.config
    geometry = geometry_of(cfg, args.content_group)
    table = SensitivityTable.load(args.sensitivity) if args.sensitivity else None
    check_same_basis(table, model)
    # What the saved runs must also share with this one: the basis and the
    # rounding rule of the cache.
    storage = {"latent_basis": model.latent_basis_meta, "codes": "tread" if geometry.tread else "rise"}
    if not recorded_settings_agree(state["settings"], storage):
        if state["tokens"]:
            print("the saved runs used another latent basis or rounding rule: starting again", flush=True)
        state = {"settings": settings, "service": None, "rows": {}, "timeline": {}, "tokens": {}}
    state["settings"].update(storage)
    # The sensitivity table (identified by its content: the file name does not
    # change when it is measured again) and the estimator decide the ladders
    # and the static optima.  If either differs from the saved runs, the runs of
    # the policies that use them are repeated; the exact cache, the uniform
    # plans and the ladders without sensitivities are kept.
    allocation = {"sensitivity_table": file_digest(args.sensitivity) if args.sensitivity else None,
                  "estimator": args.estimator}
    saved = state.get("allocation") or {k: state["settings"].get(k) for k in allocation}  # (older records)
    if saved != allocation:
        stale = [key for key in state["rows"] if uses_table(key[0])]
        for key in stale:
            for part in ("rows", "timeline", "tokens"):
                state[part].pop(key, None)
        if stale:
            print(f"the sensitivity table or the estimator changed: {len(stale)} runs of the policies "
                  "that allocate with it are repeated", flush=True)
    state["allocation"] = allocation
    docs = documents_for(model, tokenizer, "test")
    stream = [torch.cat(docs)]  # one long token stream; requests are windows of it

    per_token = Plan.uniform(cfg.num_hidden_layers).bytes_per_token(geometry)
    mean_len = sum(args.prompt_lengths) / len(args.prompt_lengths) + args.output_length
    unit = args.max_batch * mean_len * per_token  # bfloat16 bytes of a full batch
    high, low = args.high * unit, args.low * unit
    max_tokens = max(args.prompt_lengths) + args.output_length + args.page_size
    base = ControllerConfig(recent_pages=args.recent_pages, sink_pages=args.sink_pages,
                            raise_patience=args.raise_patience)

    def new_cache():
        return ArenaCache(
            cfg, int(args.arena * high) + (4 << 20), max_slots=args.max_batch, max_tokens=max_tokens,
            page_size=args.page_size, split_pages=args.split_pages,
            content_group=geometry.content_group,
        )

    def serve(policy: str, requests, trace, limit=None):
        cache = new_cache()
        controller = build_policy(policy, cache, geometry, table, cfg.num_hidden_layers, base, args.estimator)
        engine = ServingEngine(model, cache, controller, max_batch=args.max_batch,
                               prefill_chunk=args.prefill_chunk, budget_trace=trace,
                               admission=args.admission)
        return engine.run(requests, max_seconds=limit), cache, controller

    # Compile all kernels, then measure how long a full batch of simultaneous
    # requests takes on the exact cache without any memory pressure.  That
    # service time fixes the time scale of the workload: the arrival rate is a
    # fraction (--load) of the resulting capacity and the budget trace changes
    # every few service times.  The first probe only warms up the libraries;
    # the median of the next three is used.
    warm_kernels(cfg, page_size=args.page_size, split_pages=args.split_pages,
                 content_group=geometry.content_group, verbose=True)
    probe_requests = make_requests(stream, [0.0] * args.max_batch, args.prompt_lengths,
                                   args.output_length, seed=10_007, bos_token_id=cfg.bos_token_id)
    probes = []
    for _ in range(4):
        result, cache, _ = serve("bf16", probe_requests, BudgetTrace.constant(high))
        probes.append(summarize(result)["makespan_s"])
        del cache
    measured = sorted(probes[1:])[1]  # median of three, after one discarded warm-up run
    if state["service"] is None:
        state["service"] = measured
        if args.service_from and Path(args.service_from).exists():
            with open(args.service_from, newline="") as f:
                state["service"] = float(next(csv.DictReader(f))["service_s"])
            print(f"service time {state['service']:.3f} s taken from {args.service_from} "
                  f"(measured here: {measured:.3f} s)", flush=True)
    service = state["service"]  # of the first start if the experiment was resumed
    rate = args.rate if args.rate > 0 else args.load * args.max_batch / service
    period = args.period * service
    print(f"service time of a full batch {service:.2f} s -> arrival rate {rate:.3f}/s, "
          f"budget period {period:.1f} s", flush=True)

    def save() -> None:
        """Rewrite the result files from ``state`` (called after every run)."""
        RESULTS.mkdir(parents=True, exist_ok=True)
        save_atomic(state, state_path)
        write_rows(RESULTS / f"serving_{tag}.csv", state["rows"].values(), vars(args))
        write_rows(RESULTS / f"serving_{tag}_timeline.csv",
                   [t for rows in state["timeline"].values() for t in rows], vars(args))
        save_atomic(state["tokens"], RESULTS / f"serving_{tag}_tokens.pt")

    for seed in args.seeds:
        arrivals = poisson_arrivals(args.requests, rate, seed=seed)
        requests = make_requests(stream, arrivals, args.prompt_lengths, args.output_length,
                                 seed=seed, bos_token_id=cfg.bos_token_id)
        horizon = arrivals[-1] * 3 + 600
        trace = make_trace(args.trace, high, low, period, args.duty, horizon, seed)
        for policy in args.policies:
            key = (policy, seed)
            if key in state["tokens"]:
                continue
            t0 = time.time()
            # A policy that cannot keep up stops being interesting after a while;
            # the cap keeps a pathological run from occupying the GPU for hours.
            try:
                result, cache, controller = serve(policy, requests, trace, limit=20 * arrivals[-1] + 600)
            except Exception as error:  # noqa: BLE001  one failing policy must not lose the others
                traceback.print_exc()
                state["rows"][key] = {"policy": policy, "seed": seed, "trace": args.trace,
                                      "error": repr(error)}
                save()
                torch.cuda.empty_cache()
                continue
            summary = summarize(result)
            nll = torch.tensor([x for r in result.records for x in r.nll], dtype=torch.float64)
            gaps = torch.tensor([g for r in result.records for g in r.inter_token])
            reference = state["tokens"].get(("bf16", seed))
            reference_nll = nll if policy == "bf16" else (reference["nll"] if reference else None)
            if reference_nll is not None and nll.numel() == reference_nll.numel():
                diff = nll - reference_nll  # same tokens, different cache policy
                summary["dnll_vs_bf16"] = diff.mean().item()
                summary["dnll_se"] = diff.std().item() / math.sqrt(diff.numel())
            row = {"policy": policy, "seed": seed, "trace": args.trace, **summary,
                   "conversion_pages": cache.stats.pages,
                   "conversion_gib_read": cache.stats.bytes_read / 2**30,
                   "compactions": cache.stats.compactions,
                   "compaction_gib_moved": cache.stats.bytes_moved / 2**30,
                   "compaction_s": cache.stats.compaction_seconds,
                   "demotions": controller.demotions, "relaxations": controller.relaxations,
                   "budget_high_gib": high / 2**30, "budget_low_gib": low / 2**30,
                   "service_s": service, "arrival_rate": rate, "period_s": period,
                   "wall_s": time.time() - t0}
            step = max(1, len(result.timeline) // 400)
            state["rows"][key] = row
            state["timeline"][key] = [{"policy": policy, "seed": seed, **t} for t in result.timeline[::step]]
            done = [r for r in result.records if r.finished_at is not None]
            state["tokens"][key] = {
                "nll": nll, "gaps": gaps.float(),
                # one entry per finished request, in the order of the records
                "rid": torch.tensor([r.rid for r in done]),
                "arrival": torch.tensor([r.arrival for r in done], dtype=torch.float64),
                "ttft": torch.tensor([r.ttft for r in done]),
                "e2e": torch.tensor([r.finished_at - r.arrival for r in done]),
                "prompt_tokens": torch.tensor([r.prompt_tokens for r in done]),
                "preemptions": torch.tensor([r.preemptions for r in done]),
            }
            print(f"seed {seed} {policy:22s} p50 {1e3 * summary['tbt_p50']:7.1f} ms  "
                  f"p95 {1e3 * summary['tbt_p95']:8.1f} ms  ttft95 {summary['ttft_p95']:6.2f} s  "
                  f"ppl {summary['ppl']:8.3f}  preempt {summary['preemptions']:3d}  "
                  f"level {summary['max_level']:3d}  ({row['wall_s']:.0f} s)", flush=True)
            del cache, controller
            torch.cuda.empty_cache()
            save()
    save()
    failed = [f"{row['policy']} (seed {row['seed']})" for row in state["rows"].values() if row.get("error")]
    if failed:
        # The other runs are saved; a later start repeats only the failed ones.
        raise SystemExit(f"{len(failed)} runs failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()

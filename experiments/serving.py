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

Example::

    python experiments/serving.py --model models/DeepSeek-V2-Lite \
        --sensitivity results/sensitivity_deepseek-v2-lite_g512.json --trace dips
"""

from __future__ import annotations

import argparse
import math
import time

import torch

from mlakv.cache.arena import ArenaCache
from mlakv.eval.configs import ladder_plan_for_budget
from mlakv.eval.generate import ladder_for_plan
from mlakv.policy.controller import ControllerConfig, PrecisionController
from mlakv.policy.plan import (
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
from mlakv.utils.run import RESULTS, documents_for, geometry_of, load_model, model_tag, write_rows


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


def build_policy(name: str, cache, geometry, table, num_layers: int, base: ControllerConfig):
    """Return a controller implementing the policy ``name`` (see the module docstring)."""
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
        ladder = ladder_for_plan(optimal_static_plan(table, geometry, target), geometry)
        return PrecisionController(cache, ladder, geometry, cfg(adaptive=False), start_level=len(ladder))
    if kind == "static-ladder":
        ladder = ladder_for_plan(
            ladder_plan_for_budget(demotion_ladder(table, geometry), num_layers, geometry, target), geometry)
        return PrecisionController(cache, ladder, geometry, cfg(adaptive=False), start_level=len(ladder))
    ladders = {
        "adaptive": lambda: demotion_ladder(table, geometry),
        "adaptive-nohyst": lambda: demotion_ladder(table, geometry),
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
    ap.add_argument("--rate", type=float, default=1.0, help="mean arrivals per second")
    ap.add_argument("--prompt-lengths", type=int, nargs="+", default=[2048, 4096, 8192])
    ap.add_argument("--output-length", type=int, default=128)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--prefill-chunk", type=int, default=2048)
    ap.add_argument("--high", type=float, default=1.0,
                    help="high budget, as a multiple of the bfloat16 bytes of max_batch mean-length sequences")
    ap.add_argument("--low", type=float, default=0.35, help="low budget, same unit")
    ap.add_argument("--period", type=float, default=30.0)
    ap.add_argument("--duty", type=float, default=0.4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--content-group", type=int, default=0,
                    help="content coordinates per scale; 0 = one scale per token (folded kernel)")
    ap.add_argument("--recent-pages", type=int, default=2)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--split-pages", type=int, default=8)
    ap.add_argument("--admission", default="prompt", choices=["prompt", "reserve"])
    ap.add_argument("--raise-patience", type=int, default=64)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    model, tokenizer = load_model(args.model)
    cfg = model.config
    geometry = geometry_of(cfg, args.content_group)
    table = SensitivityTable.load(args.sensitivity) if args.sensitivity else None
    docs = documents_for(model, tokenizer, "test")
    stream = [torch.cat(docs)]  # one long token stream; requests are windows of it

    per_token = Plan.uniform(cfg.num_hidden_layers).bytes_per_token(geometry)
    mean_len = sum(args.prompt_lengths) / len(args.prompt_lengths) + args.output_length
    unit = args.max_batch * mean_len * per_token  # bfloat16 bytes of a full batch
    high, low = args.high * unit, args.low * unit
    max_tokens = max(args.prompt_lengths) + args.output_length + args.page_size
    base = ControllerConfig(recent_pages=args.recent_pages, raise_patience=args.raise_patience)

    rows, timeline_rows, token_dump = [], [], {}
    for seed in args.seeds:
        arrivals = poisson_arrivals(args.requests, args.rate, seed=seed)
        requests = make_requests(stream, arrivals, args.prompt_lengths, args.output_length, seed=seed)
        horizon = arrivals[-1] * 3 + 600
        trace = make_trace(args.trace, high, low, args.period, args.duty, horizon, seed)
        reference_nll = None
        for policy in args.policies:
            cache = ArenaCache(
                cfg, int(1.3 * high) + (64 << 20), max_slots=args.max_batch, max_tokens=max_tokens,
                page_size=args.page_size, split_pages=args.split_pages,
                content_group=geometry.content_group,
            )
            controller = build_policy(policy, cache, geometry, table, cfg.num_hidden_layers, base)
            engine = ServingEngine(model, cache, controller, max_batch=args.max_batch,
                                   prefill_chunk=args.prefill_chunk, budget_trace=trace,
                                   admission=args.admission)
            t0 = time.time()
            result = engine.run(requests)
            summary = summarize(result)
            nll = torch.tensor([x for r in result.records for x in r.nll], dtype=torch.float64)
            gaps = torch.tensor([g for r in result.records for g in r.inter_token])
            if policy == "bf16":
                reference_nll = nll
            if reference_nll is not None and nll.numel() == reference_nll.numel():
                diff = nll - reference_nll  # same tokens, different cache policy
                summary["dnll_vs_bf16"] = diff.mean().item()
                summary["dnll_se"] = diff.std().item() / math.sqrt(diff.numel())
            row = {"policy": policy, "seed": seed, "trace": args.trace, **summary,
                   "conversion_pages": cache.stats.pages,
                   "conversion_gib_read": cache.stats.bytes_read / 2**30,
                   "demotions": controller.demotions, "relaxations": controller.relaxations,
                   "budget_high_gib": high / 2**30, "budget_low_gib": low / 2**30,
                   "wall_s": time.time() - t0}
            rows.append(row)
            step = max(1, len(result.timeline) // 400)
            timeline_rows += [{"policy": policy, "seed": seed, **t} for t in result.timeline[::step]]
            token_dump[(policy, seed)] = {"nll": nll.float(), "gaps": gaps.float(),
                                          "ttft": torch.tensor([r.ttft for r in result.records])}
            print(f"seed {seed} {policy:22s} p50 {1e3 * summary['tbt_p50']:7.1f} ms  "
                  f"p95 {1e3 * summary['tbt_p95']:8.1f} ms  ttft95 {summary['ttft_p95']:6.2f} s  "
                  f"ppl {summary['ppl']:8.3f}  preempt {summary['preemptions']:3d}  "
                  f"level {summary['max_level']:3d}  ({row['wall_s']:.0f} s)", flush=True)
            del cache, engine, controller
            torch.cuda.empty_cache()

    tag = f"{model_tag(args.model)}_{args.trace}{args.tag}"
    write_rows(RESULTS / f"serving_{tag}.csv", rows, vars(args))
    write_rows(RESULTS / f"serving_{tag}_timeline.csv", timeline_rows, vars(args))
    torch.save(token_dump, RESULTS / f"serving_{tag}_tokens.pt")


if __name__ == "__main__":
    main()

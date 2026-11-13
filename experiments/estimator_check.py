"""Which reading of the sensitivity table gives the better plans?  A check on held-out text.

The allocators do not use the measured table directly but estimates derived
from it (:meth:`mlakv.policy.plan.SensitivityTable.pooled`).  How the estimates
are formed was decided with this experiment and without the test split: the
ladders that the candidate estimators produce are cut at a series of byte
budgets, and the loss of every resulting plan is measured on windows of the
*training* split that were not used to fill the table (the same windows as the
additivity check of ``calibrate.py``).

Candidates
----------
``pooled``            random-effects shrinkage per group of entries, a group
                      counts as differing only if Cochran's test says so, mean
                      fixed by the level (the estimator of this project);
``pooled, no test``   the same without the test: the moment estimate of the
                      between-layer variance is used whenever it is positive;
``shared profile``    pooled, with one layer profile per path: the estimates of
                      the 2-bit entries say which share of a path's loss a
                      layer carries, and the levels of the other widths are
                      distributed in those shares;
``one by one``        every entry on its own, plus two standard errors;
``none``              the ladder that ignores the table (all layers of a path
                      are lowered together).

Like the entries of the table, the losses are taken against the null read of
all layers.  Output: ``results/estimator_check_<model>_g<G>.csv`` with one row
per candidate and budget.

Example::

    python experiments/estimator_check.py --model models/DeepSeek-V2-Lite \
        --content-group 0 --sensitivity results/sensitivity_deepseek-v2-lite_g512.json
"""

from __future__ import annotations

import argparse

from mlakv.calib.sensitivity import plan_loss, reference_losses
from mlakv.data.text import token_windows, tokenized_articles
from mlakv.eval.configs import BETWEEN, UNIFORM, ladder_plan_for_budget
from mlakv.policy.plan import Plan, SensitivityTable, demotion_ladder, uniform_ladder
from mlakv.utils.run import RESULTS, check_same_basis, geometry_of, load_model, model_tag, write_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sensitivity", required=True, help="table written by calibrate.py")
    ap.add_argument("--content-group", type=int, default=64,
                    help="content coordinates per scale; 0 = one scale per token")
    ap.add_argument("--windows", type=int, default=None,
                    help="held-out windows (default: as many as the table was measured on)")
    ap.add_argument("--articles", type=int, default=400)
    ap.add_argument("--significance", type=float, default=0.01, help="level of Cochran's test")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    model, tokenizer = load_model(args.model)
    cfg = model.config
    L = cfg.num_hidden_layers
    geometry = geometry_of(cfg, args.content_group)
    table = SensitivityTable.load(args.sensitivity)
    check_same_basis(table, model)

    # The windows calibrate.py held out: the second half of the same shuffled draw.
    meta = table.meta
    used = meta["windows"]
    docs = tokenized_articles(tokenizer, "train", max_articles=args.articles)
    windows = token_windows(docs, meta["length"], 2 * used, cfg.bos_token_id, meta["seed"], shuffle=True)
    held_out = [w.unsqueeze(0) for w in windows[used:][: args.windows or used]]
    kw = dict(recent_pages=meta["recent_pages"], sink_pages=meta["sink_pages"],
              page_size=meta["page_size"], skip_first=meta["skip_first"])

    estimates = {
        "pooled": table.pooled(args.significance),
        "pooled, no test": table.pooled(None),
        "shared profile": table.pooled(args.significance, share_profile=True),
        "one by one": table.conservative(2.0),
    }
    # The estimates are final: the ladders are built from them as they are.
    ladders = {name: demotion_ladder(t, geometry, estimator="raw") for name, t in estimates.items()}
    ladders["none"] = uniform_ladder(L, geometry)

    full = Plan.uniform(L).bytes_per_token(geometry)
    budgets = [(f"C{c}R{r}", Plan.uniform(L, c, r).bytes_per_token(geometry)) for c, r in UNIFORM]
    budgets += [(f"f{percent}", percent / 100 * full) for percent in BETWEEN]
    budgets.sort(key=lambda b: -b[1])

    reference = reference_losses(model, held_out, **kw)
    measured: dict[str, tuple[float, float]] = {}  # plans shared by several candidates are measured once
    rows = []
    for budget_name, budget in budgets:
        for name, ladder in ladders.items():
            plan = ladder_plan_for_budget(ladder, L, geometry, budget)
            label = plan.label()
            if label not in measured:
                loss, stderr, _ = plan_loss(model, held_out, plan, geometry, reference=reference, **kw)
                measured[label] = (loss, stderr)
            loss, stderr = measured[label]
            predicted = estimates[name].predicted_loss(plan) if name in estimates else None
            rows.append({"estimator": name, "budget": budget_name, "bytes_per_token": plan.bytes_per_token(geometry),
                         "share_of_exact": plan.bytes_per_token(geometry) / full, "measured": loss,
                         "stderr": stderr, "predicted": predicted, "plan": label})
        line = "  ".join(f"{r['estimator']}: {r['measured']:+.5f}" for r in rows[-len(ladders):])
        print(f"{budget_name:6s} {100 * budget / full:5.1f}%   {line}   (+- {rows[-1]['stderr']:.5f})", flush=True)
        write_rows(RESULTS / f"estimator_check_{model_tag(args.model)}_g{geometry.content_group}{args.tag}.csv",
                   rows, {**vars(args), "held_out_windows": len(held_out)})

    # Summary: mean loss over the budgets, and at how many budgets a candidate is
    # the best one or within one standard error of the best.
    print(f"\n{'estimator':18s} {'mean loss':>10s} {'best or within 1 s.e.':>24s}")
    for name in ladders:
        own = [r for r in rows if r["estimator"] == name]
        wins = 0
        for r in own:
            best = min(x["measured"] for x in rows if x["budget"] == r["budget"])
            wins += r["measured"] - best <= r["stderr"]
        mean = sum(r["measured"] for r in own) / len(own)
        print(f"{name:18s} {mean:+10.5f} {wins:14d} of {len(own)}")


if __name__ == "__main__":
    main()

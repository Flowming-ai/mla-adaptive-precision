"""Measure the sensitivity table of a model and check the additivity assumption.

Calibration text comes from the WikiText-103 *training* split; nothing from the
test split is touched here.  Outputs (under ``results/``):

* ``sensitivity_<model>_g<G>.json``   loss increase per (layer, path, bits) and per
  level (path, bits: all layers at once), each against a null read
* ``estimates_<model>_g<G>.csv``      the measured entries next to the pooled
  estimates the allocators use
* ``additivity_<model>_g<G>.csv``     predicted vs measured loss of mixed plans
* ``ladder_<model>_g<G>.csv``         the demotion ladder derived from the table

The measurement is deterministic.  If a table measured with the same settings
is already there, it is loaded instead of measured again (``--fresh`` forces a
new measurement), and only the files derived from it are written: they depend
on how the allocators read the table, the table does not.

Example::

    python experiments/calibrate.py --model models/DeepSeek-V2-Lite --windows 16
"""

from __future__ import annotations

import argparse

from mlakv.calib.sensitivity import check_additivity, measure_sensitivity, random_plans
from mlakv.data.text import token_windows, tokenized_articles
from mlakv.policy.plan import (
    ESTIMATORS,
    SensitivityTable,
    allocation_table,
    demotion_ladder,
    ladder_profile,
    optimal_static_plan,
    plan_after,
)
from mlakv.utils.run import RESULTS, geometry_of, load_model, model_tag, write_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--windows", type=int, default=16, help="calibration windows")
    ap.add_argument("--length", type=int, default=2048, help="tokens per window")
    ap.add_argument("--articles", type=int, default=400, help="training articles to draw from")
    ap.add_argument("--content-group", type=int, default=64,
                    help="content coordinates per scale; 0 = one scale per token")
    ap.add_argument("--recent-pages", type=int, default=2)
    ap.add_argument("--sink-pages", type=int, default=1)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--estimator", default="profile", choices=ESTIMATORS,
                    help="how the allocators read the table (for the ladder and the plans checked here)")
    ap.add_argument("--additivity-plans", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="appended to the names of the output files")
    ap.add_argument("--fresh", action="store_true", help="measure the table even if it exists")
    args = ap.parse_args()

    model, tokenizer = load_model(args.model)
    cfg = model.config
    geometry = geometry_of(cfg, args.content_group)
    docs = tokenized_articles(tokenizer, "train", max_articles=args.articles)
    windows = token_windows(docs, args.length, 2 * args.windows, cfg.bos_token_id, args.seed, shuffle=True)
    calib = [w.unsqueeze(0) for w in windows[: args.windows]]
    held_out = [w.unsqueeze(0) for w in windows[args.windows :]]  # for the additivity check
    skip = (args.recent_pages + 1) * args.page_size  # positions that never read a quantised page
    kw = {"recent_pages": args.recent_pages, "sink_pages": args.sink_pages,
          "page_size": args.page_size, "skip_first": skip}

    tag = f"{model_tag(args.model)}_g{geometry.content_group}{args.tag}"
    table_path = RESULTS / f"sensitivity_{tag}.json"
    # Everything that determines the measurement; an existing table is reused
    # only if all of it agrees.
    settings = {"model": args.model, "windows": args.windows, "length": args.length,
                "split": "wikitext-103 train", "seed": args.seed, "articles": args.articles,
                "latent_basis": model.latent_basis_meta, "codes": "tread" if geometry.tread else "rise",
                "content_group": geometry.content_group, "recent_pages": args.recent_pages,
                "sink_pages": args.sink_pages, "page_size": args.page_size, "skip_first": skip,
                "reference": "null read"}
    table = None
    if table_path.exists() and not args.fresh:
        previous = SensitivityTable.load(table_path)
        # (Tables written before the number of articles was recorded used the default.)
        recorded = {"articles": ap.get_default("articles"), **previous.meta}
        if previous.level and all(recorded.get(k) == v for k, v in settings.items()):
            table = previous
            print(f"table {table_path.name} was measured with these settings: loaded, not measured again")
    if table is None:
        table = measure_sensitivity(model, calib, geometry, progress=True, **kw)
        table.meta.update(settings)
        table.save(table_path)

    # What was measured and what the allocators make of it, entry by entry.
    used = allocation_table(table, args.estimator)
    rows = [{"layer": layer, "path": path, "bits": bits, "measured": value,
             "stderr": table.stderr.get((layer, path, bits)), "estimate": used.delta[(layer, path, bits)],
             "level_per_layer": table.level[(path, bits)] / table.num_layers if table.level else None}
            for (layer, path, bits), value in sorted(table.delta.items())]
    write_rows(RESULTS / f"estimates_{tag}.csv", rows, {**vars(args), "groups": used.meta.get("groups")})
    null = table.meta["null_read"]["all"]
    print(f"null read of all layers against the plain exact run: {null[0]:+.5f} +- {null[1]:.5f} nats")
    for name, g in (used.meta.get("groups") or {}).items():
        print(f"  {name}: level {g['level']:+.5f}  sum of entries {g['sum_of_entries']:+.5f}  "
              f"between-layer sd {g['tau']:.5f}")

    # Ladder and its predicted profile.
    ladder = demotion_ladder(table, geometry, estimator=args.estimator)
    profile = ladder_profile(ladder, cfg.num_hidden_layers, geometry)
    rows = [{"rung": 0, "bytes_per_token": profile[0][1], "predicted_dnll": 0.0}]
    for step, (k, size, loss) in zip(ladder, profile[1:]):
        rows.append({"rung": k, "layer": step.layer, "path": step.path, "from_bits": step.from_bits,
                     "to_bits": step.to_bits, "dloss": step.dloss, "dbytes": step.dbytes,
                     "bytes_per_token": size, "predicted_dnll": loss})
    write_rows(RESULTS / f"ladder_{tag}.csv", rows, vars(args))

    # Additivity: random mixed plans plus the static optima at a few budgets,
    # measured on windows that were not used to fill the table.
    full = profile[0][1]
    plans = random_plans(cfg.num_hidden_layers, args.additivity_plans, seed=args.seed)
    kinds = ["random"] * len(plans)
    for fraction in (0.6, 0.45, 0.3, 0.22, 0.16):
        plans.append(optimal_static_plan(table, geometry, fraction * full, estimator=args.estimator))
        kinds.append(f"optimum@{fraction}")
    for k in range(len(ladder) // 6, len(ladder) + 1, max(1, len(ladder) // 6)):
        plans.append(plan_after(ladder, cfg.num_hidden_layers, k))
        kinds.append(f"ladder-rung-{k}")
    rows = check_additivity(
        model, held_out, table, geometry, plans, estimator=args.estimator, **kw
    )
    for row, kind in zip(rows, kinds):
        row["kind"] = kind
    write_rows(RESULTS / f"additivity_{tag}.csv", rows, vars(args))
    print(f"wrote sensitivity, ladder and additivity files with tag {tag}")


if __name__ == "__main__":
    main()

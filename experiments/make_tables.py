"""Tables of the report, as LaTeX, from the CSV files in ``results/``.

Every table of ``paper/main.tex`` is an ``\\input`` of a file written here, so
that no number in a table is typed by hand:

``paper/tables/static_<model>.tex``     loss and size of the fixed plans and baselines
``paper/tables/serving_<model>_<trace>.tex``  latency, pre-emptions and loss per policy
``paper/tables/serving_<model>_depths.tex``   the same for two depths of the budget dips, side by side
``paper/tables/longbench_<model>.tex``  LongBench-E scores by context-length bucket

Run ``python experiments/make_tables.py`` (or ``make figures``); a table whose
input file is missing is skipped.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("MLAKV_RESULTS") or REPO / "results")
TABLES = Path(os.environ.get("MLAKV_TABLES") or REPO / "paper" / "tables")

#: Rows of the static table: (configuration, label, group heading or None).
STATIC_ROWS = [
    ("bf16", "exact (bfloat16)", "Uniform nested codes"),
    ("C8R8", "8 / 8 bits", None),
    ("C4R4", "4 / 4 bits", None),
    ("C2R4", "2 / 4 bits", None),
    ("C2R2", "2 / 2 bits", None),
    ("ladder@C4R4", "ladder at the size of 4 / 4", "Layer-wise (ours)"),
    ("ladder@C2R4", "ladder at the size of 2 / 4", None),
    ("opt@C2R4", "static optimum at that size", None),
    ("snapmla", "SnapMLA format (FP8 / bf16)", "Baselines"),
    ("quantmla-rtn-C4R4", "QuantMLA-RTN 4 / 4", None),
    ("quarot-C4R4", "QuaRot (QuantMLA's) 4 / 4", None),
    ("quantmla-rtn-C2R4", "QuantMLA-RTN 2 / 4", None),
    ("quarot-C2R4", "QuaRot (QuantMLA's) 2 / 4", None),
]

#: Rows of the serving table: (policy, label).
SERVING_ROWS = [
    ("bf16", "exact, pre-emption"),
    ("static-C8R8", "static 8 / 8"),
    ("static-C4R4", "static 4 / 4"),
    ("static-C2R4", "static 2 / 4"),
    ("static-opt@C4R4", "static optimum (4 / 4 size)"),
    ("adaptive@C4R4", "adaptive, floor 4 / 4"),
    ("adaptive@C2R4", "adaptive, floor 2 / 4"),
    ("adaptive-flat@C2R4", "\\quad ladder without sensitivities"),
    ("adaptive-joint@C2R4", "\\quad no separate RoPE budget"),
    ("adaptive-nohyst@C2R4", "\\quad no hysteresis"),
]


def _loss(value: float, digits: int = 4) -> str:
    """A loss increase with its sign; values that round to zero are written as 0."""
    text = f"{value:+.{digits}f}"
    return "0" if float(text) == 0 else text.replace("-", "$-$").replace("+", "$+$")


def write(name: str, lines: list[str]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n")
    print(f"wrote paper/tables/{name}")


def table_static(model: str, group: int) -> bool:
    f = RESULTS / f"static_quality_{model}_g{group}.csv"
    if not f.exists():
        return False
    d = pd.read_csv(f)
    d = d[d.dnll.notna()].set_index("config")
    full = d.loc["bf16", "bytes_per_token"]
    lines = ["% written by experiments/make_tables.py from " + f.name,
             "\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
             "Cache format & bytes/token & ratio & $\\Delta$NLL \\\\"]
    for config, label, heading in STATIC_ROWS:
        if config not in d.index:
            continue
        row = d.loc[config]
        lines.append("\\midrule" if heading else "")
        if heading:
            lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{heading}}}}} \\\\")
        loss = "--" if config == "bf16" else f"{_loss(row.dnll)} $\\pm$ {row.dnll_se:.4f}"
        lines.append(f"{label} & {int(row.bytes_per_token):,} & {full / row.bytes_per_token:.2f}$\\times$ & {loss} \\\\"
                     .replace(",", "{,}"))
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(f"static_{model}.tex", [x for x in lines if x])
    return True


def table_serving(model: str, trace: str, tag: str = "") -> bool:
    f = RESULTS / f"serving_{model}_{trace}{tag}.csv"
    if not f.exists():
        return False
    d = pd.read_csv(f)
    if "error" in d.columns:
        d = d[d.error.isna()]
    if d.empty:
        return False
    seeds = d.groupby("policy").seed.nunique()
    stats = d.groupby("policy").agg(
        ttft=("ttft_p95", "mean"), e2e=("e2e_p95", "mean"), step=("step_p95", "mean"),
        pre=("preemptions", "mean"), loss=("dnll_vs_bf16", "mean"), loss_sd=("dnll_vs_bf16", "std"))
    lines = ["% written by experiments/make_tables.py from " + f.name,
             "\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
             "Policy & TTFT & latency & step & pre- & $\\Delta$NLL \\\\",
             " & p95 (s) & p95 (s) & p95 (ms) & emptions & \\\\", "\\midrule"]
    for policy, label in SERVING_ROWS:
        if policy not in stats.index:
            continue
        r = stats.loc[policy]
        loss = "--" if policy == "bf16" else _loss(r.loss)
        lines.append(f"{label} & {r.ttft:.2f} & {r.e2e:.2f} & {1e3 * r.step:.1f} & {r.pre:.1f} & {loss} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              f"% seeds per policy: {int(seeds.min())} to {int(seeds.max())}"]
    write(f"serving_{model}_{trace}{tag}.tex", lines)
    return True


def table_serving_depths(model: str, low_tag: str = "_low0.2") -> bool:
    """Policies under the dips trace at its default depth and at a deeper one, side by side."""
    files = [RESULTS / f"serving_{model}_dips.csv", RESULTS / f"serving_{model}_dips{low_tag}.csv"]
    if not all(f.exists() for f in files):
        return False
    stats, lows = [], []
    for f in files:
        d = pd.read_csv(f)
        if "error" in d.columns:
            d = d[d.error.isna()]
        if d.empty:
            return False
        lows.append(float(d.budget_low_gib.iloc[0] / d.budget_high_gib.iloc[0]))
        stats.append(d.groupby("policy").agg(ttft=("ttft_p95", "mean"), pre=("preemptions", "mean"),
                                             loss=("dnll_vs_bf16", "mean")))
    head = " & ".join(f"\\multicolumn{{3}}{{c}}{{budget dips to {100 * low:.0f}\\%}}" for low in lows)
    lines = ["% written by experiments/make_tables.py from " + " and ".join(f.name for f in files),
             "\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
             f" & {head} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}",
             "Policy & TTFT & pre- & $\\Delta$NLL & TTFT & pre- & $\\Delta$NLL \\\\",
             " & p95 (s) & empt. & & p95 (s) & empt. & \\\\", "\\midrule"]
    for policy, label in SERVING_ROWS:
        if not all(policy in t.index for t in stats):
            continue
        cells = []
        for t in stats:
            r = t.loc[policy]
            cells += [f"{r.ttft:.1f}", f"{r.pre:.0f}", "--" if policy == "bf16" else _loss(r.loss)]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(f"serving_{model}_depths.tex", lines)
    return True


def table_longbench(model: str, group: int) -> bool:
    f = RESULTS / f"longbench_{model}_g{group}.csv"
    if not f.exists():
        return False
    d = pd.read_csv(f)
    buckets = [b for b in ("0-4k", "4-8k", "8k+") if b in set(d.bucket)]
    # Mean over tasks of the per-task score in each bucket, then over buckets.
    score = d.groupby(["config", "bucket"]).score.mean().unstack()
    size = d.groupby("config").bytes_per_token.first()
    full = size.get("bf16", size.max())
    lines = ["% written by experiments/make_tables.py from " + f.name,
             "\\begin{tabular}{@{}lr" + "r" * (len(buckets) + 1) + "@{}}", "\\toprule",
             "Cache format & ratio & " + " & ".join(buckets) + " & mean \\\\", "\\midrule"]
    for config, label, _ in STATIC_ROWS:
        if config not in score.index:
            continue
        values = [score.loc[config, b] for b in buckets]
        cells = " & ".join(f"{v:.1f}" for v in values)
        lines.append(f"{label} & {full / size[config]:.2f}$\\times$ & {cells} & {sum(values) / len(values):.1f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(f"longbench_{model}.tex", lines)
    return True


def _tags(pattern: str) -> list[tuple[str, ...]]:
    found = []
    if RESULTS.exists():
        for f in sorted(RESULTS.iterdir()):
            m = re.fullmatch(pattern, f.name)
            if m:
                found.append(m.groups())
    return found


def main() -> None:
    wanted = sys.argv[1:]
    jobs = {}
    for model, group in _tags(r"static_quality_((?:(?!_g\d).)+)_g(\d+)\.csv"):
        jobs[f"static_{model}_g{group}"] = lambda m=model, g=int(group): table_static(m, g)
    for model, trace in _tags(r"serving_(.+)_(dips|walk|tight|constant)\.csv"):
        jobs[f"serving_{model}_{trace}"] = lambda m=model, t=trace: table_serving(m, t)
    for model, trace, tag in _tags(r"serving_(.+)_(dips)(_low[0-9.]+)\.csv"):
        jobs[f"serving_{model}_{trace}{tag}"] = lambda m=model, t=trace, g=tag: table_serving(m, t, g)
    for (model,) in _tags(r"serving_(.+)_dips_low0\.2\.csv"):
        jobs[f"serving_{model}_depths"] = lambda m=model: table_serving_depths(m)
    for model, group in _tags(r"longbench_(.+)_g(\d+)\.csv"):
        jobs[f"longbench_{model}_g{group}"] = lambda m=model, g=int(group): table_longbench(m, g)
    if not jobs:
        print(f"no result files in {RESULTS}")
    for name, fn in jobs.items():
        if wanted and not any(w in name for w in wanted):
            continue
        if not fn():
            print(f"skipped {name}: nothing to tabulate")


if __name__ == "__main__":
    main()

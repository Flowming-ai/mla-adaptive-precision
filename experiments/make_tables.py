"""Tables of the report, as LaTeX, from the CSV files in ``results/``.

Every table of ``paper/main.tex`` is an ``\\input`` of a file written here, so
that no number in a table is typed by hand:

``paper/tables/static_<model>_g<G>.tex``   loss and size of the fixed plans and baselines
``paper/tables/ladders_<model>_g<G>.tex``  the three ladders at the same byte budgets
``paper/tables/serving_<model>_<trace>.tex``  latency, pre-emptions and loss per policy
``paper/tables/serving_<model>_depths.tex``   the same for two depths of the budget dips, side by side
``paper/tables/longbench_<model>.tex``  LongBench-E scores by context-length bucket

Run ``python experiments/make_tables.py`` (or ``make figures``); a table whose
input file is missing is skipped.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("MLAKV_RESULTS") or REPO / "results")
TABLES = Path(os.environ.get("MLAKV_TABLES") or REPO / "paper" / "tables")

#: Rows of the static table: (configuration, label, group heading or None).
#: (The layer-wise plans are in the figure of the three ladders.)
STATIC_ROWS = [
    ("bf16", "exact (bfloat16)", "Uniform nested codes"),
    ("null-read", "null read (same values)", None),
    ("C8R8", "8 / 8 bits", None),
    ("C4R4", "4 / 4 bits", None),
    ("C2R4", "2 / 4 bits", None),
    ("C2R2", "2 / 2 bits", None),
    ("snapmla", "SnapMLA (FP8 / bfloat16)", "Baselines"),
    ("quantmla-rtn-C4R4", "QuantMLA-RTN 4 / 4", None),
    ("quarot-C4R4", "QuantMLA's QuaRot 4 / 4", None),
    ("quantmla-rtn-C2R4", "QuantMLA-RTN 2 / 4", None),
    ("quarot-C2R4", "QuantMLA's QuaRot 2 / 4", None),
]

#: Rows of the LongBench table: (configuration, label).
LONGBENCH_ROWS = [
    ("bf16", "exact (bfloat16)"),
    ("C8R8", "8 / 8 bits"),
    ("C4R8", "4 / 8 bits"),
    ("C4R4", "4 / 4 bits"),
    ("C2R8", "2 / 8 bits"),
    ("C2R4", "2 / 4 bits"),
    ("opt@C4R4", "static optimum, size of 4 / 4"),
    ("ladder@C4R4", "ladder, size of 4 / 4"),
    ("snapmla", "SnapMLA (FP8 / bfloat16)"),
    ("quantmla-rtn-C4R4", "QuantMLA-RTN 4 / 4"),
    ("quantmla-rtn-C2R4", "QuantMLA-RTN 2 / 4"),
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


#: Shorter policy names for the table with two depths of the dips.
DEPTH_LABELS = {"bf16": "exact", "static-C4R4": "static 4/4", "static-C2R4": "static 2/4",
                "static-opt@C4R4": "static optimum", "adaptive@C4R4": "adaptive, floor 4/4",
                "adaptive@C2R4": "adaptive, floor 2/4"}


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
    write(f"static_{model}_g{group}.tex", [x for x in lines if x])
    return True


#: Budgets of the ladder table, largest first: names of uniform plans or ``f<per cent>``.
LADDER_BUDGETS = ["C8R8", "f40", "f33", "C4R8", "C4R4", "f22", "f19", "C2R8", "f16", "C2R4"]


def table_ladders(model: str, group: int) -> bool:
    """Loss of the three ladders at the same byte budgets, in units of 1e-3 nats."""
    f = RESULTS / f"static_quality_{model}_g{group}.csv"
    if not f.exists():
        return False
    d = pd.read_csv(f)
    d = d[d.dnll.notna()].set_index("config")
    full = d.loc["bf16", "bytes_per_token"]
    kinds = [("flat-ladder", "none"), ("nopool-ladder", "one by one"), ("ladder", "ours")]
    lines = ["% written by experiments/make_tables.py from " + f.name,
             "\\begin{tabular}{@{}rrrr@{}}", "\\toprule",
             "Budget & \\multicolumn{3}{c}{$\\Delta$NLL ($10^{-3}$ nats), sensitivities used} \\\\",
             "\\cmidrule(l){2-4}",
             "(bytes) & " + " & ".join(label for _, label in kinds) + " \\\\", "\\midrule"]
    rows = 0
    for budget in LADDER_BUDGETS:
        names = [f"{kind}@{budget}" for kind, _ in kinds]
        if not all(n in d.index for n in names):
            continue
        values = [1e3 * d.loc[n, "dnll"] for n in names]
        best = min(values)
        # Bold: the smallest value and every value within one standard error of it.
        cells = []
        for n, v in zip(names, values):
            text = f"{v:.2f}".replace("-", "$-$")
            cells.append(f"\\textbf{{{text}}}" if v - best <= 1e3 * d.loc[n, "dnll_se"] else text)
        share = 100 * d.loc[names[-1], "bytes_per_token"] / full
        lines.append(f"{share:.0f}\\% & " + " & ".join(cells) + " \\\\")
        rows += 1
    if not rows:
        return False
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(f"ladders_{model}_g{group}.tex", lines)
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
        label = DEPTH_LABELS.get(policy, label)  # seven columns: the short names
        cells = []
        for t in stats:
            r = t.loc[policy]
            pre = "0" if r.pre == 0 else (f"{r.pre:.1f}" if r.pre < 10 or r.pre % 1 else f"{r.pre:.0f}")
            cells += [f"{r.ttft:.1f}", pre, "--" if policy == "bf16" else _loss(r.loss)]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(f"serving_{model}_depths.tex", lines)
    return True


def _longbench_differences(model: str, group: int) -> dict[str, tuple[float, float]]:
    """Score of every configuration minus the exact cache, paired over the samples.

    Returns ``{config: (mean difference, standard error)}`` in score points,
    from the predictions file (one line per sample and configuration); empty if
    the file is not there.  The same samples are answered with every cache
    format, so the difference of two formats is known far better than either
    mean: a mean over 300 answers scored between 0 and 100 has a standard
    error of about two points.
    """
    f = RESULTS / f"longbench_{model}_g{group}_preds.jsonl"
    if not f.exists():
        return {}
    scores: dict[str, dict[tuple[str, int], float]] = {}
    for line in f.read_text().splitlines()[1:]:  # the first line holds the settings
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # a line cut off when a job was stopped
            continue
        scores.setdefault(r["config"], {})[(r["task"], r["index"])] = 100.0 * r["score"]
    base = scores.get("bf16", {})
    out = {}
    for config, values in scores.items():
        common = sorted(set(values) & set(base))
        if config == "bf16" or len(common) < 2:
            continue
        d = pd.Series([values[k] - base[k] for k in common])
        out[config] = (d.mean(), d.std(ddof=1) / len(d) ** 0.5)
    return out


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
    paired = _longbench_differences(model, group)
    lines = ["% written by experiments/make_tables.py from " + f.name,
             "\\begin{tabular}{@{}lr" + "r" * (len(buckets) + 1) + ("r" if paired else "") + "@{}}", "\\toprule",
             "Cache format & ratio & " + " & ".join(buckets) + " & mean"
             + (" & vs.\\ exact" if paired else "") + " \\\\", "\\midrule"]
    for config, label in LONGBENCH_ROWS:
        if config not in score.index:
            continue
        values = [score.loc[config, b] for b in buckets]
        cells = " & ".join(f"{v:.1f}" for v in values)
        row = f"{label} & {full / size[config]:.2f}$\\times$ & {cells} & {sum(values) / len(values):.1f}"
        if paired:
            if config in paired:
                mean, se = paired[config]
                row += f" & {mean:+.1f} $\\pm$ {se:.1f}".replace("+", "$+$").replace("-", "$-$")
            else:
                row += " & --"
        lines.append(row + " \\\\")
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
        jobs[f"ladders_{model}_g{group}"] = lambda m=model, g=int(group): table_ladders(m, g)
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

"""Regenerate every figure of the report from the raw files in ``results/``.

    python experiments/make_figures.py            # all figures whose inputs exist
    python experiments/make_figures.py kernel     # only figures whose name contains "kernel"

Each figure is a function that reads CSV files and writes ``figures/<name>.pdf``
and ``.png``.  A figure whose input files are missing is skipped with a
message, so the script can be run at any stage of the experiments.

Style: one sans-serif font, text of 6-7.5 pt at the final size (a figure is
drawn at the width it has in the two-column paper: 3.45 in for one column,
7.1 in for two), white background, thin lines, three hues - grey/black for the
exact cache, blue for our cache, orange for baselines.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

REPO = Path(__file__).resolve().parents[1]
# MLAKV_RESULTS / MLAKV_FIGURES redirect input and output (used for smoke runs).
RESULTS = Path(os.environ.get("MLAKV_RESULTS") or REPO / "results")
FIGURES = Path(os.environ.get("MLAKV_FIGURES") or REPO / "figures")
COL, WIDE = 3.45, 7.1  # inches

BLACK, GREY, LIGHT = "#222222", "#8a8a8a", "#c9c9c9"
BLUE, BLUE_LIGHT, ORANGE = "#1f5fa8", "#8fb4dd", "#d9772b"


def setup_style() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans") if f in available),
                  "sans-serif")
    plt.rcParams.update({
        "font.family": family, "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "lines.linewidth": 1.1, "lines.markersize": 3.2,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "axes.titlelocation": "left",
        "grid.linewidth": 0.4, "grid.color": "#e3e3e3",
    })


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def panel(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}")


def k_ticks(ax, values) -> None:
    ax.set_xticks(list(values))
    ax.set_xticklabels([f"{v // 1024}K" if v >= 1024 else str(v) for v in values])
    ax.minorticks_off()


# ----------------------------------------------------------------------
# Figure: read latency of the cache kernels
# ----------------------------------------------------------------------
PAIR_STYLE = {  # (content bits, RoPE bits) -> label, colour, marker
    (16, 16): ("bfloat16 (exact)", BLACK, "o"),
    (8, 8): ("8-bit", BLUE_LIGHT, "s"),
    (4, 8): ("4-bit content, 8-bit RoPE", BLUE, "^"),
    (2, 4): ("2-bit content, 4-bit RoPE", "#0b2f5c", "v"),
}


def fig_kernel_latency(gpu: str = "rtx5060ti") -> bool:
    files = {g: RESULTS / f"kernel_latency_{gpu}_g{g}.csv" for g in (512, 64)}
    if not all(f.exists() for f in files.values()):
        return False
    data = {g: pd.read_csv(f) for g, f in files.items()}
    fold = data[512]
    ours = fold[fold.kernel == "ours"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.1), gridspec_kw={"wspace": 0.34})

    # (a) absolute latency at batch 8
    ax = axes[0]
    b8 = ours[ours.batch == 8]
    dense = fold[(fold.kernel == "torch-dense") & (fold.batch == 8)].sort_values("context")
    ax.plot(dense.context, dense.median_ms, color=LIGHT, marker="x", label="PyTorch bmm, bfloat16")
    for (c, r), (label, colour, marker) in PAIR_STYLE.items():
        d = b8[(b8.c_bits == c) & (b8.r_bits == r)].sort_values("context")
        ax.plot(d.context, d.median_ms, color=colour, marker=marker, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    k_ticks(ax, sorted(b8.context.unique()))
    ax.set_xlabel("cached tokens per sequence")
    ax.set_ylabel("read latency (ms)")
    ax.grid(True, which="major")
    # One legend for the whole figure: the same four cache formats appear in every panel.
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.09),
               handlelength=1.8, columnspacing=1.4)
    panel(ax, "a", "One layer, batch of 8")

    # (b), (c) latency relative to the exact cache versus total cached tokens
    for ax, g, letter, title in ((axes[1], 512, "b", "One scale per token"),
                                 (axes[2], 64, "c", "One scale per 64 coordinates")):
        d = data[g]
        d = d[d.kernel == "ours"].copy()
        d["total"] = d.batch * d.context
        base = d[(d.c_bits == 16) & (d.r_bits == 16)].set_index(["batch", "context"]).median_ms
        for (c, r), (label, colour, marker) in list(PAIR_STYLE.items())[1:]:
            sub = d[(d.c_bits == c) & (d.r_bits == r)]
            ratio = sub.set_index(["batch", "context"]).median_ms / base
            pts = ratio.reset_index()
            pts["total"] = pts.batch * pts.context
            pts = pts.groupby("total").median_ms.median().reset_index()  # same size, other shape
            ax.plot(pts.total, pts.median_ms, color=colour, marker=marker, label=label)
        ax.axhline(1.0, color=BLACK, linewidth=0.6, linestyle=(0, (3, 2)))
        ax.set_xscale("log", base=2)
        totals = [2**k for k in range(10, 21, 2)]
        ax.set_xticks(totals)
        ax.set_xticklabels([f"{t // 1024}K" if t < 2**20 else "1M" for t in totals])
        ax.minorticks_off()
        ax.set_ylim(0.5, 2.0)
        ax.set_xlabel("cached tokens in the batch")
        ax.set_ylabel("latency / exact cache")
        ax.grid(True, which="major")
        panel(ax, letter, title)
    for ax in axes[1:]:
        ax.text(2**9.9, 1.02, "slower", fontsize=6, color=GREY, va="bottom")
        ax.text(2**9.9, 0.98, "faster", fontsize=6, color=GREY, va="top")
    save(fig, f"kernel_latency_{gpu}")
    return True


# ----------------------------------------------------------------------
# Figure: cost of in-place demotion
# ----------------------------------------------------------------------
def fig_conversion_cost(gpu: str = "rtx5060ti") -> bool:
    f = RESULTS / f"conversion_cost_{gpu}.csv"
    if not f.exists():
        return False
    d = pd.read_csv(f)
    d = d[(d.path == "c") & (d.context == d.context.max())]
    order = [(16, 8), (8, 4), (4, 2), (16, 4), (16, 2)]
    rows = [d[(d.from_bits == a) & (d.to_bits == b)].iloc[0] for a, b in order]
    labels = [f"{a}→{b}" for a, b in order]
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    x = range(len(rows))
    kernel = [1e3 * r.kernel_seconds for r in rows]
    host = [1e3 * r.host_seconds for r in rows]
    ax.bar(x, kernel, width=0.6, color=BLUE, label="GPU kernel")
    ax.bar(x, host, width=0.6, bottom=kernel, color=LIGHT, label="host bookkeeping")
    read = 1e3 * rows[0].decode_read_s
    ax.axhline(read, color=BLACK, linewidth=0.6, linestyle=(0, (3, 2)),
               label="one decode read of the layer")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("demotion of the content path (bits per coordinate)")
    ax.set_ylabel("time for one layer (ms)")
    ax.set_ylim(0, 1.75 * max(k + h for k, h in zip(kernel, host)))
    ax.legend(loc="upper left", ncol=1, handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    batch, context = int(rows[0].batch), int(rows[0].context)
    ax.set_title(f"In-place demotion of {int(rows[0].pages):,} pages "
                 f"({batch} sequences of {context // 1024}K tokens)")
    save(fig, f"conversion_cost_{gpu}")
    return True


# ----------------------------------------------------------------------
# Figure: quality of fixed configurations and per-layer sensitivities
# ----------------------------------------------------------------------
def _valid(d: pd.DataFrame) -> pd.DataFrame:
    """Rows of a result file without the runs that ended in an error."""
    return d[d["error"].isna()] if "error" in d.columns else d


def fig_static_quality(model: str, group: int) -> bool:
    """(a) loss increase versus cache bytes of all fixed configurations,
    (b) measured sensitivity of every layer and path."""
    f = RESULTS / f"static_quality_{model}_g{group}.csv"
    sens_file = RESULTS / f"sensitivity_{model}_g{group}.json"
    if not (f.exists() and sens_file.exists()):
        return False
    d = _valid(pd.read_csv(f)).set_index("config")
    full = d.loc["bf16", "bytes_per_token"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.2), gridspec_kw={"wspace": 0.27, "width_ratios": [1.25, 1.0]})

    ax = axes[0]

    def draw(names, label, colour, marker, line="-", hollow=False, annotate=False, size=3.4):
        sub = d.loc[[n for n in names if n in d.index]].sort_values("bytes_per_token")
        if sub.empty:
            return
        x = 100 * sub.bytes_per_token / full
        ax.errorbar(x, sub.dnll, yerr=sub.dnll_se, color=colour, marker=marker, linestyle=line,
                    markersize=size, markerfacecolor="white" if hollow else colour, capsize=1.5,
                    elinewidth=0.6, linewidth=0.9 if line != "none" else 0, label=label)
        if annotate:
            for name, xi, yi in zip(sub.index, x, sub.dnll):
                ax.annotate(name, (xi, yi), textcoords="offset points", xytext=(3, 3), fontsize=5.5, color=GREY)

    names = list(d.index)
    draw([n for n in names if d.family[n] == "uniform"], "uniform (same bits in every layer)", GREY, "o", annotate=True)
    draw([n for n in names if n.startswith("opt@")], "static optimum (DP)", ORANGE, "s", line=(0, (3, 1.5)), hollow=True)
    draw([n for n in names if n.startswith("joint-ladder@")], "ladder without a separate RoPE budget", BLUE_LIGHT, "v", line=(0, (1, 1)))
    draw([n for n in names if n.startswith("ladder@")], "demotion ladder (ours)", BLUE, "o")
    draw(["snapmla"], "SnapMLA format (FP8 content)", ORANGE, "*", line="none", size=5.5)
    draw(["quantmla-rtn-C4R4", "quantmla-rtn-C2R4"], "QuantMLA quantiser (RTN)", ORANGE, "^", line="none")
    ax.axhline(0.0, color=BLACK, linewidth=0.5)
    ax.set_xscale("log")
    ticks = [12.5, 25, 50, 100]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}%" for t in ticks])
    ax.minorticks_off()
    top = max(d.dnll.max(), 1e-3)
    ax.set_yscale("symlog", linthresh=1e-3, linscale=0.6)
    ax.set_ylim(-1e-3, top * 1.6)
    ax.set_xlabel("cache bytes per token, relative to bfloat16")
    ax.set_ylabel("loss increase (nats per token)")
    ax.grid(True, which="major")
    ax.legend(loc="upper right", handlelength=2.0, labelspacing=0.25, borderaxespad=0.2)
    panel(ax, "a", "Fixed configurations, WikiText-103 test")

    ax = axes[1]
    table = pd.DataFrame(json.loads(sens_file.read_text())["rows"])
    floor = 1e-5
    for path, colour, name in (("c", BLUE, "content latent"), ("r", BLACK, "RoPE key")):
        for bits, line, marker in ((4, "-", "o"), (2, (0, (3, 1.5)), "^")):
            sub = table[(table.path == path) & (table.bits == bits)].sort_values("layer")
            ax.plot(sub.layer, sub.delta.clip(lower=floor), color=colour, linestyle=line, marker=marker,
                    markersize=2.6, label=f"{name}, {bits} bits")
    ax.set_yscale("log")
    ax.set_xlabel("layer")
    ax.set_ylabel("loss increase when only this\nlayer and path are lowered")
    ax.grid(True, which="major")
    ax.legend(loc="best", ncol=2, handlelength=2.0, labelspacing=0.25, columnspacing=1.0)
    panel(ax, "b", "Sensitivity by layer and path")
    save(fig, f"static_quality_{model}_g{group}")
    return True


# ----------------------------------------------------------------------
# Figure: serving under a changing budget
# ----------------------------------------------------------------------
POLICY_STYLE = {  # policy -> label, colour, marker, filled
    "bf16": ("exact (bfloat16)", BLACK, "o", True),
    "static-C8R8": ("static C8R8", ORANGE, "s", True),
    "static-C4R8": ("static C4R8", ORANGE, "D", True),
    "static-C4R4": ("static C4R4", ORANGE, "^", True),
    "static-C2R4": ("static C2R4", ORANGE, "v", True),
    "static-opt@C4R4": ("static optimum at C4R4 bytes", ORANGE, "s", False),
    "adaptive@C4R4": ("adaptive, floor C4R4 (ours)", BLUE, "o", True),
    "adaptive@C2R4": ("adaptive, floor C2R4 (ours)", BLUE, "v", True),
}


def fig_serving(model: str, trace: str) -> bool:
    """(a) memory against the budget over time, (b) tail latency versus loss increase,
    (c) time to first token and pre-emptions."""
    f = RESULTS / f"serving_{model}_{trace}.csv"
    tl_file = RESULTS / f"serving_{model}_{trace}_timeline.csv"
    if not (f.exists() and tl_file.exists()):
        return False
    d = _valid(pd.read_csv(f))
    tl = pd.read_csv(tl_file)
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.15), gridspec_kw={"wspace": 0.36, "width_ratios": [1.3, 1.0, 1.0]})

    # (a) one seed: bytes in use and the budget
    ax = axes[0]
    seed = int(d.seed.min())
    service = float(d.service_s.iloc[0])
    one = tl[tl.seed == seed]
    budget = one.sort_values("clock")
    ax.step(budget.clock / service, budget.budget / 2**30, where="post", color=BLACK, linewidth=0.8,
            linestyle=(0, (3, 1.5)), label="budget")
    for policy in ("bf16", "static-C4R4", "adaptive@C4R4"):
        sub = one[one.policy == policy].sort_values("clock")
        if sub.empty:
            continue
        label, colour, _, _ = POLICY_STYLE[policy]
        ax.plot(sub.clock / service, sub.bytes_used / 2**30, color=GREY if policy == "bf16" else colour,
                linewidth=0.8, label=label)
    ax.set_xlim(0, min(float(one.clock.max()) / service, 20))
    ax.set_xlabel("time (service times of a full batch)")
    ax.set_ylabel("cache memory (GiB)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.6, labelspacing=0.2,
              columnspacing=1.0, borderaxespad=0.1)
    ax.set_ylim(0, 1.45 * float(one.budget.max()) / 2**30)
    panel(ax, "a", f"Memory and budget, seed {seed}")

    # (b) tail latency against quality, mean and spread over seeds
    stats = d.groupby("policy").agg(
        dnll=("dnll_vs_bf16", "mean"), e2e=("e2e_p95", "mean"), e2e_sd=("e2e_p95", "std"),
        ttft=("ttft_p95", "mean"), ttft_sd=("ttft_p95", "std"), preempt=("preemptions", "mean"),
    ).fillna(0.0)
    ax = axes[1]
    for policy, (label, colour, marker, filled) in POLICY_STYLE.items():
        if policy not in stats.index:
            continue
        row = stats.loc[policy]
        ax.errorbar(row.dnll, row.e2e, yerr=row.e2e_sd, color=colour, marker=marker, markersize=4,
                    markerfacecolor=colour if filled else "white", capsize=1.5, elinewidth=0.6,
                    linestyle="none", label=label)
    ax.set_xlabel("loss increase over the exact cache (nats per token)")
    ax.set_ylabel("request latency, 95th percentile (s)")
    ax.grid(True, which="major")
    ax.set_ylim(bottom=0)
    panel(ax, "b", "Tail latency versus quality")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.62, 1.12), handlelength=1.2,
               columnspacing=1.2, labelspacing=0.25)

    # (c) queueing: time to first token, with the number of pre-emptions
    ax = axes[2]
    shown = [p for p in POLICY_STYLE if p in stats.index]
    for i, policy in enumerate(shown):
        _, colour, _, filled = POLICY_STYLE[policy]
        row = stats.loc[policy]
        ax.bar(i, row.ttft, yerr=row.ttft_sd, width=0.65, color=colour if filled else "white",
               edgecolor=colour, linewidth=0.8, error_kw={"elinewidth": 0.6, "capsize": 1.5})
        ax.text(i, row.ttft + row.ttft_sd, f"{row.preempt:.0f}", ha="center", va="bottom", fontsize=5.5, color=GREY)
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels([POLICY_STYLE[p][0].split(" (")[0].replace("static optimum at C4R4 bytes", "static opt.")
                        .replace("adaptive, floor ", "adapt. ").replace("static ", "") for p in shown],
                       rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("time to first token,\n95th percentile (s)")
    ax.set_ylim(0, 1.18 * float((stats.ttft + stats.ttft_sd).max()))
    panel(ax, "c", "Queueing (numbers: pre-emptions)")
    save(fig, f"serving_{model}_{trace}")
    return True


# ----------------------------------------------------------------------
# Registry: one entry per figure whose input files exist
# ----------------------------------------------------------------------
def _tags(pattern: str) -> list[tuple[str, ...]]:
    """Groups of ``pattern`` (a regular expression) for every matching file name in ``RESULTS``."""
    found = []
    if RESULTS.exists():
        for f in sorted(RESULTS.iterdir()):
            m = re.fullmatch(pattern, f.name)
            if m:
                found.append(m.groups())
    return found


def all_figures() -> dict:
    figures = {}
    for (gpu,) in _tags(r"kernel_latency_(.+)_g512\.csv"):
        figures[f"kernel_latency_{gpu}"] = lambda gpu=gpu: fig_kernel_latency(gpu)
    for (gpu,) in _tags(r"conversion_cost_(.+)\.csv"):
        figures[f"conversion_cost_{gpu}"] = lambda gpu=gpu: fig_conversion_cost(gpu)
    for model, group in _tags(r"static_quality_(.+)_g(\d+)\.csv"):
        figures[f"static_quality_{model}_g{group}"] = lambda m=model, g=int(group): fig_static_quality(m, g)
    for model, trace in _tags(r"serving_(.+)_(dips|walk|tight|constant)\.csv"):
        figures[f"serving_{model}_{trace}"] = lambda m=model, t=trace: fig_serving(m, t)
    return figures


def main() -> None:
    setup_style()
    wanted = sys.argv[1:]
    figures = all_figures()
    if not figures:
        print(f"no result files in {RESULTS}")
    for name, fn in figures.items():
        if wanted and not any(w in name for w in wanted):
            continue
        if not fn():
            print(f"skipped {name}: input files incomplete")


if __name__ == "__main__":
    main()

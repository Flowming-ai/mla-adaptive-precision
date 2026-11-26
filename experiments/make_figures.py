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
        max_pow = 22 if d.total.max() >= 2**21 else 20
        step = 3 if max_pow == 22 else 2
        totals = [2**k for k in range(10, max_pow + 1, step)]
        ax.set_xticks(totals)
        ax.set_xticklabels([f"{t // 1024}K" if t < 2**20 else f"{t // 2**20}M" for t in totals])
        ax.minorticks_off()
        hi = max(1.9, float(d.groupby(["batch", "context"]).median_ms.max().div(base).max()) * 1.08)
        ax.set_ylim(0.32, min(hi, 3.0))
        ax.set_xlabel("cached tokens in the batch")
        ax.set_ylabel("latency / exact cache")
        ax.grid(True, which="major")
        panel(ax, letter, title)
    for ax in axes[1:]:
        ax.text(2**9.9, 1.02, "slower", fontsize=6, color=GREY, va="bottom")
        ax.text(2**9.9, 0.98, "faster", fontsize=6, color=GREY, va="top")
    save(fig, f"kernel_latency_{gpu}")
    return True


GPU_NAMES = {"rtx5060ti": "RTX 5060 Ti (448 GB/s)", "h200": "H200 (4.8 TB/s)"}


def fig_kernel_gpus() -> bool:
    """Read latency relative to the exact cache on every GPU that was measured (one scale per token)."""
    gpus = [g for g in GPU_NAMES if (RESULTS / f"kernel_latency_{g}_g512.csv").exists()]
    if len(gpus) < 2:
        return False
    fig, axes = plt.subplots(1, len(gpus), figsize=(COL, 1.45), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, gpu, letter in zip(axes, gpus, "ab"):
        d = pd.read_csv(RESULTS / f"kernel_latency_{gpu}_g512.csv")
        d = d[d.kernel == "ours"]
        base = d[(d.c_bits == 16) & (d.r_bits == 16)].set_index(["batch", "context"]).median_ms
        for (c, r), (label, colour, marker) in list(PAIR_STYLE.items())[1:]:
            sub = d[(d.c_bits == c) & (d.r_bits == r)]
            pts = (sub.set_index(["batch", "context"]).median_ms / base).dropna().reset_index()
            pts["total"] = pts.batch * pts.context
            pts = pts.groupby("total").median_ms.median().reset_index()  # same size, other shape
            ax.plot(pts.total, pts.median_ms, color=colour, marker=marker, markersize=2.4,
                    label=f"{c} / {r}")
        ax.axhline(1.0, color=BLACK, linewidth=0.6, linestyle=(0, (3, 2)))
        ax.set_xscale("log", base=2)
        totals = [2**k for k in range(10, 23, 3)]
        ax.set_xticks(totals)
        ax.set_xticklabels([f"{t // 1024}K" if t < 2**20 else f"{t // 2**20}M" for t in totals])
        ax.minorticks_off()
        ax.set_ylim(0.32, 1.9)
        ax.set_xlabel("cached tokens in the batch")
        ax.grid(True, which="major")
        panel(ax, letter, GPU_NAMES[gpu])
    axes[0].set_ylabel("read latency / exact cache")
    axes[0].legend(loc="upper right", handlelength=1.4, labelspacing=0.25, borderaxespad=0.1,
                   title="content / RoPE bits", title_fontsize=6)
    save(fig, "kernel_latency_gpus")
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
# Figure: the storage format (design study and its mechanism)
# ----------------------------------------------------------------------
FORMAT_ROWS = [  # (candidate without the bit width, label)
    ("rise{b}.g512", "mid-rise"),
    ("tread{b}.g512", "mid-tread"),
    ("rise{b}.g512.eq", "equalised + mid-rise"),
    ("affine{b}.g64", "affine, 8 scales [QuantMLA]"),
    ("affine{b}.g64.nhad", "rotated + affine [QuaRot]"),
    ("rise{b}.g512.had", "rotated + mid-rise (ours)"),
]


def fig_codec_study(model: str, column: bool = False) -> bool:
    """(a) loss of each storage format of the content latent; (b) what three of them do to a layer.

    ``column`` draws panel (a) alone at the width of one text column (the version in the report).
    """
    f = RESULTS / f"codec_study_{model}.csv"
    if not f.exists():
        return False
    d = pd.read_csv(f).set_index("candidate")
    # "g512" in FORMAT_ROWS stands for one scale per token; the files name the width of the model.
    widths = [int(m.group(1)) for c in d.index if (m := re.fullmatch(r"rise4\.g(\d+)", c))]
    if not widths:
        return False
    token = f".g{max(widths)}"
    names = lambda cand, bits: cand.format(b=bits).replace(".g512", token)
    shift_file = RESULTS / f"attention_shift_{model}.csv"
    panels = 2 if shift_file.exists() and not column else 1
    fig, axes = plt.subplots(1, panels, figsize=(WIDE if panels == 2 else COL, 1.9 if panels == 2 else 1.55),
                             gridspec_kw={"width_ratios": [1.5, 1.0][:panels], "wspace": 0.55})
    axes = [axes] if panels == 1 else list(axes)

    # (a) one row per format, one marker per bit width, logarithmic loss axis
    ax = axes[0]
    rows = [(c, label) for c, label in FORMAT_ROWS if names(c, 4) in d.index and names(c, 2) in d.index]
    floor = 2e-4  # losses below the resolution of the measurement are drawn at this value
    for y, (cand, _) in enumerate(rows):
        for bits, colour, filled in ((4, BLUE, True), (2, ORANGE, True)):
            r = d.loc[names(cand, bits)]
            x = max(float(r.dnll), floor)
            ax.plot([x], [y], marker="o", markersize=4.2, color=colour,
                    markerfacecolor=colour if filled else "white", linestyle="none",
                    label=f"{bits} bits" if y == 0 else None)
            ax.text(x * 1.35, y, f"{float(r.dnll):+.4f}" if abs(r.dnll) < 0.1 else f"{float(r.dnll):+.2f}",
                    va="center", ha="left", fontsize=5.5, color=colour)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for _, label in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(floor * 0.7, 60)
    ax.set_xlabel("loss increase over the exact cache (nats)")
    ax.grid(axis="x")
    ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    if column:
        ax.set_title("Content latent, one format in all layers")
    else:
        panel(ax, "a", "Content latent, one format in all layers")

    # (b) the most affected layer at 2 bits: change of the layer output and of the attention mass
    if panels == 2:
        ax = axes[1]
        s = pd.read_csv(shift_file)
        picks = [(names(c, 2), label) for c, label in FORMAT_ROWS
                 if c in ("rise{b}.g512", "tread{b}.g512", "rise{b}.g512.had")]
        picks = [(c, label) for c, label in picks if (s.candidate == c).any()]
        if not picks:
            return False
        worst = s[s.candidate == picks[0][0]].sort_values("output_error").iloc[-1].layer
        sel = s[s.layer == worst].set_index("candidate")
        y = range(len(picks))
        ax.barh(list(y), [sel.loc[c].output_error for c, _ in picks], height=0.55, color=BLUE)
        for i, (c, _) in enumerate(picks):
            r = sel.loc[c]
            ax.text(r.output_error * 1.15, i, f"KL {r.kl:.2f}, mass {r.mass_change:+.2f}",
                    va="center", ha="left", fontsize=5.5, color=BLACK)
        ax.set_yticks(list(y))
        ax.set_yticklabels([label.replace(" (ours)", "") for _, label in picks])
        ax.invert_yaxis()
        ax.set_xscale("log")
        shown = [sel.loc[c].output_error for c, _ in picks]
        ax.set_xlim(min(shown) / 10, max(shown) * 60)
        ax.set_xlabel("change of the layer output (relative, squared)")
        panel(ax, "b", f"Layer {int(worst)} at 2 bits")
    save(fig, f"codec_study_{model}" + ("_col" if column else ""))
    return True


# ----------------------------------------------------------------------
# Figure: quality of fixed configurations and per-layer sensitivities
# ----------------------------------------------------------------------
def _valid(d: pd.DataFrame) -> pd.DataFrame:
    """Rows of a result file without the runs that ended in an error."""
    return d[d["error"].isna()] if "error" in d.columns else d


def fig_static_quality(model: str, group: int, column: bool = False) -> bool:
    """(a) loss increase versus cache bytes of the fixed configurations,
    (b) measured sensitivity of every layer and path.

    ``column`` draws panel (a) alone at the width of one column (the version
    the report uses).
    """
    f = RESULTS / f"static_quality_{model}_g{group}.csv"
    sens_file = RESULTS / f"sensitivity_{model}_g{group}.json"
    if not (f.exists() and sens_file.exists()):
        return False
    d = _valid(pd.read_csv(f)).set_index("config")
    if not any(n.startswith("ladder@") for n in d.index):
        return False
    full = d.loc["bf16", "bytes_per_token"]
    if column:
        fig, ax = plt.subplots(figsize=(COL, 1.8))
        axes = [ax]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.15),
                                 gridspec_kw={"wspace": 0.27, "width_ratios": [1.25, 1.0]})

    ax = axes[0]

    def draw(names, label, colour, marker, line="-", hollow=False, size=3.4, zorder=2):
        sub = d.loc[[n for n in names if n in d.index]].sort_values("bytes_per_token")
        if sub.empty:
            return sub
        x = 100 * sub.bytes_per_token / full
        ax.errorbar(x, sub.dnll, yerr=sub.dnll_se, color=colour, marker=marker, linestyle=line,
                    markersize=size, markerfacecolor="white" if hollow else colour, capsize=1.5,
                    elinewidth=0.6, linewidth=0.9 if line != "none" else 0, label=label, zorder=zorder)
        return sub

    # The plan with 2 bits on both paths is left out: it loses twenty times as
    # much as anything else here (the text gives the number).
    names = [n for n in d.index if not n.endswith("C2R2")]
    # Three ladders evaluated at the same budgets: without sensitivities (it passes
    # through the uniform plans), from the table entry by entry, and from the
    # estimates of the project.  The uniform plans are marked and named.
    draw([n for n in names if n.startswith("flat-ladder@")], "ladder, no sensitivities", GREY, "o", size=2.2)
    draw([n for n in names if n.startswith("nopool-ladder@")], "ladder, entries one by one", ORANGE, "s",
         line=(0, (3, 1.5)), hollow=True, size=2.6)
    draw([n for n in names if n.startswith("ladder@")], "ladder, calibrated (ours)", BLUE, "o", zorder=3,
         size=2.6)
    uniform = draw([n for n in names if d.family[n] == "uniform"], "uniform plans", GREY, "D", line="none",
                   size=3.4, zorder=4)
    draw(["snapmla"], "SnapMLA format", BLACK, "*", line="none", size=5.5)
    draw(["quantmla-rtn-C4R4", "quantmla-rtn-C2R4"], "QuantMLA-RTN", BLACK, "^", line="none")
    draw(["quarot-C4R4", "quarot-C2R4"], "QuaRot of QuantMLA", BLACK, "v", line="none", hollow=True)
    # Name the uniform plans by their bit widths (content / RoPE key), below and
    # to the left of the marker, where no curve runs.
    for name, row in uniform.iterrows():
        c_bits, r_bits = name[1:].split("R")
        # (2/8 sits between two curves: its label goes above and to the right.)
        offset, align = ((4, 4), "left") if name == "C2R8" else ((-3, -7), "right")
        ax.annotate(f"{c_bits}/{r_bits}", (100 * row.bytes_per_token / full, row.dnll), textcoords="offset points",
                    xytext=offset, ha=align, fontsize=5.3, color=GREY)
    ax.axhline(0.0, color=BLACK, linewidth=0.5)
    ax.set_xscale("log")
    ticks = [15, 20, 30, 40, 60]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}%" for t in ticks])
    ax.set_xlim(12.6, 64)
    ax.minorticks_off()
    shown = d.dnll[[n for n in names if d.family[n] in ("uniform", "layerwise", "baseline", "ablation")
                    and not n.endswith(("-noprotect", "-ourbasis", "-nowindow", "-nosink"))
                    and not n.startswith("joint-ladder@")]]
    ax.set_yscale("symlog", linthresh=1e-3, linscale=0.6)
    ax.set_ylim(-1e-3, max(shown.max(), 1e-3) * 3)
    ax.set_xlabel("cache bytes per token, relative to bfloat16")
    ax.set_ylabel("loss increase (nats per token)")
    ax.grid(True, which="major")
    ax.legend(loc="upper right", ncol=1, handlelength=1.6, labelspacing=0.2, borderaxespad=0.1, fontsize=6.0)
    if column:
        save(fig, f"static_quality_{model}_g{group}_col")
        return True
    panel(ax, "a", "Fixed plans, WikiText-103 test")

    ax = axes[1]
    est_file = RESULTS / f"estimates_{model}_g{group}.csv"
    if est_file.exists():
        # Measured entries (markers with their standard errors) and the estimates
        # the allocators use (lines), for three groups of entries.
        est = pd.read_csv(est_file)
        series = (("c", 4, GREY, "s", "content, 4 bits"), ("c", 2, BLUE, "o", "content, 2 bits"),
                  ("r", 2, BLACK, "^", "RoPE key, 2 bits"))
        for path, bits, colour, marker, name in series:
            sub = est[(est.path == path) & (est.bits == bits)].sort_values("layer")
            ax.errorbar(sub.layer, sub.measured, yerr=sub.stderr, color=colour, marker=marker, linestyle="none",
                        markersize=2.4, markerfacecolor="white", markeredgewidth=0.6, elinewidth=0.5, capsize=0)
            ax.plot(sub.layer, sub.estimate, color=colour, linewidth=1.1, label=name)
        shown = est[est.bits <= 4]
        ax.set_yscale("symlog", linthresh=1e-4, linscale=0.7)
        ax.set_ylim(min(-2e-4, 1.5 * shown.measured.min()), max(shown.measured.max(), 1e-3) * 30)
        ax.axhline(0.0, color=BLACK, linewidth=0.5)
        layers = sorted(est.layer.unique())
        title = "Entries (markers) and estimates (lines)"
    else:
        table = pd.DataFrame(json.loads(sens_file.read_text())["rows"])
        floor = 1e-5
        for path, colour, name in (("c", BLUE, "content"), ("r", BLACK, "RoPE key")):
            for bits, line, marker in ((4, "-", "o"), (2, (0, (3, 1.5)), "^")):
                sub = table[(table.path == path) & (table.bits == bits)].sort_values("layer")
                ax.plot(sub.layer, sub.delta.clip(lower=floor), color=colour, linestyle=line, marker=marker,
                        markersize=2.6, label=f"{name}, {bits} bits")
        ax.set_yscale("log")
        low_bits = table[table.bits <= 4]
        ax.set_ylim(floor * 0.6, max(low_bits.delta.max(), 1e-3) * 40)  # head room for the legend
        layers = sorted(table.layer.unique())
        title = "Sensitivity by layer and path"
    ax.set_xticks(layers[:: max(1, len(layers) // 9)])
    ax.set_xlabel("layer")
    ax.set_ylabel("loss increase when only this\nlayer and path are lowered")
    ax.grid(True, which="major")
    ax.legend(loc="upper center", ncol=2, handlelength=2.0, labelspacing=0.25, columnspacing=1.0,
              borderaxespad=0.2)
    panel(ax, "b", title)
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
    # Short labels: the legend of this panel has to fit above the curves.
    for policy, label in (("bf16", "exact"), ("static-C4R4", "static 4/4"), ("adaptive@C4R4", "adaptive (ours)")):
        sub = one[one.policy == policy].sort_values("clock")
        if sub.empty:
            continue
        colour = POLICY_STYLE[policy][1]
        ax.plot(sub.clock / service, sub.bytes_used / 2**30, color=GREY if policy == "bf16" else colour,
                linewidth=0.8, label=label)
    ax.set_xlim(0, min(float(one.clock.max()) / service, 20))
    ax.set_xlabel("time (service times of a full batch)")
    ax.set_ylabel("cache memory (GiB)")
    ax.legend(loc="upper right", ncol=2, handlelength=1.4, labelspacing=0.2, columnspacing=0.9,
              borderaxespad=0.1, fontsize=6.0)
    ax.set_ylim(0, 1.45 * float(one.budget.max()) / 2**30)  # head room for the legend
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
    ax.set_xlabel("loss increase (nats per token)")
    ax.set_ylabel("request latency, p95 (s)")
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
        pre_txt = (
            "0"
            if row.preempt == 0
            else (f"{row.preempt:.1f}" if row.preempt < 10 or row.preempt % 1 else f"{row.preempt:.0f}")
        )
        ax.text(i, row.ttft + row.ttft_sd, pre_txt, ha="center", va="bottom", fontsize=5.5, color=GREY)
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels([POLICY_STYLE[p][0].split(" (")[0].replace("static optimum at C4R4 bytes", "static opt.")
                        .replace("adaptive, floor ", "adapt. ").replace("static ", "") for p in shown],
                       rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("time to first token, p95 (s)")
    ax.set_ylim(0, 1.18 * float((stats.ttft + stats.ttft_sd).max()))
    panel(ax, "c", "Queueing (numbers: pre-emptions)")
    save(fig, f"serving_{model}_{trace}")
    return True


# ----------------------------------------------------------------------
# Figure: system overview (a drawing, no input data)
# ----------------------------------------------------------------------
BLUE_DARK = "#0b2f5c"


def fig_overview() -> bool:
    """Schematic of the three parts of the system: paged cache, control, read."""
    from matplotlib.patches import FancyArrowPatch, Rectangle

    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.05), gridspec_kw={"wspace": 0.06, "width_ratios": [1.25, 1.0, 1.0]})
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

    def box(ax, x, y, w, h, face="white", edge=BLACK, text=None, size=6.0, colour=BLACK, **kw):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=0.6, **kw))
        if text:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=colour)

    def arrow(ax, a, b, colour=BLACK, style="-|>", width=0.7):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=6, linewidth=width,
                                     color=colour, shrinkA=0, shrinkB=0))

    # (a) pages of one sequence; the height of a page is its size in memory
    ax = axes[0]
    ax.set_title("(a) Paged latent cache", loc="left")
    ax.text(0.2, 5.7, "one sequence: pages of 64 rotated latents, height = bytes", fontsize=5.8, color=GREY,
            va="center")
    base, w, gap = 3.0, 0.78, 0.09
    pages = [("16", LIGHT)] + [("2", BLUE_DARK)] * 3 + [("4", BLUE)] * 2 + [("8", BLUE_LIGHT)] * 2 + [("16", LIGHT)] * 3
    height = {"16": 1.9, "8": 0.95, "4": 0.48, "2": 0.24}
    for i, (bits, face) in enumerate(pages):
        x = 0.2 + i * (w + gap)
        tail = i == len(pages) - 1
        box(ax, x, base, w, height[bits], face="white" if tail else face, hatch="////" if tail else None,
            edge=GREY if tail else BLACK)
        ax.text(x + w / 2, base + height[bits] + 0.1, bits, ha="center", va="bottom", fontsize=5.6)

    def under(i0, i1, text):
        x0, x1 = 0.2 + i0 * (w + gap), 0.2 + i1 * (w + gap) + w
        ax.plot([x0, x0, x1, x1], [base - 0.1, base - 0.22, base - 0.22, base - 0.1], color=GREY, linewidth=0.5)
        ax.text((x0 + x1) / 2, base - 0.3, text, ha="center", va="top", fontsize=5.8)

    under(0, 0, "sink")
    under(1, 7, "aged pages (2, 4, 8 bit)")
    under(8, 9, "recent")
    under(10, 10, "tail")
    # in-place demotion of one block
    box(ax, 0.2, 0.75, 3.5, 0.85, face=LIGHT, text="bfloat16 page")
    arrow(ax, (3.85, 1.17), (5.35, 1.17))
    ax.text(4.6, 1.27, "demote", ha="center", va="bottom", fontsize=5.8)
    box(ax, 5.5, 0.75, 1.75, 0.85, face=BLUE_LIGHT, text="8 bit")
    box(ax, 7.25, 0.75, 1.75, 0.85, face="white", edge=GREY, linestyle=(0, (2, 1.5)), text="freed", colour=GREY)
    ax.text(0.2, 0.5, "in place; freed tails are merged by compaction", fontsize=5.8, color=GREY, va="top")

    # (b) control: budget, usage, ladder
    ax = axes[1]
    ax.set_title("(b) Control", loc="left")
    ax.plot([0.5, 3.4, 3.4, 6.6, 6.6, 9.6], [5.3, 5.3, 4.1, 4.1, 5.3, 5.3], color=BLACK, linewidth=0.8,
            linestyle=(0, (3, 1.5)))
    ax.plot([0.5, 2.2, 3.4, 3.45, 6.6, 8.2, 9.6], [4.3, 5.05, 5.15, 3.95, 4.0, 4.9, 5.12], color=BLUE, linewidth=1.0)
    ax.text(9.6, 5.42, "budget $B(t)$", ha="right", va="bottom", fontsize=5.8)
    ax.text(5.0, 3.82, "bytes in use", ha="center", va="top", fontsize=5.8, color=BLUE)
    ax.text(0.5, 2.95, "demotion ladder: steps ordered by\nloss increase per byte saved", fontsize=5.8,
            color=GREY, va="center")
    rungs = ["L21 RoPE 16→8 bit", "L21 content 16→8 bit", "L4 content 16→8 bit", "L21 content 8→4 bit"]
    for i, text in enumerate(rungs):
        box(ax, 0.5, 1.95 - i * 0.5, 5.2, 0.44, face=BLUE_LIGHT if i < 2 else "white", text=text, size=5.6)
    arrow(ax, (6.1, 2.35), (6.1, 1.5), colour=BLUE)
    ax.text(6.4, 1.92, "over budget:\nnext rungs", fontsize=5.6, va="center", color=BLUE)
    arrow(ax, (6.1, 0.45), (6.1, 1.25), colour=GREY)
    ax.text(6.4, 0.85, "slack: new\npages exact", fontsize=5.6, va="center", color=GREY)

    # (c) read: one kernel per precision pair, exact merge
    ax = axes[2]
    ax.set_title("(c) Read", loc="left")
    box(ax, 0.0, 2.45, 2.0, 1.1, text="queries", size=5.8)
    kernels = [("exact pages", LIGHT, BLACK), ("4-bit content\n8-bit RoPE", BLUE, "white"),
               ("2-bit content\n4-bit RoPE", BLUE_DARK, "white")]
    for i, (text, face, colour) in enumerate(kernels):
        y = 4.15 - i * 1.7
        box(ax, 2.9, y, 3.7, 1.1, face=face, text=text, colour=colour, size=5.8)
        arrow(ax, (2.0, 3.0), (2.9, y + 0.55))
        arrow(ax, (6.6, y + 0.55), (7.5, 3.0))
    box(ax, 7.5, 2.45, 2.3, 1.1, text="exact\nmerge", size=5.8)
    ax.text(4.75, 5.62, "one kernel per precision pair", ha="center", fontsize=5.8, color=GREY)
    ax.text(4.75, 0.3, "codes de-quantized in registers", ha="center", fontsize=5.8, color=GREY)
    save(fig, "overview")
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
    figures = {"overview": fig_overview, "kernel_latency_gpus": fig_kernel_gpus}
    for (gpu,) in _tags(r"kernel_latency_(.+)_g512\.csv"):
        figures[f"kernel_latency_{gpu}"] = lambda gpu=gpu: fig_kernel_latency(gpu)
    for (gpu,) in _tags(r"conversion_cost_(.+)\.csv"):
        figures[f"conversion_cost_{gpu}"] = lambda gpu=gpu: fig_conversion_cost(gpu)
    for (model,) in _tags(r"codec_study_((?:(?!_latents).)+)\.csv"):
        figures[f"codec_study_{model}"] = lambda m=model: fig_codec_study(m)
        figures[f"codec_study_{model}_col"] = lambda m=model: fig_codec_study(m, column=True)
    for model, group in _tags(r"static_quality_(.+)_g(\d+)\.csv"):
        figures[f"static_quality_{model}_g{group}"] = lambda m=model, g=int(group): fig_static_quality(m, g)
        figures[f"static_quality_{model}_g{group}_col"] = lambda m=model, g=int(group): fig_static_quality(m, g, True)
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

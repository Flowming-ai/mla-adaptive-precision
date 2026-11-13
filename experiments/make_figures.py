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

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = REPO / "results", REPO / "figures"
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
    FIGURES.mkdir(exist_ok=True)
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


FIGURES_ALL = {
    "kernel_latency": fig_kernel_latency,
    "conversion_cost": fig_conversion_cost,
}


def main() -> None:
    setup_style()
    wanted = sys.argv[1:]
    for name, fn in FIGURES_ALL.items():
        if wanted and not any(w in name for w in wanted):
            continue
        if not fn():
            print(f"skipped {name}: input files not found in results/")


if __name__ == "__main__":
    main()

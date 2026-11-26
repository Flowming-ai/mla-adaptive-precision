"""Sweep the decode-read latency over context length, batch size and cache precision.

Example (writes ``results/kernel_latency_<gpu>.csv`` and ``..._env.json``)::

    python experiments/kernel_latency.py --contexts 1024 4096 16384 --batches 1 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mlakv.bench.kernel_latency import measure_dense_torch, measure_read, one_layer_config
from mlakv.config import deepseek_v2_lite
from mlakv.utils.env import gpu_tag
from mlakv.utils.run import RESULTS, write_rows

# (content bits, RoPE bits).  (8, 16) has the byte count of SnapMLA's layout
# (8-bit content, bfloat16 RoPE key); (4, 4) that of QuantMLA's C4R4.
DEFAULT_PAIRS = [(16, 16), (8, 16), (8, 8), (4, 8), (4, 4), (2, 4), (2, 2)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--contexts", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--pairs", type=str, nargs="+", default=None,
                    help="precision pairs as C,R (e.g. 4,8); default: the standard seven")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--split-pages", type=int, default=0,
                    help="pages per split-KV program (0 = SM-aware auto)")
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--num-warps", type=int, default=None)
    ap.add_argument("--recent-pages", type=int, default=2)
    ap.add_argument("--content-group", type=int, default=None,
                    help="content coordinates per scale (default 64; 512 = one scale per token)")
    ap.add_argument("--max-cache-gib", type=float, default=None,
                    help="skip configurations whose bfloat16 cache would exceed this size")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    pairs = DEFAULT_PAIRS if args.pairs is None else [tuple(map(int, p.split(","))) for p in args.pairs]
    config = one_layer_config(deepseek_v2_lite())
    out = args.out or RESULTS / f"kernel_latency_{gpu_tag()}{args.tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    limit = args.max_cache_gib if args.max_cache_gib is not None else 0.4 * free_gib

    rows = []
    for batch in args.batches:
        for context in args.contexts:
            bf16_gib = batch * context * config.latent_dim * 2 / 2**30
            if bf16_gib > limit:
                print(f"skip B={batch} N={context}: {bf16_gib:.1f} GiB cache exceeds the limit")
                continue
            dense = measure_dense_torch(config, batch, context, reps=args.reps)
            rows.append({"kernel": "torch-dense", "batch": batch, "context": context,
                         "c_bits": 16, "r_bits": 16, "median_ms": dense})
            print(f"B={batch:3d} N={context:6d} torch-dense bf16      {dense:8.3f} ms")
            for c_bits, r_bits in pairs:
                res = measure_read(
                    config, batch, context, c_bits, r_bits, reps=args.reps,
                    split_pages=args.split_pages, block=args.block, num_warps=args.num_warps,
                    recent_pages=args.recent_pages, content_group=args.content_group,
                )
                rows.append({"kernel": "ours", **res.as_row()})
                print(f"B={batch:3d} N={context:6d} ours C{c_bits:<2d}R{r_bits:<2d}            "
                      f"{res.median_ms:8.3f} ms   {res.gb_per_s:7.1f} GB/s   "
                      f"[{res.p05_ms:.3f}, {res.p95_ms:.3f}]")
    fields = sorted({k for row in rows for k in row}, key=lambda k: (k != "kernel", k))
    # Same column order for every row; the environment (with the rounding rule
    # of the codes) goes next to the file like for every other experiment.
    write_rows(out, [{k: row.get(k, "") for k in fields} for row in rows], vars(args))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

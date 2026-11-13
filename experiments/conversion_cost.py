"""Cost of lowering the precision of cached pages (the "conversion cost").

For one layer of a cache with the widths of the chosen model, the script times
every conversion the controller can issue (16->8, 8->4, 4->2 and the direct
jumps) on all demotable pages at once and reports

* total seconds and the part spent in the GPU kernel (the rest is host-side
  bookkeeping: allocation, page tables, work lists), with the implied throughputs,
* GiB freed per second,
* the time of one decode read of the same cache before the conversion, as a
  yardstick: "a conversion of the whole layer costs as much as x decode reads".

Timing includes the host-side work of a conversion (allocation, page-table
update, work-list upload) because the serving engine pays for it as well.
Output: ``results/conversion_cost_<gpu>.csv``.
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from mlakv.bench.kernel_latency import build_cache, one_layer_config
from mlakv.config import deepseek_v2_lite
from mlakv.utils.env import gpu_tag
from mlakv.utils.run import RESULTS, write_rows

CONVERSIONS = [(16, 8), (8, 4), (4, 2), (16, 4), (16, 2), (8, 2)]


def time_read(cache, config, batch: int, reps: int = 20) -> float:
    H, dc, dr = config.num_attention_heads, config.kv_lora_rank, config.qk_rope_head_dim
    q_c = torch.randn(batch, H, dc, device="cuda").to(torch.bfloat16) * 0.05
    q_r = torch.randn(batch, H, dr, device="cuda").to(torch.bfloat16) * 0.05
    for _ in range(5):
        cache.read(0, q_c, q_r)
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        cache.read(0, q_c, q_r)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--contexts", type=int, nargs="+", default=[4096, 16384])
    ap.add_argument("--content-group", type=int, default=512)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    config = one_layer_config(deepseek_v2_lite())

    rows = []
    for context in args.contexts:
        for path in ("c", "r"):
            for src, dst in CONVERSIONS:
                samples = []
                for rep in range(args.reps + 1):  # the first repetition compiles the kernels
                    # Build the cache at the source precision of this path.
                    cb, rb = (src, 16) if path == "c" else (16, src)
                    cache = build_cache(config, args.batch, context, cb, rb, recent_pages=0,
                                        content_group=args.content_group, seed=rep)
                    read_s = time_read(cache, config, args.batch)
                    pages = [(s, p) for s in range(args.batch) for p in range(cache.num_pages(s) - 1)]
                    src_bytes = len(pages) * cache.page_bytes(0 if path == "c" else 1, src)
                    cache.profile = True  # also time the GPU kernel on its own
                    cache.stats.kernel_seconds = 0.0
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    freed = cache.demote(0, path, pages, dst)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    if rep:
                        samples.append((dt, read_s, cache.stats.kernel_seconds))
                    del cache
                    torch.cuda.empty_cache()
                dt = statistics.median(s[0] for s in samples)
                read_s = statistics.median(s[1] for s in samples)
                kernel = statistics.median(s[2] for s in samples)
                rows.append({
                    "kernel_seconds": kernel, "host_seconds": dt - kernel,
                    "kernel_gib_per_s": src_bytes / 2**30 / kernel,
                    "batch": args.batch, "context": context, "path": path, "from_bits": src,
                    "to_bits": dst, "pages": len(pages), "source_gib": src_bytes / 2**30,
                    "freed_gib": freed / 2**30, "seconds": dt,
                    "source_gib_per_s": src_bytes / 2**30 / dt, "freed_gib_per_s": freed / 2**30 / dt,
                    "decode_read_s": read_s, "reads_equivalent": dt / read_s,
                    "content_group": args.content_group,
                })
                print(f"N={context:6d} {path} {src:2d}->{dst}: {1e3 * dt:7.2f} ms for "
                      f"{src_bytes / 2**20:8.1f} MiB  (kernel {1e3 * kernel:6.2f} ms = "
                      f"{rows[-1]['kernel_gib_per_s']:6.1f} GiB/s; "
                      f"total = {rows[-1]['reads_equivalent']:.1f} decode reads)", flush=True)
    write_rows(RESULTS / f"conversion_cost_{gpu_tag()}.csv", rows, vars(args))


if __name__ == "__main__":
    main()

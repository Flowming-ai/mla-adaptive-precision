"""End-to-end latency of one decode step of the full model versus context length and precision.

The kernel benchmark isolates the cache read; this one measures what a user
sees: one batched ``model.step`` (all layers: projections, cache read,
feed-forward / mixture of experts, LM head) and the share of it spent reading
the cache.  The cache is filled with random latents - the cost of a step does
not depend on the values - and every full page outside the protected window is
stored with the given uniform precision.

Output: ``results/e2e_decode_<model>_<gpu>.csv``.

With ``--trace-batch B --trace-context N`` the script also records a profiler
trace of three decode steps for every precision pair at that operating point:

* ``results/traces/decode_<model>_<gpu>_B<B>_N<N>_C<c>R<r>.json.gz``  Chrome trace
  (open with ``chrome://tracing`` or https://ui.perfetto.dev) with every CPU
  operator and every GPU kernel, including the Triton kernels of the cache;
* ``..._ops.csv``  the same steps aggregated per operation (calls, CPU and GPU time).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import shutil
import statistics
import time

import torch

from mlakv.cache.arena import ArenaCache
from mlakv.eval.generate import PlanRule
from mlakv.kernels.warmup import warm_kernels
from mlakv.policy.plan import Plan
from mlakv.utils.env import gpu_tag
from mlakv.utils.run import RESULTS, geometry_of, load_model, model_tag, write_rows

PAIRS = [(16, 16), (8, 16), (8, 8), (4, 8), (4, 4), (2, 4)]


@torch.no_grad()
def measure(model, geometry, batch, context, c_bits, r_bits, args) -> dict:
    cfg = model.config
    per_token = Plan.uniform(cfg.num_hidden_layers).bytes_per_token(geometry)
    capacity = int(batch * (context + 4 * args.page_size) * per_token * 1.3) + (64 << 20)
    cache = ArenaCache(cfg, capacity, max_slots=batch, max_tokens=context + 8 * args.page_size,
                       page_size=args.page_size, split_pages=args.split_pages,
                       content_group=geometry.content_group, profile=True)
    rule = PlanRule(cache, Plan.uniform(cfg.num_hidden_layers, c_bits, r_bits), geometry, args.recent_pages)
    g = torch.Generator(device="cuda").manual_seed(0)
    for s in range(batch):
        cache.add_sequence(s, context + 8 * args.page_size)
        chunk = 4096
        for start in range(0, context, chunk):  # fill and age in pieces to bound the transient memory
            n = min(chunk, context - start)
            cache.load_tokens(s, torch.randn(n, geometry.d_c, generator=g, device="cuda"),
                              torch.randn(n, geometry.d_r, generator=g, device="cuda") * 4)
            rule.apply(cache, s)
    cache.set_active(list(range(batch)))
    used = cache.bytes_used()
    tokens = torch.randint(2, cfg.vocab_size, (batch, 1), generator=g, device="cuda")
    times, reads = [], []
    for i in range(args.warmup + args.steps):
        positions = torch.full((batch, 1), context + i, device="cuda")
        for s in range(batch):
            rule.apply(cache, s)
        cache.read_seconds = 0.0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.step(tokens, positions, cache, max_pos=context + i, last_only=True)
        torch.cuda.synchronize()
        if i >= args.warmup:
            times.append(time.perf_counter() - t0)
            reads.append(cache.read_seconds)
    if args.trace_batch == batch and args.trace_context == context:
        stem = (RESULTS / "traces" / f"decode_{model_tag(args.model)}_{gpu_tag()}"
                f"_B{batch}_N{context}_C{c_bits}R{r_bits}")
        record_trace(lambda i: model.step(tokens, torch.full((batch, 1), context + i, device="cuda"), cache,
                                          max_pos=context + i, last_only=True),
                     first_step=args.warmup + args.steps, stem=stem)
    del cache
    torch.cuda.empty_cache()
    step, read = statistics.median(times), statistics.median(reads)
    ordered = sorted(times)
    return {"batch": batch, "context": context, "c_bits": c_bits, "r_bits": r_bits,
            "step_ms": 1e3 * step, "step_p95_ms": 1e3 * ordered[int(0.95 * (len(ordered) - 1))],
            "step_min_ms": 1e3 * ordered[0],
            "cache_read_ms": 1e3 * read, "read_share": read / step,
            "cache_gib": used / 2**30, "content_group": geometry.content_group}


def record_trace(step, first_step: int, stem, steps: int = 3) -> None:
    """Profile ``steps`` calls of ``step(i)`` and write the trace and its per-operation summary."""
    from torch.profiler import ProfilerActivity, profile

    stem.parent.mkdir(parents=True, exist_ok=True)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(first_step, first_step + steps):
            step(i)
        torch.cuda.synchronize()
    raw = stem.with_suffix(".json")
    prof.export_chrome_trace(str(raw))
    with raw.open("rb") as src, gzip.open(f"{raw}.gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    raw.unlink()
    with open(f"{stem}_ops.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["operation", "calls", "cpu_ms_per_step", "gpu_ms_per_step"])
        events = prof.key_averages()
        gpu = lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))  # noqa: E731
        for e in sorted(events, key=lambda e: -(gpu(e) + e.self_cpu_time_total)):
            writer.writerow([e.key, e.count, f"{e.self_cpu_time_total / 1e3 / steps:.4f}",
                             f"{gpu(e) / 1e3 / steps:.4f}"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096, 8192, 16384, 32768])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--content-group", type=int, default=0)
    ap.add_argument("--recent-pages", type=int, default=2)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--split-pages", type=int, default=8)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--max-cache-gib", type=float, default=None)
    ap.add_argument("--trace-batch", type=int, default=None, help="batch size at which traces are recorded")
    ap.add_argument("--trace-context", type=int, default=None, help="context length at which traces are recorded")
    args = ap.parse_args()

    model, _ = load_model(args.model)
    geometry = geometry_of(model.config, args.content_group)
    warm_kernels(model.config, page_size=args.page_size, split_pages=args.split_pages,
                 content_group=geometry.content_group, verbose=True)
    per_token = Plan.uniform(model.config.num_hidden_layers).bytes_per_token(geometry)
    free = torch.cuda.mem_get_info()[0] / 2**30
    limit = args.max_cache_gib if args.max_cache_gib is not None else 0.6 * free
    rows = []
    for batch in args.batches:
        for context in args.contexts:
            if batch * context * per_token / 2**30 > limit:
                print(f"skip B={batch} N={context}: cache would not fit")
                continue
            for c_bits, r_bits in PAIRS:
                row = measure(model, geometry, batch, context, c_bits, r_bits, args)
                rows.append(row)
                print(f"B={batch:2d} N={context:6d} C{c_bits:<2d}R{r_bits:<2d}: step {row['step_ms']:7.2f} ms "
                      f"(p95 {row['step_p95_ms']:7.2f}), "
                      f"cache read {row['cache_read_ms']:7.2f} ms ({100 * row['read_share']:4.1f} %)", flush=True)
    write_rows(RESULTS / f"e2e_decode_{model_tag(args.model)}_{gpu_tag()}.csv", rows, vars(args))


if __name__ == "__main__":
    main()

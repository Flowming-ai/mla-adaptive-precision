"""Latency of one decode-step cache read as a function of context length and precision.

For a batch of ``B`` sequences with ``N`` cached tokens each, all in one
layer, the benchmark times :meth:`mlakv.cache.arena.ArenaCache.read`, i.e. the
decode kernels of every precision pair present plus the merge kernel, with the
cache widths of the chosen model (DeepSeek-V2-Lite by default: 16 heads,
``d_c = 512``, ``d_r = 64``).

What is and is not included
---------------------------
Included: all memory traffic of the read, in-kernel unpacking and
de-quantisation, the split merge, the float16 copy of the queries.
Not included: the rest of the transformer layer (projections, MoE), which is
identical for all cache precisions and measured separately in the end-to-end
experiments.

Timing uses CUDA events around the read, after warm-up iterations that also
trigger kernel compilation; compilation time is therefore never part of a
reported number.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass

import torch

from mlakv.cache.arena import ArenaCache
from mlakv.config import MLAConfig


@dataclass
class LatencyResult:
    batch: int
    context: int
    c_bits: int
    r_bits: int
    recent_pages: int
    split_pages: int
    block: int
    num_warps: int
    content_group: int
    reps: int
    median_ms: float
    p05_ms: float
    p95_ms: float
    min_ms: float
    cache_bytes: int  # bytes this layer's cache occupies for the whole batch
    gb_per_s: float  # cache_bytes / median time: achieved read bandwidth

    def as_row(self) -> dict:
        return asdict(self)


def one_layer_config(base: MLAConfig) -> MLAConfig:
    """A single-layer config with the attention widths of ``base`` (cache benchmark only)."""
    return MLAConfig(
        vocab_size=16, hidden_size=base.hidden_size, num_hidden_layers=1,
        num_attention_heads=base.num_attention_heads, kv_lora_rank=base.kv_lora_rank,
        qk_rope_head_dim=base.qk_rope_head_dim, qk_nope_head_dim=base.qk_nope_head_dim,
        v_head_dim=base.v_head_dim, n_routed_experts=None, n_shared_experts=None,
        first_k_dense_replace=0, rope_scaling=None,
    )


def build_cache(
    config: MLAConfig,
    batch: int,
    context: int,
    c_bits: int,
    r_bits: int,
    *,
    recent_pages: int = 2,
    page_size: int = 64,
    split_pages: int = 8,
    block: int | None = None,
    num_warps: int | None = None,
    content_group: int | None = None,
    seed: int = 0,
) -> ArenaCache:
    """Cache with ``batch`` sequences of ``context`` random tokens at the given precision.

    All full pages except the newest ``recent_pages`` are demoted; the page
    being filled and the recent pages stay bfloat16, as in the serving engine.
    """
    dc, dr = config.kv_lora_rank, config.qk_rope_head_dim
    per_seq = -(-context // page_size) * page_size * (dc + dr) * 2  # bf16 upper bound
    capacity = int(batch * per_seq * 1.6) + (1 << 22)
    cache = ArenaCache(
        config, capacity, max_slots=batch, max_tokens=context + page_size,
        page_size=page_size, split_pages=split_pages, block=block, num_warps=num_warps,
        content_group=content_group,
    )
    g = torch.Generator(device="cuda").manual_seed(seed)
    for s in range(batch):
        cache.add_sequence(s, context + page_size)
        c = torch.randn(context, dc, generator=g, device="cuda")
        r = torch.randn(context, dr, generator=g, device="cuda") * 4
        cache.load_tokens(s, c, r)
        last = cache.num_pages(s) - 1  # the tail page always stays exact
        old = [(s, p) for p in range(max(0, min(context // page_size - recent_pages, last)))]
        if old and c_bits != 16:
            cache.demote(0, "c", old, c_bits)
        if old and r_bits != 16:
            cache.demote(0, "r", old, r_bits)
        del c, r
    cache.set_active(list(range(batch)))
    return cache


def _time_ms(fn, reps: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return times


def measure_read(
    config: MLAConfig,
    batch: int,
    context: int,
    c_bits: int,
    r_bits: int,
    *,
    reps: int = 50,
    warmup: int = 10,
    **build_kwargs,
) -> LatencyResult:
    """Median latency of one cache read (see the module docstring)."""
    from mlakv.kernels.decode import pick_launch

    cache = build_cache(config, batch, context, c_bits, r_bits, **build_kwargs)
    H, dc, dr = config.num_attention_heads, config.kv_lora_rank, config.qk_rope_head_dim
    g = torch.Generator(device="cuda").manual_seed(1)
    q_c = (torch.randn(batch, H, dc, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    q_r = (torch.randn(batch, H, dr, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    times = sorted(_time_ms(lambda: cache.read(0, q_c, q_r), reps, warmup))
    median = statistics.median(times)
    block, warps, _ = pick_launch(
        cache.page, dc, cache.groups[0], c_bits, cache.block, cache.num_warps
    )
    result = LatencyResult(
        batch=batch, context=context, c_bits=c_bits, r_bits=r_bits,
        recent_pages=build_kwargs.get("recent_pages", 2), split_pages=cache.split_pages,
        block=block, num_warps=warps, content_group=cache.groups[0],
        reps=reps, median_ms=median,
        p05_ms=times[int(0.05 * (reps - 1))], p95_ms=times[int(0.95 * (reps - 1))],
        min_ms=times[0], cache_bytes=cache.bytes_used(),
        gb_per_s=cache.bytes_used() / (median * 1e-3) / 1e9,
    )
    cache = None  # release the arena before the next configuration is built
    torch.cuda.empty_cache()
    return result


def measure_dense_torch(
    config: MLAConfig, batch: int, context: int, *, reps: int = 50, warmup: int = 10
) -> float:
    """Median latency (ms) of the same read done with stock PyTorch on a dense bfloat16 cache.

    ``S = Q K^T`` and ``O = softmax(S) C`` with ``torch.bmm`` (cuBLAS) and a
    float32 softmax, the arithmetic of the Hugging Face reference in absorbed
    form.  It is the "vendor default" baseline: no paging, one precision, and
    all sequences must have the same length.
    """
    H, dc, dr = config.num_attention_heads, config.kv_lora_rank, config.qk_rope_head_dim
    g = torch.Generator(device="cuda").manual_seed(0)
    keys = torch.randn(batch, context, dc + dr, generator=g, device="cuda").to(torch.bfloat16)
    q = (torch.randn(batch, H, dc + dr, generator=g, device="cuda") * 0.05).to(torch.bfloat16)

    def read():
        scores = torch.bmm(q, keys.transpose(1, 2))
        probs = torch.softmax(scores.float(), dim=-1).to(torch.bfloat16)
        return torch.bmm(probs, keys[:, :, :dc])

    times = _time_ms(read, reps, warmup)
    keys = None  # release the dense cache
    torch.cuda.empty_cache()
    return statistics.median(times)

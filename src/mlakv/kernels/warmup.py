"""Compile every GPU kernel variant before anything is timed.

Triton compiles a kernel the first time a given combination of compile-time
constants is used, which takes seconds.  In a serving run that would show up as
a latency spike the first time a precision pair appears, and policies that use
more pairs would be charged more compile time.  :func:`warm_kernels` runs every
decode variant and every conversion once on a throw-away single-layer cache
with the widths of the model, so that all later launches are cache hits.
"""

from __future__ import annotations

import itertools
import time

import torch

from mlakv.cache.arena import ArenaCache
from mlakv.config import MLAConfig

BITS = (16, 8, 4, 2)


def _one_layer(config: MLAConfig) -> MLAConfig:
    """Single-layer config with the attention widths of ``config`` (kernels do not depend on depth)."""
    return MLAConfig(
        vocab_size=16, hidden_size=config.hidden_size, num_hidden_layers=1,
        num_attention_heads=config.num_attention_heads, kv_lora_rank=config.kv_lora_rank,
        qk_rope_head_dim=config.qk_rope_head_dim, qk_nope_head_dim=config.qk_nope_head_dim,
        v_head_dim=config.v_head_dim, n_routed_experts=None, n_shared_experts=None,
        first_k_dense_replace=0, rope_scaling=None,
    )


@torch.no_grad()
def warm_kernels(
    config: MLAConfig,
    *,
    page_size: int = 64,
    split_pages: int = 8,
    content_group: int | None = None,
    verbose: bool = False,
) -> float:
    """Launch all kernel variants once; returns the seconds spent (mostly compilation)."""
    t0 = time.perf_counter()
    cfg = _one_layer(config)
    H, dc, dr = cfg.num_attention_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
    tokens = 3 * page_size + 5  # two full pages to demote, one full exact page, and a partial tail
    cache = ArenaCache(
        cfg, capacity_bytes=64 * tokens * (dc + dr) * 2 + (8 << 20), max_slots=20,
        max_tokens=tokens + page_size, page_size=page_size, split_pages=1,
        content_group=content_group,
    )
    cache._full_bf16_min_splits = 1  # also compile the HAS_TAIL=False bfloat16 variant
    g = torch.Generator(device="cuda").manual_seed(0)

    def rnd(*shape):
        return torch.randn(*shape, generator=g, device="cuda").to(torch.bfloat16)

    # Every (content bits, RoPE bits) decode variant; pages are quantised directly
    # from bfloat16, which also compiles the three encode variants per path.
    for seq, (c_bits, r_bits) in enumerate(itertools.product(BITS, BITS)):
        cache.add_sequence(seq, tokens + page_size)
        cache.load_tokens(seq, rnd(tokens, dc), rnd(tokens, dr))
        pages = [(seq, 0), (seq, 1)]
        if c_bits != 16:
            cache.demote(0, "c", pages, c_bits)
        if r_bits != 16:
            cache.demote(0, "r", pages, r_bits)
        cache.set_active([seq])
        # One decode step: append kernel, decode variant(s), merge kernel.
        cache.attend_and_append(0, rnd(1, 1, H, dc), rnd(1, 1, H, dr), rnd(1, 1, dc), rnd(1, 1, dr))
        cache.free_sequence(seq)
    # Truncations 8 -> 4, 8 -> 2, 4 -> 2 for both paths.
    for seq, (src, dst) in enumerate(((8, 4), (8, 2), (4, 2)), start=16):
        cache.add_sequence(seq, tokens + page_size)
        cache.load_tokens(seq, rnd(tokens, dc), rnd(tokens, dr))
        for path in ("c", "r"):
            cache.demote(0, path, [(seq, 0)], src)
            cache.demote(0, path, [(seq, 0)], dst)
        cache.free_sequence(seq)
    torch.cuda.synchronize()
    del cache
    torch.cuda.empty_cache()
    elapsed = time.perf_counter() - t0
    if verbose:
        print(f"kernels ready ({elapsed:.1f} s)", flush=True)
    return elapsed

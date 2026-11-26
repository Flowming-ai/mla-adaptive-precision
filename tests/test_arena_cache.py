"""The GPU arena cache against the reference backend.

Both backends are driven with the same random queries and cache entries; the
arena must (a) hold exactly the stored values the reference defines and
(b) return the same attention outputs from its Triton kernels, for every mix of
precisions, for several sequences of different length and across demotions.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mlakv.cache.arena import ArenaCache
from mlakv.cache.reference import ReferenceCache
from mlakv.config import MLAConfig
from mlakv.quant.codecs import BF16, I2, I4, I8

pytestmark = pytest.mark.gpu
CODEC = {16: BF16, 8: I8, 4: I4, 2: I2}
PAGE = 16


def _config(dc=64, dr=16, layers=2):
    return MLAConfig(
        vocab_size=50, hidden_size=32, num_hidden_layers=layers, num_attention_heads=16,
        kv_lora_rank=dc, qk_rope_head_dim=dr, qk_nope_head_dim=8, v_head_dim=8,
        n_routed_experts=None, n_shared_experts=None, first_k_dense_replace=0, rope_scaling=None,
    )


class Pair:
    """Drives an :class:`ArenaCache` and a :class:`ReferenceCache` in lockstep."""

    def __init__(self, config, capacity=1 << 24, split_pages=2):
        self.config = config
        # 32-byte allocation units: with the tiny test widths a scale page is only
        # 32 bytes, and the test compares exact byte counts with the reference.
        # (For the DeepSeek-V2-Lite widths every page is a multiple of the
        # default 128-byte unit, see test_wide_cache_dimensions.)
        self.arena = ArenaCache(config, capacity, max_slots=8, max_tokens=1024,
                                page_size=PAGE, split_pages=split_pages, unit_bytes=32)
        self.ref = ReferenceCache(config, page_size=PAGE, device="cuda", dtype=torch.bfloat16)
        self.g = torch.Generator(device="cuda").manual_seed(0)

    def add(self, seq_id, capacity=1024):
        self.arena.add_sequence(seq_id, capacity)
        self.ref.add_sequence(seq_id, capacity)

    def step(self, seq_ids, n=1, scale=1.0):
        """Append ``n`` random tokens per sequence in every layer; return both outputs."""
        cfg = self.config
        B, H = len(seq_ids), cfg.num_attention_heads
        self.arena.set_active(seq_ids)
        self.ref.set_active(seq_ids)
        outs = []
        for layer in range(cfg.num_hidden_layers):
            def rnd(*shape, s=1.0):
                return (torch.randn(*shape, generator=self.g, device="cuda") * s).to(torch.bfloat16)
            q_c, q_r = rnd(B, n, H, cfg.kv_lora_rank, s=0.3), rnd(B, n, H, cfg.qk_rope_head_dim, s=0.3)
            c, r = rnd(B, n, cfg.kv_lora_rank, s=scale), rnd(B, n, cfg.qk_rope_head_dim, s=4 * scale)
            outs.append((self.arena.attend_and_append(layer, q_c, q_r, c, r),
                         self.ref.attend_and_append(layer, q_c, q_r, c, r)))
        return outs

    def demote(self, layer, path, seq_id, pages, bits):
        freed = self.arena.demote(layer, path, [(seq_id, p) for p in pages], bits)
        self.ref.set_page_codec(seq_id, layer, path, pages, CODEC[bits])
        return freed

    def check_storage(self, seq_id):
        """The arena holds bit-for-bit the values the reference defines."""
        for layer in range(self.config.num_hidden_layers):
            c, r = self.arena.materialize(seq_id, layer)
            state = self.ref._seqs[seq_id].layers[layer]
            n = self.ref.length(seq_id)
            assert torch.equal(c, state.view["c"][:n]), f"content of layer {layer} differs"
            assert torch.equal(r, state.view["r"][:n]), f"RoPE keys of layer {layer} differ"
        assert self.arena.bytes_used() == self.ref.bytes_used()


def _close(a, b, rel):
    """Kernel outputs agree with the float32 reference up to operand rounding."""
    scale = b.abs().max().item()
    err = (a.float() - b.float()).abs().max().item()
    assert err <= rel * scale, f"max abs error {err:.3e} on outputs of scale {scale:.3e}"


# Tolerances.  Exact pages: the kernel rounds the softmax weights to bfloat16
# (8 significant bits) before the value product, the reference keeps float32.
# Integer pages use float16 operands (11 bits) and are tighter.
TOL_BF16 = 6e-3
TOL_INT = 1.5e-3


def test_exact_cache_single_sequence():
    pair = Pair(_config())
    pair.add(0)
    for out_a, out_r in pair.step([0], n=40):  # prefill 40 tokens
        _close(out_a, out_r, 1e-5)  # dense path on both sides
    for _ in range(30):  # then decode across page boundaries
        for out_a, out_r in pair.step([0]):
            _close(out_a, out_r, TOL_BF16)
    pair.check_storage(0)
    assert pair.arena.length(0) == 70 and pair.arena.num_pages(0) == 5


@pytest.mark.parametrize("c_bits,r_bits", [(8, 16), (8, 8), (4, 8), (4, 4), (2, 4), (2, 2), (16, 4)])
def test_demoted_pages_match_reference(c_bits, r_bits):
    """Every precision pair: stored values identical, kernel outputs within tolerance."""
    pair = Pair(_config())
    pair.add(0)
    pair.step([0], n=100)  # 6 full pages + 4 tokens
    for layer in range(2):
        if c_bits != 16:
            pair.demote(layer, "c", 0, range(5), c_bits)
        if r_bits != 16:
            pair.demote(layer, "r", 0, range(5), r_bits)
    pair.check_storage(0)
    for _ in range(3):
        for out_a, out_r in pair.step([0]):
            _close(out_a, out_r, TOL_BF16)
    pair.check_storage(0)


def test_stepwise_demotion_is_bit_identical_to_direct():
    """16 -> 8 -> 4 -> 2 on the GPU equals 16 -> 2 directly (and the reference)."""
    pair = Pair(_config())
    pair.add(0)
    pair.add(1)
    pair.step([0, 1], n=64)
    for layer in range(2):
        for path in ("c", "r"):
            for bits in (8, 4, 2):
                pair.demote(layer, path, 0, range(3), bits)
            pair.demote(layer, path, 1, range(3), 2)
    pair.check_storage(0)
    pair.check_storage(1)
    for layer in range(2):
        a = pair.arena.materialize(0, layer)
        assert pair.arena.page_bits(0, layer, "c").tolist() == [2, 2, 2, 16]
        assert a[0].shape == (64, 64)


def test_mixed_precisions_and_batch_of_sequences():
    """Three sequences of different length and different precision layouts, decoded jointly."""
    pair = Pair(_config(), split_pages=2)
    for seq, n in ((0, 150), (1, 37), (2, 96)):
        pair.add(seq)
        pair.step([seq], n=n)
    # sequence 0: old pages 2 bit, middle 4 bit / 8 bit RoPE, then 8 bit, recent exact
    for layer in range(2):
        pair.demote(layer, "c", 0, range(3), 2)
        pair.demote(layer, "r", 0, range(3), 4)
        pair.demote(layer, "c", 0, range(3, 6), 4)
        pair.demote(layer, "r", 0, range(3, 6), 8)
        pair.demote(layer, "c", 0, range(6, 8), 8)
        pair.demote(layer, "c", 2, range(4), 4)  # sequence 2: content only
    pair.demote(1, "r", 2, range(1, 3), 2)  # one layer differs from the other
    for seq in (0, 1, 2):
        pair.check_storage(seq)
    for step in range(20):  # crosses a page boundary for every sequence
        for out_a, out_r in pair.step([0, 1, 2]):
            _close(out_a, out_r, TOL_BF16)
    # a different batch order and a subset must work as well
    for out_a, out_r in pair.step([2, 0]):
        _close(out_a, out_r, TOL_BF16)
    for seq in (0, 1, 2):
        pair.check_storage(seq)


def test_integer_only_reads_are_tight():
    """With everything but the tail page at 8 bit the float16 path dominates the read."""
    pair = Pair(_config())
    pair.add(0)
    pair.step([0], n=16 * 12 + 1)  # 12 full pages and a tail page holding one token
    for layer in range(2):
        pair.demote(layer, "c", 0, range(12), 8)
        pair.demote(layer, "r", 0, range(12), 8)
    for out_a, out_r in pair.step([0]):
        _close(out_a, out_r, TOL_INT)


def test_memory_accounting_and_freeing():
    cfg = _config()
    pair = Pair(cfg)
    pair.add(0)
    pair.step([0], n=64)  # 4 pages are full, a 5th is not allocated yet
    per_page = PAGE * (64 + 16) * 2
    assert pair.arena.bytes_used() == 2 * 4 * per_page
    assert pair.arena.bytes_needed([0], 1) == 2 * per_page  # next token opens a page in both layers
    freed = pair.demote(0, "c", 0, range(2), 4)
    # two content pages: 16*64*2 bytes -> 16*64/2 bytes + a 16*1*2 byte scale page
    assert freed == 2 * (PAGE * 64 * 2 - PAGE * 32 - PAGE * 2)
    assert pair.arena.demote(0, "c", [(0, 0)], 8) == 0  # precision never goes up
    with pytest.raises(ValueError):
        pair.arena.demote(0, "c", [(0, 3)], 4)  # the last allocated page is the tail page
    stats = pair.arena.stats
    assert stats.pages == 2 and stats.bytes_freed == freed
    pair.arena.free_sequence(0)
    pair.ref.free_sequence(0)
    assert pair.arena.bytes_used() == 0
    pair.arena.alloc.check_invariants()


def test_budget_blocks_growth_until_memory_is_freed():
    from mlakv.cache.allocator import OutOfBudget

    cfg = _config()
    pair = Pair(cfg)
    pair.add(0)
    pair.step([0], n=64)
    pair.arena.set_budget(pair.arena.bytes_used())  # no headroom left
    with pytest.raises(OutOfBudget):
        pair.arena.set_active([0])
        pair.arena._grow([pair.arena._slot_of[0]], 1)
    for layer in range(2):
        pair.arena.demote(layer, "c", [(0, p) for p in range(3)], 4)
        pair.ref.set_page_codec(0, layer, "c", range(3), I4)
    for out_a, out_r in pair.step([0]):  # now there is room again
        _close(out_a, out_r, TOL_BF16)
    assert pair.arena.bytes_used() <= pair.arena.budget_bytes


def test_wide_cache_dimensions():
    """DeepSeek-V2-Lite cache widths (d_c = 512, d_r = 64) with 64-token pages."""
    cfg = _config(dc=512, dr=64, layers=1)
    arena = ArenaCache(cfg, 1 << 26, max_slots=2, max_tokens=2048, page_size=64, split_pages=4)
    ref = ReferenceCache(cfg, page_size=64, device="cuda", dtype=torch.bfloat16)
    g = torch.Generator(device="cuda").manual_seed(1)
    for cache in (arena, ref):
        cache.add_sequence(0, 2048)
        cache.set_active([0])

    def rnd(*shape, s=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * s).to(torch.bfloat16)

    def both(n):
        q_c, q_r, c, r = rnd(1, n, 16, 512, s=0.1), rnd(1, n, 16, 64, s=0.1), rnd(1, n, 512), rnd(1, n, 64, s=8)
        return arena.attend_and_append(0, q_c, q_r, c, r), ref.attend_and_append(0, q_c, q_r, c, r)

    both(64 * 9 + 5)
    arena.demote(0, "c", [(0, p) for p in range(3)], 2)
    arena.demote(0, "r", [(0, p) for p in range(3)], 4)
    arena.demote(0, "c", [(0, p) for p in range(3, 6)], 4)
    arena.demote(0, "c", [(0, p) for p in range(6, 8)], 8)
    ref.set_page_codec(0, 0, "c", range(3), I2)
    ref.set_page_codec(0, 0, "r", range(3), I4)
    ref.set_page_codec(0, 0, "c", range(3, 6), I4)
    ref.set_page_codec(0, 0, "c", range(6, 8), I8)
    c, r = arena.materialize(0, 0)
    assert torch.equal(c, ref._seqs[0].layers[0].view["c"][: c.shape[0]])
    assert torch.equal(r, ref._seqs[0].layers[0].view["r"][: r.shape[0]])
    assert arena.bytes_used() == ref.bytes_used()
    for _ in range(3):
        a, b = both(1)
        _close(a, b, TOL_BF16)
    assert np.array_equal(arena.page_bits(0, 0, "c"), [2, 2, 2, 4, 4, 4, 8, 8, 16, 16])


@pytest.mark.parametrize("c_bits,r_bits", [(8, 16), (4, 8), (2, 4), (2, 2)])
def test_one_scale_per_token_uses_the_folded_kernel_path(c_bits, r_bits):
    """content_group = d_c: the scale is folded into the scores instead of the tile."""
    from mlakv.quant.codecs import NestedInt

    cfg = _config(dc=512, dr=64, layers=1)
    arena = ArenaCache(cfg, 1 << 26, max_slots=2, max_tokens=2048, page_size=64,
                       split_pages=4, content_group=512)
    ref = ReferenceCache(cfg, page_size=64, device="cuda", dtype=torch.bfloat16)
    g = torch.Generator(device="cuda").manual_seed(2)
    for cache in (arena, ref):
        cache.add_sequence(0, 2048)
        cache.set_active([0])

    def rnd(*shape, s=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * s).to(torch.bfloat16)

    def both(n):
        q_c, q_r, c, r = rnd(1, n, 16, 512, s=0.1), rnd(1, n, 16, 64, s=0.1), rnd(1, n, 512), rnd(1, n, 64, s=8)
        return arena.attend_and_append(0, q_c, q_r, c, r), ref.attend_and_append(0, q_c, q_r, c, r)

    both(64 * 6 + 3)
    pages = range(5)
    arena.demote(0, "c", [(0, p) for p in pages], c_bits)
    ref.set_page_codec(0, 0, "c", pages, NestedInt(f"i{c_bits}", c_bits, group=512, tread=I8.tread))
    if r_bits != 16:
        arena.demote(0, "r", [(0, p) for p in pages], r_bits)
        ref.set_page_codec(0, 0, "r", pages, CODEC[r_bits])
    c, r = arena.materialize(0, 0)
    assert torch.equal(c, ref._seqs[0].layers[0].view["c"][: c.shape[0]])
    assert torch.equal(r, ref._seqs[0].layers[0].view["r"][: r.shape[0]])
    assert arena.bytes_used() == ref.bytes_used()  # one float16 scale per token and path
    for _ in range(2):
        a, b = both(1)
        _close(a, b, TOL_BF16)


def test_demoting_several_layers_at_once_equals_layer_by_layer():
    """``demote_layers`` (one kernel launch for all layers) stores what per-layer calls store.

    The layers start from *different* precisions, so one call has to encode
    exact pages of one layer and truncate integer pages of the other, and it
    must skip the pages that are already low enough.
    """
    pair = Pair(_config())
    for seq, n in ((0, 150), (1, 100)):
        pair.add(seq)
        pair.step([seq], n=n)
    pair.demote(1, "c", 0, range(2), 8)   # layer 1 already holds two 8-bit pages
    pair.demote(1, "r", 1, range(3), 2)   # ... and three RoPE pages that are lower than the target
    pages = [(0, p) for p in range(6)] + [(1, p) for p in range(4)]
    for path, bits in (("c", 4), ("r", 4)):
        freed = pair.arena.demote_layers([0, 1], path, pages, bits)
        assert freed == pair.ref.demote_layers([0, 1], path, pages, bits) > 0
    assert pair.arena.page_bits(0, 0, "c")[:6].tolist() == [4] * 6
    assert pair.arena.page_bits(1, 1, "r")[:4].tolist() == [2, 2, 2, 4]  # never raised
    for seq in (0, 1):
        pair.check_storage(seq)
    for out_a, out_r in pair.step([0, 1]):  # and the kernels read the result correctly
        _close(out_a, out_r, TOL_BF16)
    assert pair.arena.demote_layers([0, 1], "c", pages, 4) == 0  # nothing left to do


def test_compaction_makes_room_for_new_pages_and_keeps_every_value():
    """The failure of the first full-size run, in miniature.

    Pages demoted in place leave their blocks half free.  New pages need whole
    blocks, so without compaction the cache runs out of them while most of the
    arena is unused.  With it the cache keeps growing, and every stored value
    and every kernel output still equals the reference.
    """
    cfg = _config()
    page_bytes = PAGE * 64 * 2  # one bfloat16 content page = one largest block
    pair = Pair(cfg, capacity=24 * page_bytes)
    pair.add(0)
    pair.step([0], n=8 * PAGE)
    for layer in range(cfg.num_hidden_layers):
        pair.demote(layer, "c", 0, range(7), 4)
        pair.demote(layer, "r", 0, range(7), 4)
    alloc = pair.arena.alloc
    added = 0
    while alloc.can_supply([(page_bytes, cfg.num_hidden_layers)]):  # use up the whole blocks
        pair.step([0], n=PAGE)
        added += 1
    assert added > 0 and pair.arena.stats.compactions == 0
    assert alloc.capacity_bytes - alloc.used_bytes > 4 * cfg.num_hidden_layers * page_bytes  # plenty is free
    for _ in range(3):
        for out_a, out_r in pair.step([0], n=PAGE):  # these pages exist only thanks to compaction
            _close(out_a, out_r, TOL_BF16)
    assert pair.arena.stats.compactions >= 1 and pair.arena.stats.bytes_moved > 0
    pair.check_storage(0)
    for out_a, out_r in pair.step([0]):  # a kernel read over moved and unmoved pages
        _close(out_a, out_r, TOL_BF16)
    alloc.check_invariants()


def test_compaction_at_random_moments_never_changes_the_cache():
    """Random growth, demotions, frees and compactions against the reference backend."""
    cfg = _config()
    pair = Pair(cfg, capacity=1 << 21)
    rng = np.random.default_rng(0)
    alive = []
    next_id = 0
    for step in range(60):
        if len(alive) < 3 and (not alive or rng.random() < 0.3):
            pair.add(next_id)
            alive.append(next_id)
            pair.step([next_id], n=int(rng.integers(20, 70)))
            next_id += 1
        seq = int(rng.choice(alive))
        action = rng.random()
        if action < 0.35:
            pair.step([seq], n=int(rng.choice([1, 5, PAGE])))
        elif action < 0.75:
            body = pair.arena.num_pages(seq) - 1
            if body > 0:
                pages = sorted(set(rng.integers(0, body, size=3).tolist()))
                layer, path, bits = int(rng.integers(0, 2)), str(rng.choice(["c", "r"])), int(rng.choice([8, 4, 2]))
                todo = [p for p in pages if pair.arena.page_bits(seq, layer, path)[p] > bits]
                if todo:
                    pair.demote(layer, path, seq, todo, bits)
        elif action < 0.9:
            pair.arena.compact()
        elif len(alive) > 1:
            alive.remove(seq)
            pair.arena.free_sequence(seq)
            pair.ref.free_sequence(seq)
        if step % 10 == 9:
            pair.arena.compact()
            pair.arena.alloc.check_invariants()
            for s in alive:
                pair.check_storage(s)
    for out_a, out_r in pair.step(alive):
        _close(out_a, out_r, TOL_BF16)
    assert pair.arena.stats.compactions > 0


def test_adaptive_split_pages_and_full_bf16_split_path():
    """Adaptive split_pages=0 and HAS_TAIL=False full-page bfloat16 splits match reference."""
    cfg = _config(dc=512, dr=64, layers=1)
    arena = ArenaCache(cfg, 1 << 26, max_slots=2, max_tokens=2048, page_size=64,
                       split_pages=0, content_group=512)
    arena._full_bf16_min_splits = 4  # deterministic across GPU SM counts
    ref = ReferenceCache(cfg, page_size=64, device="cuda", dtype=torch.bfloat16)
    g = torch.Generator(device="cuda").manual_seed(9)
    for cache in (arena, ref):
        cache.add_sequence(0, 2048)
        cache.set_active([0])

    def rnd(*shape, s=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * s).to(torch.bfloat16)

    def both(n):
        q_c, q_r, c, r = rnd(1, n, 16, 512, s=0.1), rnd(1, n, 16, 64, s=0.1), rnd(1, n, 512), rnd(1, n, 64, s=8)
        return arena.attend_and_append(0, q_c, q_r, c, r), ref.attend_and_append(0, q_c, q_r, c, r)

    # 12 full pages + partial tail -> >= 8 full splits under auto split_pages, hitting HAS_TAIL=False.
    both(64 * 12 + 7)
    a, b = both(1)
    _close(a, b, TOL_BF16)
    _, combos, _, _ = arena._worklist(0)
    assert any(cb == 16 and rb == 16 and not ht for cb, rb, ht, _, _ in combos)
    assert any(cb == 16 and rb == 16 and ht for cb, rb, ht, _, _ in combos)


def test_fused_rmsnorm_and_rope_match_pytorch():
    """Fused Triton RMSNorm and apply_rope match PyTorch reference numerics on CUDA."""
    from mlakv.kernels.ops import fused_apply_rope, fused_rms_norm
    from mlakv.model.rope import _rotate_half

    g = torch.Generator(device="cuda").manual_seed(4)
    for dim in (128, 512, 2048):
        x = torch.randn(8, 1, dim, generator=g, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(dim, generator=g, device="cuda", dtype=torch.bfloat16)
        eps = 1e-6
        work = x.float()
        ref = w * (work * torch.rsqrt(work.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
        got = fused_rms_norm(x, w, eps)
        assert (got.float() - ref.float()).abs().max().item() <= 1e-2

    for d_r in (16, 32, 64):
        xq = torch.randn(8, 1, 16, d_r, generator=g, device="cuda", dtype=torch.bfloat16)
        cos = torch.randn(8, 1, 1, d_r, generator=g, device="cuda", dtype=torch.bfloat16)
        sin = torch.randn(8, 1, 1, d_r, generator=g, device="cuda", dtype=torch.bfloat16)
        x_deint = xq.reshape(8, 1, 16, d_r // 2, 2).transpose(-1, -2).reshape(8, 1, 16, d_r)
        ref_q = x_deint * cos + _rotate_half(x_deint) * sin
        got_q = fused_apply_rope(xq, cos, sin)
        assert torch.allclose(got_q.float(), ref_q.float(), rtol=2e-2, atol=1e-2)

        xk = torch.randn(8, 1, d_r, generator=g, device="cuda", dtype=torch.bfloat16)
        cos_k, sin_k = cos.squeeze(-2), sin.squeeze(-2)
        xk_deint = xk.reshape(8, 1, d_r // 2, 2).transpose(-1, -2).reshape(8, 1, d_r)
        ref_k = xk_deint * cos_k + _rotate_half(xk_deint) * sin_k
        got_k = fused_apply_rope(xk, cos_k, sin_k)
        assert torch.allclose(got_k.float(), ref_k.float(), rtol=2e-2, atol=1e-2)


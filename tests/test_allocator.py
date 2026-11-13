"""Buddy allocator: tiling, coalescing, budget and byte accounting."""

from __future__ import annotations

import random

import pytest

from mlakv.cache.allocator import BuddyAllocator, OutOfArena, OutOfBudget

KIB = 1024


def test_sizes_and_alignment():
    a = BuddyAllocator(4 * 64 * KIB)
    assert a.capacity_bytes == 4 * 64 * KIB
    off = a.alloc(8 * KIB)
    assert a.block_bytes(off) == 8 * KIB and (off * a.unit) % (8 * KIB) == 0
    small = a.alloc(100)  # rounded up to one 128-byte unit
    assert a.block_bytes(small) == 128
    assert a.used_bytes == 8 * KIB + 128
    a.check_invariants()


def test_full_coalescing_after_random_workload():
    """After everything is freed, the arena consists of top-level blocks again."""
    rng = random.Random(0)
    a = BuddyAllocator(64 * 64 * KIB)
    sizes = [128, KIB, 2 * KIB, 4 * KIB, 8 * KIB, 16 * KIB, 32 * KIB, 64 * KIB]
    live = []
    for step in range(4000):
        if live and (rng.random() < 0.45 or a.free_bytes < 64 * KIB):
            a.free(live.pop(rng.randrange(len(live))))
        else:
            try:
                live.append(a.alloc(rng.choice(sizes)))
            except (OutOfArena, OutOfBudget):
                pass
        if step % 500 == 0:
            a.check_invariants()
    for off in live:
        a.free(off)
    a.check_invariants()
    assert a.used_bytes == 0
    assert len(a._free[a.max_order]) == 64 and not any(a._free[: a.max_order])


def test_demotion_returns_reusable_memory():
    """Replacing a 64 KiB page by a 16 KiB page frees room for three more 16 KiB pages."""
    a = BuddyAllocator(64 * KIB)
    big = a.alloc(64 * KIB)
    with pytest.raises(OutOfBudget):
        a.alloc(128)
    a.free(big)
    quarter = [a.alloc(16 * KIB) for _ in range(4)]
    assert a.used_bytes == 64 * KIB and len(set(quarter)) == 4
    a.check_invariants()


def test_budget_is_enforced_and_can_change():
    a = BuddyAllocator(8 * 64 * KIB)
    a.set_budget(100 * KIB)
    first = a.alloc(64 * KIB)
    with pytest.raises(OutOfBudget):
        a.alloc(64 * KIB)
    a.alloc(32 * KIB)
    assert a.free_bytes == 4 * KIB
    a.set_budget(50 * KIB)  # budget below usage: nothing can be allocated ...
    assert a.free_bytes < 0
    with pytest.raises(OutOfBudget):
        a.alloc(128)
    a.free(first)  # ... until memory is given back
    a.alloc(8 * KIB)
    assert a.peak_bytes == 96 * KIB
    a.set_budget(10**12)  # clamped to the arena size
    assert a.budget_bytes == a.capacity_bytes


def test_bulk_allocation_and_rollback():
    a = BuddyAllocator(16 * 64 * KIB)
    blocks = a.alloc_many(8 * KIB, 20)  # needs to split three 64 KiB blocks
    assert len(set(blocks)) == 20 and a.used_bytes == 160 * KIB
    assert all(a.block_bytes(b) == 8 * KIB for b in blocks)
    a.check_invariants()
    with pytest.raises(OutOfBudget):
        a.alloc_many(64 * KIB, 100)  # the budget (here: the arena size) is checked first
    with pytest.raises(OutOfArena):
        a.alloc_many(64 * KIB, 100, enforce_budget=False)  # ... and a failure hands out nothing
    assert a.used_bytes == 160 * KIB
    a.check_invariants()
    a.set_budget(200 * KIB)
    with pytest.raises(OutOfBudget):
        a.alloc_many(8 * KIB, 6)
    assert len(a.alloc_many(8 * KIB, 6, enforce_budget=False)) == 6
    for b in blocks:
        a.free(b)
    a.check_invariants()


def test_shrinking_a_block_in_place():
    """A page that is rewritten at lower precision keeps its address and returns its tail."""
    a = BuddyAllocator(4 * 64 * KIB)
    page = a.alloc(64 * KIB)
    assert a.shrink(page, 32 * KIB) == 32 * KIB  # bfloat16 -> 8 bit
    assert a.block_bytes(page) == 32 * KIB and a.used_bytes == 32 * KIB
    assert a.shrink(page, 8 * KIB) == 24 * KIB  # 8 bit -> 2 bit, two halvings at once
    assert a.used_bytes == 8 * KIB
    a.check_invariants()
    # the freed tail is usable immediately and sits right behind the kept prefix
    other = a.alloc(8 * KIB)
    assert other != page and a.shrink(page, 8 * KIB) == 0
    with pytest.raises(ValueError):
        a.shrink(page, 16 * KIB)
    a.free(page)
    a.free(other)
    a.check_invariants()
    assert a.used_bytes == 0 and len(a._free[a.max_order]) == 4

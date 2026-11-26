"""Buddy allocator: tiling, coalescing, budget, byte accounting and compaction."""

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


def test_in_place_shrinking_fragments_the_arena_and_compaction_repairs_it():
    """Eight pages demoted in place leave half of the arena free and no room for one page."""
    a = BuddyAllocator(8 * 64 * KIB)
    pages = [a.alloc(64 * KIB) for _ in range(8)]
    for block in pages:
        a.shrink(block, 32 * KIB)
    assert a.used_bytes == 8 * 32 * KIB
    assert not a.can_supply([(64 * KIB, 1)])
    with pytest.raises(OutOfArena):
        a.alloc(64 * KIB)
    plan = a.compact()
    a.check_invariants()
    ((order, regions, moved),) = plan
    assert order == a.order_for(32 * KIB) and len(regions) == 4 and len(moved) == 4
    assert a.used_bytes == 8 * 32 * KIB  # compaction moves memory, it does not free any
    assert a.can_supply([(64 * KIB, 4)]) and not a.can_supply([(64 * KIB, 5)])
    for _ in range(4):
        a.alloc(64 * KIB)
    a.check_invariants()


def _random_state(rng: random.Random, top_blocks: int = 64):
    """An allocator after a random mix of allocations, in-place shrinks and frees."""
    a = BuddyAllocator(top_blocks * 64 * KIB)
    live = []
    for _ in range(rng.randint(50, 400)):
        r = rng.random()
        try:
            if r < 0.5:
                live.append(a.alloc(rng.choice([64 * KIB, 8 * KIB, KIB, 128])))
            elif r < 0.8 and live:
                block = rng.choice(live)
                if a.block_bytes(block) > 128:
                    a.shrink(block, max(128, a.block_bytes(block) // rng.choice([2, 4, 8])))
            elif live:
                a.free(live.pop(rng.randrange(len(live))))
        except (OutOfArena, OutOfBudget):
            pass
    return a, live


def test_compaction_after_random_workloads():
    """A pass leaves at most one free block per order below the largest and loses no block."""
    rng = random.Random(1)
    for _ in range(100):
        a, live = _random_state(rng)
        used = a.used_bytes
        sizes = {block: a.block_bytes(block) for block in live}
        plan = a.compact()
        a.check_invariants()
        assert a.used_bytes == used
        now = {block: block for block in live}  # original offset -> current offset
        origin = {block: block for block in live}  # current offset -> original offset
        for _, regions, moved in plan:
            touched = [x for pair in regions for x in pair]
            assert len(set(touched)) == len(touched)  # copies of one order never overlap
            for old, new in moved:
                first = origin.pop(old)
                origin[new] = first
                now[first] = new
        assert set(now.values()) == set(a._order_of)
        assert all(a.block_bytes(now[block]) == size for block, size in sizes.items())
        assert all(len(a._free[k]) <= 1 for k in range(a.max_order))
        assert a.compact() == []  # nothing left to do


def test_shrink_many_uniform_and_mixed():
    a = BuddyAllocator(16 * 64 * KIB)
    pages = a.alloc_many(64 * KIB, 8)
    freed = a.shrink_many(pages, 16 * KIB)
    assert freed == 8 * 48 * KIB
    assert a.used_bytes == 8 * 16 * KIB
    assert all(a.block_bytes(b) == 16 * KIB for b in pages)
    a.check_invariants()
    # Mixed initial orders (shrink half to 8 KiB, then shrink all to 4 KiB)
    assert a.shrink_many(pages[:4], 8 * KIB) == 4 * 8 * KIB
    freed2 = a.shrink_many(pages, 4 * KIB)
    assert freed2 == 4 * 4 * KIB + 4 * 12 * KIB
    assert a.used_bytes == 8 * 4 * KIB
    assert a.shrink_many(pages, 4 * KIB) == 0
    with pytest.raises(ValueError):
        a.shrink_many(pages, 8 * KIB)
    a.check_invariants()


def test_can_supply_predicts_bulk_allocation():
    rng = random.Random(2)
    for _ in range(100):
        a, _ = _random_state(rng, top_blocks=16)
        requests = [(64 * KIB, rng.randint(0, 6)), (8 * KIB, rng.randint(0, 40)), (128, rng.randint(0, 200))]
        predicted = a.can_supply(requests)
        try:
            for nbytes, count in requests:  # largest first, as can_supply assumes
                a.alloc_many(nbytes, count, enforce_budget=False)
            possible = True
        except OutOfArena:
            possible = False
        assert predicted == possible


"""Buddy allocator for the KV arena, with explicit byte accounting and a budget.

Why an allocator at all
-----------------------
The cache keeps pages of *different sizes* in one block of GPU memory (the
arena): a page of 64 tokens of the content path takes 64 KiB as bfloat16,
32 KiB as 8-bit codes, 16 KiB as 4-bit and 8 KiB as 2-bit codes; RoPE pages and
scale pages are smaller still.  When a page is demoted the part of its block it
no longer needs must become usable for other pages, otherwise lowering the
precision would not actually return memory.  All page sizes are powers of two,
which is the case a buddy allocator handles without internal fragmentation.

How it works
------------
Memory is measured in *units* (128 bytes by default).  A block of order ``k``
spans ``2^k`` units and starts at a multiple of its size.  Allocation takes the
smallest free block that is large enough and splits it in halves until it has
the requested order; freeing a block merges it with its "buddy" (the other half
of the parent block) whenever that buddy is free too, repeatedly.

Fragmentation and compaction
----------------------------
A page that is demoted *in place* keeps the first part of its block and frees
the rest (:meth:`BuddyAllocator.shrink`).  The freed part is a smaller block
whose buddy is still in use, so it cannot merge: after many demotions half of
the arena may be free and yet hold no block large enough for a new bfloat16
page.  :meth:`BuddyAllocator.compact` repairs this.  For every block size it
pairs the half-free parent blocks and moves the used half of one into the free
half of the other; one parent becomes full, the other entirely free.  After a
pass at most one free block of every size below the largest remains, so less
than one largest block is lost to fragmentation.  The allocator only does the
bookkeeping and reports the moves; the owner of the memory copies the bytes
and updates its references (:meth:`mlakv.cache.arena.ArenaCache.compact`).

The **budget** is a soft upper bound on the bytes handed out, lower than or
equal to the arena size.  It models the memory the KV cache is allowed to use
at this moment and can be changed at run time (:meth:`set_budget`); an
allocation that would exceed it fails with :class:`OutOfBudget`, which is the
signal the precision controller reacts to.
"""

from __future__ import annotations

import itertools


class OutOfBudget(RuntimeError):
    """Raised when an allocation would exceed the current byte budget."""


class OutOfArena(RuntimeError):
    """Raised when the arena has no free block of the requested size (fragmentation)."""


class BuddyAllocator:
    """Power-of-two block allocator over ``capacity_bytes`` of arena memory."""

    def __init__(self, capacity_bytes: int, unit_bytes: int = 128, max_order: int = 9) -> None:
        """
        Args:
            capacity_bytes: size of the arena; rounded down to whole top-level blocks.
            unit_bytes: size of an order-0 block (the allocation granularity).
            max_order: order of the largest block; ``unit_bytes << max_order`` must
                be at least the largest page (64 KiB for the default values).
        """
        self.unit = unit_bytes
        self.max_order = max_order
        top = 1 << max_order  # units per top-level block
        self.num_units = (capacity_bytes // unit_bytes) // top * top
        if self.num_units == 0:
            raise ValueError("arena smaller than one top-level block")
        # free[k] holds the unit offsets of all free blocks of order k.
        self._free: list[set[int]] = [set() for _ in range(max_order + 1)]
        self._free[max_order].update(range(0, self.num_units, top))
        self._order_of: dict[int, int] = {}  # offset -> order of every live block
        self.used_bytes = 0
        self.budget_bytes = self.capacity_bytes
        self.peak_bytes = 0

    # ------------------------------------------------------------------
    @property
    def capacity_bytes(self) -> int:
        return self.num_units * self.unit

    @property
    def free_bytes(self) -> int:
        """Bytes that can still be allocated under the current budget."""
        return self.budget_bytes - self.used_bytes

    def order_for(self, nbytes: int) -> int:
        """Smallest order whose block holds ``nbytes``."""
        units = -(-nbytes // self.unit)
        order = max(0, (units - 1).bit_length())
        if order > self.max_order:
            raise ValueError(f"{nbytes} bytes exceed the largest block")
        return order

    def set_budget(self, budget_bytes: int) -> None:
        """Change the byte budget.  It may drop below ``used_bytes``; the caller
        is then expected to free memory before allocating again."""
        self.budget_bytes = min(int(budget_bytes), self.capacity_bytes)

    # ------------------------------------------------------------------
    def alloc(self, nbytes: int) -> int:
        """Allocate a block of at least ``nbytes``; returns its offset in units."""
        order = self.order_for(nbytes)
        size = self.unit << order
        if self.used_bytes + size > self.budget_bytes:
            raise OutOfBudget(
                f"need {size} bytes, {self.used_bytes} of {self.budget_bytes} budget bytes in use"
            )
        k = order
        while k <= self.max_order and not self._free[k]:
            k += 1
        if k > self.max_order:
            raise OutOfArena(f"no free block of {size} bytes (arena fragmented or full)")
        offset = self._free[k].pop()
        while k > order:  # split: keep the lower half, release the upper half
            k -= 1
            self._free[k].add(offset + (1 << k))
        self._order_of[offset] = order
        self.used_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.used_bytes)
        return offset

    def free(self, offset: int) -> None:
        """Return the block that starts at ``offset`` (units) to the arena."""
        order = self._order_of.pop(offset)
        self.used_bytes -= self.unit << order
        self._insert_free(offset, order)

    def _insert_free(self, offset: int, order: int) -> None:
        """Add a free block and merge it with its buddy as long as that is free too."""
        while order < self.max_order:
            buddy = offset ^ (1 << order)
            if buddy not in self._free[order]:
                break
            self._free[order].remove(buddy)
            offset = min(offset, buddy)
            order += 1
        self._free[order].add(offset)

    def alloc_many(self, nbytes: int, count: int, enforce_budget: bool = True) -> list[int]:
        """Allocate ``count`` blocks of ``nbytes``; all or nothing with respect to budget and arena."""
        order = self.order_for(nbytes)
        size = self.unit << order
        if enforce_budget and self.used_bytes + count * size > self.budget_bytes:
            raise OutOfBudget(
                f"need {count * size} bytes, {self.used_bytes} of {self.budget_bytes} budget bytes in use"
            )
        free, order_of = self._free, self._order_of
        step = 1 << order
        out: list[int] = []
        while len(out) < count:
            exact = free[order]
            while exact and len(out) < count:
                out.append(exact.pop())
            if len(out) == count:
                break
            k = order + 1
            while k <= self.max_order and not free[k]:
                k += 1
            if k > self.max_order:
                for offset in out:  # roll back: nothing is handed out
                    self._insert_free(offset, order)
                raise OutOfArena(f"no free block of {size} bytes (arena fragmented or full)")
            # Cut blocks of the wanted size from the start of one larger block.
            # What is left of it goes back as the few largest blocks that tile
            # the remainder, so that free buddies are never left unmerged.
            base = free[k].pop()
            taken = min(count - len(out), 1 << (k - order))
            out.extend(range(base, base + taken * step, step))
            lo, hi = base + taken * step, base + (1 << k)
            while lo < hi:
                fit = min((lo & -lo).bit_length(), (hi - lo).bit_length()) - 1
                free[fit].add(lo)
                lo += 1 << fit
        for offset in out:
            order_of[offset] = order
        self.used_bytes += count * size
        self.peak_bytes = max(self.peak_bytes, self.used_bytes)
        return out

    def shrink(self, offset: int, nbytes: int) -> int:
        """Keep the first ``nbytes`` of the live block at ``offset`` and free the rest.

        A block of order ``k`` that shrinks to order ``j`` releases its upper
        halves: one block each of order ``k-1, k-2, ..., j``.  The data in the
        kept prefix is untouched, so a page can be rewritten smaller *in place*
        and return the remainder without ever needing a second block.  Returns
        the number of bytes freed.
        """
        old = self._order_of[offset]
        new = self.order_for(nbytes)
        if new > old:
            raise ValueError("a block cannot grow in place")
        for k in range(old - 1, new - 1, -1):
            self._free[k].add(offset + (1 << k))  # the buddy of the kept part is live: no merge
        self._order_of[offset] = new
        freed = (self.unit << old) - (self.unit << new)
        self.used_bytes -= freed
        return freed

    def shrink_many(self, offsets: list[int], nbytes: int) -> int:
        """Bulk version of :meth:`shrink` for many blocks shrunk to the same ``nbytes``."""
        if not offsets:
            return 0
        new = self.order_for(nbytes)
        order_of = self._order_of
        free = self._free
        unit = self.unit
        new_size = unit << new
        first_old = order_of[offsets[0]]
        if new > first_old:
            raise ValueError("a block cannot grow in place")
        # Fast path: in ArenaCache.demote_layers every block in one from_bits
        # batch starts at the exact same order.
        if all(order_of[o] == first_old for o in offsets):
            if first_old == new:
                return 0
            for k in range(first_old - 1, new - 1, -1):
                bit = 1 << k
                free[k].update(o + bit for o in offsets)
            for o in offsets:
                order_of[o] = new
            freed = len(offsets) * ((unit << first_old) - new_size)
            self.used_bytes -= freed
            return freed
        freed = 0
        for offset in offsets:
            old = order_of[offset]
            if new > old:
                raise ValueError("a block cannot grow in place")
            for k in range(old - 1, new - 1, -1):
                free[k].add(offset + (1 << k))
            order_of[offset] = new
            freed += (unit << old) - new_size
        self.used_bytes -= freed
        return freed

    def block_bytes(self, offset: int) -> int:
        """Size in bytes of the live block at ``offset``."""
        return self.unit << self._order_of[offset]

    def can_supply(self, requests) -> bool:
        """Whether the free blocks, as they are now, satisfy all ``(nbytes, count)`` requests.

        The requests are served largest first, each from the smallest free
        blocks that fit - the way :meth:`alloc_many` would serve them - but only
        on a copy of the free-block counts.
        """
        free = [len(blocks) for blocks in self._free]
        for nbytes, count in sorted(requests, key=lambda r: -r[0]):
            order = self.order_for(nbytes)
            k = order
            while count > 0 and k <= self.max_order:
                per_block = 1 << (k - order)
                take = min(free[k], -(-count // per_block))
                free[k] -= take
                got = take * per_block
                if got > count:
                    free[order] += got - count  # pieces of a split block that are left over
                count -= min(got, count)
                k += 1
            if count > 0:
                return False
        return True

    # ------------------------------------------------------------------
    # Compaction
    # ------------------------------------------------------------------
    def _pieces(self, start: int, order: int) -> list[tuple[int, int, bool]]:
        """The blocks that tile the aligned region of ``2^order`` units at ``start``.

        Returns ``(offset, order, live)`` for each of them: the region is one
        live block, one free block, or split into two halves that are tiled in
        the same way.
        """
        if self._order_of.get(start) == order:
            return [(start, order, True)]
        if start in self._free[order]:
            return [(start, order, False)]
        if order == 0:
            raise AssertionError(f"unit {start} is neither live nor free")
        half = 1 << (order - 1)
        return self._pieces(start, order - 1) + self._pieces(start + half, order - 1)

    def compact(self) -> list[tuple[int, list[tuple[int, int]], list[tuple[int, int]]]]:
        """Move the used halves of half-free blocks together (bookkeeping only).

        A free block of order ``k`` below the largest always has a buddy that is
        in use (otherwise the two would have merged).  Two such blocks are taken
        at a time: the buddy region of one is moved into the other free block.
        The first parent block is then entirely free and merges, the second is
        entirely used.  The pass goes from the smallest order to the largest,
        because every merge creates a free block of the next order.

        Returns:
            One entry per order that had moves, in the sequence in which the
            caller has to apply them: ``(order, regions, blocks)``.  ``regions``
            lists ``(source, destination)`` offsets (in units) of the regions of
            ``2^order`` units whose bytes have to be copied; all sources and
            destinations of one entry are disjoint.  ``blocks`` lists
            ``(old offset, new offset)`` of every live block inside those
            regions, for the caller's references.  The allocator's own state
            already reflects the moves when the method returns; the number of
            bytes in use does not change.
        """
        plan = []
        for k in range(self.max_order):
            holes = sorted(self._free[k])
            regions: list[tuple[int, int]] = []
            blocks: list[tuple[int, int]] = []
            lo, hi = 0, len(holes) - 1
            while lo < hi:  # fill the lowest hole from next to the highest one: data moves down
                dst, emptied = holes[lo], holes[hi]
                src = emptied ^ (1 << k)  # the used half next to the hole that goes away
                pieces = self._pieces(src, k)
                self._free[k].remove(dst)
                for offset, order, live in pieces:
                    moved = dst + (offset - src)
                    if live:
                        del self._order_of[offset]
                        self._order_of[moved] = order
                        blocks.append((offset, moved))
                    else:
                        self._free[order].remove(offset)
                        self._free[order].add(moved)
                self._insert_free(src, k)  # merges with ``emptied`` and possibly further up
                regions.append((src, dst))
                lo += 1
                hi -= 1
            if regions:
                plan.append((k, regions, blocks))
        return plan

    # ------------------------------------------------------------------
    def check_invariants(self) -> None:
        """Verify that live and free blocks tile the arena exactly (used by the tests)."""
        covered = 0
        spans = []
        for offset, order in self._order_of.items():
            assert offset % (1 << order) == 0, "block not aligned to its size"
            spans.append((offset, offset + (1 << order)))
        for order, blocks in enumerate(self._free):
            for offset in blocks:
                assert offset % (1 << order) == 0
                spans.append((offset, offset + (1 << order)))
        spans.sort()
        for (a0, a1), (b0, _) in itertools.pairwise(spans):
            assert a1 <= b0, "overlapping blocks"
        covered = sum(b - a for a, b in spans)
        assert covered == self.num_units, "arena not fully covered"
        live = sum(self.unit << o for o in self._order_of.values())
        assert live == self.used_bytes, "byte accounting out of sync"
        for order, blocks in enumerate(self._free[: self.max_order]):
            for offset in blocks:
                assert offset ^ (1 << order) not in blocks, "two free buddies were not merged"

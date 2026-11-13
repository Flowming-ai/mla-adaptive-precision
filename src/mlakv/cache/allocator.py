"""Buddy allocator for the KV arena, with explicit byte accounting and a budget.

Why an allocator at all
-----------------------
The cache keeps pages of *different sizes* in one block of GPU memory (the
arena): a page of 64 tokens of the content path takes 64 KiB as bfloat16,
32 KiB as 8-bit codes, 16 KiB as 4-bit and 8 KiB as 2-bit codes; RoPE pages and
scale pages are smaller still.  When a page is demoted its old block is freed
and must become usable for other pages, otherwise lowering the precision would
not actually return memory.  All page sizes are powers of two, which is exactly
the case a buddy allocator handles without internal fragmentation.

How it works
------------
Memory is measured in *units* (128 bytes by default).  A block of order ``k``
spans ``2^k`` units and starts at a multiple of its size.  Allocation takes the
smallest free block that is large enough and splits it in halves until it has
the requested order; freeing a block merges it with its "buddy" (the other half
of the parent block) whenever that buddy is free too, repeatedly.

The **budget** is a soft upper bound on the bytes handed out, lower than or
equal to the arena size.  It models the memory the KV cache is allowed to use
at this moment and can be changed at run time (:meth:`set_budget`); an
allocation that would exceed it fails with :class:`OutOfBudget`, which is the
signal the precision controller reacts to.
"""

from __future__ import annotations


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
        while order < self.max_order:
            buddy = offset ^ (1 << order)
            if buddy not in self._free[order]:
                break
            self._free[order].remove(buddy)  # merge with the free buddy
            offset = min(offset, buddy)
            order += 1
        self._free[order].add(offset)

    def alloc_many(self, nbytes: int, count: int, enforce_budget: bool = True) -> list[int]:
        """Allocate ``count`` blocks of ``nbytes``; all or nothing with respect to the budget."""
        order = self.order_for(nbytes)
        size = self.unit << order
        if enforce_budget and self.used_bytes + count * size > self.budget_bytes:
            raise OutOfBudget(
                f"need {count * size} bytes, {self.used_bytes} of {self.budget_bytes} budget bytes in use"
            )
        free, order_of = self._free, self._order_of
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
                    free[order].add(offset)
                raise OutOfArena(f"no free block of {size} bytes (arena fragmented or full)")
            # Split one larger block into 2^(k - order) blocks of the wanted size.
            base = free[k].pop()
            exact.update(range(base, base + (1 << k), 1 << order))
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

    def block_bytes(self, offset: int) -> int:
        """Size in bytes of the live block at ``offset``."""
        return self.unit << self._order_of[offset]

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
        for (a0, a1), (b0, _) in zip(spans, spans[1:]):
            assert a1 <= b0, "overlapping blocks"
        covered = sum(b - a for a, b in spans)
        assert covered == self.num_units, "arena not fully covered"
        live = sum(self.unit << o for o in self._order_of.values())
        assert live == self.used_bytes, "byte accounting out of sync"

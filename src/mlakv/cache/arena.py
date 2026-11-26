"""Paged, mixed-precision latent KV cache on the GPU.

This is the cache the serving engine runs on.  It stores exactly the bytes it
is charged for, serves decode-step reads with the Triton kernels of
:mod:`mlakv.kernels.decode`, and lowers the precision of pages with the kernels
of :mod:`mlakv.kernels.convert`.  Its observable behaviour is specified by
:class:`mlakv.cache.reference.ReferenceCache`; ``tests/test_arena_cache.py``
checks that both return the same values.

Layout
------
* **Arena** - one ``uint8`` tensor.  Every page is a block handed out by a
  :class:`~mlakv.cache.allocator.BuddyAllocator`; the bytes in use are the sum
  of the live blocks, which is the quantity the memory budget constrains.
* **Pages** - ``page_size`` consecutive tokens of one sequence, one layer and
  one *path* (0 = content latent ``c``, 1 = RoPE key ``k^R``).  A page is stored
  as bfloat16 (``bits == 16``) or as nested integer codes with 8, 4 or 2 bits;
  integer pages have a companion *scale page* (one float16 per token and group)
  that is allocated when the page is first quantised and survives later
  demotions unchanged.  A demotion rewrites a page **in place** and returns the
  unused tail of its block; it needs no free memory.  The tails are smaller
  than a bfloat16 page, so when no whole block is left for a new page the cache
  **compacts** the arena (:meth:`ArenaCache.compact`): half-free blocks are
  merged pairwise by copying, which is the only time a page moves.
* **Page tables** - for every (layer, path, sequence slot, page index) the
  arena offset of the payload and of the scale page, mirrored on the GPU for
  the kernels, plus the bit width on the host for the control logic.
* **Work lists** - per layer, the runs of pages with equal (content bits, RoPE
  bits), cut into splits; rebuilt only when a page changes precision, a new
  page is added or the set of active sequences changes.

Invariants
----------
* The last allocated page of a sequence (the tail page, which receives new
  tokens) is always bfloat16; every page before it is full, and only those are
  ever demoted.
* Precision only goes down: 16 -> 8 -> 4 -> 2 bits.
* ``bytes_used`` equals the allocator's count of live bytes at all times.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from mlakv.cache.allocator import BuddyAllocator, OutOfArena, OutOfBudget
from mlakv.config import MLAConfig
from mlakv.kernels import convert as kc
from mlakv.kernels import decode as kd
from mlakv.model.mla import latent_attention
from mlakv.quant.codecs import default_tread, group_size_for, nested_decode, unpack_codes

CONTENT, ROPE = 0, 1
PATH_INDEX = {"c": CONTENT, "r": ROPE}
LADDER = (16, 8, 4, 2)  # bit widths, most to least precise


def _is_pow2(x: int) -> bool:
    return x > 0 and x & (x - 1) == 0


@dataclass
class ConversionStats:
    """Running totals of the work done by precision conversions."""

    pages: int = 0
    bytes_freed: int = 0
    bytes_read: int = 0
    bytes_written: int = 0
    seconds: float = 0.0  # wall-clock, measured with synchronisation when profiling is on
    kernel_seconds: float = 0.0  # part of ``seconds`` spent in the GPU kernels (profiling only)
    events: int = 0
    compactions: int = 0  # passes of ArenaCache.compact that moved something
    bytes_moved: int = 0  # bytes copied by those passes
    compaction_seconds: float = 0.0  # time spent in them: host work, plus the copies when profiling

    def as_dict(self) -> dict[str, float]:
        return dict(self.__dict__)


@dataclass
class _Slot:
    seq_id: int
    capacity_pages: int
    length: int = 0  # cached tokens (before the step in progress)
    num_pages: int = 0  # allocated pages
    layout_version: int = 0  # bumped whenever pages are added or change precision
    runs: dict[int, tuple[int, int, list[tuple[int, int, int, int, int]]]] = field(
        default_factory=dict
    )


class ArenaCache:
    """GPU implementation of :class:`mlakv.model.transformer.LatentCacheBackend`."""

    def __init__(
        self,
        config: MLAConfig,
        capacity_bytes: int,
        max_slots: int = 32,
        max_tokens: int = 32768,
        page_size: int = 64,
        split_pages: int = 8,
        unit_bytes: int = 128,
        device: torch.device | str = "cuda",
        profile: bool = False,
        block: int | None = None,
        num_warps: int | None = None,
        content_group: int | None = None,
        tread: bool | None = None,
    ) -> None:
        """
        Args:
            config: model configuration (number of layers and the cache widths).
            capacity_bytes: size of the arena.  The byte *budget* starts equal to
                it and is lowered or raised with :meth:`set_budget`.
            max_slots: maximum number of sequences cached at the same time.
            max_tokens: maximum tokens per sequence (sizes the page tables).
            page_size: tokens per page; a multiple of 16.
            split_pages: pages handled by one GPU program of the decode kernel.
            unit_bytes: allocation granularity of the arena.
            profile: synchronise the device around conversions and reads so that
                their wall-clock time can be attributed (slower; for experiments).
            block: tokens per kernel tile (default: chosen by ``kernels.decode.pick_block``).
            num_warps: warps per GPU program of the decode kernel (default: by tile size).
            content_group: coordinates of the content latent that share one scale
                (default 64, i.e. ``d_c / 64`` scales per token).  ``d_c`` selects
                one scale per token, which lets the decode kernel fold the scale
                into the scores (faster) at the price of a coarser quantiser.
            tread: rounding rule of the integer codes: mid-tread (255/15/3 levels
                around zero) instead of mid-rise (256/16/4 levels); see
                :mod:`mlakv.quant.codecs`.  ``None`` takes the project default.
        """
        self.config = config
        self.L = config.num_hidden_layers
        self.H = config.num_attention_heads
        self.dims = (config.kv_lora_rank, config.qk_rope_head_dim)
        self.groups = (content_group or group_size_for(self.dims[0]), group_size_for(self.dims[1]))
        if self.dims[0] % self.groups[0]:
            raise ValueError("content_group must divide the content width")
        self.page = page_size
        self.split_pages = split_pages
        self.unit = unit_bytes
        self.device = torch.device(device)
        self.profile = profile
        self.tread = default_tread() if tread is None else tread
        self.block = block
        self.num_warps = num_warps
        if page_size % 16:
            raise ValueError("page_size must be a multiple of 16")
        for d in self.dims:
            if not _is_pow2(d) or not _is_pow2(page_size):
                raise ValueError("cache widths and page size must be powers of two")

        largest_page = self.page_bytes(CONTENT, 16)
        max_order = max(0, (largest_page // unit_bytes - 1).bit_length())
        self.alloc = BuddyAllocator(capacity_bytes, unit_bytes, max_order)
        self.arena = torch.zeros(self.alloc.capacity_bytes, dtype=torch.uint8, device=self.device)
        # Typed views of the same memory for the kernels.
        self.arena_bf16 = self.arena.view(torch.bfloat16)
        self.arena_f16 = self.arena.view(torch.float16)

        self.S = max_slots
        self.P = -(-max_tokens // page_size)
        shape = (self.L, 2, self.S, self.P)
        # Host copies (control plane) ...
        self.off = np.full(shape, -1, dtype=np.int32)  # payload offset in units
        self.soff = np.full(shape, -1, dtype=np.int32)  # scale-page offset in units
        self.bits = np.zeros(shape, dtype=np.int8)  # 0 = page not allocated
        # ... and device copies (data plane): [L, 2 paths, 2 fields (off, soff), S, P].
        self.tab = torch.zeros((self.L, 2, 2, self.S, self.P), dtype=torch.int32, device=self.device)
        self._pending: list[tuple[int, int, int, int, int, int]] = []  # table writes to flush
        self.ntok = torch.zeros(self.S, dtype=torch.int32, device=self.device)

        self._slots: dict[int, _Slot] = {}  # slot index -> state
        self._slot_of: dict[int, int] = {}  # seq_id -> slot index
        self._slot_num_pages = np.zeros(self.S, dtype=np.int64)
        self._free_slots = list(range(self.S - 1, -1, -1))
        self._active: list[int] = []  # slot indices in batch order
        self._active_version = 0
        self._active_slots_gpu: torch.Tensor | None = None
        self._active_slots_long: torch.Tensor | None = None
        self._sm_count = (
            torch.cuda.get_device_properties(self.device).multi_processor_count
            if self.device.type == "cuda"
            else 1
        )
        self._full_bf16_min_splits = 2 * self._sm_count
        self._worklists: dict[int, tuple] = {}  # layer -> cached work list
        self._partials: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.stats = ConversionStats()
        self.read_seconds = 0.0  # time spent in decode reads (profile mode only)

    # ------------------------------------------------------------------
    # Sizes and accounting
    # ------------------------------------------------------------------
    def page_bytes(self, path: int, bits: int) -> int:
        """Payload bytes of one page (scales are accounted separately)."""
        return self.page * self.dims[path] * bits // 8

    def scale_page_bytes(self, path: int) -> int:
        return self.page * (self.dims[path] // self.groups[path]) * 2

    def token_bytes(self, path: int, bits: int) -> float:
        """Bytes per token of one path at ``bits``, scales included."""
        extra = 0 if bits == 16 else self.scale_page_bytes(path)
        return (self.page_bytes(path, bits) + extra) / self.page

    def bytes_used(self) -> int:
        return self.alloc.used_bytes

    def set_budget(self, budget_bytes: int) -> None:
        self.alloc.set_budget(budget_bytes)

    @property
    def budget_bytes(self) -> int:
        return self.alloc.budget_bytes

    def bytes_needed(self, seq_ids: Iterable[int], new_tokens: int = 1) -> int:
        """Bytes of new bfloat16 pages a step with ``new_tokens`` per sequence allocates."""
        per_page = self.L * (self.page_bytes(CONTENT, 16) + self.page_bytes(ROPE, 16))
        pages = 0
        for seq_id in seq_ids:
            slot = self._slots[self._slot_of[seq_id]]
            pages += -(-(slot.length + new_tokens) // self.page) - slot.num_pages
        return pages * per_page

    # ------------------------------------------------------------------
    # Sequences
    # ------------------------------------------------------------------
    def add_sequence(self, seq_id: int, capacity: int) -> None:
        if seq_id in self._slot_of:
            raise KeyError(f"sequence {seq_id} already exists")
        if not self._free_slots:
            raise RuntimeError("no free sequence slot")
        pages = -(-capacity // self.page)
        if pages > self.P:
            raise ValueError(f"capacity {capacity} exceeds max_tokens of the cache")
        index = self._free_slots.pop()
        self._slots[index] = _Slot(seq_id=seq_id, capacity_pages=pages)
        self._slot_of[seq_id] = index
        self._slot_num_pages[index] = 0
        self.ntok[index] = 0

    def free_sequence(self, seq_id: int) -> None:
        """Release every page of a sequence (it finished or was pre-empted)."""
        index = self._slot_of.pop(seq_id)
        slot = self._slots.pop(index)
        self._slot_num_pages[index] = 0
        n = slot.num_pages
        for arr in (self.off[:, :, index, :n], self.soff[:, :, index, :n]):
            for offset in arr.reshape(-1).tolist():
                if offset >= 0:
                    self.alloc.free(offset)
        self.off[:, :, index, :] = -1
        self.soff[:, :, index, :] = -1
        self.bits[:, :, index, :] = 0
        self._free_slots.append(index)
        if index in self._active:
            self.set_active([self._slots[s].seq_id for s in self._active if s != index])

    def set_active(self, seq_ids: Sequence[int]) -> None:
        """Select the sequences (batch order) processed by the next model steps."""
        slots = [self._slot_of[s] for s in seq_ids]
        if slots != self._active:
            self._active = slots
            self._active_version += 1
            self._active_slots_gpu = torch.tensor(slots, dtype=torch.int32, device=self.device)
            self._active_slots_long = self._active_slots_gpu.long()

    def sequences(self) -> list[int]:
        return list(self._slot_of)

    def length(self, seq_id: int) -> int:
        return self._slots[self._slot_of[seq_id]].length

    def num_pages(self, seq_id: int) -> int:
        return self._slots[self._slot_of[seq_id]].num_pages

    def page_bits(self, seq_id: int, layer: int, path: str | int) -> np.ndarray:
        """Bit width of every page of one sequence, layer and path (a copy)."""
        index = self._slot_of[seq_id]
        p = PATH_INDEX.get(path, path)
        return self.bits[layer, p, index, : self._slots[index].num_pages].copy()

    # ------------------------------------------------------------------
    # Page tables
    # ------------------------------------------------------------------
    def _set_entry(self, layer: int, path: int, index: int, page: int, off: int, soff: int) -> None:
        self.off[layer, path, index, page] = off
        self.soff[layer, path, index, page] = soff
        self._pending.append((layer, path, index, page, off, soff))

    def _flush_tables(self) -> None:
        """Push pending page-table changes to the device in one scatter."""
        if not self._pending:
            return
        upd = torch.tensor(self._pending, dtype=torch.int64, device=self.device)
        layer, path, index, page = upd[:, 0], upd[:, 1], upd[:, 2], upd[:, 3]
        self.tab[layer, path, 0, index, page] = upd[:, 4].to(torch.int32)
        self.tab[layer, path, 1, index, page] = upd[:, 5].to(torch.int32)
        self._pending.clear()

    def _grow(self, indices: Sequence[int], new_tokens: int) -> None:
        """Allocate the bfloat16 pages needed to append ``new_tokens`` to each of the slots.

        All or nothing: if the budget or the arena cannot supply every page, an
        exception is raised before any state has changed.
        """
        todo = []  # (slot index, first new page, number of pages after growing)
        pages = 0
        for index in indices:
            slot = self._slots[index]
            target = -(-(slot.length + new_tokens) // self.page)
            if target > slot.capacity_pages:
                raise RuntimeError(f"sequence {slot.seq_id} exceeds its capacity")
            if target > slot.num_pages:
                todo.append((index, slot.num_pages, target))
                pages += target - slot.num_pages
        if not pages:
            return
        sizes = (self.page_bytes(CONTENT, 16), self.page_bytes(ROPE, 16))
        count = pages * self.L
        if self.alloc.used_bytes + count * sum(sizes) > self.alloc.budget_bytes:
            raise OutOfBudget(
                f"need {count * sum(sizes)} bytes, {self.alloc.used_bytes} of "
                f"{self.alloc.budget_bytes} budget bytes in use"
            )
        self._ensure_blocks([(sizes[CONTENT], count), (sizes[ROPE], count)])
        blocks = [self.alloc.alloc_many(sizes[path], count) for path in (CONTENT, ROPE)]
        k = 0
        for index, first, target in todo:
            for page in range(first, target):
                for layer in range(self.L):
                    self._set_entry(layer, CONTENT, index, page, blocks[CONTENT][k], -1)
                    self._set_entry(layer, ROPE, index, page, blocks[ROPE][k], -1)
                    k += 1
                self.bits[:, :, index, page] = 16
            slot = self._slots[index]
            slot.num_pages = target
            self._slot_num_pages[index] = target
            slot.layout_version += 1

    def _ensure_blocks(self, requests: Sequence[tuple[int, int]]) -> None:
        """Make sure the arena can supply ``count`` blocks of ``nbytes`` for every request.

        If the free memory is too fragmented the arena is compacted first; if
        that is not enough either, :class:`OutOfArena` is raised.  Nothing is
        allocated here, so no block is in flight while pages are moved.
        """
        if not self.alloc.can_supply(requests):
            self.compact()
            if not self.alloc.can_supply(requests):
                raise OutOfArena("the arena is full: not enough free blocks even after compaction")

    def compact(self) -> int:
        """Merge the free memory of the arena into whole blocks; returns the bytes copied.

        In-place demotion leaves the tail of every demoted block free.  Those
        tails serve scale pages and RoPE pages, but a new bfloat16 content page
        needs a whole block.  The allocator pairs the half-free blocks
        (:meth:`mlakv.cache.allocator.BuddyAllocator.compact`); this method
        copies the bytes and redirects the page tables.  Work lists hold page
        numbers, not addresses, so they stay valid; kernels that were launched
        earlier run before the copies because the device executes in order.
        """
        if self.profile:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self._flush_tables()
        moved = 0
        origin: dict[int, int] = {}  # offset now -> offset before the pass
        for order, regions, blocks in self.alloc.compact():
            size = self.unit << order
            rows = self.arena.view(-1, size)  # the arena as an array of blocks of this order
            src = torch.tensor([a >> order for a, _ in regions], device=self.device)
            dst = torch.tensor([b >> order for _, b in regions], device=self.device)
            rows[dst] = rows[src]
            moved += len(regions) * size
            for old, new in blocks:
                origin[new] = origin.pop(old, old)
        if origin:
            news = np.fromiter(origin.keys(), dtype=np.int64, count=len(origin))
            olds = np.fromiter(origin.values(), dtype=np.int64, count=len(origin))
            order = np.argsort(olds)
            olds, news = olds[order], news[order]
            for table in (self.off, self.soff):  # every block is referenced by exactly one entry
                flat = table.reshape(-1)
                pos = np.minimum(np.searchsorted(olds, flat), len(olds) - 1)
                hit = olds[pos] == flat
                flat[hit] = news[pos[hit]]
            self.tab[:, :, 0] = torch.from_numpy(self.off).to(self.device)
            self.tab[:, :, 1] = torch.from_numpy(self.soff).to(self.device)
            self.stats.compactions += 1
            self.stats.bytes_moved += moved
        if self.profile:
            torch.cuda.synchronize()
        self.stats.compaction_seconds += time.perf_counter() - t0
        return moved

    # ------------------------------------------------------------------
    # Model-facing interface (LatentCacheBackend)
    # ------------------------------------------------------------------
    def attend_and_append(
        self,
        layer: int,
        q_c: torch.Tensor,
        q_r: torch.Tensor,
        c_new: torch.Tensor,
        k_r_new: torch.Tensor,
    ) -> torch.Tensor:
        """See :class:`mlakv.model.transformer.LatentCacheBackend`."""
        B, n = c_new.shape[:2]
        if B != len(self._active):
            raise ValueError(f"batch of {B} but {len(self._active)} active sequences")
        if c_new.dtype != torch.bfloat16:
            raise TypeError("the arena cache stores bfloat16; run the model in bfloat16")
        if layer == 0:
            # Allocate for all layers up front so that a step either has all the
            # memory it needs or fails before any state was changed.
            self._grow(self._active, n)
            self._flush_tables()
            self.ntok[self._active_slots_long] += n  # kernels see the new tokens
        if n == 1:
            out = self._decode(layer, q_c[:, 0], q_r[:, 0], c_new[:, 0], k_r_new[:, 0]).unsqueeze(1)
        else:
            out = self._prefill(layer, q_c, q_r, c_new, k_r_new)
        if layer == self.L - 1:
            for index in self._active:
                self._slots[index].length += n
        return out

    def _decode(
        self,
        layer: int,
        q_c: torch.Tensor,
        q_r: torch.Tensor,
        c_new: torch.Tensor,
        k_r_new: torch.Tensor,
    ) -> torch.Tensor:
        """One new token per sequence: append it, then read the whole cache with kernels."""
        kd.append_tokens(
            c_new.contiguous(), k_r_new.contiguous(), self.arena_bf16,
            self.tab[layer, CONTENT, 0], self.tab[layer, ROPE, 0],
            self.ntok, self._active_slots_gpu, self.page, self.unit,
        )
        return self.read(layer, q_c, q_r)

    def read(self, layer: int, q_c: torch.Tensor, q_r: torch.Tensor) -> torch.Tensor:
        """Attention of one query per active sequence over its whole cache.

        Args:
            q_c: ``[B, H, d_c]`` absorbed content queries (bfloat16).
            q_r: ``[B, H, d_r]`` RoPE queries (bfloat16).

        Returns:
            ``[B, H, d_c]`` float32 latent-space outputs.
        """
        c_off, c_soff = self.tab[layer, CONTENT, 0], self.tab[layer, CONTENT, 1]
        r_off, r_soff = self.tab[layer, ROPE, 0], self.tab[layer, ROPE, 1]
        worklist, combos, spans, total = self._worklist(layer)
        qc_contig = q_c.contiguous()
        qr_contig = q_r.contiguous()
        part, m, l = self._partial_buffers(total)
        if self.profile:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        for c_bits, r_bits, has_tail, start, count in combos:
            kd.decode_partial(
                q_c=qc_contig, q_r=qr_contig,
                arena=self.arena, arena_bf16=self.arena_bf16, arena_f16=self.arena_f16,
                c_off=c_off, c_soff=c_soff, r_off=r_off, r_soff=r_soff,
                ntok=self.ntok, worklist=worklist[start:], count=count,
                out=part, m=m, l=l,
                H=self.H, dc=self.dims[0], dr=self.dims[1],
                gc=self.groups[0], gr=self.groups[1],
                c_bits=c_bits, r_bits=r_bits, page=self.page, unit=self.unit,
                block=self.block, num_warps=self.num_warps, tread=self.tread,
                has_tail=has_tail,
            )
        out = torch.empty(len(self._active), self.H, self.dims[0], dtype=torch.float32, device=self.device)
        kd.merge_partials(part, m, l, spans, out)
        if self.profile:
            torch.cuda.synchronize()
            self.read_seconds += time.perf_counter() - t0
        return out

    def load_tokens(self, seq_id: int, c: torch.Tensor, k_r: torch.Tensor) -> None:
        """Append tokens to *every layer* of a sequence without running attention.

        ``c [n, d_c]`` and ``k_r [n, d_r]`` are stored as bfloat16 in all layers.
        Used by the kernel benchmarks and tests to build caches of a given size
        quickly; the model never calls this.
        """
        index = self._slot_of[seq_id]
        slot = self._slots[index]
        n = c.shape[0]
        self._grow([index], n)
        self._flush_tables()
        c, k_r = c.to(torch.bfloat16), k_r.to(torch.bfloat16)
        for layer in range(self.L):
            self._write_chunk(layer, index, slot.length, c, k_r)
        slot.length += n
        self.ntok[index] += n

    def _prefill(
        self,
        layer: int,
        q_c: torch.Tensor,
        q_r: torch.Tensor,
        c_new: torch.Tensor,
        k_r_new: torch.Tensor,
    ) -> torch.Tensor:
        """Several new tokens per sequence: dense attention, then store the chunk.

        The chunk attends to the already cached tokens *as stored* (they are
        de-quantised into a temporary dense tensor) and to itself exactly.
        """
        n = c_new.shape[1]
        outputs = []
        for b, index in enumerate(self._active):
            slot = self._slots[index]
            start = slot.length
            self._write_chunk(layer, index, start, c_new[b], k_r_new[b])
            if start:
                old_c, old_r = self.materialize(slot.seq_id, layer, upto=start)
                keys_c = torch.cat([old_c, c_new[b].float()], dim=0)
                keys_r = torch.cat([old_r, k_r_new[b].float()], dim=0)
            else:
                keys_c, keys_r = c_new[b], k_r_new[b]
            positions = torch.arange(start + n, device=self.device)
            outputs.append(
                latent_attention(
                    q_c[b : b + 1], q_r[b : b + 1],
                    [(keys_c.unsqueeze(0), keys_r.unsqueeze(0))],
                    q_pos=positions[start:], k_pos=positions,
                )
            )
        return torch.cat(outputs, dim=0)

    def _write_chunk(
        self, layer: int, index: int, start: int, c_new: torch.Tensor, k_r_new: torch.Tensor
    ) -> None:
        """Store tokens ``start .. start + n - 1`` of one slot as bfloat16."""
        n = c_new.shape[0]
        # Bound temporary int64 index memory when loading long sequences (e.g. 32K+ tokens).
        chunk = 2048
        for s0 in range(0, n, chunk):
            s1 = min(s0 + chunk, n)
            t = torch.arange(start + s0, start + s1, device=self.device)
            page, inside = t // self.page, t % self.page
            for path, values in ((CONTENT, c_new[s0:s1]), (ROPE, k_r_new[s0:s1])):
                d = self.dims[path]
                off = self.tab[layer, path, 0, index, page].long()  # page offsets in units
                base = off * (self.unit // 2) + inside * d  # element index into arena_bf16
                idx = base.unsqueeze(1) + torch.arange(d, device=self.device)
                self.arena_bf16[idx] = values

    # ------------------------------------------------------------------
    # Work lists
    # ------------------------------------------------------------------
    def _effective_split_pages(self) -> int:
        """Pages per split: explicit ``split_pages``, or SM-aware auto-selection when 0.

        Auto-selection chooses the largest power-of-two split size (up to 16
        pages) that keeps the grid around 1--2 full SM waves: small batches use
        smaller splits to saturate all SMs, while large batches use larger
        splits to shrink partial-output traffic and the sequential merge loop.
        """
        if self.split_pages > 0:
            return self.split_pages
        per_seq = [max(0, self._slots[i].num_pages - 1) for i in self._active]
        total_pages = sum(per_seq)
        max_pages = max(per_seq, default=0)
        sm = max(1, self._sm_count)
        sp = 1
        while sp < 16 and (
            total_pages >= sm * sp * 2 or (max_pages > 32 * sp and total_pages >= sm * sp)
        ):
            sp *= 2
        return sp

    def _runs(self, layer: int, index: int, split_pages: int) -> list[tuple[int, int, int, int, int]]:
        """Splits ``(c_bits, r_bits, first_page, full_pages, tail)`` of one sequence in one layer.

        The last allocated page is the *tail page*: it may be partly filled, so
        the kernel has to mask it.  It is always bfloat16 and is attached (as
        ``tail = 1``) to the last split of the exact variant; every other page
        is full and read without masks.
        """
        slot = self._slots[index]
        cached = slot.runs.get(layer)
        if cached is not None and cached[0] == slot.layout_version and cached[1] == split_pages:
            return cached[2]
        n = slot.num_pages
        body = n - 1  # pages before the tail page
        cb = self.bits[layer, CONTENT, index, :n].astype(np.int32)
        rb = self.bits[layer, ROPE, index, :n].astype(np.int32)
        runs: list[tuple[int, int, int, int, int]] = []
        if body > 0:
            combo = cb[:body] * 32 + rb[:body]
            edges = np.flatnonzero(np.diff(combo)) + 1  # boundaries of equal-precision runs
            starts = np.concatenate(([0], edges)).tolist()
            stops = np.concatenate((edges, [body])).tolist()
            for a, z in zip(starts, stops):
                for p0 in range(a, z, split_pages):
                    runs.append((int(cb[a]), int(rb[a]), p0, min(split_pages, z - p0), 0))
        last = runs[-1] if runs else None
        if last is not None and last[0] == 16 and last[1] == 16 and last[2] + last[3] == body:
            runs[-1] = (16, 16, last[2], last[3], 1)  # tail rides on the preceding exact split
        else:
            runs.append((16, 16, body, 0, 1))  # tail on its own
        slot.runs[layer] = (slot.layout_version, split_pages, runs)
        return runs

    def _worklist(self, layer: int):
        """Device work list of ``layer`` for the active batch (cached)."""
        eff_split = self._effective_split_pages()
        key = (self._active_version, eff_split, tuple(self._slots[i].layout_version for i in self._active))
        cached = self._worklists.get(layer)
        if cached is not None and cached[0] == key:
            return cached[1:]
        by_combo: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
        spans = []
        out_index = 0
        for row, index in enumerate(self._active):
            runs = self._runs(layer, index, eff_split)
            spans.append((out_index, len(runs)))
            for c_bits, r_bits, p0, npg, tail in runs:
                by_combo[(c_bits, r_bits)].append([index, row, p0, npg, out_index, tail, 0, 0])
                out_index += 1
        entries: list[list[int]] = []
        combos: list[tuple[int, int, bool, int, int]] = []
        for (c_bits, r_bits), rows in sorted(by_combo.items(), reverse=True):
            if c_bits == 16 and r_bits == 16:
                full_rows = [r for r in rows if r[5] == 0]
                tail_rows = [r for r in rows if r[5] != 0]
                # Specialise full-page bfloat16 splits with HAS_TAIL=False when
                # enough splits exist to amortise a separate launch (at least
                # two SM waves): removes the masked tail loop and eliminates
                # register spilling.
                if len(full_rows) >= self._full_bf16_min_splits and tail_rows:
                    combos.append((16, 16, False, len(entries), len(full_rows)))
                    entries.extend(full_rows)
                    combos.append((16, 16, True, len(entries), len(tail_rows)))
                    entries.extend(tail_rows)
                else:
                    combos.append((16, 16, bool(tail_rows), len(entries), len(rows)))
                    entries.extend(rows)
            else:
                combos.append((c_bits, r_bits, False, len(entries), len(rows)))
                entries.extend(rows)
        worklist = torch.tensor(entries, dtype=torch.int32, device=self.device)
        spans_gpu = torch.tensor(spans, dtype=torch.int32, device=self.device)
        self._worklists[layer] = (key, worklist, combos, spans_gpu, out_index)
        return worklist, combos, spans_gpu, out_index

    def _partial_buffers(self, total: int):
        if self._partials is None or self._partials[0].shape[0] < total:
            size = max(total, 64) * 2
            self._partials = (
                torch.empty(size, self.H, self.dims[0], dtype=torch.float32, device=self.device),
                torch.empty(size, self.H, dtype=torch.float32, device=self.device),
                torch.empty(size, self.H, dtype=torch.float32, device=self.device),
            )
        return self._partials

    # ------------------------------------------------------------------
    # Precision conversions
    # ------------------------------------------------------------------
    def demote(
        self, layer: int, path: str | int, pages: Sequence[tuple[int, int]], to_bits: int
    ) -> int:
        """Lower the precision of ``pages`` (``(seq_id, page)`` pairs) of one layer and path.

        Pages that already have ``to_bits`` or fewer bits are skipped.  Returns
        the number of bytes freed.

        The conversion is done **in place**: the kernel overwrites the start of
        each page's block with the smaller representation and the block is then
        shrunk, which returns its tail to the allocator.  No free memory is
        needed, so a cache that is exactly at its budget can still be demoted.
        The only allocation is the scale page a page receives when it is
        quantised for the first time (2 bytes per token and scale group).
        """
        return self.demote_layers([layer], path, pages, to_bits)

    def demote_layers(
        self, layers: Sequence[int], path: str | int, pages: Sequence[tuple[int, int]], to_bits: int
    ) -> int:
        """:meth:`demote` for the same pages in several layers at once.

        The conversion kernels address pages by their offset in the arena, so
        the pages of all layers go into one work list: one kernel launch and one
        pass of bookkeeping per source precision, instead of one per layer.
        This is what keeps the ageing of a page cheap - a page that leaves the
        protected window is lowered in every layer of the model at the same
        moment (27 layers and two paths for DeepSeek-V2-Lite).
        """
        p = PATH_INDEX.get(path, path)
        if to_bits not in (8, 4, 2):
            raise ValueError("target precision must be 8, 4 or 2 bits")
        if not len(pages) or not len(layers):
            return 0
        pairs = np.asarray(pages, dtype=np.int64).reshape(-1, 2)
        slot_of = self._slot_of
        seq_col = pairs[:, 0]
        if len(slot_of) == 1:
            only_seq, only_slot = next(iter(slot_of.items()))
            if (seq_col == only_seq).all():
                index = np.full(len(pairs), only_slot, dtype=np.int64)
            else:
                index = np.fromiter((slot_of[s] for s in seq_col.tolist()), dtype=np.int64, count=len(pairs))
        else:
            index = np.fromiter((slot_of[s] for s in seq_col.tolist()), dtype=np.int64, count=len(pairs))
        page = pairs[:, 1]
        # The last allocated page is the tail page: it receives the next tokens
        # and the kernels read it as bfloat16, so it stays exact even at the
        # moment it happens to be full.
        last = self._slot_num_pages[index] - 1
        if (page >= last).any():
            bad = int(np.flatnonzero(page >= last)[0])
            raise ValueError(f"page {int(page[bad])} of sequence {int(pairs[bad, 0])} is the tail page")
        # Every (layer, page) combination, as three parallel index vectors.
        layer_ids = np.asarray(list(layers), dtype=np.int64)
        lay = np.repeat(layer_ids, len(pairs))
        index = np.tile(index, len(layer_ids))
        page = np.tile(page, len(layer_ids))
        current = self.bits[lay, p, index, page]
        todo = current > to_bits
        if not todo.any():
            return 0
        if self.profile:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        self._flush_tables()
        before = self.alloc.used_bytes
        dst_bytes = self.page_bytes(p, to_bits)

        for from_bits in np.unique(current[todo]).tolist():
            sel = todo & (current == from_bits)
            la, idx, pg = lay[sel], index[sel], page[sel]
            n = int(sel.sum())
            rows = np.empty((n, 2), dtype=np.int32)
            if from_bits == 16:
                # First quantisation: the page gets its scale page.  This small
                # allocation is the only memory a demotion ever asks for; it is
                # exempt from the budget because the page it belongs to shrinks
                # by far more in the same call.  It comes before the addresses
                # of the pages are read, because it may compact the arena.
                self._ensure_blocks([(self.scale_page_bytes(p), n)])
                scale_blocks = np.asarray(
                    self.alloc.alloc_many(self.scale_page_bytes(p), n, enforce_budget=False), dtype=np.int32
                )
                rows[:, 1] = scale_blocks
                self.soff[la, p, idx, pg] = scale_blocks
            else:
                rows[:, 1] = 0
            blocks = self.off[la, p, idx, pg]
            rows[:, 0] = blocks
            worklist = torch.from_numpy(rows).to(self.device)
            if from_bits == 16:
                # Single combined H2D upload for (layer, slot, page) indices;
                # scale offsets are already on the GPU in worklist[:, 1].
                coords = torch.from_numpy(np.vstack((la, idx, pg))).to(self.device)
                self.tab[coords[0], p, 1, coords[1], coords[2]] = worklist[:, 1]
            if self.profile:
                torch.cuda.synchronize()
                k0 = time.perf_counter()
            if from_bits == 16:
                kc.encode_pages(
                    self.arena, self.arena_bf16, self.arena_f16, worklist,
                    dim=self.dims[p], group=self.groups[p], bits=to_bits,
                    page=self.page, unit=self.unit, tread=self.tread,
                )
            else:
                kc.truncate_pages(
                    self.arena, worklist, dim=self.dims[p],
                    from_bits=from_bits, to_bits=to_bits, page=self.page, unit=self.unit,
                    tread=self.tread,
                )
            if self.profile:
                torch.cuda.synchronize()
                self.stats.kernel_seconds += time.perf_counter() - k0
            self.alloc.shrink_many(blocks.tolist(), dst_bytes)
            self.bits[la, p, idx, pg] = to_bits
            self.stats.pages += n
            self.stats.bytes_read += n * self.page_bytes(p, from_bits)
            self.stats.bytes_written += n * dst_bytes
        for i in np.unique(index[todo]).tolist():
            self._slots[i].layout_version += 1
        freed = before - self.alloc.used_bytes
        self.stats.bytes_freed += freed
        self.stats.events += 1
        if self.profile:
            torch.cuda.synchronize()
            self.stats.seconds += time.perf_counter() - t0
        return freed

    # ------------------------------------------------------------------
    # Inspection (tests, chunked prefill)
    # ------------------------------------------------------------------
    def materialize(
        self, seq_id: int, layer: int, upto: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """De-quantised content latents and RoPE keys of one sequence, as float32.

        Returns exactly the values a decode kernel uses as operands for the
        first ``upto`` tokens (default: all cached tokens).
        """
        self._flush_tables()
        index = self._slot_of[seq_id]
        slot = self._slots[index]
        n = slot.length if upto is None else upto
        pages = -(-n // self.page)
        result = []
        for path in (CONTENT, ROPE):
            d, g = self.dims[path], self.groups[path]
            dense = torch.zeros(pages * self.page, d, dtype=torch.float32, device=self.device)
            bits = self.bits[layer, path, index, :pages]
            for b in LADDER:
                which = np.flatnonzero(bits == b)
                if which.size == 0:
                    continue
                off = torch.from_numpy(self.off[layer, path, index, which]).to(self.device).long()
                rows = (torch.from_numpy(which).to(self.device) * self.page).unsqueeze(1) + torch.arange(
                    self.page, device=self.device
                )
                if b == 16:
                    idx = (off * (self.unit // 2)).view(-1, 1, 1) + torch.arange(
                        self.page * d, device=self.device
                    ).view(1, self.page, d)
                    dense[rows] = self.arena_bf16[idx].float()
                else:
                    nbytes = d * b // 8
                    idx = (off * self.unit).view(-1, 1, 1) + torch.arange(
                        self.page * nbytes, device=self.device
                    ).view(1, self.page, nbytes)
                    codes = unpack_codes(self.arena[idx], b)  # [pages, PAGE, d]
                    soff = torch.from_numpy(self.soff[layer, path, index, which]).to(self.device).long()
                    ng = d // g
                    sidx = (soff * (self.unit // 2)).view(-1, 1, 1) + torch.arange(
                        self.page * ng, device=self.device
                    ).view(1, self.page, ng)
                    scale = self.arena_f16[sidx].float()
                    dense[rows] = nested_decode(codes, scale, b, g, self.tread)
            result.append(dense[:n])
        return result[0], result[1]

"""Reference latent-cache backend: the definition of what a cache read returns.

This backend is deliberately simple and slow.  For every sequence and layer it
keeps

* the **exact** cache entries (content latent and RoPE key) as produced by the
  model, and
* a **codec tag per page** and path ("this page of the content path is stored
  as nested 4-bit codes"),

and it serves reads from a *view* that holds ``codec.qdq(exact)`` for every
page.  Because the nested codes of :mod:`mlakv.quant.codecs` satisfy
"truncating stored codes equals quantising the original values directly", the
pair (exact value, current codec) fully determines the stored value, so this
backend is an exact model of a real quantised cache no matter how often a page
was demoted.  The paged GPU cache in :mod:`mlakv.cache.arena` is tested against
it, and the quality experiments that do not need timing use it directly.

Memory is *accounted* (``bytes_used``) as a real paged cache would allocate it:
whole pages, payload plus quantisation metadata.  The tensors this backend
actually holds are larger (it keeps the exact values), which is irrelevant for
its purpose.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from mlakv.config import MLAConfig
from mlakv.model.mla import latent_attention
from mlakv.quant.codecs import BF16, Codec, NestedInt, default_tread, group_size_for

PATHS = ("c", "r")  # content latent, RoPE key


@dataclass
class _LayerState:
    """Cache of one sequence in one layer."""

    exact: dict[str, torch.Tensor]  # path -> [capacity, dim], model dtype
    view: dict[str, torch.Tensor]  # path -> [capacity, dim], accumulation dtype
    codecs: dict[str, list[Codec]] = field(default_factory=lambda: {"c": [], "r": []})


@dataclass
class _Sequence:
    capacity: int
    length: int = 0
    layers: list[_LayerState] = field(default_factory=list)


class ReferenceCache:
    """Dense, per-sequence implementation of the latent cache semantics.

    Usage::

        cache = ReferenceCache(model.config)
        cache.add_sequence(seq_id=0, capacity=4096)
        cache.set_active([0])
        logits = model.step(tokens, positions, cache)        # prefill or decode
        cache.set_page_codec(0, layer=3, path="c", pages=range(0, 8), codec=I4)
    """

    def __init__(
        self,
        config: MLAConfig,
        page_size: int = 64,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        content_group: int | None = None,
        tread: bool | None = None,
    ) -> None:
        self.config = config
        # Rounding rule of the nested codes (None: the project default).
        self.tread = default_tread() if tread is None else tread
        self.page_size = page_size
        self.page = page_size  # same attribute name as ArenaCache
        self.groups = {
            "c": content_group or group_size_for(config.kv_lora_rank),
            "r": group_size_for(config.qk_rope_head_dim),
        }
        self.budget_bytes = float("inf")
        self.device = device
        self.dtype = dtype
        self.work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        self.dims = {"c": config.kv_lora_rank, "r": config.qk_rope_head_dim}
        self._seqs: dict[int, _Sequence] = {}
        self._active: list[int] = []

    # ------------------------------------------------------------------
    # Sequence management
    # ------------------------------------------------------------------
    def add_sequence(self, seq_id: int, capacity: int) -> None:
        """Reserve room for ``capacity`` tokens of a new sequence."""
        if seq_id in self._seqs:
            raise KeyError(f"sequence {seq_id} already exists")
        seq = _Sequence(capacity=capacity)
        for _ in range(self.config.num_hidden_layers):
            seq.layers.append(
                _LayerState(
                    exact={
                        p: torch.zeros(capacity, d, dtype=self.dtype, device=self.device)
                        for p, d in self.dims.items()
                    },
                    view={
                        p: torch.zeros(capacity, d, dtype=self.work_dtype, device=self.device)
                        for p, d in self.dims.items()
                    },
                )
            )
        self._seqs[seq_id] = seq

    def free_sequence(self, seq_id: int) -> None:
        del self._seqs[seq_id]
        self._active = [s for s in self._active if s != seq_id]

    def set_active(self, seq_ids: Sequence[int]) -> None:
        """Select the sequences (in batch order) that the next model step processes."""
        self._active = list(seq_ids)

    def length(self, seq_id: int) -> int:
        return self._seqs[seq_id].length

    def num_pages(self, seq_id: int) -> int:
        return -(-self._seqs[seq_id].length // self.page_size)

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
        outputs = []
        for b, seq_id in enumerate(self._active):
            seq = self._seqs[seq_id]
            # All layers of a step see the same pre-step length; it is advanced
            # once, after the last layer (see ``_finish_step``).
            start, stop = seq.length, seq.length + n
            if stop > seq.capacity:
                raise RuntimeError(f"sequence {seq_id} exceeds its capacity {seq.capacity}")
            state = seq.layers[layer]
            for path, new in (("c", c_new[b]), ("r", k_r_new[b])):
                state.exact[path][start:stop] = new
                state.view[path][start:stop] = new  # new tokens are stored exactly (BF16 page)
                while len(state.codecs[path]) * self.page_size < stop:
                    state.codecs[path].append(BF16)
            positions = torch.arange(stop, device=c_new.device)
            out = latent_attention(
                q_c[b : b + 1],
                q_r[b : b + 1],
                [(state.view["c"][:stop].unsqueeze(0), state.view["r"][:stop].unsqueeze(0))],
                q_pos=positions[start:stop],
                k_pos=positions,
            )
            outputs.append(out)
        if layer == self.config.num_hidden_layers - 1:
            for seq_id in self._active:
                self._seqs[seq_id].length += n
        return torch.cat(outputs, dim=0)

    # ------------------------------------------------------------------
    # Precision management
    # ------------------------------------------------------------------
    def page_codecs(self, seq_id: int, layer: int, path: str) -> list[Codec]:
        return list(self._seqs[seq_id].layers[layer].codecs[path])

    def set_page_codec(
        self, seq_id: int, layer: int, path: str, pages: Sequence[int], codec: Codec
    ) -> None:
        """Store the given pages of one path with ``codec`` from now on.

        The view is recomputed from the exact values.  Enforcing that precision
        only ever goes *down* is the job of the caller (the controller); this
        backend allows any transition so that non-nested baselines can be set up.
        """
        seq = self._seqs[seq_id]
        state = seq.layers[layer]
        for page in pages:
            lo = page * self.page_size
            hi = min(lo + self.page_size, seq.length)
            if lo >= seq.length:
                raise IndexError(f"page {page} is beyond the cached length {seq.length}")
            exact = state.exact[path][lo:hi]
            state.view[path][lo:hi] = codec.qdq(exact.to(self.work_dtype))
            state.codecs[path][page] = codec

    def set_range_codec(
        self, seq_id: int, layer: int, path: str, lo: int, hi: int, codec: Codec
    ) -> None:
        """Store tokens ``lo .. hi - 1`` of one path with ``codec`` (token granular).

        Used by baselines whose protected window is defined in tokens rather
        than pages.  Only the read view changes; the page-level tags that
        ``bytes_used`` counts are left alone, so memory figures of such
        baselines are computed from their own formulas instead.
        """
        state = self._seqs[seq_id].layers[layer]
        state.view[path][lo:hi] = codec.qdq(state.exact[path][lo:hi].to(self.work_dtype))

    # ------------------------------------------------------------------
    # Control interface shared with ArenaCache (used by the precision controller)
    # ------------------------------------------------------------------
    def sequences(self) -> list[int]:
        return list(self._seqs)

    def set_budget(self, budget_bytes: float) -> None:
        self.budget_bytes = budget_bytes

    def nested_codec(self, path: str, bits: int) -> Codec:
        if bits == 16:
            return BF16
        return NestedInt(f"i{bits}", bits, group=self.groups[path], tread=self.tread)

    def page_bits(self, seq_id: int, layer: int, path: str) -> list[int]:
        """Bit width of every page of one sequence, layer and path."""
        return [codec.bits for codec in self._seqs[seq_id].layers[layer].codecs[path]]

    def demote(
        self, layer: int, path: str, pages: Sequence[tuple[int, int]], to_bits: int
    ) -> int:
        """Lower ``(seq_id, page)`` pairs of one layer and path to ``to_bits`` nested codes.

        Mirrors :meth:`mlakv.cache.arena.ArenaCache.demote`: pages that already
        have at most ``to_bits`` bits are skipped, the tail page is refused, and
        the number of bytes freed is returned.
        """
        return self.demote_layers([layer], path, pages, to_bits)

    def demote_layers(
        self, layers: Sequence[int], path: str, pages: Sequence[tuple[int, int]], to_bits: int
    ) -> int:
        """:meth:`demote` for the same pages in several layers (see the arena cache)."""
        before = self.bytes_used()
        codec = self.nested_codec(path, to_bits)
        for seq_id, page in pages:
            if page >= self.num_pages(seq_id) - 1:
                raise ValueError(f"page {page} of sequence {seq_id} is the tail page")
        for layer in layers:
            for seq_id, page in pages:
                if self._seqs[seq_id].layers[layer].codecs[path][page].bits > to_bits:
                    self.set_page_codec(seq_id, layer, path, [page], codec)
        return before - self.bytes_used()

    def bytes_needed(self, seq_ids: Sequence[int], new_tokens: int = 1) -> int:
        """Bytes of new bfloat16 pages a step with ``new_tokens`` per sequence allocates."""
        per_page = self.config.num_hidden_layers * sum(
            self.page_bytes(p, BF16) for p in PATHS
        )
        pages = 0
        for seq_id in seq_ids:
            seq = self._seqs[seq_id]
            pages += -(-(seq.length + new_tokens) // self.page_size) - self.num_pages(seq_id)
        return pages * per_page

    # ------------------------------------------------------------------
    # Accounting
    # ------------------------------------------------------------------
    def page_bytes(self, path: str, codec: Codec) -> int:
        """Bytes one page of ``path`` occupies when stored with ``codec``."""
        return self.page_size * codec.bytes_per_token(self.dims[path])

    def bytes_used(self, seq_id: int | None = None) -> int:
        """Bytes a paged cache would hold for one sequence (or for all of them)."""
        seqs = self._seqs.values() if seq_id is None else [self._seqs[seq_id]]
        total = 0
        for seq in seqs:
            for state in seq.layers:
                for path in PATHS:
                    total += sum(self.page_bytes(path, codec) for codec in state.codecs[path])
        return total

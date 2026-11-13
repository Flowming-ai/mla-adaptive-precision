"""Read specifications for the teacher-forced ("simulated") cache-quantisation forward.

A token-by-token decode through a quantised cache can be reproduced in a single
full-sequence forward pass: every query position ``t`` attends to the keys
``j <= t``, and for each pair ``(t, j)`` we only have to know *which stored
version* of token ``j`` the query would have read at step ``t``.  A read
specification provides those versions and the selection rule for one layer; it
is consumed by :func:`mlakv.model.mla.latent_attention`.

Two protection rules are supported, because both occur in the literature and in
our engine:

* **token window** (QuantMLA): the first ``sink`` tokens and the most recent
  ``window`` tokens (including the query itself) are read exactly.
* **page window** (our engine): tokens live in pages of ``page_size`` tokens.
  For a query that is written to page ``q``, the pages ``q - recent_pages .. q``
  are exact, optionally also the first ``sink_pages`` pages.  This is what a
  page-granular cache can implement without per-token bookkeeping, and it is
  exactly the rule of :class:`mlakv.policy.controller.PrecisionController`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from mlakv.model.mla import VersionSelector
from mlakv.quant.codecs import BF16, Codec, Exact

#: Exact values behind the read path of a quantised cache: the query reads two
#: versions of every token that hold the same numbers.  Nothing is quantised,
#: but the sums of the attention are formed in another order, and in a
#: bfloat16 model that alone changes the loss of individual tokens (rounding
#: decisions flip and propagate).  A read with this "codec" is the *null read*
#: against which the calibration measures: it carries the numerical noise of a
#: quantised read without any of its error.
SAME = Exact(name="same")


@dataclass
class StaticReadSpec:
    """One layer read with fixed codecs for the content and the RoPE path.

    Attributes:
        content: codec of the content latent ``c`` outside the protected region.
        rope: codec of the RoPE key ``k^R`` outside the protected region.
        window: number of most recent tokens read exactly (token-window rule);
            ``0`` means that a token even reads *itself* quantised.
        sink: number of leading tokens read exactly (token-window rule).
        recent_pages: if not ``None``, use the page-window rule with this many
            full pages kept exact in addition to the page being filled.
        sink_pages: leading pages kept exact under the page-window rule.
        page_size: tokens per page.
    """

    content: Codec = BF16
    rope: Codec = BF16
    window: int = 0
    sink: int = 0
    recent_pages: int | None = None
    sink_pages: int = 0
    page_size: int = 64

    @property
    def _is_exact(self) -> bool:
        return self.content.name == "bf16" and self.rope.name == "bf16"

    @property
    def _has_protection(self) -> bool:
        if self.recent_pages is not None:
            return True
        return self.window > 0 or self.sink > 0

    def versions(
        self, c: torch.Tensor, k_r: torch.Tensor
    ) -> Sequence[tuple[torch.Tensor, torch.Tensor]]:
        """Version 0 is the exact cache, version 1 the quantised one."""
        if self._is_exact:
            return [(c, k_r)]
        degraded = (self.content.qdq(c), self.rope.qdq(k_r))
        return [(c, k_r), degraded] if self._has_protection else [degraded]

    @property
    def select(self) -> VersionSelector | None:
        if self._is_exact or not self._has_protection:
            return None
        if self.recent_pages is not None:
            return self._select_by_page
        return self._select_by_token

    def _select_by_token(self, q_pos: torch.Tensor, k_pos: torch.Tensor) -> torch.Tensor:
        distance = q_pos.unsqueeze(1) - k_pos.unsqueeze(0)  # [Tq, N], >= 0 for visible keys
        exact = (distance < self.window) | (k_pos.unsqueeze(0) < self.sink)
        return (~exact).long()  # 0 = exact, 1 = quantised

    def _select_by_page(self, q_pos: torch.Tensor, k_pos: torch.Tensor) -> torch.Tensor:
        q_page = (q_pos // self.page_size).unsqueeze(1)
        k_page = (k_pos // self.page_size).unsqueeze(0)
        exact = (k_page >= q_page - self.recent_pages) | (k_page < self.sink_pages)
        # The first token of a page is written while the previous page is still the
        # last allocated one, which the cache always keeps exact.  (Redundant
        # unless recent_pages == 0.)
        opens_page = (q_pos % self.page_size == 0).unsqueeze(1)
        exact |= opens_page & (k_page == q_page - 1)
        return (~exact).long()


def null_read_spec(
    num_layers: int, layers: Sequence[int] | None = None, **protection
) -> list[StaticReadSpec | None]:
    """Per-layer specifications of a null read (see :data:`SAME`) of ``layers`` (default: all).

    ``protection`` are the window arguments of :class:`StaticReadSpec`; they
    must select the same protected region as the read the null read is
    compared with, so that both evaluate the same sums in the same order.
    """
    chosen = set(range(num_layers) if layers is None else layers)
    return [StaticReadSpec(content=SAME, rope=SAME, **protection) if i in chosen else None
            for i in range(num_layers)]


def uniform_spec(num_layers: int, **kwargs) -> list[StaticReadSpec]:
    """The same :class:`StaticReadSpec` for every layer."""
    return [StaticReadSpec(**kwargs) for _ in range(num_layers)]

"""Online precision controller for the latent KV cache.

The controller decides, while the engine is serving, at which precision the
pages of the cache are stored.  It never sees future requests or future budget
changes; its inputs are the bytes in use, the current byte budget and a
*demotion ladder* computed offline (:func:`mlakv.policy.plan.demotion_ladder`).

State
-----
``level``
    Number of ladder rungs currently in force.  ``plan_after(ladder, level)``
    is the *write plan*: the precision a page receives when it leaves the
    protected window ("ages").  Level 0 keeps everything bfloat16.

Protected window
----------------
The tail page of a sequence, the ``recent_pages`` full pages before it and the
first ``sink_pages`` pages are never touched.  Recent tokens and the beginning
of a sequence receive most of the attention mass, and the tail page has to stay
exact anyway because it is still being written.

Three operations
----------------
``age``
    Called before tokens are appended.  Pages that are no longer in the
    protected window of the token about to be written are stored according to
    the write plan.
``make_room``
    Called before memory is allocated.  If the request does not fit under the
    high-water mark, rungs are applied one after the other - each lowers one
    (layer, path) item for all eligible pages of all sequences - until usage is
    below the low-water mark or the *floor* rung is reached.  The gap between
    the two marks makes conversions happen in few, larger batches instead of a
    small one at every step.
``relax``
    Called once per decode step.  Precision that was given up cannot be
    restored for pages that are already stored, but new pages can be written
    better again.  When usage has stayed below ``raise_below`` of the budget for
    ``raise_patience`` consecutive steps, the level returns to 0: pages that age
    from then on are stored exactly, and the ladder is walked again from the top
    if pressure comes back (pages that are already low are skipped, so this
    costs nothing extra).  Requiring a sustained margin is the hysteresis that
    keeps the write plan from oscillating when the budget does.  With
    ``relax_step`` the level decreases by that many rungs per trigger instead.

A controller with ``adaptive=False`` never changes its level.  With level ``k``
it implements "always store aged pages with plan ``k``", which covers the
static baselines (uniform precision, static sensitivity allocation) and, with
``k = 0``, the unquantised cache.  All policies therefore run through the same
code path and differ only in ladder, level and adaptivity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from mlakv.policy.plan import CacheGeometry, Plan, Step, plan_after


@dataclass
class ControllerConfig:
    recent_pages: int = 2  # full pages kept exact behind the tail page
    sink_pages: int = 0  # leading pages kept exact
    high_water: float = 0.97  # demote when usage + request exceeds this fraction of the budget
    low_water: float = 0.90  # ... until usage + request is below this fraction
    raise_below: float = 0.75  # usage fraction under which better writes are considered
    raise_patience: int = 64  # consecutive steps below ``raise_below`` before relaxing
    relax_step: int | None = None  # rungs given back per trigger (None: back to level 0)
    floor: int | None = None  # deepest level allowed (None: the whole ladder)
    adaptive: bool = True


class PrecisionController:
    """Applies a demotion ladder to a cache; see the module docstring."""

    def __init__(
        self,
        cache,
        ladder: Sequence[Step],
        geometry: CacheGeometry,
        config: ControllerConfig | None = None,
        start_level: int = 0,
    ) -> None:
        """
        Args:
            cache: an :class:`~mlakv.cache.arena.ArenaCache` or
                :class:`~mlakv.cache.reference.ReferenceCache`.
            ladder: demotion steps, cheapest first.
            geometry: cache widths, used to predict sizes for admission.
            config: thresholds and window sizes.
            start_level: initial level; the fixed level of a static policy.
        """
        self.cache = cache
        self.ladder = list(ladder)
        self.geometry = geometry
        self.cfg = config or ControllerConfig()
        self.num_layers = cache.config.num_hidden_layers
        self.floor = len(self.ladder) if self.cfg.floor is None else min(self.cfg.floor, len(self.ladder))
        self.level = start_level
        self._below = 0  # consecutive steps with usage under raise_below
        self._aged: dict[int, tuple[int, int]] = {}  # seq -> (level, pages) at the last ageing
        self.demotions = 0  # rungs applied because of pressure
        self.relaxations = 0  # rungs taken back for new pages

    # ------------------------------------------------------------------
    @property
    def plan(self) -> Plan:
        """The write plan at the current level."""
        return plan_after(self.ladder, self.num_layers, self.level)

    def _eligible(self, seq_id: int) -> range:
        """Pages of a sequence outside the protected window.

        The window is defined relative to the page ``q`` that the *next* token
        will be written to: pages ``q - recent_pages .. q`` are protected.  The
        last allocated page is protected in any case, because the cache keeps
        it bfloat16 (it matters only when it is full and ``recent_pages == 0``).
        """
        q = self.cache.length(seq_id) // self.cache.page
        stop = min(q - self.cfg.recent_pages, self.cache.num_pages(seq_id) - 1)
        return range(self.cfg.sink_pages, max(self.cfg.sink_pages, stop))

    # ------------------------------------------------------------------
    def age(self, seq_ids: Sequence[int] | None = None) -> int:
        """Store pages that left the protected window with the write plan.

        Returns the number of bytes freed.  Cheap when nothing changed: a
        sequence is only inspected after it gained a page or the level moved.
        """
        seq_ids = self.cache.sequences() if seq_ids is None else seq_ids
        todo = []
        for seq_id in seq_ids:
            state = (self.level, self.cache.length(seq_id) // self.cache.page)
            if self._aged.get(seq_id) != state:
                todo.append(seq_id)
                self._aged[seq_id] = state
        if not todo or self.level == 0:
            return 0
        pages = [(seq_id, p) for seq_id in todo for p in self._eligible(seq_id)]
        if not pages:
            return 0
        # Layers that share a target precision on a path are converted together:
        # at most six calls (two paths, three bit widths) however deep the
        # model is.  The cache skips the pages that are already low enough.
        groups: dict[tuple[str, int], list[int]] = {}
        for layer, path, bits in self.plan.items():
            if bits != 16:
                groups.setdefault((path, bits), []).append(layer)
        freed = 0
        for (path, bits), layers in groups.items():
            freed += self.cache.demote_layers(layers, path, pages, bits)
        return freed

    def _apply_rung(self, step: Step) -> int:
        """Lower one item for every eligible page of every sequence."""
        pages = []
        for seq_id in self.cache.sequences():
            eligible = self._eligible(seq_id)
            if len(eligible) == 0:
                continue
            current = self.cache.page_bits(seq_id, step.layer, step.path)
            pages.extend((seq_id, p) for p in eligible if current[p] > step.to_bits)
        return self.cache.demote(step.layer, step.path, pages, step.to_bits) if pages else 0

    def make_room(self, need_bytes: int) -> bool:
        """Ensure ``need_bytes`` can be allocated; returns ``False`` if they cannot.

        A ``False`` result means the cache is at its floor (or the policy is
        static) and still too full; the engine then has to queue or pre-empt.
        """
        budget = self.cache.budget_bytes
        if self.cache.bytes_used() + need_bytes <= self.cfg.high_water * budget:
            return True
        if self.cfg.adaptive:
            target = self.cfg.low_water * budget - need_bytes
            while self.cache.bytes_used() > target and self.level < self.floor:
                self._apply_rung(self.ladder[self.level])
                self.level += 1
                self.demotions += 1
            self._below = 0
        return self.cache.bytes_used() + need_bytes <= budget

    def relax(self) -> None:
        """Per-step hysteresis update; resets to level 0 (or steps up by ``relax_step``)."""
        if not self.cfg.adaptive or self.level == 0:
            return
        if self.cache.bytes_used() <= self.cfg.raise_below * self.cache.budget_bytes:
            self._below += 1
        else:
            self._below = 0
        if self._below >= self.cfg.raise_patience:
            step = self.level if self.cfg.relax_step is None else self.cfg.relax_step
            self.level = max(0, self.level - step)
            self.relaxations += 1
            self._below = 0

    def forget(self, seq_id: int) -> None:
        """Drop bookkeeping of a sequence that left the cache."""
        self._aged.pop(seq_id, None)

    # ------------------------------------------------------------------
    def bytes_at_floor(self, tokens: int) -> int:
        """Estimated bytes of a ``tokens``-long sequence once it is as small as allowed.

        Used for admission: protected pages stay bfloat16, the rest is stored
        with the deepest plan this controller may use.
        """
        page = self.cache.page
        deepest = plan_after(
            self.ladder, self.num_layers, self.floor if self.cfg.adaptive else self.level
        )
        exact = Plan.uniform(self.num_layers)
        pages = -(-tokens // page)
        protected = min(pages, self.cfg.recent_pages + 1 + self.cfg.sink_pages)
        return page * (
            protected * exact.bytes_per_token(self.geometry)
            + (pages - protected) * deepest.bytes_per_token(self.geometry)
        )

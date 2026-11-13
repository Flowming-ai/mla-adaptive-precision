"""Greedy generation through a quantised cache (used for LongBench).

Protocol, the same for every method:

1. The prompt is **prefilled in one pass with exact attention** and written to
   the cache.  This is what a serving engine does with a prompt that fits its
   prefill budget, and it means that quantisation affects the *generated*
   tokens through what they read, not the prompt's own hidden states.
2. The cache is then stored according to the method's rule (which tokens stay
   exact, which codec the others get).
3. Tokens are generated greedily; before every step the rule is applied again,
   so tokens that leave a protected window are quantised on the way.

The rule is a small object with a single method ``apply(cache, seq_id)``.  Two
families exist: page-granular nested plans driven by the precision controller
(our cache, also executable on the GPU arena) and token-granular baselines
with arbitrary codecs, which only the reference cache can represent.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import torch

from mlakv.cache.reference import ReferenceCache
from mlakv.model.transformer import MLATransformer
from mlakv.policy.controller import ControllerConfig, PrecisionController
from mlakv.policy.plan import CacheGeometry, Plan, Step
from mlakv.quant.codecs import Codec


class StorageRule(Protocol):
    def apply(self, cache: ReferenceCache, seq_id: int) -> None: ...

    def forget(self, seq_id: int) -> None: ...


def ladder_for_plan(plan: Plan, geometry: CacheGeometry) -> list[Step]:
    """A ladder whose last rung is ``plan`` (one direct step per item below 16 bits)."""
    steps = []
    for layer, path, bits in plan.items():
        if bits != 16:
            saved = geometry.token_bytes(path, 16) - geometry.token_bytes(path, bits)
            steps.append(Step(layer, path, 16, bits, 0.0, saved))
    return steps


class PlanRule:
    """Page-window rule: pages outside the window are stored with a fixed nested plan."""

    def __init__(self, cache, plan: Plan, geometry: CacheGeometry, recent_pages: int = 2,
                 sink_pages: int = 0) -> None:
        ladder = ladder_for_plan(plan, geometry)
        self.controller = PrecisionController(
            cache, ladder, geometry,
            ControllerConfig(recent_pages=recent_pages, sink_pages=sink_pages, adaptive=False),
            start_level=len(ladder),
        )

    def apply(self, cache, seq_id: int) -> None:
        self.controller.age([seq_id])

    def forget(self, seq_id: int) -> None:
        self.controller.forget(seq_id)


@dataclass
class TokenWindowRule:
    """Token-granular rule of the baselines: ``sink`` first and ``window`` last tokens exact.

    The window counts the token that is being generated, exactly as in
    :class:`mlakv.quant.readspec.StaticReadSpec`: with ``window = w`` the query at
    position ``t`` reads the tokens ``t - w + 1 .. t`` exactly.  ``sink = 4,
    window = 128`` is QuantMLA's protection policy.  ``window = 1`` quantises
    every token right after the step that wrote it, which is how a cache that
    quantises on insertion (SnapMLA) behaves for all later readers; a window of
    0 is treated as 1 here because a token cannot be re-read before it exists.

    ``content`` and ``rope`` are one codec for all layers or a sequence with a
    codec per layer (needed when the model caches its latents in a per-layer
    basis and the codec has to be applied in the reference basis).
    """

    content: Codec | Sequence[Codec]
    rope: Codec | Sequence[Codec]
    window: int = 0
    sink: int = 0
    _done: dict[int, int] = field(default_factory=dict)  # seq -> tokens already quantised

    def apply(self, cache: ReferenceCache, seq_id: int) -> None:
        n = cache.length(seq_id)  # position of the token about to be generated
        lo = max(self._done.get(seq_id, self.sink), self.sink)
        hi = n - max(self.window, 1) + 1
        if hi > lo:
            for layer in range(cache.config.num_hidden_layers):
                content = self.content if isinstance(self.content, Codec) else self.content[layer]
                rope = self.rope if isinstance(self.rope, Codec) else self.rope[layer]
                cache.set_range_codec(seq_id, layer, "c", lo, hi, content)
                cache.set_range_codec(seq_id, layer, "r", lo, hi, rope)
            self._done[seq_id] = hi

    def forget(self, seq_id: int) -> None:
        self._done.pop(seq_id, None)


@torch.no_grad()
def greedy_generate(
    model: MLATransformer,
    cache,
    rule: StorageRule,
    input_ids: Sequence[int],
    max_new_tokens: int,
    eos_token_id: int | None = None,
    seq_id: int = 0,
    stop_ids: Sequence[int] = (),
) -> list[int]:
    """Generate up to ``max_new_tokens`` tokens after ``input_ids``; returns the new tokens."""
    device = model.device
    prompt = torch.tensor(list(input_ids), device=device).unsqueeze(0)
    n = prompt.shape[1]
    cache.add_sequence(seq_id, n + max_new_tokens + 1)
    cache.set_active([seq_id])
    try:
        logits = model.step(prompt, torch.arange(n, device=device).unsqueeze(0), cache,
                            max_pos=n - 1, last_only=True)
        out: list[int] = []
        for i in range(max_new_tokens):
            token = int(logits[0, -1].argmax())
            if token == eos_token_id or token in stop_ids:
                break
            out.append(token)
            if i + 1 == max_new_tokens:
                break
            rule.apply(cache, seq_id)  # store what has left the protected region
            logits = model.step(
                torch.tensor([[token]], device=device), torch.tensor([[n + i]], device=device),
                cache, max_pos=n + i, last_only=True,
            )
        return out
    finally:
        cache.free_sequence(seq_id)
        rule.forget(seq_id)

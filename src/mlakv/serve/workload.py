"""Synthetic serving workloads: request streams and memory-budget traces.

Everything here is *generated* from public text and a seed.  Nothing is a
production trace, and results obtained with these workloads are labelled as
such wherever they are reported.

A request consists of a prompt (the first part of a document) and a target
(the tokens that follow it in the same document).  The engine feeds the target
tokens back one by one ("teacher forcing"), so the time per decode step is that
of real generation while the next-token loss is measured against real text.
"""

from __future__ import annotations

import bisect
import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass
class Request:
    rid: int
    arrival: float  # seconds on the engine's clock
    prompt: torch.Tensor  # [n_in] token ids
    target: torch.Tensor  # [n_out] token ids that follow the prompt

    @property
    def total_tokens(self) -> int:
        return int(self.prompt.numel() + self.target.numel())


class BudgetTrace:
    """Piecewise-constant byte budget ``B(t)`` of the KV cache."""

    def __init__(self, times: Sequence[float], budgets: Sequence[float]) -> None:
        """``budgets[i]`` holds from ``times[i]`` until ``times[i + 1]``; ``times[0]`` must be 0."""
        if len(times) != len(budgets) or not times or times[0] != 0:
            raise ValueError("need equally long lists starting at time 0")
        if list(times) != sorted(times):
            raise ValueError("times must be increasing")
        self.times = list(times)
        self.budgets = [float(b) for b in budgets]

    def at(self, t: float) -> float:
        return self.budgets[bisect.bisect_right(self.times, t) - 1]

    def next_change(self, t: float) -> float | None:
        """Time of the first budget change after ``t`` (``None`` if there is none)."""
        i = bisect.bisect_right(self.times, t)
        return self.times[i] if i < len(self.times) else None

    @property
    def minimum(self) -> float:
        return min(self.budgets)

    # -- generators --------------------------------------------------------
    @classmethod
    def constant(cls, budget: float) -> BudgetTrace:
        return cls([0.0], [budget])

    @classmethod
    def dips(
        cls,
        high: float,
        low: float,
        period: float,
        duty: float,
        horizon: float,
        start: float = 0.0,
    ) -> BudgetTrace:
        """Budget ``high`` that drops to ``low`` for ``duty * period`` seconds every period.

        Models a co-located tenant (another model, a prefill burst) that
        periodically claims part of the GPU memory.
        """
        times, budgets = [0.0], [high]
        t = start
        while t < horizon:
            if t > 0:
                times.append(t)
                budgets.append(low)
            else:
                budgets[0] = low
            times.append(t + duty * period)
            budgets.append(high)
            t += period
        return cls(times, budgets)

    @classmethod
    def random_walk(
        cls, high: float, low: float, interval: float, horizon: float, seed: int = 0, levels: int = 5
    ) -> BudgetTrace:
        """Budget that moves between ``levels`` evenly spaced values every ``interval`` seconds."""
        rng = random.Random(seed)
        grid = [low + (high - low) * i / (levels - 1) for i in range(levels)]
        idx = levels - 1
        times, budgets = [0.0], [grid[idx]]
        t = interval
        while t < horizon:
            idx = min(levels - 1, max(0, idx + rng.choice((-1, -1, 0, 1, 1))))
            times.append(t)
            budgets.append(grid[idx])
            t += interval
        return cls(times, budgets)


def poisson_arrivals(n: int, rate: float, seed: int = 0, start: float = 0.0) -> list[float]:
    """Arrival times of ``n`` requests of a Poisson process with ``rate`` requests/second."""
    rng = random.Random(seed)
    t, out = start, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def make_requests(
    documents: Sequence[torch.Tensor],
    arrivals: Sequence[float],
    prompt_lengths: Sequence[int],
    output_length: int,
    seed: int = 0,
    bos_token_id: int | None = None,
) -> list[Request]:
    """Cut one request out of a document per arrival.

    Args:
        documents: token tensors of whole documents (1-D).
        arrivals: arrival time of every request.
        prompt_lengths: allowed prompt lengths; one is drawn per request.
        output_length: number of target tokens of every request.
        bos_token_id: if given, every prompt starts with this token (and holds
            one text token less), as the model saw during training.

    Documents are used in a shuffled order and re-used cyclically if there are
    fewer documents than requests; a document must be at least as long as the
    drawn prompt plus the output.
    """
    rng = random.Random(seed)
    order = list(range(len(documents)))
    rng.shuffle(order)
    requests = []
    cursor = 0
    for rid, arrival in enumerate(arrivals):
        n_in = rng.choice(list(prompt_lengths))
        need = n_in + output_length
        for _ in range(len(order)):
            doc = documents[order[cursor % len(order)]]
            cursor += 1
            if doc.numel() >= need:
                break
        else:
            raise ValueError(f"no document with at least {need} tokens")
        offset = rng.randrange(0, doc.numel() - need + 1)
        piece = doc[offset : offset + need]
        if bos_token_id is not None:
            piece = torch.cat([torch.tensor([bos_token_id], dtype=piece.dtype), piece[:-1]])
        requests.append(Request(rid, float(arrival), piece[:n_in].clone(), piece[n_in:].clone()))
    return requests

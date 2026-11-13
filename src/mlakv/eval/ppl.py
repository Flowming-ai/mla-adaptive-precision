"""Perplexity under cache quantisation, measured with the teacher-forced simulation.

One forward pass over a window of text yields, at every position, the logits a
token-by-token decode through the quantised cache would produce
(:mod:`mlakv.quant.readspec`; equality with the real engine is tested in
``tests/test_controller_engine.py``).  Every configuration is compared with the
exact cache on the *same tokens*, so the loss increase is reported together
with the standard error of the mean paired difference.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from mlakv.calib.sensitivity import token_nll
from mlakv.model.transformer import MLATransformer


@torch.no_grad()
def window_losses(
    model: MLATransformer,
    windows: Sequence[torch.Tensor],
    read_spec=None,
    query_block: int = 512,
) -> torch.Tensor:
    """Per-token loss ``[num_windows, T - 1]`` (float64, CPU) of equally long windows."""
    rows = []
    for w in windows:
        ids = w.unsqueeze(0).to(model.device)
        rows.append(token_nll(model(ids, read_spec=read_spec, query_block=query_block), ids).cpu())
    return torch.cat(rows, dim=0)


def position_buckets(length: int, edges: Sequence[int]) -> list[tuple[str, slice]]:
    """Named slices of the loss positions, e.g. ``[("0-1024", slice(0, 1024)), ...]``."""
    out = []
    lo = 0
    for hi in list(edges) + [length]:
        hi = min(hi, length)
        if hi > lo:
            out.append((f"{lo}-{hi}", slice(lo, hi)))
        lo = hi
    return out


def compare(
    base: torch.Tensor,
    other: torch.Tensor,
    skip_first: int = 0,
    bucket_edges: Sequence[int] = (),
) -> dict:
    """Summary of ``other`` against the exact-cache losses ``base`` (same shape).

    Returns the mean loss, perplexity, mean paired increase and its standard
    error over the positions after ``skip_first``, plus the increase per
    position bucket (context length the queries had).

    ``changed`` (share of tokens whose loss is not bit-identical),
    ``abs_dnll`` (mean absolute change) and ``max_abs_dnll`` describe how the
    individual tokens moved.  They matter for reading the mean: in a bfloat16
    model a read that changes no value at all (the ``null-read``
    configuration) moves almost every token, and the mean of those movements
    is the resolution below which a loss increase means nothing.
    """
    b, o = base[:, skip_first:], other[:, skip_first:]
    diff = (o - b).flatten()
    n = diff.numel()
    row = {
        "tokens": n,
        "nll": o.mean().item(),
        "ppl": math.exp(o.mean().item()),
        "dnll": diff.mean().item(),
        "dnll_se": diff.std(unbiased=True).item() / math.sqrt(n) if n > 1 else float("nan"),
        "ppl_ratio": math.exp(diff.mean().item()),
        "changed": (diff != 0).double().mean().item(),
        "abs_dnll": diff.abs().mean().item(),
        "max_abs_dnll": diff.abs().max().item(),
    }
    for name, sl in position_buckets(base.shape[1], bucket_edges):
        d = (other[:, sl] - base[:, sl]).flatten()
        if d.numel():
            row[f"dnll@{name}"] = d.mean().item()
    return row

"""Summary statistics of a serving run."""

from __future__ import annotations

import math
from collections.abc import Sequence

from mlakv.serve.engine import RequestRecord, RunResult


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (``q`` in [0, 100]); NaN for an empty input."""
    if not values:
        return float("nan")
    data = sorted(values)
    pos = (len(data) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


def summarize(result: RunResult) -> dict:
    """Latency, quality and memory figures of one run.

    * ``tbt_*``: percentiles of the inter-token latency over all generated
      tokens of all requests (seconds).  Stalls caused by conversions, by other
      requests' prefills and by pre-emption are part of these gaps.
    * ``ttft_*``: time to first token (queueing plus prefill).
    * ``e2e_*``: time from the arrival of a request to its last token.
    * ``tpot_*``: mean time per output token of a request after its first
      token (the per-request average of its inter-token latencies).
    * ``stall_share``: fraction of inter-token latencies longer than three
      times the median one, i.e. of tokens the user had to wait for visibly.
    * ``step_*``: duration of the batched decode step alone; ``control_*`` is
      the time spent in the controller (ageing, demotion under pressure).
    * ``nll`` / ``ppl``: mean next-token loss over all target tokens and its exponential.
    * ``mean_fill``: time-average of bytes used divided by the budget.
    """
    done: list[RequestRecord] = [r for r in result.records if r.finished_at is not None]
    gaps = [g for r in done for g in r.inter_token]
    ttft = [r.ttft for r in done]
    e2e = [r.finished_at - r.arrival for r in done]
    tpot = [sum(r.inter_token) / len(r.inter_token) for r in done if r.inter_token]
    median_gap = percentile(gaps, 50)
    nll = [x for r in done for x in r.nll]
    tokens = sum(len(r.nll) for r in done)
    end = max((r.finished_at for r in done), default=0.0)
    decode = [row["decode_s"] for row in result.timeline]
    control = sum(row["control_s"] for row in result.timeline)
    fill = [row["bytes_used"] / row["budget"] for row in result.timeline if row["budget"] > 0]
    mean_nll = sum(nll) / len(nll) if nll else float("nan")
    return {
        "requests": len(result.records),
        "finished": len(done),
        "tokens": tokens,
        "makespan_s": end,
        "throughput_tok_s": tokens / end if end > 0 else float("nan"),
        "tbt_p50": percentile(gaps, 50),
        "tbt_p95": percentile(gaps, 95),
        "tbt_p99": percentile(gaps, 99),
        "tbt_max": max(gaps, default=float("nan")),
        "stall_share": sum(g > 3 * median_gap for g in gaps) / len(gaps) if gaps else float("nan"),
        "ttft_p50": percentile(ttft, 50),
        "ttft_p95": percentile(ttft, 95),
        "e2e_p50": percentile(e2e, 50),
        "e2e_p95": percentile(e2e, 95),
        "tpot_p50": percentile(tpot, 50),
        "tpot_p95": percentile(tpot, 95),
        "step_p50": percentile(decode, 50),
        "step_p95": percentile(decode, 95),
        "control_s": control,
        "control_share": control / end if end > 0 else float("nan"),
        "nll": mean_nll,
        "ppl": math.exp(mean_nll) if nll else float("nan"),
        "preemptions": sum(r.preemptions for r in result.records),
        "recomputed_tokens": sum(r.recomputed_tokens for r in result.records),
        "mean_fill": sum(fill) / len(fill) if fill else float("nan"),
        "max_level": max((row["level"] for row in result.timeline), default=0),
    }

"""A small continuous-batching serving engine with a memory-budgeted latent cache.

Purpose
-------
The engine executes a request stream on the real model and the real cache and
records, per request, when every token was produced and how well the model
predicted it.  It is deliberately minimal - one process, one GPU, PyTorch plus
the Triton kernels, no CUDA graphs - because all policies that are compared
run through exactly this code; only the precision controller differs.

One iteration of :meth:`ServingEngine.run`
------------------------------------------
1. Move requests whose arrival time has passed into the waiting queue and set
   the cache's byte budget to the value of the budget trace at the current time.
2. **Admit** waiting requests in FIFO order while a batch slot is free and the
   controller predicts that the request fits.  An admitted request is
   *prefilled* in chunks: its prompt is run through the model and cached.
3. **Age and make room** for the next token of every running request: pages
   that leave the protected window are stored at the current write plan, and
   the controller may lower precision further; if it cannot free enough, the
   most recently admitted
   request is *pre-empted*: its cache is dropped and it returns to the front of
   the queue, to be recomputed from its prompt later.  This is the behaviour of
   vLLM's scheduler and is the only remedy a fixed-precision cache has.
4. **Decode** one token for all running requests in one batched model step.
5. Update the controller's hysteresis state; retire finished requests.

Clock
-----
Arrivals and budget changes are defined on a virtual clock that advances by the
*measured* duration of every action (prefill, conversions, decode step), with
the GPU synchronised around each measurement.  When nothing is running, the
clock jumps to the next arrival.  The stream is therefore open-loop: a slow
policy does not get a lighter load, it accumulates a queue.

Reported per request: time to first token (queueing + prefill), the time of
every later token (their differences are the inter-token latencies, including
any stall caused by conversions, by other requests' prefills or by a
pre-emption), and the next-token loss of every target token.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from mlakv.cache.allocator import OutOfArena, OutOfBudget
from mlakv.model.transformer import MLATransformer
from mlakv.policy.controller import PrecisionController
from mlakv.serve.workload import BudgetTrace, Request

# A clock function replaces wall-clock timing in the CPU tests: it receives the
# kind of action ("prefill", "decode", "control") and the number of tokens
# processed and returns the duration to charge, in seconds.
ClockFn = Callable[[str, int], float]


@dataclass
class RequestRecord:
    rid: int
    arrival: float
    prompt_tokens: int
    target_tokens: int
    token_times: list[float] = field(default_factory=list)  # completion time of every target token
    nll: list[float] = field(default_factory=list)  # loss of every target token (nats)
    preemptions: int = 0
    recomputed_tokens: int = 0
    finished_at: float | None = None

    @property
    def ttft(self) -> float:
        return self.token_times[0] - self.arrival

    @property
    def inter_token(self) -> list[float]:
        return [b - a for a, b in zip(self.token_times, self.token_times[1:])]


@dataclass
class RunResult:
    records: list[RequestRecord]
    timeline: list[dict]  # one row per engine iteration
    wall_seconds: float
    summary: dict = field(default_factory=dict)


@dataclass
class _Running:
    request: Request
    record: RequestRecord
    fed: int = 0  # target tokens already appended to the cache
    admitted_order: int = 0


class ServingEngine:
    def __init__(
        self,
        model: MLATransformer,
        cache,
        controller: PrecisionController,
        *,
        max_batch: int = 16,
        prefill_chunk: int = 1024,
        budget_trace: BudgetTrace | None = None,
        clock_fn: ClockFn | None = None,
        moe_mode: str = "auto",
        admission: str = "prompt",
    ) -> None:
        """
        Args:
            model: the language model (bfloat16 on the GPU for timed runs).
            cache: :class:`~mlakv.cache.arena.ArenaCache` for timed runs or
                :class:`~mlakv.cache.reference.ReferenceCache` for functional tests.
            controller: precision policy bound to ``cache``.
            max_batch: maximum number of requests decoded together.
            prefill_chunk: prompt tokens processed per prefill step.
            budget_trace: byte budget over time (default: the cache's current budget).
            clock_fn: optional deterministic replacement of wall-clock timing.
            admission: ``"prompt"`` admits a request when its prompt fits next to
                what the running requests hold now (optimistic, as vLLM does; a
                request may later be pre-empted when the cache fills up);
                ``"reserve"`` also reserves room for all tokens the running and
                the new request will still generate (no pre-emption, more
                queueing).  Sizes are those at the deepest precision the
                controller may use.
        """
        if admission not in ("prompt", "reserve"):
            raise ValueError("admission must be 'prompt' or 'reserve'")
        self.admission = admission
        self.model = model
        self.cache = cache
        self.controller = controller
        self.max_batch = max_batch
        self.prefill_chunk = prefill_chunk
        self.budget_trace = budget_trace
        self.clock_fn = clock_fn
        self.moe_mode = moe_mode
        self.device = model.device
        self.clock = 0.0

    # ------------------------------------------------------------------
    # Timing
    # ------------------------------------------------------------------
    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _charge(self, kind: str, tokens: int, started: float) -> float:
        """Advance the virtual clock by the duration of the action that just ended."""
        if self.clock_fn is not None:
            dt = self.clock_fn(kind, tokens)
        else:
            self._sync()
            dt = time.perf_counter() - started
        self.clock += dt
        return dt

    def _start(self) -> float:
        if self.clock_fn is None:
            self._sync()
        return time.perf_counter()

    # ------------------------------------------------------------------
    # Building blocks
    # ------------------------------------------------------------------
    def _loss(self, logits: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
        """Loss of the gold next tokens given last-position logits ``[B, 1, V]``."""
        return F.cross_entropy(logits[:, -1].float(), gold, reduction="none")

    def _prefill(self, run: _Running) -> bool:
        """Cache the prompt (and, after a pre-emption, the tokens produced so far).

        Returns ``False`` if memory ran out half-way; the partial cache is then
        released and the request has to be admitted again later.
        """
        req, rid = run.request, run.request.rid
        tokens = torch.cat([req.prompt, req.target[: run.fed]]).to(self.device)
        n = tokens.numel()
        self.cache.add_sequence(rid, req.total_tokens + 1)
        self.cache.set_active([rid])
        logits = None
        for start in range(0, n, self.prefill_chunk):
            stop = min(start + self.prefill_chunk, n)
            t0 = self._start()
            self.controller.age([rid])  # pages that left the window of this chunk
            ok = self.controller.make_room(self.cache.bytes_needed([rid], stop - start))
            if ok:
                try:
                    positions = torch.arange(start, stop, device=self.device).unsqueeze(0)
                    logits = self.model.step(
                        tokens[start:stop].unsqueeze(0), positions, self.cache,
                        max_pos=stop - 1, moe_mode=self.moe_mode, last_only=True,
                    )
                except (OutOfBudget, OutOfArena):
                    ok = False
            self._charge("prefill", stop - start, t0)
            if not ok:
                self.cache.free_sequence(rid)
                self.controller.forget(rid)
                return False
        if run.fed == 0:
            # The prompt's last position predicts the first target token.
            run.record.nll.append(self._loss(logits, req.target[:1].to(self.device)).item())
            run.record.token_times.append(self.clock)
        else:
            run.record.recomputed_tokens += n
        return True

    def _preempt(self, running: list[_Running], waiting: deque) -> None:
        """Drop the most recently admitted request and put it back first in line."""
        victim = max(running, key=lambda r: r.admitted_order)
        running.remove(victim)
        self.cache.free_sequence(victim.request.rid)
        self.controller.forget(victim.request.rid)
        victim.record.preemptions += 1
        waiting.appendleft(victim)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self, requests: Sequence[Request], max_seconds: float | None = None) -> RunResult:
        pending = deque(sorted(requests, key=lambda r: r.arrival))
        records = {
            r.rid: RequestRecord(r.rid, r.arrival, int(r.prompt.numel()), int(r.target.numel()))
            for r in requests
        }
        waiting: deque[_Running] = deque()
        running: list[_Running] = []
        timeline: list[dict] = []
        admitted = 0
        finished = 0
        hold: tuple[float, int] | None = None  # set after a failed prefill, see step 2
        self.clock = 0.0
        wall0 = time.perf_counter()

        while pending or waiting or running:
            if max_seconds is not None and self.clock > max_seconds:
                break
            # -- 1. arrivals and budget -------------------------------------
            if not running and not waiting and pending and pending[0].arrival > self.clock:
                self.clock = pending[0].arrival  # idle: jump to the next arrival
            while pending and pending[0].arrival <= self.clock:
                req = pending.popleft()
                waiting.append(_Running(req, records[req.rid]))
            if self.budget_trace is not None:
                self.cache.set_budget(self.budget_trace.at(self.clock))

            # -- 2. admission (FIFO, head-of-line blocking) -----------------
            blocked = False
            state = (self.cache.budget_bytes, finished)
            if hold is not None and hold != state:
                hold = None  # a request finished or the budget changed: try again
            while waiting and len(running) < self.max_batch and not blocked and hold is None:
                head = waiting[0]
                if self.admission == "reserve":
                    size = head.request.total_tokens
                    committed = sum(
                        self.controller.bytes_at_floor(r.request.total_tokens) for r in running
                    )
                else:
                    size = head.request.prompt.numel() + head.fed + 1
                    committed = sum(
                        self.controller.bytes_at_floor(self.cache.length(r.request.rid) + 1)
                        for r in running
                    )
                if committed + self.controller.bytes_at_floor(size) > self.cache.budget_bytes:
                    blocked = True
                    break
                waiting.popleft()
                if self._prefill(head):
                    head.admitted_order = admitted
                    admitted += 1
                    if head.fed + 1 >= head.request.target.numel():
                        self._finish(head)  # a one-token request is complete after prefill
                        finished += 1
                    else:
                        running.append(head)
                else:
                    # The size estimate was too optimistic.  Do not retry (and pay
                    # for the prefill again) before something has changed.
                    waiting.appendleft(head)
                    blocked = True
                    hold = (self.cache.budget_bytes, finished)

            if not running:
                if waiting and (blocked or hold is not None):
                    # Nothing can run and the head request does not fit: wait for
                    # the budget to change (or give up if it never will).
                    nxt = self.budget_trace.next_change(self.clock) if self.budget_trace else None
                    if nxt is None:
                        raise RuntimeError(
                            f"request {waiting[0].request.rid} can never be admitted under this budget"
                        )
                    self.clock = nxt
                continue

            # -- 3. room for one more token per running request --------------
            t0 = self._start()
            ids = [r.request.rid for r in running]
            self.controller.age(ids)  # pages that left the window of the coming token
            while running and not self.controller.make_room(self.cache.bytes_needed(ids, 1)):
                self._preempt(running, waiting)
                ids = [r.request.rid for r in running]
            control_dt = self._charge("control", 0, t0)
            if not running:
                continue

            # -- 4. one decode step for the whole batch -----------------------
            t0 = self._start()
            self.cache.set_active(ids)
            tokens = torch.stack([r.request.target[r.fed] for r in running]).to(self.device)
            gold = torch.stack([r.request.target[r.fed + 1] for r in running]).to(self.device)
            lengths = [self.cache.length(rid) for rid in ids]
            positions = torch.tensor(lengths, device=self.device).unsqueeze(1)
            logits = self.model.step(
                tokens.unsqueeze(1), positions, self.cache,
                max_pos=max(lengths), moe_mode=self.moe_mode, last_only=True,
            )
            losses = self._loss(logits, gold).tolist()
            decode_dt = self._charge("decode", len(running), t0)

            # -- 5. bookkeeping and hysteresis --------------------------------
            t0 = self._start()
            self.controller.relax()
            age_dt = self._charge("control", 0, t0)
            still = []
            for run, loss in zip(running, losses):
                run.fed += 1
                run.record.nll.append(loss)
                run.record.token_times.append(self.clock)
                if run.fed + 1 >= run.request.target.numel():
                    self._finish(run)
                    finished += 1
                else:
                    still.append(run)
            timeline.append(
                {
                    "clock": self.clock,
                    "batch": len(running),
                    "decode_s": decode_dt,
                    "control_s": control_dt + age_dt,
                    "bytes_used": self.cache.bytes_used(),
                    "budget": self.cache.budget_bytes,
                    "level": self.controller.level,
                    "waiting": len(waiting) + len(pending),
                }
            )
            running = still

        return RunResult(list(records.values()), timeline, time.perf_counter() - wall0)

    def _finish(self, run: _Running) -> None:
        run.record.finished_at = self.clock
        self.cache.free_sequence(run.request.rid)
        self.controller.forget(run.request.rid)

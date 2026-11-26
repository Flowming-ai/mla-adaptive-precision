"""Normalisation and feed-forward blocks of the DeepSeek-V2 architecture.

Everything here is a re-implementation of the corresponding classes of the
reference code (``third_party/deepseek_v2/modeling_deepseek.py``):

==========================  ===========================================
this file                   reference class
==========================  ===========================================
:class:`RMSNorm`            ``DeepseekV2RMSNorm``
:class:`MLP`                ``DeepseekV2MLP``
:class:`MoE`                ``MoEGate`` + ``DeepseekV2MoE`` (inference path)
==========================  ===========================================

What we changed and why
-----------------------
* **Stacked expert weights.**  The reference keeps one ``nn.Linear`` triple per
  expert in a ``ModuleList`` and loops over the experts in Python.  That loop
  costs roughly 200 kernel launches per MoE layer when a handful of tokens are
  decoded, which would bury the attention cost this project is about.  We store
  the expert weights as three stacked tensors and offer two mathematically
  equivalent execution paths:

  - ``grouped`` - sort the (token, expert) pairs by expert and run every active
    expert once.  Same algorithm as the reference ``moe_infer``; efficient when
    many tokens are processed (prefill, perplexity evaluation).
  - ``dense`` - evaluate *all* experts for all tokens with three large matrix
    products and zero the unselected ones through the routing weights.  Wasteful
    in FLOPs but only three kernel launches; faster for the few tokens of a
    decode step, where the cost is dominated by reading the expert weights from
    memory once in either case.

* **No training path.**  The auxiliary load-balancing loss and expert-parallel
  communication of the reference are not needed for inference and are omitted.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mlakv.config import MLAConfig


class RMSNorm(nn.Module):
    """Root-mean-square layer normalisation with a learned per-channel gain.

    The statistics are computed in float32 regardless of the input dtype and
    the result is cast back before the gain is applied, exactly as in the
    reference (this matters for bfloat16 inputs).
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, device=None, dtype=None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        if x.is_cuda and not x.requires_grad and not self.weight.requires_grad and in_dtype in (
            torch.bfloat16,
            torch.float16,
        ):
            from mlakv.kernels.ops import fused_rms_norm

            return fused_rms_norm(x, self.weight, self.eps)
        # Never *down*-cast: the unit tests run the model in float64.
        work = x.to(torch.float32) if in_dtype in (torch.bfloat16, torch.float16) else x
        variance = work.pow(2).mean(-1, keepdim=True)
        work = work * torch.rsqrt(variance + self.eps)
        return self.weight * work.to(in_dtype)


class MLP(nn.Module):
    """SwiGLU feed-forward block: ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, hidden_size: int, intermediate_size: int, device=None, dtype=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, **kw)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, **kw)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, **kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    """Mixture of experts with a softmax router, top-k selection and shared experts.

    Parameters (``E`` routed experts of width ``I``, residual width ``D``):

    * ``gate_weight``  ``[E, D]``     router, evaluated in float32 like the reference
    * ``w_gate``       ``[E, I, D]``  stacked ``gate_proj`` weights of the experts
    * ``w_up``         ``[E, I, D]``  stacked ``up_proj`` weights
    * ``w_down_t``     ``[E, I, D]``  stacked ``down_proj`` weights, **transposed**
      (``w_down_t[e] == down_proj_e.weight.T``).  Storing the transpose makes
      ``w_down_t.view(E * I, D)`` a zero-copy view that the dense path needs.
    * ``shared_experts``  one :class:`MLP` of width ``I * n_shared`` (always on)
    """

    def __init__(self, config: MLAConfig, device=None, dtype=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        assert config.n_routed_experts is not None
        if config.scoring_func != "softmax" or config.topk_method != "greedy":
            raise NotImplementedError("only softmax scoring with greedy top-k is implemented")
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        E, I, D = self.num_experts, config.moe_intermediate_size, config.hidden_size
        self.gate_weight = nn.Parameter(torch.empty(E, D, **kw))
        self.w_gate = nn.Parameter(torch.empty(E, I, D, **kw))
        self.w_up = nn.Parameter(torch.empty(E, I, D, **kw))
        self.w_down_t = nn.Parameter(torch.empty(E, I, D, **kw))
        for p in (self.gate_weight, self.w_gate, self.w_up, self.w_down_t):
            nn.init.normal_(p, std=0.02)
        self.shared_experts = (
            MLP(D, I * config.n_shared_experts, **kw) if config.n_shared_experts else None
        )
        # Token counts up to this value use the dense path (see module docstring).
        self.dense_max_tokens = 64

    # ------------------------------------------------------------------
    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(topk_idx [n, k], topk_weight [n, k])`` for tokens ``x [n, D]``."""
        work_dtype = torch.float32 if x.dtype in (torch.bfloat16, torch.float16) else x.dtype
        logits = F.linear(x.to(work_dtype), self.gate_weight.to(work_dtype))
        scores = logits.softmax(dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1 and self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        else:
            topk_weight = topk_weight * self.routed_scaling_factor
        return topk_idx, topk_weight

    def _routed_grouped(
        self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weight: torch.Tensor
    ) -> torch.Tensor:
        """Reference algorithm: one pass per active expert over its own tokens."""
        n, k = topk_idx.shape
        flat_expert = topk_idx.reshape(-1)  # expert of every (token, slot) pair
        order = flat_expert.argsort()  # pairs sorted by expert
        sorted_tokens = x[order // k]  # token of every sorted pair
        counts = torch.bincount(flat_expert, minlength=self.num_experts).tolist()
        outputs = []
        start = 0
        for e, count in enumerate(counts):
            if count == 0:
                continue
            xe = sorted_tokens[start : start + count]
            he = F.silu(F.linear(xe, self.w_gate[e])) * F.linear(xe, self.w_up[e])
            outputs.append(he @ self.w_down_t[e])
            start += count
        outs = torch.cat(outputs, dim=0)
        unsorted = torch.empty_like(outs)
        unsorted[order] = outs  # back to (token, slot) order
        # Weighted sum over the k slots in the router dtype (float32), as in the reference.
        mixed = (unsorted.view(n, k, -1).to(topk_weight.dtype) * topk_weight.unsqueeze(-1)).sum(1)
        return mixed.to(x.dtype)

    def _routed_dense(
        self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weight: torch.Tensor
    ) -> torch.Tensor:
        """All experts for all tokens with three matrix products (few tokens only)."""
        n = x.shape[0]
        E, I, D = self.w_gate.shape
        # Routing weights as a dense [n, E] matrix: zero for experts that were not selected.
        dense_w = torch.zeros(n, E, dtype=topk_weight.dtype, device=x.device)
        dense_w.scatter_(1, topk_idx, topk_weight)
        hidden = F.silu(x @ self.w_gate.view(E * I, D).T) * (x @ self.w_up.view(E * I, D).T)
        # Scale every expert's activations by its routing weight *before* the
        # down projection; the down projection is linear, so this equals
        # weighting the expert outputs afterwards.
        hidden = hidden.view(n, E, I) * dense_w.unsqueeze(-1).to(hidden.dtype)
        return hidden.view(n, E * I) @ self.w_down_t.view(E * I, D)

    def forward(self, x: torch.Tensor, mode: str = "auto") -> torch.Tensor:
        """Apply the MoE block to ``x [..., D]``.

        ``mode`` is ``"grouped"``, ``"dense"`` or ``"auto"`` (dense when at most
        ``dense_max_tokens`` tokens are processed).
        """
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        topk_idx, topk_weight = self.route(flat)
        if mode == "auto":
            mode = "dense" if flat.shape[0] <= self.dense_max_tokens else "grouped"
        if mode == "dense":
            y = self._routed_dense(flat, topk_idx, topk_weight)
        elif mode == "grouped":
            y = self._routed_grouped(flat, topk_idx, topk_weight)
        else:
            raise ValueError(f"unknown MoE mode {mode!r}")
        if self.shared_experts is not None:
            y = y + self.shared_experts(flat)
        return y.view(shape)

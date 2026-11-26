"""Rotary position embeddings (RoPE) with the YaRN frequency schedule.

MLA applies RoPE only to a small, separate part of the query and key (the
"decoupled RoPE" of DeepSeek-V2): ``d_r`` dimensions that are shared by all
heads on the key side.  The rotated key ``k^R`` is what the cache stores, so
the cache holds *position-dependent* values for that part.

The functions below reproduce ``DeepseekV2YarnRotaryEmbedding`` and
``apply_rotary_pos_emb`` of the reference implementation
(``third_party/deepseek_v2/modeling_deepseek.py``) operation by operation.  Two
details of the reference are easy to miss and matter for bit-level agreement:

* The projection outputs are stored as interleaved pairs
  ``(x_0, y_0, x_1, y_1, ...)``.  Before rotating, the reference *de-interleaves*
  them to ``(x_0, x_1, ..., y_0, y_1, ...)`` and then uses the usual
  "rotate half" formula.  The rotated vectors (and therefore the cached RoPE
  keys) are in the de-interleaved layout.
* The cosine/sine tables are multiplied by a YaRN magnitude factor and cast to
  the dtype of the activations (bfloat16 for the released checkpoints).
"""

from __future__ import annotations

import math

import torch


def _yarn_find_correction_dim(
    num_rotations: float, dim: int, base: float, max_position_embeddings: int
) -> float:
    """Dimension index at which a frequency completes ``num_rotations`` turns."""
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def _yarn_find_correction_range(
    low_rot: float, high_rot: float, dim: int, base: float, max_position_embeddings: int
) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


def yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    """YaRN attention-temperature correction (``1`` when no scaling is used)."""
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn_linear_ramp_mask(lo: float, hi: float, dim: int) -> torch.Tensor:
    if lo == hi:
        hi += 0.001  # prevent a division by zero, as in the reference
    linear = (torch.arange(dim, dtype=torch.float32) - lo) / (hi - lo)
    return torch.clamp(linear, 0, 1)


def rope_inverse_frequencies(
    dim: int, base: float, rope_scaling: dict | None
) -> tuple[torch.Tensor, float]:
    """Return ``(inv_freq, mscale)`` for a RoPE block of width ``dim``.

    ``inv_freq`` has ``dim // 2`` entries (one per rotation plane) and is float32.
    ``mscale`` multiplies the cos/sin tables (it is 1 for DeepSeek-V2-Lite
    because ``mscale == mscale_all_dim`` in its config, but it is kept for
    fidelity with other checkpoints).
    """
    exponents = torch.arange(0, dim, 2, dtype=torch.float32) / dim
    if rope_scaling is None:
        return 1.0 / (base**exponents), 1.0

    kind = rope_scaling.get("type")
    if kind != "yarn":
        raise NotImplementedError(f"RoPE scaling type {kind!r} is not implemented")

    factor = rope_scaling["factor"]
    original_max = rope_scaling.get("original_max_position_embeddings", 4096)
    beta_fast = rope_scaling.get("beta_fast", 32)
    beta_slow = rope_scaling.get("beta_slow", 1)
    mscale = rope_scaling.get("mscale", 1)
    mscale_all_dim = rope_scaling.get("mscale_all_dim", 0)

    # YaRN keeps high frequencies ("extrapolation"), stretches low frequencies by
    # ``factor`` ("interpolation") and blends linearly in between.
    freq_extra = 1.0 / (base**exponents)
    freq_inter = 1.0 / (factor * base**exponents)
    low, high = _yarn_find_correction_range(beta_fast, beta_slow, dim, base, original_max)
    inv_freq_mask = 1.0 - _yarn_linear_ramp_mask(low, high, dim // 2)
    inv_freq = freq_inter * (1 - inv_freq_mask) + freq_extra * inv_freq_mask

    table_scale = float(yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, mscale_all_dim))
    return inv_freq, table_scale


def softmax_scale(q_head_dim: int, rope_scaling: dict | None) -> float:
    """Attention temperature ``1/sqrt(d_n + d_r)``, with the YaRN correction."""
    scale = q_head_dim ** (-0.5)
    if rope_scaling is not None:
        mscale_all_dim = rope_scaling.get("mscale_all_dim", 0)
        if mscale_all_dim:
            m = yarn_get_mscale(rope_scaling["factor"], mscale_all_dim)
            scale = scale * m * m
    return scale


class RotaryTable(torch.nn.Module):
    """Cosine/sine tables for positions ``0 .. max_len-1``.

    The tables are built once for ``initial_len`` positions and grown on demand.
    They are kept in float32; :func:`apply_rope` casts the gathered rows to the
    dtype of the activations, exactly like the reference implementation (which
    stores the table directly in the activation dtype).
    """

    def __init__(
        self, dim: int, base: float, rope_scaling: dict | None, initial_len: int = 4096
    ) -> None:
        super().__init__()
        if dim % 2:
            raise ValueError("RoPE width must be even")
        self.dim = dim
        inv_freq, table_scale = rope_inverse_frequencies(dim, base, rope_scaling)
        self.table_scale = table_scale
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos", torch.empty(0, dim), persistent=False)
        self.register_buffer("sin", torch.empty(0, dim), persistent=False)
        self._grow(initial_len)

    def _grow(self, length: int) -> None:
        t = torch.arange(length, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # [length, dim/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [length, dim], matches the reference layout
        self.cos = emb.cos() * self.table_scale
        self.sin = emb.sin() * self.table_scale
        # Tables already cast to an activation dtype (filled lazily by ``lookup``).
        self._typed: dict[tuple[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def lookup(
        self, positions: torch.Tensor, dtype: torch.dtype, max_pos: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``cos[positions]`` and ``sin[positions]`` cast to ``dtype``.

        ``max_pos`` is the largest position in ``positions`` if the caller knows
        it (the decode loop does); passing it avoids reading the maximum back
        from the GPU, which would force a synchronisation in every layer.
        """
        if max_pos is None:
            max_pos = int(positions.max().item()) if positions.numel() else -1
        if max_pos + 1 > self.cos.shape[0]:
            self._grow(max(max_pos + 1, 2 * self.cos.shape[0]))
        # Cast the *table* first and gather afterwards: the reference stores the
        # table in the activation dtype, so the rounding happens before the gather.
        key = (dtype, self.cos.device)
        if key not in self._typed:
            self._typed[key] = (self.cos.to(dtype), self.sin.to(dtype))
        cos, sin = self._typed[key]
        return cos[positions], sin[positions]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x[..., d_r]`` by the angles encoded in ``cos``/``sin``.

    ``cos`` and ``sin`` must broadcast against ``x``.  The input is in the
    interleaved layout produced by the linear projections; the output is in the
    de-interleaved layout (see the module docstring).
    """
    d = x.shape[-1]
    if (
        x.is_cuda
        and not x.requires_grad
        and x.dtype in (torch.bfloat16, torch.float16)
        and (d & (d - 1)) == 0
        and d >= 16
        and cos.shape[:-2] == x.shape[:-2]
        and (cos.ndim == x.ndim)
        and (cos.shape[-2] == 1 or cos.shape[-2] == x.shape[-2])
    ):
        from mlakv.kernels.ops import fused_apply_rope

        return fused_apply_rope(x, cos, sin)
    # (x0, y0, x1, y1, ...) -> (x0, x1, ..., y0, y1, ...)
    x = x.reshape(*x.shape[:-1], d // 2, 2).transpose(-1, -2).reshape(*x.shape[:-1], d)
    return x * cos + _rotate_half(x) * sin

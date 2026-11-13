"""A change of basis for the cache entries, folded into the model.

Why
---
A uniform quantiser with one range per token works well on a vector whose
coordinates have similar magnitudes and badly on one that is dominated by a few
large coordinates: the range follows the largest coordinate and all the others
fall into the innermost cells.  The content latents of DeepSeek-V2-Lite are of
the second kind (``experiments/codec_study.py`` measures it).  The classical
remedy is to quantise in another basis.

Why it is free in MLA
---------------------
The absorbed form of MLA touches a cached content latent ``c`` only through
two matrices: the scores use ``W_UK c`` and the output uses ``W_UV sum_j a_j
c_j``.  For any invertible ``T`` the cache can therefore hold ``c' = T c`` if
both matrices are replaced by ``W_UK T^-1`` and ``W_UV T^-1``; scores and
outputs are unchanged.  The two products are computed once, so a read costs
exactly what it cost before.  The only new work is ``c' = T c`` for a token
that enters the cache, one ``d_c x d_c`` product per layer.

The RoPE key is cached *after* the position encoding has rotated it, and the
query it meets is computed, and rotated, at every step anyway.  The score
``q k^T`` of a rotated query and a rotated key is therefore unchanged if the
cache holds ``k' = k T^T`` and the query becomes ``q' = q T^-1``, for any
invertible ``T`` - one ``d_r x d_r`` product per query and per cached token.
(What is *not* possible is to fold such a transform into the projection
weights in front of the position encoding: only a scaling or rotation of whole
rotation planes commutes with it.  QuantMLA restricts itself to that offline
family; its QuaRot baseline uses the post-RoPE rotation described here.)

What is offered
---------------
``content``
    ``"hadamard"``: a randomised Hadamard rotation ``H diag(+-1) / sqrt(d_c)``
    (orthogonal, needs no data).  Every new coordinate is a signed mean of all
    old ones, so the coordinates of a token become alike whatever the latent
    looked like.  ``"nhad"``: the same rotation applied to the latent before
    the gain of its RMSNorm - the variant that could be fused into the weights
    entirely.  ``"eq"``: every channel divided by its root-mean-square value
    over calibration text.  ``"eqhad"``: both.  ``"none"``.
``rope``
    ``"hadamard"``: a randomised Hadamard rotation of the rotated key.
    ``"eq"``: every rotation plane divided by its root-mean-square value over
    calibration text.  ``"none"``.

A basis belongs to a checkpoint.  :func:`save_basis` writes it next to the
weights (``latent_basis.pt``), and :func:`mlakv.utils.run.load_model` applies
it when the file exists.  A model without the file behaves exactly like the
reference implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

BASIS_FILE = "latent_basis.pt"


@dataclass
class LayerBasis:
    """Basis of the cache entries of one layer; ``None`` fields mean "as in the reference"."""

    content: torch.Tensor | None = None  # T      [d_c, d_c]: the cache holds T c
    content_inv: torch.Tensor | None = None  # T^-1   [d_c, d_c]
    rope: torch.Tensor | None = None  # T_r    [d_r, d_r]: the cache holds T_r k, the query is q T_r^-1
    rope_inv: torch.Tensor | None = None  # T_r^-1 [d_r, d_r]


def hadamard_rotation(n: int, seed: int) -> torch.Tensor:
    """Randomised Hadamard rotation ``H diag(signs) / sqrt(n)`` as float64 ``[n, n]``.

    ``H`` is the Sylvester matrix, which exists for powers of two.  For another
    width the orthogonal factor of a Gaussian matrix is returned instead: it
    mixes the coordinates in the same way but is not a fast transform.
    """
    g = torch.Generator().manual_seed(seed)
    if n & (n - 1):
        q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
        return q
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    signs = torch.randint(0, 2, (n,), generator=g, dtype=torch.float64) * 2 - 1
    return h * signs / math.sqrt(n)


class _Moments:
    """A read specification that reads exactly and accumulates second moments of what it is shown."""

    def __init__(self) -> None:
        self.c2: torch.Tensor | None = None
        self.r2: torch.Tensor | None = None
        self.tokens = 0

    def versions(self, c: torch.Tensor, k_r: torch.Tensor):
        c2 = c.double().pow(2).reshape(-1, c.shape[-1]).sum(0)
        r2 = k_r.double().pow(2).reshape(-1, k_r.shape[-1]).sum(0)
        self.c2 = c2 if self.c2 is None else self.c2 + c2
        self.r2 = r2 if self.r2 is None else self.r2 + r2
        self.tokens += c.numel() // c.shape[-1]
        return [(c, k_r)]

    select = None


@torch.no_grad()
def latent_moments(model, windows) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Mean square of every content channel and RoPE coordinate, per layer, over ``windows``.

    The model must not have a basis yet: the statistics describe the latents of
    the reference model.
    """
    if model.latent_basis is not None:
        raise ValueError("statistics are collected in the original basis; remove the basis first")
    probes = [_Moments() for _ in model.layers]
    for w in windows:
        model(w.unsqueeze(0).to(model.device), read_spec=probes)
    return [(p.c2 / p.tokens, p.r2 / p.tokens) for p in probes]


def make_basis(
    model, windows=None, content: str = "hadamard", rope: str = "none", seed: int = 0
) -> tuple[list[LayerBasis], dict]:
    """Bases for all layers of ``model`` and a description of how they were made.

    ``windows`` (token tensors of calibration text) are needed only for the
    data-dependent choices (``"eq"``, ``"eqhad"`` and ``rope="eq"``).
    """
    if content not in ("none", "hadamard", "eq", "eqhad", "nhad") or rope not in ("none", "hadamard", "eq"):
        raise ValueError(f"unknown basis: content={content!r}, rope={rope!r}")
    needs_data = content in ("eq", "eqhad") or rope == "eq"
    if needs_data and not windows:
        raise ValueError("this basis is fitted to data: calibration windows are required")
    moments = latent_moments(model, windows) if needs_data else [None] * len(model.layers)
    d_c, d_r = model.config.kv_lora_rank, model.config.qk_rope_head_dim
    bases = []
    for layer, m in enumerate(moments):
        basis = LayerBasis()
        if content != "none":
            t = torch.eye(d_c, dtype=torch.float64)
            t_inv = torch.eye(d_c, dtype=torch.float64)
            if content in ("eq", "eqhad"):
                rms = m[0].sqrt().clamp(min=1e-6).cpu()
                t, t_inv = torch.diag(1.0 / rms), torch.diag(rms)
            if content == "nhad":  # rotate the normalised latent: undo the gain of its RMSNorm first
                gain = model.layers[layer].self_attn.kv_a_layernorm.weight.detach().double().cpu()
                t, t_inv = torch.diag(1.0 / gain), torch.diag(gain)
            if content in ("hadamard", "eqhad", "nhad"):
                q = hadamard_rotation(d_c, seed + layer)
                t, t_inv = q @ t, t_inv @ q.T
            basis.content, basis.content_inv = t, t_inv
        if rope == "hadamard":
            q = hadamard_rotation(d_r, seed + 1000 + layer)  # independent of the content rotations
            basis.rope, basis.rope_inv = q, q.T
        elif rope == "eq":
            half = d_r // 2  # plane i consists of the coordinates i and i + d_r / 2
            plane = ((m[1][:half] + m[1][half:]) / 2).sqrt().clamp(min=1e-6).cpu()
            scale = torch.cat([plane, plane])
            basis.rope, basis.rope_inv = torch.diag(1.0 / scale), torch.diag(scale)
        bases.append(basis)
    meta = {"content": content, "rope": rope, "seed": seed,
            "windows": len(windows) if needs_data else 0,
            "tokens": int(sum(w.numel() for w in windows)) if needs_data else 0}
    return bases, meta


def save_basis(directory: str | Path, bases: list[LayerBasis], meta: dict) -> Path:
    """Write the basis next to the weights of a checkpoint (atomically)."""
    path = Path(directory) / BASIS_FILE
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"meta": meta, "layers": [vars(b) for b in bases]}, tmp)
    tmp.replace(path)
    return path


def load_basis(directory: str | Path) -> tuple[list[LayerBasis], dict] | None:
    """The basis stored with a checkpoint, or ``None`` if it has none."""
    path = Path(directory) / BASIS_FILE
    if not path.exists():
        return None
    data = torch.load(path, map_location="cpu")
    return [LayerBasis(**layer) for layer in data["layers"]], data["meta"]

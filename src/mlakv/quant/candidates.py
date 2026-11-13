"""Storage-format candidates of the design study (simulation only).

A candidate is a codec for one path of one layer, given by a short name:

``<rule><bits>.g<group>[.<basis>]``  for the content latent
    rule: ``rise`` (nested mid-rise codes), ``tread`` (nested mid-tread codes),
    ``arise`` (mid-rise over the range ``[min, max]`` of the group), ``crise``
    (2 bits only: mid-rise over the inner three quarters of the range, still a
    function of the 4-bit code) or ``affine`` (the quantiser of QuantMLA);
    group: coordinates per scale
    (``g512`` stands for one scale per token whatever the width of the
    latent); basis: ``eq`` (every channel divided by its root-mean-square
    value), ``had`` (randomised Hadamard rotation), ``eqhad`` (both) or
    ``nhad`` (the rotation applied to the latent *before* the gain of its
    RMSNorm, i.e. to the normalised vector).  ``nhad`` is the form that can be
    fused into the weights without any work at run time, and the form of the
    QuaRot adaptation that QuantMLA compares with; ``had`` rotates the latent
    the attention actually consumes and needs one product per cached token.
``R:<rule><bits>[.g<group>][.eq|.had]``  for the RoPE key
    the default group is the whole key; ``eq`` divides every rotation plane by
    its root-mean-square value, ``had`` applies a randomised Hadamard rotation
    to the key after the position encoding has rotated it.

``experiments/codec_study.py`` measures what each candidate costs,
``experiments/attention_shift.py`` what it does to the attention of a layer.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mlakv.quant.codecs import AffineInt, Codec, InBasis, NestedInt, _grouped, _round_to, _work


@dataclass(frozen=True)
class NestedRange(Codec):
    """Mid-rise codes over the range ``[min, max]`` of every group (float16 each).

    ``u = clamp(floor((x - min) / (max - min) * 2^b), 0, 2^b - 1)`` and
    ``x^ = min + (u + 1/2) (max - min) / 2^b``.  The codes are nested by bit
    shifts exactly like the symmetric mid-rise codes; the range costs a second
    stored number per group.
    """

    name: str = "r8"
    bits: int = 8
    group: int = 64

    def _group(self, dim: int) -> int:
        return min(self.group, dim)

    def qdq(self, x: torch.Tensor) -> torch.Tensor:
        xg = _grouped(_work(x), self._group(x.shape[-1]))
        lo = _round_to(xg.amin(dim=-1, keepdim=True), torch.float16)
        hi = _round_to(xg.amax(dim=-1, keepdim=True), torch.float16)
        width = (hi - lo).clamp(min=1e-6)
        levels = float(1 << self.bits)
        u = torch.floor((xg - lo) / width * levels).clamp_(0, levels - 1)
        return (lo + (u + 0.5) * width / levels).reshape(x.shape).to(x.dtype)

    def metadata_bytes(self, dim: int) -> int:
        return (dim // self._group(dim)) * 4  # two float16 numbers per group


@dataclass(frozen=True)
class NestedClip2(Codec):
    """Two-bit mid-rise code over the inner three quarters of the range.

    The 2-bit level of the nested codes shares the range ``s`` of the finer
    levels, which is wide for four levels: for a Gaussian vector of 512
    coordinates the largest coordinate is 3.2 standard deviations, and the best
    uniform four-level code has a step of one standard deviation, not 1.6.
    This variant uses the step ``3 s / 8``.  Its thresholds are cell boundaries
    of the 4-bit code (``u_2 = clamp((u_4 - 2) // 3, 0, 3)``), so it is nested
    in the same sense as the other levels; values beyond ``0.75 s`` are clipped.
    """

    name: str = "c2"
    bits: int = 2
    group: int = 64

    def _group(self, dim: int) -> int:
        return min(self.group, dim)

    def qdq(self, x: torch.Tensor) -> torch.Tensor:
        xg = _grouped(_work(x), self._group(x.shape[-1]))
        s = _round_to(xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6), torch.float16)
        u4 = torch.floor((xg / s + 1.0) * 8.0).clamp_(0, 15)  # the 4-bit code of the nested family
        u2 = torch.div(u4 - 2, 3, rounding_mode="floor").clamp_(0, 3)
        return ((2 * u2 + 1 - 4) * (0.1875 * s)).reshape(x.shape).to(x.dtype)

    def metadata_bytes(self, dim: int) -> int:
        return (dim // self._group(dim)) * 2


def _rule_and_bits(token: str) -> tuple[str, int]:
    return token.rstrip("0123456789"), int(token.lstrip("abcdefghijklmnopqrstuvwxyz"))


def base_codec(rule: str, bits: int, group: int) -> Codec:
    """The codec of a rounding rule in the reference basis."""
    if rule == "rise":
        return NestedInt(f"i{bits}", bits, group)
    if rule == "tread":
        return NestedInt(f"i{bits}", bits, group, tread=True)
    if rule == "arise":
        return NestedRange(f"r{bits}", bits, group)
    if rule == "crise":
        if bits != 2:
            raise ValueError("the clipped code is defined for 2 bits only")
        return NestedClip2("c2", 2, group)
    if rule == "affine":
        return AffineInt(f"a{bits}", bits, group)
    raise ValueError(rule)


def content_codec(name: str, rms: torch.Tensor, rotation: torch.Tensor,
                  gain: torch.Tensor | None = None) -> Codec:
    """Codec of one layer for a content candidate such as ``tread4.g512.had``.

    ``rms [d_c]`` are the root-mean-square values of the channels,
    ``rotation [d_c, d_c]`` the Hadamard rotation of the layer and ``gain
    [d_c]`` the weight of the RMSNorm that produces the latent; they are used
    by the candidates that name a basis.
    """
    parts = name.split(".")
    rule, bits = _rule_and_bits(parts[0])
    inner = base_codec(rule, bits, int(parts[1][1:]))
    basis = parts[2] if len(parts) > 2 else None
    if basis is None:
        return inner
    if basis == "eq":
        fwd, inv = torch.diag(1.0 / rms), torch.diag(rms)
    elif basis == "had":
        fwd, inv = rotation, rotation.T
    elif basis == "eqhad":
        fwd, inv = rotation @ torch.diag(1.0 / rms), torch.diag(rms) @ rotation.T
    elif basis == "nhad":
        fwd, inv = rotation @ torch.diag(1.0 / gain), torch.diag(gain) @ rotation.T
    else:
        raise ValueError(basis)
    return InBasis(name, bits, inner, fwd, inv)


def rope_codec(name: str, plane_rms: torch.Tensor, d_r: int, rotation: torch.Tensor | None = None) -> Codec:
    """Codec of one layer for a RoPE candidate such as ``R:tread4.eq`` or ``R:rise4.had``.

    ``plane_rms [d_r / 2]`` are the root-mean-square values of the rotation
    planes (plane ``i`` consists of the coordinates ``i`` and ``i + d_r / 2``),
    ``rotation [d_r, d_r]`` the Hadamard rotation of the layer's RoPE key.
    """
    parts = name[2:].split(".")
    rule, bits = _rule_and_bits(parts[0])
    group = next((int(x[1:]) for x in parts[1:] if x.startswith("g")), d_r)
    inner = base_codec(rule, bits, min(group, d_r))
    if "had" in parts[1:]:
        return InBasis(name, bits, inner, rotation, rotation.T)
    if "eq" not in parts[1:]:
        return inner
    scale = torch.cat([plane_rms, plane_rms])
    return InBasis(name, bits, inner, torch.diag(1.0 / scale), torch.diag(scale))


def one_scale_per_token(name: str, d_c: int) -> str:
    """``g512`` in a candidate name means one scale per token: adapt it to the width of the model."""
    return name.replace(".g512", f".g{d_c}")


#: The content candidates of the study, 4 bits then 2 bits, and two 8-bit checks.
CONTENT = [f"{rule}{bits}.g{group}{basis}"
           for bits in (4, 2)
           for rule, group, basis in (
               ("rise", 512, ""), ("rise", 64, ""), ("tread", 512, ""), ("tread", 64, ""),
               ("affine", 64, ""), ("rise", 512, ".eq"), ("tread", 512, ".eq"),
               ("rise", 512, ".had"), ("rise", 64, ".had"), ("tread", 512, ".had"),
               ("tread", 64, ".had"), ("rise", 512, ".eqhad"), ("rise", 512, ".nhad"),
               ("affine", 64, ".had"), ("affine", 64, ".nhad"))]
CONTENT += ["tread8.g512", "rise8.g512.had", "crise2.g512.had", "crise2.g64.had"]
#: The RoPE candidates of the study.
ROPE = [f"R:{rule}{bits}{rest}" for bits in (4, 2)
        for rule, rest in (("rise", ""), ("tread", ""), ("affine", ""), ("rise", ".eq"), ("tread", ".eq"),
                           ("arise", ""), ("rise", ".g16"), ("tread", ".g16"), ("arise", ".g16"),
                           ("rise", ".had"), ("tread", ".had"), ("affine", ".had"), ("rise", ".g16.had"))]
ROPE += ["R:crise2.had"]

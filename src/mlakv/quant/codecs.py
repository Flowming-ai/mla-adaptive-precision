"""Storage formats ("codecs") for the two paths of the MLA latent cache.

A cached token consists of a content latent ``c`` (``d_c`` numbers) and a RoPE
key ``k^R`` (``d_r`` numbers).  Each path is stored with its own codec.  Every
codec offers the same small interface (:class:`Codec`): encode a float tensor
``[..., D]`` into stored fields, decode them again, and report how many bytes a
token occupies *including quantisation metadata*, which is what the memory
budget is charged with.

Codecs implemented here
-----------------------
``Exact``
    The unquantised baseline.  Accounting assumes 16-bit storage (bfloat16).

``NestedInt(bits)``  (ours)
    Uniform quantiser with one scale ``s`` (the absolute maximum) per group of
    coordinates of a token, in one of two rounding rules.

    *Mid-rise* (``tread=False``): ``2^b`` levels, none of them zero::

        u    = clamp(floor((x / s + 1) * 2^(b-1)), 0, 2^b - 1)      (code)
        x^   = ((2u + 1) / 2^b - 1) * s                             (reconstruction)

    *Mid-tread* (``tread=True``): ``2^b - 1`` levels, symmetric around a zero
    level (255, 15 or 3 levels).  With the 8-bit step ``s / 127``::

        u_8  = clamp(round(x * 127 / s), -127, 127) + 127           (8-bit code)
        u_4  = u_8 // 17,    u_2 = u_4 // 5 = u_8 // 85             (coarser codes)
        x^   = (u_b - M_b) * w_b * s / 127,   M = 127, 7, 1,  w = 1, 17, 85

    The property both rules are built for is that the codes are **nested**:
    a coarser code is a function of the finer one - a bit shift for mid-rise,
    an integer division for mid-tread (which works because 255 = 17 * 15 and
    15 = 5 * 3: every cell of the coarser quantiser is the union of an odd
    number of cells of the finer one, centred on the same level).  Lowering the
    precision of a token that is already in the cache needs neither the
    original values nor a new scale, and the result is *identical* to
    quantising the original values directly at the lower precision.  A token's
    stored value therefore depends only on its current bit width, not on the
    history of budget changes it went through.

    Which rule is better depends on the data.  Mid-rise has one more level
    and suits a vector whose coordinates fill the range.  Mid-tread maps a
    coordinate that is small against the range to zero instead of to half a
    step, which is what a vector dominated by a few large coordinates needs.

``AffineInt(bits)``  (baseline, QuantMLA Appendix C.4)
    Per-token asymmetric affine round-to-nearest quantiser with group size 64,
    reproduced from the paper's equations (35)-(36).  Its codes are not nested.

``FP8E4M3``  (baseline, SnapMLA Sec. 3.1)
    One scale per token, values stored as 8-bit floats (1 sign, 4 exponent,
    3 mantissa bits).  SnapMLA uses this for the content path and keeps the
    RoPE path in bfloat16.

``InBasis(codec, B)``
    Any of the above applied in another basis: ``x^ = B^-1 codec(B x)``.  It is
    how a codec that is defined on the latents of the reference model is
    evaluated on a model that caches transformed latents
    (:mod:`mlakv.model.basis`), and the other way round.

All quantisers work on float32 copies of the input (float64 in the unit tests)
and round the stored scales to the precision they are stored in, so that the
simulated values equal what a kernel reading the stored fields reconstructs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import NamedTuple

import torch

GROUP = 64  # coordinates per quantisation group (one scale each)
#: Rounding rule of the nested codes when a cache or geometry is created without
#: saying which: "rise" or "tread".  ``MLAKV_CODES`` in the environment
#: overrides it for a whole process (used for the ablation runs); the rule in
#: force is written into the metadata of every result file.
DEFAULT_CODES = "rise"


def default_tread() -> bool:
    """Whether nested codes are mid-tread unless stated otherwise (see ``DEFAULT_CODES``)."""
    value = os.environ.get("MLAKV_CODES") or DEFAULT_CODES
    if value not in ("rise", "tread"):
        raise ValueError(f"MLAKV_CODES must be 'rise' or 'tread', not {value!r}")
    return value == "tread"

_FP16_MAX = 65504.0
_TINY = 1e-6  # lower bound for scales, avoids division by zero for all-zero groups


def _work(x: torch.Tensor) -> torch.Tensor:
    """Float32 working copy (float64 inputs stay float64 for the unit tests)."""
    return x if x.dtype == torch.float64 else x.to(torch.float32)


def _round_to(x: torch.Tensor, storage: torch.dtype) -> torch.Tensor:
    """Round ``x`` to the precision of ``storage`` and return it in its own dtype."""
    return x.to(storage).to(x.dtype)


def _grouped(x: torch.Tensor, group: int) -> torch.Tensor:
    """View ``[..., D]`` as ``[..., D // group, group]``."""
    d = x.shape[-1]
    if d % group:
        raise ValueError(f"width {d} is not a multiple of the group size {group}")
    return x.reshape(*x.shape[:-1], d // group, group)


def group_size_for(dim: int) -> int:
    """Group size used for a path of width ``dim``: 64, or the width itself if smaller."""
    return min(GROUP, dim)


class Stored(NamedTuple):
    """Fields a codec keeps for a block of tokens.

    ``codes`` holds one unsigned code per coordinate (``uint8``, *unpacked*; the
    byte-packed layout used on the GPU is produced by :func:`pack_codes`).  For
    :class:`Exact` it holds the values themselves.  ``scale`` and ``offset``
    are per-group metadata (``None`` when a codec does not use them).
    """

    codes: torch.Tensor
    scale: torch.Tensor | None = None
    offset: torch.Tensor | None = None


@dataclass(frozen=True)
class Codec:
    """Common interface; see the module docstring for the concrete codecs."""

    name: str
    bits: int  # payload bits per coordinate

    def encode(self, x: torch.Tensor) -> Stored:
        raise NotImplementedError

    def decode(self, stored: Stored) -> torch.Tensor:
        raise NotImplementedError

    def qdq(self, x: torch.Tensor) -> torch.Tensor:
        """Quantise then de-quantise: the value a reader of the cache sees."""
        return self.decode(self.encode(x)).to(x.dtype)

    def metadata_bytes(self, dim: int) -> int:
        """Bytes of scales/offsets stored per token for a path of width ``dim``."""
        return 0

    def bytes_per_token(self, dim: int) -> int:
        """Total bytes one token occupies on a path of width ``dim``."""
        return dim * self.bits // 8 + self.metadata_bytes(dim)


# ----------------------------------------------------------------------
# Exact (bfloat16) storage
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Exact(Codec):
    name: str = "bf16"
    bits: int = 16

    def encode(self, x: torch.Tensor) -> Stored:
        return Stored(codes=x)

    def decode(self, stored: Stored) -> torch.Tensor:
        return stored.codes

    def qdq(self, x: torch.Tensor) -> torch.Tensor:
        return x


# ----------------------------------------------------------------------
# Nested integer codes (ours)
# ----------------------------------------------------------------------
def nested_scale(x: torch.Tensor, group: int) -> torch.Tensor:
    """Per-group range ``s``: the group's absolute maximum, as stored (float16).

    Rounding to float16 can make ``s`` slightly smaller than the true maximum;
    the encoder then clamps the largest element to the top code, which costs at
    most half a quantisation step.
    """
    s = _grouped(_work(x), group).abs().amax(dim=-1)
    return _round_to(s.clamp(min=_TINY, max=_FP16_MAX), torch.float16)


# Mid-tread codes: unsigned code u = q + M with q in [-M, M].
TREAD_MAX = {8: 127, 4: 7, 2: 1}  # M_b
TREAD_WEIGHT = {8: 1, 4: 17, 2: 85}  # one step of a b-bit code in 8-bit steps; also u_b = u_8 // weight


def tread_step_factor(bits: int) -> float:
    """``step_b / s``: the factor a kernel multiplies the stored scale with (as float32)."""
    return TREAD_WEIGHT[bits] / 127.0


def nested_encode(
    x: torch.Tensor, scale: torch.Tensor, bits: int, group: int, tread: bool = False
) -> torch.Tensor:
    """Codes ``u in [0, 2^bits)`` for ``x [..., D]`` given per-group scales."""
    xg = _grouped(_work(x), group)
    if tread:
        # One float32 product gives the 8-bit step; the 8-bit code is the nearest
        # integer (half up), coarser codes are quotients of it.  All bit widths go
        # through the same 8-bit code, which is what makes them nested bit for bit.
        sigma = scale.unsqueeze(-1).to(xg.dtype) * tread_step_factor(8)
        u8 = torch.floor(xg / sigma + 0.5).clamp_(-127, 127) + 127
        u = torch.div(u8, TREAD_WEIGHT[bits], rounding_mode="floor")
        return u.to(torch.uint8).reshape(x.shape)
    t = xg / scale.unsqueeze(-1) + 1.0  # in [0, 2] up to clipping
    # Multiplying by a power of two is exact in binary floating point, so the
    # codes of different bit widths are computed from the *same* rounded ``t``;
    # this is what makes ``nested_encode(x, 8) >> 4 == nested_encode(x, 4)``
    # hold bit for bit and not only in exact arithmetic.
    u = torch.floor(t * float(1 << (bits - 1))).clamp_(0, (1 << bits) - 1)
    return u.to(torch.uint8).reshape(x.shape)


def nested_decode(
    codes: torch.Tensor, scale: torch.Tensor, bits: int, group: int, tread: bool = False
) -> torch.Tensor:
    """Reconstruction of nested codes (see the module docstring for the two rules).

    The value is computed the way the GPU kernels compute their operands, so
    that simulation and kernels read *the same numbers*.  Mid-rise: the odd
    integer ``2u + 1 - 2^bits`` (exact in float16) is multiplied by the float16
    number ``s / 2^bits`` and the product is rounded to float16.  Mid-tread:
    the integer ``u - M`` is multiplied by the float32 step ``s * (w / 127)``
    and the product is rounded to float16.  Compared with exact arithmetic
    this adds a relative error of at most ``2^-11``, far below the quantisation
    step of even the 8-bit codes.
    """
    if tread:
        integer = _grouped(codes, group).to(scale.dtype) - float(TREAD_MAX[bits])
        step = scale * tread_step_factor(bits)  # float32 (float64 in the tests), not rounded to float16
    else:
        integer = 2.0 * _grouped(codes, group).to(scale.dtype) + 1.0 - float(1 << bits)
        step = _round_to(scale / float(1 << bits), torch.float16)
    x = _round_to(integer * step.unsqueeze(-1), torch.float16)
    return x.reshape(codes.shape)


def nested_truncate(codes: torch.Tensor, from_bits: int, to_bits: int, tread: bool = False) -> torch.Tensor:
    """Lower the precision of stored codes (bit shift, or integer division for mid-tread)."""
    if to_bits > from_bits:
        raise ValueError("precision can only be lowered; the dropped bits are gone")
    if tread:
        return torch.div(codes, TREAD_WEIGHT[to_bits] // TREAD_WEIGHT[from_bits], rounding_mode="floor")
    return codes >> (from_bits - to_bits)


@dataclass(frozen=True)
class NestedInt(Codec):
    """Nested quantiser with ``bits`` in {8, 4, 2}; see the module docstring."""

    name: str = "i8"
    bits: int = 8
    group: int = GROUP
    tread: bool = False

    def _group(self, dim: int) -> int:
        return min(self.group, dim)

    def encode(self, x: torch.Tensor) -> Stored:
        g = self._group(x.shape[-1])
        scale = nested_scale(x, g)
        return Stored(codes=nested_encode(x, scale, self.bits, g, self.tread), scale=scale)

    def decode(self, stored: Stored) -> torch.Tensor:
        g = self._group(stored.codes.shape[-1])
        return nested_decode(stored.codes, stored.scale, self.bits, g, self.tread)

    def truncate(self, stored: Stored, to_bits: int) -> Stored:
        """Demote already stored tokens to ``to_bits`` (the scales are reused as they are)."""
        codes = nested_truncate(stored.codes, self.bits, to_bits, self.tread)
        return Stored(codes=codes, scale=stored.scale)

    def metadata_bytes(self, dim: int) -> int:
        return (dim // self._group(dim)) * 2  # one float16 scale per group


# ----------------------------------------------------------------------
# Asymmetric affine round-to-nearest (QuantMLA's quantiser, used for baselines)
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class AffineInt(Codec):
    """Per-token asymmetric affine RTN, group size 64 (QuantMLA, Eqs. 35-36).

    ``scale_storage`` is the dtype the scales are stored in: the paper keeps
    content scales in bfloat16 and RoPE scales in float32.
    """

    name: str = "a4"
    bits: int = 4
    group: int = GROUP
    scale_storage: torch.dtype = torch.bfloat16

    def _group(self, dim: int) -> int:
        return min(self.group, dim)

    def encode(self, x: torch.Tensor) -> Stored:
        g = self._group(x.shape[-1])
        xg = _grouped(_work(x), g)
        m = float((1 << self.bits) - 1)
        lo, hi = xg.amin(dim=-1, keepdim=True), xg.amax(dim=-1, keepdim=True)
        scale = _round_to(((hi - lo).clamp(min=1e-8)) / m, self.scale_storage)
        zero = torch.clamp(torch.round(-lo / scale), 0, m)
        q = torch.clamp(torch.round(xg / scale + zero), 0, m)  # torch.round: ties to even
        return Stored(
            codes=q.to(torch.uint8).reshape(x.shape),
            scale=scale.squeeze(-1),
            offset=zero.squeeze(-1),
        )

    def decode(self, stored: Stored) -> torch.Tensor:
        g = self._group(stored.codes.shape[-1])
        q = _grouped(stored.codes, g).to(stored.scale.dtype)
        x = stored.scale.unsqueeze(-1) * (q - stored.offset.unsqueeze(-1))
        return x.reshape(stored.codes.shape)

    def metadata_bytes(self, dim: int) -> int:
        scale_bytes = 4 if self.scale_storage == torch.float32 else 2
        return (dim // self._group(dim)) * (scale_bytes + 1)  # scale + one-byte zero point


# ----------------------------------------------------------------------
# FP8 (E4M3) with one scale per token (SnapMLA's content format)
# ----------------------------------------------------------------------
_E4M3_MAX = 448.0  # largest finite E4M3 value: 1.75 * 2^8
_E4M3_MIN_EXP = -6  # exponent of the smallest normal number (2^-6)
_E4M3_MANTISSA_BITS = 3


def round_to_e4m3(v: torch.Tensor) -> torch.Tensor:
    """Round to the nearest value representable in FP8 E4M3 (ties to even).

    E4M3 has 1 sign bit, 4 exponent bits (bias 7) and 3 mantissa bits; numbers
    below ``2^-6`` are subnormal with a fixed spacing of ``2^-9``.
    """
    v = v.clamp(-_E4M3_MAX, _E4M3_MAX)
    # frexp gives |v| = m * 2^e with m in [0.5, 1), so the binade exponent is e - 1.
    _, e = torch.frexp(v.abs().clamp(min=torch.finfo(v.dtype).tiny))
    exponent = (e - 1).clamp(min=_E4M3_MIN_EXP)
    quantum = torch.ldexp(torch.ones_like(v), exponent - _E4M3_MANTISSA_BITS)
    return torch.round(v / quantum) * quantum


@dataclass(frozen=True)
class FP8E4M3(Codec):
    """Per-token scaled FP8: ``x^ = s * e4m3(x / s)`` with ``s = max|x| / 448``."""

    name: str = "fp8"
    bits: int = 8
    scale_storage: torch.dtype = torch.bfloat16

    def encode(self, x: torch.Tensor) -> Stored:
        w = _work(x)
        scale = (w.abs().amax(dim=-1, keepdim=True) / _E4M3_MAX).clamp(min=1e-12)
        scale = _round_to(scale, self.scale_storage)
        # The 8-bit float is kept as its real value; a GPU implementation would
        # store the E4M3 bit pattern, which carries the same information.
        return Stored(codes=round_to_e4m3(w / scale), scale=scale.squeeze(-1))

    def decode(self, stored: Stored) -> torch.Tensor:
        return stored.codes * stored.scale.unsqueeze(-1)

    def metadata_bytes(self, dim: int) -> int:
        return 2  # one bfloat16 scale per token


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class InBasis(Codec):
    """``inner`` applied in another basis: the reader sees ``B^-1 inner(B x)``.

    Use :meth:`applying` to simulate, on a model in the reference basis, a
    cache that stores ``T c`` (``B = T``), and :meth:`undoing` to apply a
    codec that is defined on the reference latents to a model whose cache
    entries are ``T c`` (``B = T^-1``).  Byte accounting is that of ``inner``:
    a basis is part of the model, not of a cached token.
    """

    name: str = "basis"
    bits: int = 8
    inner: Codec | None = None
    forward: torch.Tensor | None = None  # B     [D, D]
    inverse: torch.Tensor | None = None  # B^-1  [D, D]

    @classmethod
    def applying(cls, inner: Codec, t: torch.Tensor, t_inv: torch.Tensor) -> Codec:
        return cls(inner.name, inner.bits, inner, t, t_inv)

    @classmethod
    def undoing(cls, inner: Codec, t: torch.Tensor, t_inv: torch.Tensor) -> Codec:
        return cls(inner.name, inner.bits, inner, t_inv, t)

    def qdq(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.inner, Exact):
            return x
        w = _work(x)
        y = w @ self.forward.to(w.device, w.dtype).T
        return (self.inner.qdq(y).to(w.dtype) @ self.inverse.to(w.device, w.dtype).T).to(x.dtype)

    def metadata_bytes(self, dim: int) -> int:
        return self.inner.metadata_bytes(dim)


BF16 = Exact()
# The nested codecs with 64 coordinates per scale, in the rounding rule that is in force.
I8 = NestedInt("i8", 8, tread=default_tread())
I4 = NestedInt("i4", 4, tread=default_tread())
I2 = NestedInt("i2", 2, tread=default_tread())
FP8 = FP8E4M3()

#: The precision ladder of the adaptive cache, from most to fewest bits.
NESTED_LADDER: tuple[Codec, ...] = (BF16, I8, I4, I2)


def codec_from_name(name: str) -> Codec:
    """Parse ``bf16``, ``fp8``, ``i8``/``i4``/``i2`` (nested) or ``a8``/``a4``/``a2`` (affine)."""
    table: dict[str, Codec] = {"bf16": BF16, "fp8": FP8, "i8": I8, "i4": I4, "i2": I2}
    if name in table:
        return table[name]
    if len(name) == 2 and name[0] == "a" and name[1] in "248":
        return AffineInt(name, int(name[1]))
    raise KeyError(f"unknown codec {name!r}")


# ----------------------------------------------------------------------
# Byte packing of sub-byte codes (layout shared with the GPU kernels)
# ----------------------------------------------------------------------
def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``[..., D]`` codes of ``bits`` bits into ``[..., D * bits / 8]`` bytes.

    Little-endian within a byte: for 4 bits, byte ``j`` holds coordinate ``2j``
    in its low nibble and ``2j + 1`` in its high nibble; for 2 bits, byte ``j``
    holds coordinates ``4j .. 4j + 3`` in bit pairs 0-1, 2-3, 4-5, 6-7.  The
    decode kernels read each bit field as a strided stream without re-ordering.
    """
    if bits == 8:
        return codes
    per_byte = 8 // bits
    c = codes.reshape(*codes.shape[:-1], codes.shape[-1] // per_byte, per_byte).to(torch.uint8)
    out = torch.zeros(c.shape[:-1], dtype=torch.uint8, device=codes.device)
    for k in range(per_byte):
        out |= c[..., k] << (k * bits)
    return out


def unpack_codes(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Inverse of :func:`pack_codes`."""
    if bits == 8:
        return packed
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    fields = [(packed >> (k * bits)) & mask for k in range(per_byte)]
    return torch.stack(fields, dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * per_byte)

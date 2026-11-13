"""Numerical tests of the storage codecs (reconstruction bounds, nesting, packing)."""

from __future__ import annotations

import pytest
import torch

from mlakv.quant.codecs import (
    BF16,
    FP8,
    I2,
    I4,
    I8,
    AffineInt,
    NestedInt,
    Stored,
    codec_from_name,
    nested_decode,
    nested_encode,
    nested_scale,
    nested_truncate,
    pack_codes,
    round_to_e4m3,
    unpack_codes,
)


def _latents(seed=0, tokens=257, dim=512, dtype=torch.float32, heavy_tail=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, dim, generator=g, dtype=torch.float64)
    if heavy_tail:  # a few large outliers per token, as in real activations
        x = x * (1 + 20 * (torch.rand(tokens, dim, generator=g) > 0.995))
    return x.to(dtype)


RULES = pytest.mark.parametrize("tread", [False, True], ids=["rise", "tread"])


def _nested(bits, tread, group=64):
    return NestedInt(f"i{bits}", bits, group, tread)


@RULES
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("bits", [8, 4, 2])
def test_nested_reconstruction_error_bound(bits, dtype, tread):
    """|x - x^| <= half a cell for every element (plus float16 rounding)."""
    x = _latents(dtype=dtype, heavy_tail=True)
    codec = _nested(bits, tread)
    stored = codec.encode(x)
    xh = codec.decode(stored)
    scale = stored.scale.unsqueeze(-1)
    err = (x.to(xh.dtype) - xh).abs().reshape(x.shape[0], -1, 64)
    if tread:
        # Cells are 1, 17 or 85 eight-bit steps wide and centred on their level.
        # The outermost cell of the 3-level code reaches from 42.5 to 127 steps
        # and is represented by 85, so its error can be 42.5 steps as well.
        half_cell = scale / 127 * {8: 0.5, 4: 8.5, 2: 42.5}[bits]
        levels = 2 * {8: 127, 4: 7, 2: 1}[bits] + 1
    else:
        half_cell = scale / (1 << bits)
        levels = 1 << bits
    # Float16 rounding: of the stored scale (the largest element may be clipped
    # by 2^-11 of it) and of the reconstructed value.
    assert (err <= half_cell + scale * 2.0**-10).all()
    assert stored.codes.dtype == torch.uint8 and int(stored.codes.max()) <= levels - 1


@RULES
@pytest.mark.parametrize("seed", range(5))
def test_truncating_codes_equals_direct_quantisation(seed, tread):
    """The nesting property: the code of fewer bits is a function of the code of more bits
    (a shift for mid-rise, an integer division for mid-tread), bit for bit."""
    x = _latents(seed=seed, heavy_tail=bool(seed % 2))
    scale = nested_scale(x, 64)
    u8 = nested_encode(x, scale, 8, 64, tread)
    for bits in (4, 2):
        direct = nested_encode(x, scale, bits, 64, tread)
        assert torch.equal(nested_truncate(u8, 8, bits, tread), direct)
    # ... and therefore the reconstruction after 8 -> 4 -> 2 equals direct 2-bit.
    via = nested_truncate(nested_truncate(u8, 8, 4, tread), 4, 2, tread)
    two = _nested(2, tread)
    assert torch.equal(nested_decode(via, scale, 2, 64, tread), two.decode(two.encode(x)))


@RULES
def test_nested_codec_objects_share_scales(tread):
    """The 8-, 4- and 2-bit codecs compute the same scales, so demotion can reuse the stored ones."""
    x = _latents(seed=3)
    i8, i4, i2 = (_nested(b, tread) for b in (8, 4, 2))
    s8, s4, s2 = i8.encode(x), i4.encode(x), i2.encode(x)
    assert torch.equal(s8.scale, s4.scale) and torch.equal(s8.scale, s2.scale)
    assert torch.equal(i8.truncate(s8, 4).codes, s4.codes)
    assert torch.equal(i8.truncate(s8, 2).codes, s2.codes)
    with pytest.raises(ValueError):
        nested_truncate(s4.codes, 4, 8, tread)  # precision cannot be raised again


def test_mid_tread_has_a_zero_level_and_is_symmetric():
    """Small coordinates become exactly zero and ``encode(-x) == -encode(x)`` away from ties."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 64, generator=g)
    x[:, 0] = 40.0  # one large coordinate sets the range of every token
    for bits in (4, 2):
        codec = _nested(bits, True)
        xh = codec.qdq(x)
        small = x.abs() < 40.0 / 127 * {4: 8.4, 2: 42.4}[bits]
        assert small.float().mean() > 0.9 and (xh[small] == 0).all()
        assert torch.equal(codec.qdq(-x), -xh)
        # the mid-rise code of the same width has no zero: every small coordinate becomes half a step
        assert (_nested(bits, False).qdq(x)[small] != 0).all()


def test_error_grows_as_bits_shrink():
    x = _latents(seed=4)
    for tread in (False, True):
        mse = [((_nested(b, tread).qdq(x) - x) ** 2).mean().item() for b in (8, 4, 2)]
        assert mse[0] < mse[1] < mse[2]
    # Mid-rise: every bit halves the step, i.e. quarters the MSE.
    mse = [((_nested(b, False).qdq(x) - x) ** 2).mean().item() for b in (8, 4, 2)]
    assert 150 < mse[1] / mse[0] < 350
    assert 8 < mse[2] / mse[1] < 24


def test_degenerate_groups():
    """All-zero and constant groups must not produce NaN or infinities."""
    x = torch.zeros(4, 128)
    x[1] = 3.0
    x[2, :64] = -1e-9
    for codec in (I8, I4, I2, _nested(4, True), _nested(2, True), _nested(4, False), AffineInt("a4", 4), FP8):
        xh = codec.qdq(x)
        assert torch.isfinite(xh).all()
        assert (xh - x).abs().max() <= 3.0  # no blow-up


@pytest.mark.parametrize("bits", [8, 4, 2])
def test_pack_unpack_round_trip(bits):
    g = torch.Generator().manual_seed(bits)
    codes = torch.randint(0, 1 << bits, (33, 512), generator=g, dtype=torch.uint8)
    packed = pack_codes(codes, bits)
    assert packed.shape == (33, 512 * bits // 8) and packed.dtype == torch.uint8
    assert torch.equal(unpack_codes(packed, bits), codes)


def test_pack_layout_is_little_endian():
    """The documented layout that the GPU kernels rely on."""
    codes = torch.tensor([[1, 2, 3, 0, 15, 14, 13, 12]], dtype=torch.uint8)
    assert pack_codes(codes, 4).tolist() == [[0x21, 0x03, 0xEF, 0xCD]]
    codes2 = torch.tensor([[1, 2, 3, 0, 3, 3, 0, 1]], dtype=torch.uint8)
    assert pack_codes(codes2, 2).tolist() == [[0b00111001, 0b01001111]]


def test_affine_matches_paper_equations():
    """AffineInt reproduces Eqs. (35)-(36) of QuantMLA on a hand-checked group."""
    x = torch.linspace(-1.0, 2.0, 64).unsqueeze(0).double()
    codec = AffineInt("a4", 4, scale_storage=torch.float32)
    stored = codec.encode(x)
    s = (2.0 - (-1.0)) / 15
    assert stored.scale.item() == pytest.approx(s, rel=1e-6)
    assert stored.offset.item() == 5  # round(1 / 0.2)
    expected = torch.clamp(torch.round(x / stored.scale + 5), 0, 15)  # [1, 64]
    assert torch.equal(stored.codes.double(), expected)
    assert (codec.decode(stored) - x).abs().max() <= s / 2 + 1e-6


def test_e4m3_grid():
    """Spot checks of the FP8 E4M3 value grid."""
    v = torch.tensor([0.0, 1.0, 1.0625, 1.07, 448.0, 500.0, -3.3, 2.0**-9, 2.0**-10 * 1.4, 240.0])
    r = round_to_e4m3(v)
    assert r[0] == 0 and r[1] == 1.0
    assert r[2] == 1.0  # tie between 1.0 and 1.125 goes to the even mantissa
    assert r[3] == 1.125
    assert r[4] == 448.0 and r[5] == 448.0  # saturation at the largest finite value
    assert r[6] == -3.25
    assert r[7] == 2.0**-9 and r[8] == 2.0**-9  # subnormal spacing
    assert r[9] == 240.0
    # every result has at most 4 significant bits (1 implicit + 3 mantissa)
    mant, _ = torch.frexp(r[r != 0].abs())
    assert torch.equal(mant * 16, torch.round(mant * 16))


def test_fp8_relative_error():
    x = _latents(seed=5)
    xh = FP8.qdq(x)
    # 3 mantissa bits: relative error of normal numbers is at most 2^-4.
    big = x.abs() > x.abs().amax(-1, keepdim=True) * 2.0**-8
    assert ((xh - x).abs()[big] <= x.abs()[big] * 2.0**-4 * 1.01).all()


def test_byte_accounting():
    """Bytes per token for DeepSeek-V2-Lite's cache (d_c = 512, d_r = 64)."""
    assert BF16.bytes_per_token(512) == 1024 and BF16.bytes_per_token(64) == 128
    assert I8.bytes_per_token(512) == 512 + 16  # 8 float16 scales
    assert I4.bytes_per_token(512) == 256 + 16
    assert I2.bytes_per_token(512) == 128 + 16
    assert I4.bytes_per_token(64) == 32 + 2
    assert FP8.bytes_per_token(512) == 512 + 2
    # QuantMLA reports 320 bytes per token and layer for C4R4 (Appendix C.5):
    # 256 + 8 * (2 + 1) for the content path, 32 + (4 + 1) for the RoPE path, rounded up.
    c4 = AffineInt("a4", 4)
    r4 = AffineInt("a4", 4, scale_storage=torch.float32)
    assert c4.bytes_per_token(512) + r4.bytes_per_token(64) == 317
    assert codec_from_name("i4") is I4 and codec_from_name("a2").bits == 2


def test_exact_codec_is_identity():
    x = _latents(seed=6, dtype=torch.bfloat16)
    assert torch.equal(BF16.qdq(x), x)
    assert isinstance(BF16.encode(x), Stored)

from fractions import Fraction

import pytest

from structural_vision.binary_float import (
    BFLOAT16,
    IEEE_BINARY16,
    IEEE_BINARY32,
    IEEE_BINARY64,
    BinaryFloatCodecRefused,
    BinaryFloatFormat,
    binary_bytes_to_fractions,
    fraction_to_binary_bits,
    fraction_to_binary_bytes,
)


@pytest.mark.parametrize(
    ("format", "value", "expected_bits"),
    [
        # IEEE binary16: normal ties, subnormal ties, sign and overflow boundary.
        (IEEE_BINARY16, Fraction(1), 0x3C00),
        (IEEE_BINARY16, Fraction(1) + Fraction(1, 1 << 11), 0x3C00),
        (IEEE_BINARY16, Fraction(1) + Fraction(3, 1 << 11), 0x3C02),
        (IEEE_BINARY16, Fraction(1, 1 << 24), 0x0001),
        (IEEE_BINARY16, Fraction(1, 1 << 25), 0x0000),
        (IEEE_BINARY16, Fraction(3, 1 << 25), 0x0002),
        (IEEE_BINARY16, Fraction(-1, 1 << 24), 0x8001),
        (IEEE_BINARY16, Fraction(65504), 0x7BFF),
        (IEEE_BINARY16, Fraction(65505), 0x7BFF),
        # BFloat16: wider exponent, shorter significand and distinct subnormal quantum.
        (BFLOAT16, Fraction(1), 0x3F80),
        (BFLOAT16, Fraction(1) + Fraction(1, 1 << 8), 0x3F80),
        (BFLOAT16, Fraction(1) + Fraction(3, 1 << 8), 0x3F82),
        (BFLOAT16, Fraction(1, 1 << 133), 0x0001),
        (BFLOAT16, Fraction(1, 1 << 134), 0x0000),
        (BFLOAT16, Fraction(3, 1 << 134), 0x0002),
        (BFLOAT16, Fraction(-1, 1 << 133), 0x8001),
        (BFLOAT16, Fraction(255 * (1 << 120)), 0x7F7F),
        # IEEE binary32.
        (IEEE_BINARY32, Fraction(1), 0x3F800000),
        (IEEE_BINARY32, Fraction(1) + Fraction(1, 1 << 24), 0x3F800000),
        (IEEE_BINARY32, Fraction(1) + Fraction(3, 1 << 24), 0x3F800002),
        (IEEE_BINARY32, Fraction(1, 1 << 149), 0x00000001),
        (IEEE_BINARY32, Fraction(1, 1 << 150), 0x00000000),
        (IEEE_BINARY32, Fraction(3, 1 << 150), 0x00000002),
        (IEEE_BINARY32, Fraction(-1, 1 << 149), 0x80000001),
        (IEEE_BINARY32, Fraction(((1 << 24) - 1) * (1 << 104)), 0x7F7FFFFF),
        # IEEE binary64 supports the wider reference accumulator.
        (IEEE_BINARY64, Fraction(1), 0x3FF0000000000000),
        (IEEE_BINARY64, Fraction(1) + Fraction(1, 1 << 53), 0x3FF0000000000000),
        (IEEE_BINARY64, Fraction(1) + Fraction(3, 1 << 53), 0x3FF0000000000002),
        (IEEE_BINARY64, Fraction(1, 1 << 1074), 0x0000000000000001),
        (IEEE_BINARY64, Fraction(1, 1 << 1075), 0x0000000000000000),
        (IEEE_BINARY64, Fraction(3, 1 << 1075), 0x0000000000000002),
        (IEEE_BINARY64, Fraction(-1, 1 << 1074), 0x8000000000000001),
        (IEEE_BINARY64, Fraction(((1 << 53) - 1) * (1 << 971)), 0x7FEFFFFFFFFFFFFF),
    ],
)
def test_exact_rounding_vectors(format, value, expected_bits):
    assert fraction_to_binary_bits(value, format) == expected_bits
    assert fraction_to_binary_bytes(value, format) == expected_bits.to_bytes(
        format.bytes_per_value, "little"
    )


@pytest.mark.parametrize(
    ("format", "bits", "expected"),
    [
        (IEEE_BINARY16, 0x3C00, Fraction(1)),
        (IEEE_BINARY16, 0x0001, Fraction(1, 1 << 24)),
        (IEEE_BINARY16, 0x8001, Fraction(-1, 1 << 24)),
        (IEEE_BINARY16, 0x7BFF, Fraction(65504)),
        (BFLOAT16, 0x3F80, Fraction(1)),
        (BFLOAT16, 0x0001, Fraction(1, 1 << 133)),
        (BFLOAT16, 0x8001, Fraction(-1, 1 << 133)),
        (BFLOAT16, 0x7F7F, Fraction(255 * (1 << 120))),
        (IEEE_BINARY32, 0x3F800000, Fraction(1)),
        (IEEE_BINARY32, 0x00000001, Fraction(1, 1 << 149)),
        (IEEE_BINARY32, 0x80000001, Fraction(-1, 1 << 149)),
        (IEEE_BINARY32, 0x7F7FFFFF, Fraction(((1 << 24) - 1) * (1 << 104))),
        (IEEE_BINARY64, 0x3FF0000000000000, Fraction(1)),
        (IEEE_BINARY64, 0x0000000000000001, Fraction(1, 1 << 1074)),
        (IEEE_BINARY64, 0x8000000000000001, Fraction(-1, 1 << 1074)),
        (IEEE_BINARY64, 0x7FEFFFFFFFFFFFFF, Fraction(((1 << 53) - 1) * (1 << 971))),
    ],
)
def test_exact_decode_vectors(format, bits, expected):
    payload = bits.to_bytes(format.bytes_per_value, "little")
    assert binary_bytes_to_fractions(payload, format) == (expected,)


@pytest.mark.parametrize(
    ("format", "non_finite_bits"),
    [
        (IEEE_BINARY16, 0x7C00),
        (BFLOAT16, 0x7F80),
        (IEEE_BINARY32, 0x7F800000),
        (IEEE_BINARY64, 0x7FF0000000000000),
    ],
)
def test_decoder_refuses_exponent_all_ones(format, non_finite_bits):
    payload = non_finite_bits.to_bytes(format.bytes_per_value, "little")
    with pytest.raises(BinaryFloatCodecRefused, match="NaN or infinity"):
        binary_bytes_to_fractions(payload, format)


@pytest.mark.parametrize(
    ("format", "overflow_value"),
    [
        (IEEE_BINARY16, Fraction(65520)),
        (BFLOAT16, Fraction(1 << 128)),
        (IEEE_BINARY32, Fraction(1 << 128)),
        (IEEE_BINARY64, Fraction(1 << 1024)),
    ],
)
def test_encoder_refuses_finite_overflow_instead_of_emitting_infinity(
    format, overflow_value
):
    with pytest.raises(BinaryFloatCodecRefused, match="overflows"):
        fraction_to_binary_bits(overflow_value, format)


def test_exact_zero_is_canonicalized_and_negative_zero_is_not_recoverable_as_fraction():
    negative_zero = (IEEE_BINARY16.sign_mask).to_bytes(2, "little")
    decoded = binary_bytes_to_fractions(negative_zero, IEEE_BINARY16)
    assert decoded == (Fraction(0),)
    assert fraction_to_binary_bits(decoded[0], IEEE_BINARY16) == 0


def test_empty_payload_is_a_valid_empty_sequence():
    assert binary_bytes_to_fractions(b"", IEEE_BINARY16) == ()
    assert binary_bytes_to_fractions(b"", BFLOAT16) == ()
    assert binary_bytes_to_fractions(b"", IEEE_BINARY32) == ()
    assert binary_bytes_to_fractions(b"", IEEE_BINARY64) == ()


def test_decoder_requires_immutable_complete_little_endian_words():
    with pytest.raises(BinaryFloatCodecRefused, match="immutable bytes"):
        binary_bytes_to_fractions(bytearray(b"\x00\x3c"), IEEE_BINARY16)
    with pytest.raises(BinaryFloatCodecRefused, match="divisible"):
        binary_bytes_to_fractions(b"\x00", IEEE_BINARY16)


def test_format_descriptor_rejects_inconsistent_or_ambiguous_layouts():
    with pytest.raises(ValueError, match="storage width"):
        BinaryFloatFormat("bad", 16, 5, 9, 15)
    with pytest.raises(ValueError, match="whole number of bytes"):
        BinaryFloatFormat("bad", 15, 5, 9, 15)
    with pytest.raises(ValueError, match="at least two"):
        BinaryFloatFormat("bad", 8, 1, 6, 0)
    with pytest.raises(TypeError, match="integer"):
        BinaryFloatFormat("bad", 16, 5, 10, True)


def test_encoder_rejects_non_fraction_values():
    with pytest.raises(TypeError, match="Fraction"):
        fraction_to_binary_bits(1.0, IEEE_BINARY16)

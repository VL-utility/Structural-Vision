"""Exact codecs for finite binary floating-point formats.

The codec deliberately defines a narrow interchange contract:
- input/output payloads are little-endian;
- exact rational encoding uses round-to-nearest, ties-to-even;
- exponent-all-ones encodings are rejected (no NaN/Infinity arithmetic);
- overflow is a typed refusal rather than emission of infinity;
- exact zero is canonicalized to positive zero.

Operator semantics and candidate arithmetic remain in their owning modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


class BinaryFloatCodecRefused(ValueError):
    """A payload or exact value is outside the finite binary-float codec contract."""


@dataclass(frozen=True, slots=True)
class BinaryFloatFormat:
    """Immutable description of a sign/exponent/fraction binary float encoding."""

    name: str
    storage_bits: int
    exponent_bits: int
    fraction_bits: int
    exponent_bias: int

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("format name must be a non-empty string")
        for field_name in (
            "storage_bits",
            "exponent_bits",
            "fraction_bits",
            "exponent_bias",
        ):
            if type(getattr(self, field_name)) is not int:
                raise TypeError(f"{field_name} must be an integer")
        if self.storage_bits <= 0 or self.storage_bits % 8:
            raise ValueError("storage_bits must be a positive whole number of bytes")
        if self.exponent_bits < 2:
            raise ValueError("exponent_bits must be at least two")
        if self.fraction_bits < 1:
            raise ValueError("fraction_bits must be positive")
        if self.storage_bits != 1 + self.exponent_bits + self.fraction_bits:
            raise ValueError("storage width must equal sign + exponent + fraction widths")
        if not 0 <= self.exponent_bias < (1 << self.exponent_bits) - 1:
            raise ValueError("exponent_bias is outside the finite exponent field range")

    @property
    def bytes_per_value(self) -> int:
        return self.storage_bits // 8

    @property
    def sign_mask(self) -> int:
        return 1 << (self.storage_bits - 1)

    @property
    def exponent_mask(self) -> int:
        return ((1 << self.exponent_bits) - 1) << self.fraction_bits

    @property
    def fraction_mask(self) -> int:
        return (1 << self.fraction_bits) - 1

    @property
    def max_exponent_field(self) -> int:
        return (1 << self.exponent_bits) - 1

    @property
    def max_normal_exponent(self) -> int:
        return self.max_exponent_field - 1 - self.exponent_bias

    @property
    def min_normal_exponent(self) -> int:
        return 1 - self.exponent_bias

    @property
    def min_subnormal_exponent(self) -> int:
        return self.min_normal_exponent - self.fraction_bits


IEEE_BINARY16 = BinaryFloatFormat(
    name="binary16",
    storage_bits=16,
    exponent_bits=5,
    fraction_bits=10,
    exponent_bias=15,
)
BFLOAT16 = BinaryFloatFormat(
    name="bfloat16",
    storage_bits=16,
    exponent_bits=8,
    fraction_bits=7,
    exponent_bias=127,
)
IEEE_BINARY32 = BinaryFloatFormat(
    name="binary32",
    storage_bits=32,
    exponent_bits=8,
    fraction_bits=23,
    exponent_bias=127,
)
IEEE_BINARY64 = BinaryFloatFormat(
    name="binary64",
    storage_bits=64,
    exponent_bits=11,
    fraction_bits=52,
    exponent_bias=1023,
)


def _round_ratio_to_even(numerator: int, denominator: int) -> int:
    quotient, remainder = divmod(numerator, denominator)
    doubled = remainder * 2
    if doubled > denominator or (doubled == denominator and quotient & 1):
        quotient += 1
    return quotient


def _round_scaled_fraction_to_even(
    numerator: int, denominator: int, shift: int
) -> int:
    if shift >= 0:
        return _round_ratio_to_even(numerator << shift, denominator)
    return _round_ratio_to_even(numerator, denominator << (-shift))


def _validate_error_type(error_type: type[ValueError]) -> None:
    if not isinstance(error_type, type) or not issubclass(error_type, ValueError):
        raise TypeError("error_type must be a ValueError subclass")


def fraction_to_binary_bits(
    value: Fraction,
    format: BinaryFloatFormat,
    *,
    error_type: type[ValueError] = BinaryFloatCodecRefused,
) -> int:
    """Round an exact rational into a finite format encoding using ties-to-even."""
    if not isinstance(value, Fraction):
        raise TypeError("value must be a Fraction")
    if not isinstance(format, BinaryFloatFormat):
        raise TypeError("format must be a BinaryFloatFormat")
    _validate_error_type(error_type)

    sign = 1 if value < 0 else 0
    magnitude = -value if sign else value
    sign_bits = sign * format.sign_mask
    if magnitude == 0:
        return sign_bits

    numerator = magnitude.numerator
    denominator = magnitude.denominator
    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        if numerator < (denominator << exponent):
            exponent -= 1
    elif (numerator << (-exponent)) < denominator:
        exponent -= 1

    if exponent > format.max_normal_exponent:
        raise error_type(f"exact result overflows finite {format.name}")

    precision = format.fraction_bits + 1
    if exponent >= format.min_normal_exponent:
        significand = _round_scaled_fraction_to_even(
            numerator, denominator, format.fraction_bits - exponent
        )
        if significand == (1 << precision):
            significand >>= 1
            exponent += 1
        if exponent > format.max_normal_exponent:
            raise error_type(f"rounded result overflows finite {format.name}")
        exponent_field = exponent + format.exponent_bias
        fraction_field = significand - (1 << format.fraction_bits)
        if not 0 <= fraction_field <= format.fraction_mask:
            raise error_type(f"{format.name} normal significand is outside its range")
    else:
        significand = _round_scaled_fraction_to_even(
            numerator, denominator, -format.min_subnormal_exponent
        )
        if significand == 0:
            return sign_bits
        if significand >= (1 << format.fraction_bits):
            # Rounding the largest subnormal interval can produce the minimum normal.
            exponent_field = 1
            fraction_field = 0
        else:
            exponent_field = 0
            fraction_field = significand

    return (
        sign_bits
        | (exponent_field << format.fraction_bits)
        | fraction_field
    )


def fraction_to_binary_bytes(
    value: Fraction,
    format: BinaryFloatFormat,
    *,
    error_type: type[ValueError] = BinaryFloatCodecRefused,
) -> bytes:
    """Encode one exact rational as a little-endian finite binary-float word."""
    bits = fraction_to_binary_bits(value, format, error_type=error_type)
    return bits.to_bytes(format.bytes_per_value, "little", signed=False)


def binary_bytes_to_fractions(
    raw: bytes,
    format: BinaryFloatFormat,
    *,
    error_type: type[ValueError] = BinaryFloatCodecRefused,
) -> tuple[Fraction, ...]:
    """Decode little-endian finite values into exact rational numbers.

    The sign of either zero is intentionally not retained by Fraction; encoding
    an exact zero therefore yields the canonical positive-zero bit pattern.
    """
    if not isinstance(format, BinaryFloatFormat):
        raise TypeError("format must be a BinaryFloatFormat")
    _validate_error_type(error_type)
    if type(raw) is not bytes or len(raw) % format.bytes_per_value:
        raise error_type(
            f"{format.name} payload must be immutable bytes with a length divisible "
            f"by {format.bytes_per_value}"
        )

    result: list[Fraction] = []
    width = format.bytes_per_value
    for offset in range(0, len(raw), width):
        bits = int.from_bytes(raw[offset : offset + width], "little", signed=False)
        sign = -1 if bits & format.sign_mask else 1
        exponent_field = (bits & format.exponent_mask) >> format.fraction_bits
        fraction_field = bits & format.fraction_mask
        if exponent_field == format.max_exponent_field:
            raise error_type(f"{format.name} payload contains NaN or infinity")

        if exponent_field == 0:
            significand = fraction_field
            power = format.min_subnormal_exponent
        else:
            significand = (1 << format.fraction_bits) | fraction_field
            power = exponent_field - format.exponent_bias - format.fraction_bits

        numerator = sign * significand
        if power >= 0:
            result.append(Fraction(numerator << power, 1))
        else:
            result.append(Fraction(numerator, 1 << (-power)))
    return tuple(result)


__all__ = [
    "BFLOAT16",
    "BinaryFloatCodecRefused",
    "BinaryFloatFormat",
    "IEEE_BINARY16",
    "IEEE_BINARY32",
    "IEEE_BINARY64",
    "binary_bytes_to_fractions",
    "fraction_to_binary_bits",
    "fraction_to_binary_bytes",
]

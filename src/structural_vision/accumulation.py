"""Explicit, deterministic dot-product accumulation policies.

These policies model exact rational accumulation, per-step binary32/binary64
fused multiply-add, and separate product/add rounding. They are reference
semantics, not claims about any particular accelerator or framework kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from .binary_float import (
    IEEE_BINARY32,
    IEEE_BINARY64,
    BinaryFloatCodecRefused,
    BinaryFloatFormat,
    binary_bytes_to_fractions,
    fraction_to_binary_bits,
)


class AccumulationRefused(ValueError):
    """A policy, operand, or finite accumulator transition is invalid."""


@dataclass(frozen=True, slots=True)
class AccumulationPolicy:
    """Versioned description of product rounding and accumulator precision.

    Terms are consumed in the iterator's supplied order. A bias, when present,
    initializes the accumulator before the first product.
    """

    accumulator_format: BinaryFloatFormat | None
    product_mode: str
    reduction_order: str = "provided-order"

    def __post_init__(self) -> None:
        if self.accumulator_format is not None and not isinstance(
            self.accumulator_format, BinaryFloatFormat
        ):
            raise TypeError("accumulator_format must be a BinaryFloatFormat or None")
        if self.accumulator_format not in (None, IEEE_BINARY32, IEEE_BINARY64):
            raise ValueError("only exact, binary32, and binary64 accumulation are declared")
        if type(self.product_mode) is not str:
            raise TypeError("product_mode must be a string")
        if type(self.reduction_order) is not str:
            raise TypeError("reduction_order must be a string")
        if self.reduction_order != "provided-order":
            raise ValueError("only the explicit provided-order reduction is supported")
        if self.accumulator_format is None:
            if self.product_mode != "exact":
                raise ValueError("an exact accumulator requires product_mode='exact'")
        elif self.product_mode not in {"fused", "separate"}:
            raise ValueError(
                "a floating accumulator requires product_mode='fused' or 'separate'"
            )

    @property
    def policy_id(self) -> str:
        """Canonical versioned ID derived from the complete supported policy."""
        if self.accumulator_format is None:
            return "structural-vision.accumulation.exact-rational.input-order.v1"
        format_name = self.accumulator_format.name
        operation = "fma" if self.product_mode == "fused" else "separate"
        return (
            f"structural-vision.accumulation.{format_name}-{operation}."
            "input-order.v1"
        )


EXACT_RATIONAL_ACCUMULATION = AccumulationPolicy(
    accumulator_format=None,
    product_mode="exact",
)
BINARY32_FMA_ACCUMULATION = AccumulationPolicy(
    accumulator_format=IEEE_BINARY32,
    product_mode="fused",
)
BINARY32_SEPARATE_ACCUMULATION = AccumulationPolicy(
    accumulator_format=IEEE_BINARY32,
    product_mode="separate",
)
BINARY64_FMA_ACCUMULATION = AccumulationPolicy(
    accumulator_format=IEEE_BINARY64,
    product_mode="fused",
)
BINARY64_SEPARATE_ACCUMULATION = AccumulationPolicy(
    accumulator_format=IEEE_BINARY64,
    product_mode="separate",
)


def _round_to_accumulator(value: Fraction, format: BinaryFloatFormat) -> Fraction:
    """Round to a finite accumulator word and decode that word exactly."""
    try:
        bits = fraction_to_binary_bits(value, format)
        payload = bits.to_bytes(format.bytes_per_value, "little", signed=False)
        return binary_bytes_to_fractions(payload, format)[0]
    except BinaryFloatCodecRefused as exc:
        raise AccumulationRefused(str(exc)) from exc


def accumulate_dot_products(
    terms: Iterable[tuple[Fraction, Fraction]],
    policy: AccumulationPolicy,
    *,
    bias: Fraction = Fraction(0),
) -> Fraction:
    """Accumulate ordered exact-rational products under an explicit policy.

    - `exact`: add exact products and bias without intermediate rounding.
    - `fused`: round each exact `accumulator + left * right` once.
    - `separate`: round each product, then round its addition to the accumulator.

    Floating policies first round the bias into the accumulator format. The
    returned Fraction is the exact value represented by the final accumulator
    word; output-tensor conversion is a separate operation.
    """
    if not isinstance(policy, AccumulationPolicy):
        raise TypeError("policy must be an AccumulationPolicy")
    if not isinstance(bias, Fraction):
        raise TypeError("bias must be a Fraction")
    try:
        iterator = iter(terms)
    except TypeError as exc:
        raise TypeError("terms must be an iterable of rational operand pairs") from exc

    accumulator = bias
    format = policy.accumulator_format
    if format is not None:
        accumulator = _round_to_accumulator(accumulator, format)

    for index, term in enumerate(iterator):
        try:
            left, right = term
        except (TypeError, ValueError) as exc:
            raise TypeError(f"term {index} must contain exactly two operands") from exc
        if not isinstance(left, Fraction) or not isinstance(right, Fraction):
            raise TypeError(f"term {index} operands must be Fractions")

        product = left * right
        if format is None:
            accumulator += product
        elif policy.product_mode == "fused":
            accumulator = _round_to_accumulator(accumulator + product, format)
        else:
            rounded_product = _round_to_accumulator(product, format)
            accumulator = _round_to_accumulator(
                accumulator + rounded_product, format
            )
    return accumulator


__all__ = [
    "AccumulationPolicy",
    "AccumulationRefused",
    "BINARY32_FMA_ACCUMULATION",
    "BINARY32_SEPARATE_ACCUMULATION",
    "BINARY64_FMA_ACCUMULATION",
    "BINARY64_SEPARATE_ACCUMULATION",
    "EXACT_RATIONAL_ACCUMULATION",
    "accumulate_dot_products",
]

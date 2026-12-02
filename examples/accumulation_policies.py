"""Demonstrate exact, FMA, separate and wider accumulation policies."""

from fractions import Fraction

from structural_vision.accumulation import (
    BINARY32_FMA_ACCUMULATION,
    BINARY32_SEPARATE_ACCUMULATION,
    BINARY64_FMA_ACCUMULATION,
    EXACT_RATIONAL_ACCUMULATION,
    accumulate_dot_products,
)
from structural_vision.binary_float import IEEE_BINARY32, fraction_to_binary_bits


# A product just below a binary32 midpoint followed by a cancelling bias.
left = Fraction(1) + Fraction(1, 1 << 23)
right = Fraction(1) - Fraction(1, 1 << 24)
terms = ((left, right),)
bias = Fraction(-1)

for policy in (
    EXACT_RATIONAL_ACCUMULATION,
    BINARY32_FMA_ACCUMULATION,
    BINARY32_SEPARATE_ACCUMULATION,
    BINARY64_FMA_ACCUMULATION,
):
    result = accumulate_dot_products(terms, policy, bias=bias)
    print(policy.policy_id)
    print("  exact accumulator value:", result)
    print("  rounded to binary32:", hex(fraction_to_binary_bits(result, IEEE_BINARY32)))


# Two small increments are lost by binary32's per-step ties-to-even rounding,
# but preserved by the wider binary64 accumulator.
small_terms = (
    (Fraction(1), Fraction(1)),
    (Fraction(1, 1 << 12), Fraction(1, 1 << 12)),
    (Fraction(1, 1 << 12), Fraction(1, 1 << 12)),
)
f32 = accumulate_dot_products(small_terms, BINARY32_FMA_ACCUMULATION)
f64 = accumulate_dot_products(small_terms, BINARY64_FMA_ACCUMULATION)
print("binary32 accumulation:", f32)
print("binary64 accumulation:", f64)

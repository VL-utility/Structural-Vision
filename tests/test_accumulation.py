from fractions import Fraction

import pytest

from structural_vision.accumulation import (
    AccumulationPolicy,
    AccumulationRefused,
    BINARY32_FMA_ACCUMULATION,
    BINARY32_SEPARATE_ACCUMULATION,
    BINARY64_FMA_ACCUMULATION,
    BINARY64_SEPARATE_ACCUMULATION,
    EXACT_RATIONAL_ACCUMULATION,
    accumulate_dot_products,
)
from structural_vision.binary_float import IEEE_BINARY32, fraction_to_binary_bits


def test_exact_rational_policy_preserves_products_and_bias_without_rounding():
    terms = (
        (Fraction(1, 3), Fraction(3, 5)),
        (Fraction(7, 11), Fraction(-2, 13)),
    )
    bias = Fraction(5, 17)
    expected = bias + sum((left * right for left, right in terms), Fraction(0))
    assert accumulate_dot_products(
        iter(terms), EXACT_RATIONAL_ACCUMULATION, bias=bias
    ) == expected


def test_binary32_fma_and_separate_product_add_have_distinct_declared_results():
    # Both operands are exact binary32 values. Their exact product is just below
    # the midpoint above 1.0. A separate product rounds to 1.0 before bias -1;
    # fused multiply-add rounds the exact product-plus-bias once.
    left = Fraction(1) + Fraction(1, 1 << 23)
    right = Fraction(1) - Fraction(1, 1 << 24)
    bias = Fraction(-1)
    terms = ((left, right),)

    fused = accumulate_dot_products(
        terms, BINARY32_FMA_ACCUMULATION, bias=bias
    )
    separate = accumulate_dot_products(
        terms, BINARY32_SEPARATE_ACCUMULATION, bias=bias
    )
    exact = accumulate_dot_products(
        terms, EXACT_RATIONAL_ACCUMULATION, bias=bias
    )

    assert exact == Fraction(1, 1 << 24) - Fraction(1, 1 << 47)
    assert fused == exact
    assert separate == 0


def test_wider_binary64_accumulator_preserves_terms_lost_by_binary32_accumulation():
    terms = (
        (Fraction(1), Fraction(1)),
        (Fraction(1, 1 << 12), Fraction(1, 1 << 12)),
        (Fraction(1, 1 << 12), Fraction(1, 1 << 12)),
    )
    binary32 = accumulate_dot_products(terms, BINARY32_FMA_ACCUMULATION)
    binary64 = accumulate_dot_products(terms, BINARY64_FMA_ACCUMULATION)

    assert binary32 == 1
    assert binary64 == Fraction(1) + Fraction(1, 1 << 23)
    assert fraction_to_binary_bits(binary32, IEEE_BINARY32) == 0x3F800000
    assert fraction_to_binary_bits(binary64, IEEE_BINARY32) == 0x3F800001


def test_accumulation_is_ordered_and_order_is_semantically_observable():
    one = Fraction(1)
    minus_one = Fraction(-1)
    tiny = Fraction(1, 1 << 24)
    first_order = ((one, one), (minus_one, one), (tiny, one))
    second_order = ((one, one), (tiny, one), (minus_one, one))

    first = accumulate_dot_products(first_order, BINARY32_FMA_ACCUMULATION)
    second = accumulate_dot_products(second_order, BINARY32_FMA_ACCUMULATION)

    assert first == tiny
    assert second == 0


def test_binary64_separate_policy_is_explicit_and_returns_a_finite_rational():
    terms = (
        (Fraction(1) + Fraction(1, 1 << 23), Fraction(1) - Fraction(1, 1 << 24)),
    )
    result = accumulate_dot_products(
        terms, BINARY64_SEPARATE_ACCUMULATION, bias=Fraction(-1)
    )
    assert result == Fraction(1, 1 << 24) - Fraction(1, 1 << 47)


def test_bias_is_rounded_into_the_accumulator_before_the_first_term():
    bias = Fraction(1) + Fraction(1, 1 << 24)
    empty = accumulate_dot_products((), BINARY32_FMA_ACCUMULATION, bias=bias)
    expected_bits = fraction_to_binary_bits(bias, IEEE_BINARY32)
    assert fraction_to_binary_bits(empty, IEEE_BINARY32) == expected_bits


def test_overflow_is_refused_and_not_converted_to_infinity():
    with pytest.raises(AccumulationRefused, match="overflows"):
        accumulate_dot_products(
            ((Fraction(1 << 128), Fraction(1)),),
            BINARY32_FMA_ACCUMULATION,
        )


def test_accumulation_policy_rejects_contradictory_descriptions():
    with pytest.raises(ValueError, match="exact accumulator"):
        AccumulationPolicy(None, "fused")
    with pytest.raises(ValueError, match="floating accumulator"):
        AccumulationPolicy(IEEE_BINARY32, "exact")
    with pytest.raises(ValueError, match="provided-order"):
        AccumulationPolicy(IEEE_BINARY32, "fused", "unordered")


def test_accumulation_rejects_non_rational_or_malformed_terms():
    with pytest.raises(TypeError, match="Fractions"):
        accumulate_dot_products(((1.0, Fraction(1)),), EXACT_RATIONAL_ACCUMULATION)
    with pytest.raises(TypeError, match="exactly two"):
        accumulate_dot_products(((Fraction(1),),), EXACT_RATIONAL_ACCUMULATION)
    with pytest.raises(TypeError, match="bias"):
        accumulate_dot_products((), EXACT_RATIONAL_ACCUMULATION, bias=1.0)
    with pytest.raises(TypeError, match="AccumulationPolicy"):
        accumulate_dot_products((), "f32")


def test_empty_exact_accumulation_returns_the_exact_bias():
    bias = Fraction(1, 7)
    assert accumulate_dot_products((), EXACT_RATIONAL_ACCUMULATION, bias=bias) == bias


def test_policy_ids_are_canonical_and_derived_from_the_declared_format_and_mode():
    assert EXACT_RATIONAL_ACCUMULATION.policy_id.endswith(
        "exact-rational.input-order.v1"
    )
    assert BINARY32_FMA_ACCUMULATION.policy_id.endswith(
        "binary32-fma.input-order.v1"
    )
    assert BINARY32_SEPARATE_ACCUMULATION.policy_id.endswith(
        "binary32-separate.input-order.v1"
    )
    assert BINARY64_FMA_ACCUMULATION.policy_id.endswith(
        "binary64-fma.input-order.v1"
    )
    assert BINARY64_SEPARATE_ACCUMULATION.policy_id.endswith(
        "binary64-separate.input-order.v1"
    )

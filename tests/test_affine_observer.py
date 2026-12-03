from dataclasses import replace
from fractions import Fraction

import pytest

from structural_vision.affine_observer import (
    AffineAction,
    PrimeField,
    affine_observable_quotient,
)


def test_unobservable_coordinates_are_removed_and_affine_bias_is_preserved():
    result = affine_observable_quotient(
        observation=((1, 0),),
        actions=(
            AffineAction("step", ((2, 0), (0, 3)), (4, 2)),
        ),
        prime=5,
    )

    assert result.observable_dimension == 1
    assert result.basis == ((1, 0),)
    assert result.quotient_actions == (((2,),),)
    assert result.quotient_biases == ((4,),)
    assert result.observation_decoder == ((1,),)
    assert result.verify()

    state = (2, 4)
    quotient_state = result.project_state(state)
    assert quotient_state == (2,)
    source_next = result.advance_source("step", state)
    quotient_next = result.advance("step", quotient_state)
    assert quotient_next == result.project_state(source_next) == (3,)
    assert result.decode_observation(quotient_next) == (3,)


def test_dynamic_coupling_expands_the_observable_basis():
    result = affine_observable_quotient(
        observation=((1, 0),),
        actions=(
            AffineAction("mix", ((1, 1), (0, 1)), (3, 4)),
        ),
        prime=5,
    )

    assert result.observable_dimension == 2
    assert result.basis == ((1, 0), (0, 1))
    assert result.quotient_actions == (((1, 1), (0, 1)),)
    assert result.quotient_biases == ((3, 4),)
    assert result.observation_decoder == ((1, 0),)
    assert result.verify()


def test_biases_are_transformed_for_each_action_and_actions_need_not_commute():
    result = affine_observable_quotient(
        observation=((1, 0, 0),),
        actions=(
            AffineAction(
                "shear-x",
                ((1, 1, 0), (0, 1, 0), (0, 0, 1)),
                (1, 2, 3),
            ),
            AffineAction(
                "mix-y",
                ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
                (4, 3, 2),
            ),
        ),
        prime=7,
    )

    assert result.observable_dimension == 3
    assert len(result.quotient_biases) == 2
    assert result.advance("shear-x", result.project_state((2, 3, 5))) == (
        6, 5, 1
    )
    assert result.advance("mix-y", result.project_state((2, 3, 5))) == (
        6, 1, 5
    )
    assert result.verify()

    # The order is observable: apply shear then swap/mix differs from reverse.
    initial = (1, 2, 4)
    left = result.advance(
        "mix-y", result.advance("shear-x", result.project_state(initial))
    )
    right = result.advance(
        "shear-x", result.advance("mix-y", result.project_state(initial))
    )
    assert left != right


def test_zero_observable_space_is_a_valid_exact_quotient():
    result = affine_observable_quotient(
        observation=((0, 0),),
        actions=(
            AffineAction("translation", ((1, 0), (0, 1)), (3, 4)),
        ),
        prime=5,
    )

    assert result.observable_dimension == 0
    assert result.basis == ()
    assert result.quotient_actions == ((),)
    assert result.quotient_biases == ((),)
    assert result.observation_decoder == ((),)
    assert result.project_state((2, 1)) == ()
    assert result.advance("translation", ()) == ()
    assert result.verify()


def test_no_actions_gives_the_row_space_of_the_declared_observation():
    result = affine_observable_quotient(
        observation=((1, 0, 1), (2, 0, 2)),
        actions=(),
        prime=5,
    )

    assert result.observable_dimension == 1
    assert result.basis == ((1, 0, 1),)
    assert result.observation_decoder == ((1,), (2,))
    assert result.quotient_actions == ()
    assert result.quotient_biases == ()
    assert result.verify()


def test_exact_fraction_inputs_are_coerced_into_the_prime_field():
    result = affine_observable_quotient(
        observation=((Fraction(1, 2), 0),),
        actions=(
            AffineAction("half", ((1, 0), (0, 1)), ("3/2", 0)),
        ),
        prime=5,
    )

    assert result.observation_matrix == ((3, 0),)
    assert result.quotient_biases == ((4,),)
    assert result.verify()


@pytest.mark.parametrize("bad_prime", [0, 1, 4, 9, True, 2**31])
def test_prime_field_rejects_non_primes_and_out_of_range_moduli(bad_prime):
    with pytest.raises(ValueError, match="prime"):
        PrimeField(bad_prime)


@pytest.mark.parametrize("bad_scalar", [True, 1.25, object()])
def test_prime_field_rejects_boolean_float_and_opaque_values(bad_scalar):
    with pytest.raises(TypeError):
        PrimeField(5).coerce(bad_scalar)


def test_noninvertible_rational_denominator_is_refused():
    with pytest.raises(ZeroDivisionError, match="not invertible"):
        PrimeField(5).coerce(Fraction(1, 5))


def test_invalid_action_shapes_and_duplicate_names_are_rejected():
    with pytest.raises(ValueError, match="square"):
        affine_observable_quotient(
            observation=((1, 0),),
            actions=(AffineAction("bad", ((1, 0),), (0, 0)),),
            prime=5,
        )
    with pytest.raises(ValueError, match="bias"):
        affine_observable_quotient(
            observation=((1, 0),),
            actions=(AffineAction("bad", ((1, 0), (0, 1)), (1,)),),
            prime=5,
        )
    with pytest.raises(ValueError, match="unique"):
        affine_observable_quotient(
            observation=((1, 0),),
            actions=(
                AffineAction("same", ((1, 0), (0, 1)), (0, 0)),
                AffineAction("same", ((1, 0), (0, 1)), (0, 0)),
            ),
            prime=5,
        )


def test_forged_quotient_action_bias_or_decoder_fails_verification():
    result = affine_observable_quotient(
        observation=((1, 0),),
        actions=(AffineAction("mix", ((1, 1), (0, 1)), (3, 4)),),
        prime=5,
    )

    forged_action = replace(
        result,
        quotient_actions=(((0, 0), (0, 1)),),
    )
    forged_bias = replace(
        result,
        quotient_biases=((0, 0),),
    )
    forged_decoder = replace(
        result,
        observation_decoder=((0, 1),),
    )
    assert not forged_action.verify()
    assert not forged_bias.verify()
    assert not forged_decoder.verify()


def test_closure_basis_is_canonical_under_equivalent_observation_generators():
    first = affine_observable_quotient(
        observation=((1, 0),),
        actions=(AffineAction("mix", ((1, 1), (0, 1)), (0, 0)),),
        prime=5,
    )
    second = affine_observable_quotient(
        observation=((2, 0), (3, 0)),
        actions=(AffineAction("mix", ((1, 1), (0, 1)), (0, 0)),),
        prime=5,
    )

    assert first.basis == second.basis
    assert first.quotient_actions == second.quotient_actions
    assert first.quotient_biases == second.quotient_biases
    assert first.observation_decoder != second.observation_decoder


@pytest.mark.parametrize(
    "bad_action",
    [
        AffineAction("string-matrix", ("10", "01"), (0, 0)),
        AffineAction("string-bias", ((1, 0), (0, 1)), "01"),
    ],
)
def test_affine_action_rejects_string_shaped_matrices_and_biases(bad_action):
    with pytest.raises(ValueError):
        affine_observable_quotient(
            observation=((1, 0),),
            actions=(bad_action,),
            prime=5,
        )

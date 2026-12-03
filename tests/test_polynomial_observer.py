from itertools import product

import pytest

from structural_vision.affine_observer import PrimeField
from structural_vision.polynomial_observer import (
    Polynomial,
    PolynomialAction,
    PolynomialObservableQuotient,
    PolynomialObserverLimits,
    PolynomialObserverRefused,
    build_polynomial_observer_quotient,
)
from structural_vision.quotient import FiniteObservationSystem, minimize_future_observer


def variable(prime, dimension, index):
    return Polynomial.variable(prime, dimension, index)


def poly(prime, dimension, *terms):
    return Polynomial.from_records(prime, dimension, terms)


def direct_step(action, state):
    return tuple(coordinate.evaluate(state) for coordinate in action.coordinates)


def test_nonlinear_koopman_closure_separates_feature_rank_from_observable_classes():
    # F(x,y)=(x,x*y), observed h=y. U(h)=x*y and U(x*y)=x*y.
    # The exact Koopman function-space rank is 2, but the Moore observer
    # has three future-behaviour classes.
    x = variable(2, 2, 0)
    y = variable(2, 2, 1)
    xy = poly(2, 2, ((1, (1, 1)),))
    action = PolynomialAction("nonlinear-shear", (x, xy))

    result = build_polynomial_observer_quotient(
        (y,),
        (action,),
        prime=2,
        state_dimension=2,
    )

    assert result.feature_dimension == 2
    assert result.total_basis_terms == 2
    assert result.source_state_count == 4
    assert result.verify()
    assert result.predict((0, 0), ("nonlinear-shear",) * 4) == (0,)
    assert result.predict((0, 1), ("nonlinear-shear",) * 4) == (0,)
    assert result.predict((1, 0), ("nonlinear-shear",) * 4) == (0,)
    assert result.predict((1, 1), ("nonlinear-shear",) * 4) == (1,)

    state_names = {
        state: f"s{state[0]}{state[1]}"
        for state in product(range(2), repeat=2)
    }
    transitions = {
        (state_names[state], "nonlinear-shear"): state_names[
            direct_step(action, state)
        ]
        for state in state_names
    }
    system = FiniteObservationSystem(
        states=tuple(state_names.values()),
        actions=("nonlinear-shear",),
        transitions=transitions,
        observations={
            state_names[state]: str(y.evaluate(state))
            for state in state_names
        },
    )
    moore = minimize_future_observer(system)
    assert moore.state_count == 3
    assert result.feature_dimension != moore.state_count


def test_nonlinear_two_action_koopman_matrices_reproduce_every_short_word():
    # F_a(x,y)=(y,x*y), F_b(x,y)=(x+y,y), observed h=x.
    x = variable(2, 2, 0)
    y = variable(2, 2, 1)
    xy = poly(2, 2, ((1, (1, 1)),))
    xor_xy = poly(2, 2, ((1, (1, 0)), (1, (0, 1))))
    actions = (
        PolynomialAction("multiply-swap", (y, xy)),
        PolynomialAction("xor-first", (xor_xy, y)),
    )

    result = build_polynomial_observer_quotient(
        (x,),
        actions,
        prime=2,
        state_dimension=2,
    )
    assert result.feature_dimension == 3
    assert result.verify()

    for state in product(range(2), repeat=2):
        for length in range(7):
            for word in product(result.action_names, repeat=length):
                current = state
                for action_name in word:
                    action = actions[result.action_names.index(action_name)]
                    current = direct_step(action, current)
                assert result.predict(state, word) == (current[0],)


def test_feature_transition_commutes_with_nonlinear_source_step():
    x = variable(3, 2, 0)
    y = variable(3, 2, 1)
    action = PolynomialAction(
        "quadratic",
        (
            poly(3, 2, ((1, (1, 0)), (1, (0, 2)))),
            poly(3, 2, ((1, (0, 1)), (2, (1, 1)))),
        ),
    )
    result = build_polynomial_observer_quotient(
        (x, y),
        (action,),
        prime=3,
        state_dimension=2,
    )

    for state in product(range(3), repeat=2):
        feature = result.project_state(state)
        source_next = result.source_step("quadratic", state)
        quotient_next = result.advance("quadratic", feature)
        assert quotient_next == result.project_state(source_next)
        assert result.decode_observations(quotient_next) == source_next


def test_reduced_polynomial_representatives_are_unique_over_prime_field():
    x = Polynomial(3, 1, (((4,), 1),))
    expected = Polynomial(3, 1, (((2,), 1),))
    assert x == expected
    assert x.evaluate((2,)) == expected.evaluate((2,))
    assert Polynomial(2, 1, (((19,), 1),)) == variable(2, 1, 0)


def test_exact_rational_coefficients_reduce_into_prime_field():
    value = Polynomial.from_records(5, 1, (("1/2", (0,)), ("3/2", (0,))))
    # 1/2 + 3/2 = 2 in GF(5).
    assert value.terms == (((0,), 2),)
    assert value.evaluate((3,)) == 2


def test_no_action_ground_has_only_the_observation_span():
    x = variable(5, 2, 0)
    y = variable(5, 2, 1)
    xy = poly(5, 2, ((1, (1, 1)),))
    result = build_polynomial_observer_quotient(
        (x, y, xy),
        (),
        prime=5,
        state_dimension=2,
    )

    assert result.feature_dimension == 3
    assert result.action_matrices == ()
    assert result.predict((2, 3)) == (2, 3, 1)
    assert result.verify()


def test_zero_observation_function_has_zero_dimensional_feature_space():
    zero = Polynomial.zero(2, 2)
    x = variable(2, 2, 0)
    y = variable(2, 2, 1)
    action = PolynomialAction("rotate", (y, x))
    result = build_polynomial_observer_quotient(
        (zero,),
        (action,),
        prime=2,
        state_dimension=2,
    )

    assert result.feature_dimension == 0
    assert result.basis == ()
    assert result.action_matrices == (((),),)
    assert result.observation_decoder == ((),)
    assert result.predict((1, 0), ("rotate",) * 8) == (0,)
    assert result.verify()


def test_quotient_serialization_and_memory_estimate_are_deterministic():
    x = variable(2, 2, 0)
    y = variable(2, 2, 1)
    action = PolynomialAction("swap", (y, x))
    result = build_polynomial_observer_quotient(
        (x,),
        (action,),
        prime=2,
        state_dimension=2,
    )

    payload = result.to_dict()
    assert payload["state_enumeration"] == "not-performed"
    assert payload["equivalence_scope"] == "all-finite-action-words"
    assert payload["feature_dimension"] == result.feature_dimension
    assert result.memory_estimate_bytes > 0
    assert payload == result.to_dict()


def test_feature_rank_support_work_and_closure_limits_refuse_without_truncation():
    x = variable(2, 2, 0)
    y = variable(2, 2, 1)
    xy = poly(2, 2, ((1, (1, 1)),))
    action = PolynomialAction("multiply", (x, xy))

    with pytest.raises(PolynomialObserverRefused, match="feature-rank"):
        build_polynomial_observer_quotient(
            (y,),
            (action,),
            prime=2,
            state_dimension=2,
            limits=PolynomialObserverLimits(max_features=1),
        )
    with pytest.raises(PolynomialObserverRefused, match="work budget"):
        build_polynomial_observer_quotient(
            (y,),
            (action,),
            prime=2,
            state_dimension=2,
            limits=PolynomialObserverLimits(max_work_units=0),
        )
    with pytest.raises(PolynomialObserverRefused, match="closure-round"):
        build_polynomial_observer_quotient(
            (y,),
            (action,),
            prime=2,
            state_dimension=2,
            limits=PolynomialObserverLimits(max_closure_rounds=1),
        )
    with pytest.raises(PolynomialObserverRefused, match="support"):
        build_polynomial_observer_quotient(
            (poly(2, 2, ((1, (1, 0)), (1, (0, 1)))),),
            (),
            prime=2,
            state_dimension=2,
            limits=PolynomialObserverLimits(max_terms_per_polynomial=1),
        )


def test_boolean_binary_increment_exposes_exponential_rank_and_budget_refusal():
    # F(x0,...,x3) is four-bit modular increment; observe the highest bit.
    variables = tuple(variable(2, 4, i) for i in range(4))
    one = Polynomial.one(2, 4)
    coordinates = []
    carry = one
    for i, bit in enumerate(variables):
        coordinates.append(bit.add(carry))
        carry = carry.multiply(
            bit,
            meter=__import__(
                "structural_vision.polynomial_observer",
                fromlist=["_PolynomialWorkMeter"],
            )._PolynomialWorkMeter(PolynomialObserverLimits()),
            limits=PolynomialObserverLimits(),
        )
    increment = PolynomialAction("increment", tuple(coordinates))
    highest_bit = variables[3]
    result = build_polynomial_observer_quotient(
        (highest_bit,),
        (increment,),
        prime=2,
        state_dimension=4,
        limits=PolynomialObserverLimits(
            max_features=32,
            max_work_units=2_000_000,
            max_terms_per_polynomial=1_000,
            max_total_basis_terms=20_000,
            max_closure_rounds=33,
        ),
    )
    assert result.feature_dimension == 9
    assert result.verify()


def test_forged_basis_matrix_or_decoder_fails_independent_verification():
    from dataclasses import replace

    x = variable(2, 2, 0)
    y = variable(2, 2, 1)
    action = PolynomialAction("swap", (y, x))
    result = build_polynomial_observer_quotient(
        (x,),
        (action,),
        prime=2,
        state_dimension=2,
    )

    forged_matrix = replace(
        result,
        action_matrices=(((0,) * result.feature_dimension,) * result.feature_dimension,),
    )
    forged_decoder = replace(
        result,
        observation_decoder=tuple(
            tuple(0 for _ in range(result.feature_dimension))
            for _ in result.observation_decoder
        ),
    )
    forged_work = replace(result, work_units=-1)
    assert not forged_matrix.verify()
    assert not forged_decoder.verify()
    assert not forged_work.verify()


@pytest.mark.parametrize("bad", [True, 0.5, object()])
def test_polynomial_coefficients_reject_inexact_or_non_scalar_inputs(bad):
    with pytest.raises((TypeError, ValueError)):
        Polynomial.from_records(5, 1, ((bad, (0,)),))


def test_polynomial_ring_and_action_shapes_are_strict():
    with pytest.raises(ValueError, match="prime"):
        Polynomial.zero(4, 1)

    with pytest.raises(ValueError, match="dimension"):
        Polynomial(2, 2, (((1,), 1),))

    x = variable(2, 2, 0)
    with pytest.raises(ValueError, match="coordinate count"):
        build_polynomial_observer_quotient(
            (x,),
            (PolynomialAction("bad", (x,)),),
            prime=2,
            state_dimension=2,
        )

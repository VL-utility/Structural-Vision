from itertools import product

import pytest

from structural_vision.polynomial_identification import (
    PolynomialIdentificationLimits,
    PolynomialIdentificationRefused,
    PolynomialIdentificationStatus,
    PolynomialTransitionSample,
    identify_polynomial_actions,
)


def samples_for(action, name, states):
    return tuple(
        PolynomialTransitionSample(
            action=name,
            state=state,
            next_state=action(state),
        )
        for state in states
    )


def test_unisolvent_trace_set_identifies_unique_affine_action_exactly():
    def law(state):
        x, y = state
        return ((x + y) % 2, x)

    inputs = ((0, 0), (1, 0), (0, 1))
    samples = samples_for(law, "rotate-xor", inputs)
    result = identify_polynomial_actions(
        samples,
        ("rotate-xor",),
        prime=2,
        state_dimension=2,
        max_total_degree=1,
    )

    assert result.status is PolynomialIdentificationStatus.UNIQUE
    assert result.unique
    assert len(result.monomials) == 3
    assert result.verify(samples, ("rotate-xor",))
    action = result.candidate_actions[0]
    for state in product(range(2), repeat=2):
        assert tuple(poly.evaluate(state) for poly in action.coordinates) == law(state)


def test_underdetermined_trace_set_returns_nullspace_and_exact_distinguishing_inputs():
    def observed_law(state):
        x, _y = state
        return (x, 0)

    training_states = ((0, 0), (1, 0))
    samples = samples_for(observed_law, "hidden", training_states)
    result = identify_polynomial_actions(
        samples,
        ("hidden",),
        prime=2,
        state_dimension=2,
        max_total_degree=1,
    )

    assert result.status is PolynomialIdentificationStatus.UNDERDETERMINED
    assert not result.unique
    assert result.verify(samples, ("hidden",))
    assert result.distinguishing_queries

    action_fit = result.action_fits[0]
    for coordinate_index, fit in enumerate(action_fit.coordinates):
        assert fit.nullspace_basis
        for query in fit.distinguishing_queries:
            assert query.action == "hidden"
            assert query.coordinate_index == coordinate_index
            assert query.candidate_value != query.alternative_value
            assert query.state not in training_states
            for sample in samples:
                assert fit.candidate.evaluate(sample.state) == sample.next_state[coordinate_index]
                assert all(
                    candidate.add(direction).evaluate(sample.state)
                    == sample.next_state[coordinate_index]
                    for direction in fit.nullspace_basis
                    for candidate in (fit.candidate,)
                )
            assert query.candidate_value == fit.candidate.evaluate(query.state)
            direction = fit.nullspace_basis[query.nullspace_index]
            assert query.alternative_value == fit.candidate.add(direction).evaluate(query.state)


def test_bounded_quadratic_hypothesis_identifies_a_nonlinear_finite_field_map():
    def law(state):
        x, y = state
        return (x, (x * y) % 2)

    samples = samples_for(
        law,
        "nonlinear-shear",
        tuple(product(range(2), repeat=2)),
    )
    result = identify_polynomial_actions(
        samples,
        ("nonlinear-shear",),
        prime=2,
        state_dimension=2,
        max_total_degree=2,
    )

    assert result.unique
    assert len(result.monomials) == 4
    assert result.verify(samples, ("nonlinear-shear",))
    for state in product(range(2), repeat=2):
        assert tuple(
            polynomial.evaluate(state)
            for polynomial in result.candidate_actions[0].coordinates
        ) == law(state)


def test_identification_is_scoped_to_total_degree_hypothesis_class():
    def law(state):
        x, y = state
        return ((x + y) % 2, x)

    # Three unisolvent points uniquely determine the affine hypothesis.
    # The larger quadratic class has one unobserved degree-two direction.
    samples = samples_for(
        law,
        "affine",
        ((0, 0), (1, 0), (0, 1)),
    )
    linear_result = identify_polynomial_actions(
        samples,
        ("affine",),
        prime=2,
        state_dimension=2,
        max_total_degree=1,
    )
    quadratic_result = identify_polynomial_actions(
        samples,
        ("affine",),
        prime=2,
        state_dimension=2,
        max_total_degree=2,
    )

    assert linear_result.status is PolynomialIdentificationStatus.UNIQUE
    assert quadratic_result.status is PolynomialIdentificationStatus.UNDERDETERMINED
    assert linear_result.monomials != quadratic_result.monomials


def test_empty_trace_set_returns_alternatives_instead_of_inventing_unique_law():
    result = identify_polynomial_actions(
        (),
        ("unseen",),
        prime=3,
        state_dimension=1,
        max_total_degree=1,
    )

    assert result.status is PolynomialIdentificationStatus.UNDERDETERMINED
    assert len(result.action_fits[0].coordinates[0].nullspace_basis) == 2
    assert result.distinguishing_queries
    assert result.verify((), ("unseen",))


def test_conflicting_samples_are_rejected_as_inconsistent():
    samples = (
        PolynomialTransitionSample("step", (0, 0), (0, 0)),
        PolynomialTransitionSample("step", (0, 0), (1, 0)),
    )
    with pytest.raises(
        PolynomialIdentificationRefused,
        match="inconsistent",
    ):
        identify_polynomial_actions(
            samples,
            ("step",),
            prime=2,
            state_dimension=2,
            max_total_degree=1,
        )


def test_exact_rational_sample_coordinates_are_reduced_into_prime_field():
    samples = (
        PolynomialTransitionSample("scale", ("1/2", 0), ("1/2", 0)),
        PolynomialTransitionSample("scale", (0, "1/2"), (0, "1/2")),
        PolynomialTransitionSample("scale", (0, 0), (0, 0)),
    )
    result = identify_polynomial_actions(
        samples,
        ("scale",),
        prime=5,
        state_dimension=2,
        max_total_degree=1,
    )
    assert result.unique
    assert result.candidate_actions[0].coordinates[0].evaluate((2, 0)) == 2
    assert result.candidate_actions[0].coordinates[1].evaluate((0, 2)) == 2


def test_identifier_refuses_unknown_actions_inexact_states_and_bad_degree():
    valid = (PolynomialTransitionSample("step", (0,), (0,)),)
    with pytest.raises(ValueError, match="undeclared"):
        identify_polynomial_actions(
            valid,
            ("other",),
            prime=2,
            state_dimension=1,
            max_total_degree=1,
        )
    with pytest.raises(TypeError):
        identify_polynomial_actions(
            (PolynomialTransitionSample("step", (0.5,), (0,)),),
            ("step",),
            prime=2,
            state_dimension=1,
            max_total_degree=1,
        )
    with pytest.raises(ValueError, match="degree"):
        identify_polynomial_actions(
            valid,
            ("step",),
            prime=2,
            state_dimension=1,
            max_total_degree=2,
        )


def test_identification_respects_sample_monomial_work_and_witness_budgets():
    sample = (PolynomialTransitionSample("step", (0, 0), (0, 0)),)
    with pytest.raises(PolynomialIdentificationRefused, match="sample budget"):
        identify_polynomial_actions(
            sample * 2,
            ("step",),
            prime=2,
            state_dimension=2,
            max_total_degree=1,
            limits=PolynomialIdentificationLimits(max_samples=1),
        )
    with pytest.raises(PolynomialIdentificationRefused, match="monomial budget"):
        identify_polynomial_actions(
            sample,
            ("step",),
            prime=3,
            state_dimension=2,
            max_total_degree=2,
            limits=PolynomialIdentificationLimits(max_monomials=2),
        )
    with pytest.raises(PolynomialIdentificationRefused, match="work budget"):
        identify_polynomial_actions(
            sample,
            ("step",),
            prime=2,
            state_dimension=2,
            max_total_degree=1,
            limits=PolynomialIdentificationLimits(max_work_units=0),
        )
    with pytest.raises(PolynomialIdentificationRefused, match="distinguishing-input search"):
        identify_polynomial_actions(
            (),
            ("step",),
            prime=2,
            state_dimension=2,
            max_total_degree=1,
            limits=PolynomialIdentificationLimits(max_witness_search_units=0),
        )


def test_forged_candidate_or_query_evidence_fails_result_replay():
    from dataclasses import replace

    samples = (
        PolynomialTransitionSample("step", (0, 0), (0, 0)),
        PolynomialTransitionSample("step", (1, 0), (1, 0)),
    )
    result = identify_polynomial_actions(
        samples,
        ("step",),
        prime=2,
        state_dimension=2,
        max_total_degree=1,
    )
    altered_fit = replace(
        result.action_fits[0].coordinates[0],
        design_rank=result.action_fits[0].coordinates[0].design_rank + 1,
    )
    altered_action = replace(
        result.action_fits[0],
        coordinates=(altered_fit,) + result.action_fits[0].coordinates[1:],
    )
    forged = replace(result, action_fits=(altered_action,))
    assert not forged.verify(samples, ("step",))


def test_recovery_queries_form_a_full_rank_basis_for_every_coefficient_ambiguity():
    from itertools import product

    result = identify_polynomial_actions(
        (PolynomialTransitionSample("step", (0, 0), (0, 0)),),
        ("step",),
        prime=2,
        state_dimension=2,
        max_total_degree=1,
    )
    assert not result.unique

    for action_fit in result.action_fits:
        for coordinate_fit in action_fit.coordinates:
            nullity = len(coordinate_fit.nullspace_basis)
            assert len(coordinate_fit.recovery_queries) == nullity
            assert all(
                len(query.nullspace_response) == nullity
                for query in coordinate_fit.recovery_queries
            )
            # Every nonzero affine coefficient choice changes at least one
            # recovery-query result, so no ambiguity survives the whole plan.
            for coefficients in product(range(result.prime), repeat=nullity):
                if not any(coefficients):
                    continue
                assert any(
                    query.predict(coefficients) != query.candidate_value
                    for query in coordinate_fit.recovery_queries
                )


def test_recovery_query_tampering_is_rejected_by_full_result_replay():
    from dataclasses import replace

    result = identify_polynomial_actions(
        (),
        ("unobserved",),
        prime=2,
        state_dimension=2,
        max_total_degree=1,
    )
    fit = result.action_fits[0].coordinates[0]
    altered_query = replace(
        fit.recovery_queries[0],
        query_index=fit.recovery_queries[0].query_index + 10,
    )
    altered_fit = replace(
        fit,
        recovery_queries=(altered_query,) + fit.recovery_queries[1:],
    )
    altered_action = replace(
        result.action_fits[0],
        coordinates=(altered_fit,) + result.action_fits[0].coordinates[1:],
    )
    forged = replace(result, action_fits=(altered_action,))
    assert not forged.verify((), ("unobserved",))

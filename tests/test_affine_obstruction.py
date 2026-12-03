from dataclasses import replace

import pytest

from structural_vision.affine_observer import AffineAction, affine_observable_quotient
from structural_vision.affine_obstruction import obstruct_affine_observations


def identity_action(name="identity", dimension=2):
    matrix = tuple(
        tuple(1 if row == column else 0 for column in range(dimension))
        for row in range(dimension)
    )
    return AffineAction(name, matrix, (0,) * dimension)


def test_missing_target_row_returns_normalized_null_direction_obstruction():
    quotient = affine_observable_quotient(
        observation=((1, 0),),
        actions=(identity_action(),),
        prime=5,
    )
    obstructions = obstruct_affine_observations(
        quotient,
        ((0, 1), (1, 0), (1, 1)),
    )

    assert len(obstructions) == 2
    first, third = obstructions
    assert first.target_row_index == 0
    assert first.target_row == (0, 1)
    assert first.invisible_direction == (0, 1)
    assert first.target_pairing == 1
    assert first.verify(quotient)
    assert third.target_row_index == 2
    assert third.verify(quotient)
    assert all(
        sum(a * b for a, b in zip(row, first.invisible_direction)) % 5 == 0
        for row in quotient.basis
    )
    assert sum(a * b for a, b in zip(first.target_row, first.invisible_direction)) % 5 == 1


def test_sensor_acquisition_constraint_translates_obstruction_to_pairing_condition():
    quotient = affine_observable_quotient(
        observation=((1, 0),),
        actions=(identity_action(),),
        prime=5,
    )
    obstruction = obstruct_affine_observations(quotient, ((0, 1),))[0]
    constraint = obstruction.acquisition_constraint

    assert constraint.verify(quotient)
    assert constraint.satisfied_by_sensor_rows(((1, 0),)) is False
    assert constraint.satisfied_by_sensor_rows(((0, 1),)) is True
    assert constraint.satisfied_by_sensor_rows(((1, 0), (0, 2))) is True
    assert constraint.satisfied_by_sensor_rows(()) is False
    assert constraint.to_dict()["sufficiency"] == "necessary-for-this-obstruction-only"


def test_no_obstruction_is_returned_when_future_closure_recovers_hidden_coordinate():
    quotient = affine_observable_quotient(
        observation=((1, 0),),
        actions=(
            AffineAction("mix", ((1, 1), (0, 1)), (2, 3)),
        ),
        prime=5,
    )

    assert quotient.observable_dimension == 2
    assert obstruct_affine_observations(quotient, ((0, 1),)) == ()


def test_zero_observer_space_still_has_exact_standard_basis_obstructions():
    quotient = affine_observable_quotient(
        observation=((0, 0, 0),),
        actions=(),
        prime=3,
    )
    obstruction = obstruct_affine_observations(
        quotient, ((0, 1, 0),)
    )[0]

    assert quotient.observable_dimension == 0
    assert obstruction.invisible_direction == (0, 1, 0)
    assert obstruction.verify(quotient)


def test_rational_target_rows_are_reduced_exactly_in_the_prime_field():
    quotient = affine_observable_quotient(
        observation=((1, 0),),
        actions=(identity_action(),),
        prime=5,
    )
    obstruction = obstruct_affine_observations(
        quotient, (("0", "2/3"),)
    )[0]

    assert obstruction.target_row == (0, 4)
    assert obstruction.invisible_direction == (0, 4)
    assert obstruction.target_pairing == 1
    assert obstruction.verify(quotient)


def test_forged_obstruction_and_constraint_fail_verification():
    quotient = affine_observable_quotient(
        observation=((1, 0),),
        actions=(identity_action(),),
        prime=5,
    )
    obstruction = obstruct_affine_observations(quotient, ((0, 1),))[0]

    forged_direction = replace(
        obstruction,
        invisible_direction=(1, 0),
    )
    forged_target = replace(
        obstruction,
        target_row=(1, 0),
    )
    assert not forged_direction.verify(quotient)
    assert not forged_target.verify(quotient)

    constraint = obstruction.acquisition_constraint
    forged_constraint = replace(
        constraint,
        invisible_direction=(1, 0),
    )
    assert not forged_constraint.verify(quotient)


def test_invalid_obstruction_request_is_refused():
    quotient = affine_observable_quotient(
        observation=((1, 0),),
        actions=(identity_action(),),
        prime=5,
    )
    with pytest.raises(ValueError, match="required observation matrix"):
        obstruct_affine_observations(quotient, ((1,),))
    with pytest.raises(TypeError):
        obstruct_affine_observations(object(), ((0, 1),))

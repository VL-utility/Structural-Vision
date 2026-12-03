from fractions import Fraction

import pytest

from structural_vision.affine_observer import AffineAction
from structural_vision.affine_measurement import (
    AffineSensorOption,
    minimum_cost_affine_sensors,
)


def shear_ground():
    return (
        5,
        3,
        ((1, 0, 0),),
        (AffineAction(
            "shear-y",
            ((1, 0, 0), (0, 1, 1), (0, 0, 1)),
            (0, 0, 0),
        ),),
    )


def test_minimum_cost_sensor_is_evaluated_after_future_action_closure():
    prime, dimension, base, actions = shear_ground()
    options = (
        AffineSensorOption("z-cheap", ((0, 0, 1),), Fraction(1)),
        AffineSensorOption("y-medium", ((0, 1, 0),), Fraction(3)),
        AffineSensorOption("hybrid", ((0, 1, 1),), Fraction(2)),
        AffineSensorOption("both-expensive", ((0, 1, 0), (0, 0, 1)), Fraction(5)),
    )
    plan = minimum_cost_affine_sensors(
        prime=prime,
        state_dimension=dimension,
        base_observation=base,
        actions=actions,
        options=options,
        required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )

    assert plan is not None
    assert plan.selected_names == ("hybrid",)
    assert plan.total_cost == Fraction(2)
    assert plan.quotient.observable_dimension == 3
    assert plan.quotient.preserves_observations(
        ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    )
    assert plan.searched_subsets == 16
    assert plan.verify()


def test_action_closure_is_the_reason_hybrid_sensor_suffices():
    prime, dimension, base, actions = shear_ground()
    target = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    hybrid = AffineSensorOption("hybrid", ((0, 1, 1),), 2)

    with_action = minimum_cost_affine_sensors(
        prime=prime,
        state_dimension=dimension,
        base_observation=base,
        actions=actions,
        options=(hybrid,),
        required_observation=target,
    )
    without_action = minimum_cost_affine_sensors(
        prime=prime,
        state_dimension=dimension,
        base_observation=base,
        actions=(
            AffineAction("identity", ((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0, 0, 0)),
        ),
        options=(hybrid,),
        required_observation=target,
    )

    assert with_action is not None
    assert with_action.quotient.observable_dimension == 3
    assert without_action is None


def test_cost_ceiling_can_make_the_target_infeasible():
    prime, dimension, base, actions = shear_ground()
    options = (
        AffineSensorOption("z-cheap", ((0, 0, 1),), 1),
        AffineSensorOption("hybrid", ((0, 1, 1),), 2),
    )
    plan = minimum_cost_affine_sensors(
        prime=prime,
        state_dimension=dimension,
        base_observation=base,
        actions=actions,
        options=options,
        required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        max_cost=1,
    )
    assert plan is None


def test_exact_cost_ties_are_resolved_by_lexicographic_sensor_name_tuple():
    identity = AffineAction(
        "identity",
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        (0, 0, 0),
    )
    plan = minimum_cost_affine_sensors(
        prime=5,
        state_dimension=3,
        base_observation=((1, 0, 0),),
        actions=(identity,),
        options=(
            AffineSensorOption("b-y", ((0, 1, 0),), 1),
            AffineSensorOption("a-y", ((0, 1, 0),), 1),
            AffineSensorOption("z", ((0, 0, 1),), 1),
        ),
        required_observation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    )

    assert plan is not None
    assert plan.selected_names == ("a-y", "z")
    assert plan.total_cost == 2
    assert plan.verify()


def test_base_observation_can_satisfy_target_without_new_sensors():
    plan = minimum_cost_affine_sensors(
        prime=5,
        state_dimension=2,
        base_observation=((1, 0), (0, 1)),
        actions=(),
        options=(),
        required_observation=((1, 0), (0, 1)),
    )

    assert plan is not None
    assert plan.selected_names == ()
    assert plan.total_cost == 0
    assert plan.searched_subsets == 1
    assert plan.verify()


@pytest.mark.parametrize("bad_cost", [True, 0.5, -1, object()])
def test_sensor_costs_must_be_exact_nonnegative_rationals(bad_cost):
    with pytest.raises((TypeError, ValueError)):
        AffineSensorOption("bad", ((1, 0),), bad_cost)


def test_sensor_options_must_be_unique_bounded_and_well_shaped():
    prime, dimension, base, actions = shear_ground()
    with pytest.raises(ValueError, match="unique"):
        minimum_cost_affine_sensors(
            prime=prime,
            state_dimension=dimension,
            base_observation=base,
            actions=actions,
            options=(
                AffineSensorOption("same", ((0, 1, 0),), 1),
                AffineSensorOption("same", ((0, 0, 1),), 2),
            ),
            required_observation=((1, 0, 0),),
        )

    with pytest.raises(ValueError, match="columns"):
        minimum_cost_affine_sensors(
            prime=prime,
            state_dimension=dimension,
            base_observation=base,
            actions=actions,
            options=(AffineSensorOption("bad", ((1, 0),), 1),),
            required_observation=((1, 0, 0),),
        )

    too_many = tuple(
        AffineSensorOption(f"s{i:02}", ((1, 0, 0),), 1)
        for i in range(17)
    )
    with pytest.raises(ValueError, match="limit"):
        minimum_cost_affine_sensors(
            prime=prime,
            state_dimension=dimension,
            base_observation=base,
            actions=actions,
            options=too_many,
            required_observation=((1, 0, 0),),
        )


def test_forged_optimality_trace_or_selection_fails_replay():
    plan = minimum_cost_affine_sensors(
        prime=5,
        state_dimension=2,
        base_observation=((1, 0),),
        actions=(
            AffineAction("identity", ((1, 0), (0, 1)), (0, 0)),
        ),
        options=(
            AffineSensorOption("hidden", ((0, 1),), 3),
        ),
        required_observation=((1, 0), (0, 1)),
    )
    assert plan is not None
    assert plan.verify()

    altered = plan.__class__(
        prime=plan.prime,
        state_dimension=plan.state_dimension,
        base_observation=plan.base_observation,
        required_observation=plan.required_observation,
        actions=plan.actions,
        options=plan.options,
        max_cost=plan.max_cost,
        selected_names=(),
        total_cost=Fraction(0),
        quotient=plan.quotient,
        evaluations=plan.evaluations,
    )
    assert not altered.verify()

from dataclasses import replace
from fractions import Fraction

import pytest

from structural_vision.quotient import FiniteObservationSystem
from structural_vision.ground_refinement import (
    GroundGuidedStatus,
    refine_weighted_against_ground,
)


def cycle_ground(size=4):
    states = tuple(range(size))
    actions = ("a",)
    transitions = {
        (state, "a"): (state + 1) % size
        for state in states
    }
    return FiniteObservationSystem(
        states=states,
        actions=actions,
        transitions=transitions,
        observations={state: "opaque" for state in states},
    )


def test_counterexamples_expand_hankel_window_until_all_word_certificate():
    source = cycle_ground(4)
    outputs = {0: 1, 1: 2, 2: 3, 3: 4}
    result = refine_weighted_against_ground(
        source, outputs, initial_state=0, max_refinements=12
    )

    assert result.status is GroundGuidedStatus.CERTIFIED
    assert result.certified
    assert result.refinements_used >= 1
    assert all(step.rank_after >= step.rank_before for step in result.steps)
    assert result.model.closure_verified
    assert result.verify(source, outputs, max_refinements=12)

    for length in range(40):
        assert result.model.predict(("a",) * length) == Fraction(outputs[length % 4])


def test_zero_refinement_budget_returns_unknown_with_a_counterexample():
    source = cycle_ground(4)
    outputs = {0: 1, 1: 2, 2: 3, 3: 4}
    result = refine_weighted_against_ground(
        source, outputs, initial_state=0, max_refinements=0
    )

    assert result.status is GroundGuidedStatus.BUDGET_EXHAUSTED
    assert not result.certified
    assert result.last_counterexample is not None
    assert result.last_ground_output != result.last_candidate_output
    assert result.verify(source, outputs, max_refinements=0)


def test_constant_output_ground_is_certified_without_refinement():
    source = cycle_ground(4)
    outputs = {state: 7 for state in source.states}
    result = refine_weighted_against_ground(
        source, outputs, initial_state=0
    )

    assert result.status is GroundGuidedStatus.CERTIFIED
    assert result.refinements_used == 0
    assert result.model.predict(("a",) * 100) == Fraction(7)
    assert result.verify(source, outputs, max_refinements=16)


def test_source_ground_is_not_mutated_by_refinement():
    source = cycle_ground(4)
    outputs = {0: 1, 1: 2, 2: 3, 3: 4}
    before = dict(source.transitions)

    refine_weighted_against_ground(
        source, outputs, initial_state=0, max_refinements=12
    )

    assert dict(source.transitions) == before


@pytest.mark.parametrize("bad", [-1, True, 1.5, "2", 257])
def test_refinement_limit_is_validated(bad):
    source = cycle_ground(2)
    with pytest.raises(ValueError, match="max_refinements"):
        refine_weighted_against_ground(
            source, {0: 1, 1: 2}, initial_state=0, max_refinements=bad
        )


def test_missing_output_or_initial_state_is_rejected():
    source = cycle_ground(3)
    with pytest.raises(ValueError, match="every Ground state"):
        refine_weighted_against_ground(
            source, {0: 1}, initial_state=0
        )
    with pytest.raises(KeyError):
        refine_weighted_against_ground(
            source, {0: 1, 1: 2, 2: 3}, initial_state=99
        )


def test_forged_refinement_result_fails_replay():
    source = cycle_ground(4)
    outputs = {0: 1, 1: 2, 2: 3, 3: 4}
    result = refine_weighted_against_ground(
        source, outputs, initial_state=0, max_refinements=12
    )
    forged = replace(result, status=GroundGuidedStatus.STALLED)
    assert not forged.verify(source, outputs, max_refinements=12)

from dataclasses import replace

import pytest

from structural_vision.bounded_quotient import minimize_bounded_future_observer
from structural_vision.quotient import FiniteObservationSystem


def delayed_divergence_system():
    states = ("s0", "s1", "m0", "m1", "x", "y")
    actions = ("advance",)
    transitions = {
        ("s0", "advance"): "m0",
        ("s1", "advance"): "m1",
        ("m0", "advance"): "x",
        ("m1", "advance"): "y",
        ("x", "advance"): "x",
        ("y", "advance"): "y",
    }
    observations = {
        "s0": "same",
        "s1": "same",
        "m0": "same",
        "m1": "same",
        "x": "left",
        "y": "right",
    }
    return FiniteObservationSystem(states, actions, transitions, observations)


def test_horizon_zero_only_preserves_current_observation():
    source = delayed_divergence_system()
    quotient = minimize_bounded_future_observer(source, 0)

    assert quotient.block_of["s0"] == quotient.block_of["s1"]
    assert quotient.block_of["x"] != quotient.block_of["y"]
    assert quotient.distinguishing_word(source, "s0", "s1") is None
    assert quotient.distinguishing_word(source, "x", "y") == ()
    assert quotient.transition_target_horizon is None
    assert quotient.transitions_to_previous == ()
    assert quotient.verify(source)


def test_finite_horizon_splits_only_when_a_word_within_the_bound_distinguishes():
    source = delayed_divergence_system()
    horizon_one = minimize_bounded_future_observer(source, 1)
    horizon_two = minimize_bounded_future_observer(source, 2)

    assert horizon_one.block_of["s0"] == horizon_one.block_of["s1"]
    assert horizon_one.distinguishing_word(source, "s0", "s1") is None

    assert horizon_two.block_of["s0"] != horizon_two.block_of["s1"]
    assert horizon_two.distinguishing_word(source, "s0", "s1") == (
        "advance",
        "advance",
    )
    assert horizon_two.verify(source)


def test_layered_transition_targets_previous_horizon_not_top_partition():
    source = delayed_divergence_system()
    quotient = minimize_bounded_future_observer(source, 2)

    assert quotient.transition_target_horizon == 1
    rep_index = quotient.representatives.index("s0")
    target_block = quotient.transitions_to_previous[rep_index][0]
    assert target_block == quotient.partitions[1]["m0"]
    assert target_block != quotient.partitions[1]["m1"]


def test_large_requested_horizon_saturates_without_losing_requested_bound():
    source = delayed_divergence_system()
    quotient = minimize_bounded_future_observer(source, 1_000_000)

    assert quotient.horizon == 1_000_000
    assert quotient.effective_horizon <= len(source.states) - 1
    assert quotient.block_of["s0"] != quotient.block_of["s1"]
    assert quotient.transition_target_horizon == 999_999
    assert quotient.verify(source)


def test_horizon_quotient_verifier_rejects_a_forged_transition_row():
    source = delayed_divergence_system()
    quotient = minimize_bounded_future_observer(source, 2)
    forged = replace(
        quotient,
        transitions_to_previous=((999,),) + quotient.transitions_to_previous[1:],
    )
    assert not forged.verify(source)


@pytest.mark.parametrize("horizon", [-1, True, 1.5, "2"])
def test_horizon_must_be_a_non_negative_integer(horizon):
    with pytest.raises(ValueError, match="horizon"):
        minimize_bounded_future_observer(delayed_divergence_system(), horizon)


def test_empty_finite_system_has_an_empty_bounded_quotient():
    source = FiniteObservationSystem((), (), {}, {})
    quotient = minimize_bounded_future_observer(source, 4)

    assert quotient.state_count == 0
    assert quotient.effective_horizon == 0
    assert quotient.partitions == ({},)
    assert quotient.verify(source)


def test_horizon_partition_matches_exhaustive_word_observations():
    source = delayed_divergence_system()
    for horizon in range(4):
        quotient = minimize_bounded_future_observer(source, horizon)
        for left in source.states:
            for right in source.states:
                equivalent = True
                frontier = [(left, right, 0)]
                seen = {(left, right)}
                while frontier:
                    first, second, depth = frontier.pop()
                    if source.observations[first] != source.observations[second]:
                        equivalent = False
                        break
                    if depth == horizon:
                        continue
                    for action in source.actions:
                        pair = (
                            source.transitions[(first, action)],
                            source.transitions[(second, action)],
                        )
                        if pair not in seen:
                            seen.add(pair)
                            frontier.append((pair[0], pair[1], depth + 1))
                assert (quotient.block_of[left] == quotient.block_of[right]) == equivalent

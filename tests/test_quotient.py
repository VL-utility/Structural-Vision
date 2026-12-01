import pytest

from structural_vision.quotient import (
    FiniteObservationSystem,
    minimize_future_observer,
)


def equivalent_pair() -> FiniteObservationSystem:
    states = ("a0", "a1", "b")
    actions = ("stay", "jump")
    transitions = {
        ("a0", "stay"): "a0",
        ("a1", "stay"): "a1",
        ("b", "stay"): "b",
        ("a0", "jump"): "b",
        ("a1", "jump"): "b",
        ("b", "jump"): "b",
    }
    observations = {"a0": "same", "a1": "same", "b": "other"}
    return FiniteObservationSystem(states, actions, transitions, observations)


def test_future_quotient_merges_only_future_indistinguishable_states() -> None:
    source = equivalent_pair()
    quotient = minimize_future_observer(source)

    assert quotient.state_count == 2
    assert quotient.block_of["a0"] == quotient.block_of["a1"]
    assert quotient.block_of["a0"] != quotient.block_of["b"]
    assert quotient.distinguishing_word(source, "a0", "a1") is None
    assert quotient.distinguishing_word(source, "a0", "b") == ()
    assert quotient.verify(source)


def test_future_quotient_splits_when_successor_observations_diverge() -> None:
    source = equivalent_pair()
    changed = dict(source.transitions)
    changed[("a1", "jump")] = "a1"
    divergent = FiniteObservationSystem(
        source.states, source.actions, changed, source.observations
    )

    quotient = minimize_future_observer(divergent)
    assert quotient.state_count == 3
    assert quotient.block_of["a0"] != quotient.block_of["a1"]
    assert quotient.distinguishing_word(divergent, "a0", "a1") == ("jump",)


def test_finite_system_requires_total_transitions() -> None:
    with pytest.raises(ValueError, match="total"):
        FiniteObservationSystem(
            ("a", "b"),
            ("x",),
            {("a", "x"): "b"},
            {"a": 0, "b": 0},
        )


def test_finite_observation_system_rejects_extra_transition_entries():
    source = equivalent_pair()
    changed = dict(source.transitions)
    changed[("extra", "stay")] = "a0"
    with pytest.raises(ValueError, match="exactly one successor"):
        FiniteObservationSystem(
            source.states, source.actions, changed, source.observations
        )


def test_finite_observation_system_freezes_source_mappings():
    source = equivalent_pair()
    transitions = dict(source.transitions)
    observations = dict(source.observations)
    system = FiniteObservationSystem(
        source.states, source.actions, transitions, observations
    )
    transitions[("a0", "stay")] = "b"
    observations["a0"] = "changed"
    assert system.transitions[("a0", "stay")] == "a0"
    assert system.observations["a0"] == "same"

    quotient = minimize_future_observer(system)
    with pytest.raises(TypeError):
        quotient.block_of["a0"] = 99

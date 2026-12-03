from fractions import Fraction

from structural_vision.quotient import FiniteObservationSystem
from structural_vision.weighted_automata import build_rational_wfa
from structural_vision.weighted_equivalence import (
    WeightedEquivalenceStatus,
    verify_weighted_equivalence,
)


def cycle_ground(outputs):
    states = tuple(f"s{index}" for index in range(len(outputs)))
    actions = ("advance",)
    transitions = {
        (state, "advance"): states[(index + 1) % len(states)]
        for index, state in enumerate(states)
    }
    source = FiniteObservationSystem(
        states=states,
        actions=actions,
        transitions=transitions,
        observations={state: "opaque" for state in states},
    )
    return source, dict(zip(states, outputs))


def test_periodic_weighted_ground_is_certified_for_all_action_words():
    source, outputs = cycle_ground((1, 2, 3))
    initial = source.states[0]

    def weight(word):
        state = initial
        for action in word:
            state = source.transitions[(state, action)]
        return outputs[state]

    words = tuple(("advance",) * length for length in range(4))
    candidate = build_rational_wfa(
        source.actions, words, words, weight
    )
    result = verify_weighted_equivalence(
        source, outputs, candidate, initial_state=initial
    )

    assert result.status is WeightedEquivalenceStatus.EQUIVALENT
    assert result.equivalent
    assert result.counterexample is None
    assert result.reachable_difference_rank > 0
    assert result.verify(source, outputs, candidate)


def test_all_word_verifier_returns_shortest_counterexample_outside_the_sampled_window():
    source, outputs = cycle_ground((1, 2, 3, 4))
    initial = source.states[0]

    def weight(word):
        state = initial
        for action in word:
            state = source.transitions[(state, action)]
        return outputs[state]

    sampled_words = tuple(("advance",) * length for length in range(3))
    candidate = build_rational_wfa(
        source.actions, sampled_words, sampled_words, weight
    )
    result = verify_weighted_equivalence(
        source, outputs, candidate, initial_state=initial
    )

    assert result.status is WeightedEquivalenceStatus.COUNTEREXAMPLE
    assert result.counterexample is not None
    assert len(result.counterexample) > 2
    assert result.ground_output != result.candidate_output
    assert result.verify(source, outputs, candidate)

    # Check that no shorter word distinguishes the candidate.
    for length in range(len(result.counterexample)):
        word = ("advance",) * length
        state = initial
        for action in word:
            state = source.transitions[(state, action)]
        assert candidate.predict(word) == Fraction(outputs[state])


def test_initial_state_is_part_of_equivalence_contract():
    source, outputs = cycle_ground((1, 2, 3))
    initial = source.states[0]

    def weight(word):
        state = initial
        for action in word:
            state = source.transitions[(state, action)]
        return outputs[state]

    sample = tuple(("advance",) * length for length in range(4))
    candidate = build_rational_wfa(source.actions, sample, sample, weight)

    from_first = verify_weighted_equivalence(
        source, outputs, candidate, initial_state=source.states[0]
    )
    from_second = verify_weighted_equivalence(
        source, outputs, candidate, initial_state=source.states[1]
    )
    assert from_first.equivalent
    assert not from_second.equivalent


def test_tampered_equivalence_result_fails_replay():
    source, outputs = cycle_ground((1, 2, 3))
    initial = source.states[0]

    def weight(word):
        state = initial
        for action in word:
            state = source.transitions[(state, action)]
        return outputs[state]

    sample = tuple(("advance",) * length for length in range(4))
    candidate = build_rational_wfa(source.actions, sample, sample, weight)
    result = verify_weighted_equivalence(
        source, outputs, candidate, initial_state=initial
    )
    forged = result.__class__(
        status=result.status,
        initial_state=result.initial_state,
        counterexample=result.counterexample,
        ground_output=result.ground_output,
        candidate_output=result.candidate_output,
        reachable_difference_rank=result.reachable_difference_rank + 1,
        explored_independent_vectors=result.explored_independent_vectors,
    )
    assert not forged.verify(source, outputs, candidate)


def test_ground_output_map_must_be_complete_and_exact():
    source, outputs = cycle_ground((1, 2, 3))
    initial = source.states[0]
    candidate = build_rational_wfa(
        source.actions, ((),), ((),), lambda _word: 1
    )
    try:
        verify_weighted_equivalence(
            source, {source.states[0]: 1}, candidate, initial_state=initial
        )
    except ValueError as error:
        assert "every Ground state" in str(error)
    else:
        raise AssertionError("incomplete output map was admitted")

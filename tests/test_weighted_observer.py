import itertools
from dataclasses import replace
from fractions import Fraction

import pytest

from structural_vision.quotient import FiniteObservationSystem
from structural_vision.weighted_observer import weighted_residual_realization


def three_cycle():
    return FiniteObservationSystem(
        states=("A", "B", "C"),
        actions=("shift",),
        transitions={
            ("A", "shift"): "B",
            ("B", "shift"): "C",
            ("C", "shift"): "A",
        },
        observations={"A": "opaque", "B": "opaque", "C": "opaque"},
    )


def test_distinct_future_behaviours_can_have_strictly_smaller_hankel_rank():
    source = three_cycle()
    outputs = {"A": 1, "B": 0, "C": -1}
    result = weighted_residual_realization(source, outputs)

    assert result.hankel_rank == 2
    assert result.moore_state_count == 3
    assert result.source_state_count == 3
    assert result.linear_dimension_gap == 1
    assert result.strict_linear_reduction
    assert result.verify(source, outputs)

    a = result.residual_coordinates("A")
    b = result.residual_coordinates("B")
    c = result.residual_coordinates("C")
    assert len({a, b, c}) == 3
    assert c == tuple(-x-y for x, y in zip(a, b))


def test_exact_linear_model_predicts_every_word_on_exhaustive_short_traces():
    source = FiniteObservationSystem(
        states=("s0", "s1", "s2"),
        actions=("left", "right"),
        transitions={
            ("s0", "left"): "s1",
            ("s1", "left"): "s2",
            ("s2", "left"): "s0",
            ("s0", "right"): "s0",
            ("s1", "right"): "s2",
            ("s2", "right"): "s1",
        },
        observations={"s0": "same", "s1": "same", "s2": "same"},
    )
    outputs = {
        "s0": Fraction(1, 2),
        "s1": Fraction(2, 3),
        "s2": Fraction(-3, 2),
    }
    result = weighted_residual_realization(source, outputs)

    for length in range(7):
        for word in itertools.product(source.actions, repeat=length):
            for state in source.states:
                current = state
                for action in word:
                    current = source.transitions[(current, action)]
                assert result.predict(state, word) == outputs[current]


def test_zero_output_has_zero_dimensional_residual_space_but_one_moore_class():
    source = FiniteObservationSystem(
        states=(0, 1),
        actions=("flip",),
        transitions={(0, "flip"): 1, (1, "flip"): 0},
        observations={0: "unweighted", 1: "unweighted"},
    )
    outputs = {0: 0, 1: 0}
    result = weighted_residual_realization(source, outputs)

    assert result.hankel_rank == 0
    assert result.moore_state_count == 1
    assert result.basis == ((), ())
    assert result.action_matrices == ((),)
    assert result.predict(0, ("flip", "flip")) == 0
    assert result.verify(source, outputs)


def test_constant_nonzero_output_has_rank_one_and_one_moore_class():
    source = FiniteObservationSystem(
        states=(0, 1),
        actions=("flip",),
        transitions={(0, "flip"): 1, (1, "flip"): 0},
        observations={0: None, 1: None},
    )
    outputs = {0: "7/3", 1: Fraction(7, 3)}
    result = weighted_residual_realization(source, outputs)

    assert result.hankel_rank == 1
    assert result.moore_state_count == 1
    assert result.predict(0, ("flip",) * 20) == Fraction(7, 3)
    assert result.verify(source, outputs)


def test_zero_action_alphabet_retains_the_current_weight_only():
    source = FiniteObservationSystem(
        states=("a", "b"),
        actions=(),
        transitions={},
        observations={"a": 0, "b": 0},
    )
    result = weighted_residual_realization(source, {"a": 2, "b": 5})

    assert result.hankel_rank == 1
    assert result.moore_state_count == 2
    assert result.predict("a") == 2
    assert result.predict("b") == 5
    assert result.verify(source, {"a": 2, "b": 5})


@pytest.mark.parametrize("bad", [True, 0.25, object()])
def test_weighted_outputs_reject_non_exact_scalar_types(bad):
    source = FiniteObservationSystem(
        states=("x",),
        actions=(),
        transitions={},
        observations={"x": 0},
    )
    with pytest.raises(TypeError):
        weighted_residual_realization(source, {"x": bad})


def test_incomplete_output_map_is_rejected_and_tampering_fails_verification():
    source = three_cycle()
    outputs = {"A": 1, "B": 0, "C": -1}
    with pytest.raises(ValueError, match="every source state"):
        weighted_residual_realization(source, {"A": 1})

    result = weighted_residual_realization(source, outputs)
    forged = replace(
        result,
        output_coordinates=tuple(value + 1 for value in result.output_coordinates),
    )
    assert not forged.verify(source, outputs)


def test_action_intertwining_and_output_reconstruction_are_exact():
    source = three_cycle()
    outputs = {"A": 1, "B": 0, "C": -1}
    result = weighted_residual_realization(source, outputs)

    state_index = {state: index for index, state in enumerate(source.states)}
    basis_columns = tuple(
        tuple(result.basis[row][column] for row in range(len(source.states)))
        for column in range(result.hankel_rank)
    )
    action_matrix = result.action_matrices[0]

    for column_index, column in enumerate(basis_columns):
        pulled_back = tuple(
            column[state_index[source.transitions[(state, "shift")]]]
            for state in source.states
        )
        reduced_coordinates = tuple(
            sum(
                (result.basis[row][index] * action_matrix[index][column_index]
                 for index in range(result.hankel_rank)),
                Fraction(0),
            )
            for row in range(len(source.states))
        )
        assert pulled_back == reduced_coordinates

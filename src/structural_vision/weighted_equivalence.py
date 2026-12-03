"""Exact all-word equivalence between a finite weighted Ground and a WFA.

The verifier forms a direct-sum difference representation from the Ground's
all-state residual realization and the candidate WFA. It closes the row span
reachable from one selected Ground state. A nonzero output functional yields
a shortest distinguishing word; if it annihilates the full invariant span,
the Ground and candidate agree for every action word.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Hashable, Mapping

from .quotient import FiniteObservationSystem
from .weighted_automata import RationalWFA
from .weighted_observer import (
    Matrix,
    Vector,
    _dot,
    _exact_scalar,
    _rank,
    weighted_residual_realization,
)


class WeightedEquivalenceStatus(StrEnum):
    EQUIVALENT = "equivalent"
    COUNTEREXAMPLE = "counterexample"


@dataclass(frozen=True, slots=True)
class WeightedEquivalenceResult:
    """All-word certificate or shortest exact counterexample."""

    status: WeightedEquivalenceStatus
    initial_state: Hashable
    counterexample: tuple[Hashable, ...] | None
    ground_output: Fraction | None
    candidate_output: Fraction | None
    reachable_difference_rank: int
    explored_independent_vectors: int

    @property
    def equivalent(self) -> bool:
        return self.status is WeightedEquivalenceStatus.EQUIVALENT

    def verify(
        self,
        source: FiniteObservationSystem,
        outputs: Mapping[Hashable, object],
        candidate: RationalWFA,
    ) -> bool:
        """Replay the exact span-closure procedure against the same Ground."""
        try:
            replay = verify_weighted_equivalence(
                source,
                outputs,
                candidate,
                initial_state=self.initial_state,
            )
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        return self == replay


def _row_times_matrix(
    row: Vector,
    matrix: Matrix,
) -> Vector:
    if not matrix:
        if row:
            raise ValueError("non-empty row cannot multiply a zero-dimensional matrix")
        return ()
    if len(row) != len(matrix):
        raise ValueError("row and transition matrix dimensions do not compose")
    width = len(matrix[0])
    if any(len(item) != width for item in matrix):
        raise ValueError("transition matrix must be rectangular")
    return tuple(
        sum(
            (row[index] * matrix[index][column] for index in range(len(row))),
            Fraction(0),
        )
        for column in range(width)
    )


def _block_diagonal(left: Matrix, right: Matrix) -> Matrix:
    left_size = len(left)
    right_size = len(right)
    if any(len(row) != left_size for row in left):
        raise ValueError("Ground transition matrix must be square")
    if any(len(row) != right_size for row in right):
        raise ValueError("candidate transition matrix must be square")
    rows: list[Vector] = []
    for row in left:
        rows.append(
            tuple(row) + tuple(Fraction(0) for _ in range(right_size))
        )
    for row in right:
        rows.append(
            tuple(Fraction(0) for _ in range(left_size)) + tuple(row)
        )
    return tuple(rows)


def _is_independent(
    basis: list[Vector],
    candidate: Vector,
) -> bool:
    if not candidate or not any(candidate):
        return False
    width = len(candidate)
    if any(len(row) != width for row in basis):
        raise ValueError("reachable difference basis has inconsistent dimensions")
    return _rank(tuple(basis + [candidate]), ncols=width) > _rank(
        tuple(basis), ncols=width
    )


def _ground_weight_function(
    source: FiniteObservationSystem,
    outputs: Mapping[Hashable, object],
    initial_state: Hashable,
):
    def weight(word: tuple[Hashable, ...]) -> Fraction:
        state = initial_state
        for action in word:
            state = source.transitions[(state, action)]
        return _exact_scalar(outputs[state])
    return weight


def _ground_value(
    source: FiniteObservationSystem,
    outputs: Mapping[Hashable, object],
    initial_state: Hashable,
    word: tuple[Hashable, ...],
) -> Fraction:
    state = initial_state
    for action in word:
        state = source.transitions[(state, action)]
    return _exact_scalar(outputs[state])


def _prepare_difference_representation(
    source: FiniteObservationSystem,
    outputs: Mapping[Hashable, object],
    candidate: RationalWFA,
    initial_state: Hashable,
) -> tuple[Vector, tuple[tuple[Hashable, Matrix], ...], Vector]:
    if initial_state not in source.states:
        raise KeyError(initial_state)
    if tuple(candidate.alphabet) != tuple(source.actions):
        raise ValueError("Ground actions and candidate WFA alphabet must match in order")
    if tuple(action for action, _matrix in candidate.transitions) != tuple(source.actions):
        raise ValueError("candidate WFA must provide one ordered transition per Ground action")

    candidate_dimension = candidate.dimension
    if (
        candidate_dimension != len(candidate.initial_state)
        or candidate_dimension != len(candidate.final_state)
    ):
        raise ValueError("candidate WFA vectors do not match its declared dimension")
    for _action, matrix in candidate.transitions:
        if (
            len(matrix) != candidate_dimension
            or any(len(row) != candidate_dimension for row in matrix)
        ):
            raise ValueError("candidate WFA transition matrices must be square")

    weight = _ground_weight_function(source, outputs, initial_state)
    if not candidate.verify(weight):
        raise ValueError("candidate WFA failed its finite-window replay")

    realization = weighted_residual_realization(source, outputs)
    ground_row = realization.residual_coordinates(initial_state)
    initial_difference = ground_row + tuple(
        -Fraction(value) for value in candidate.initial_state
    )
    final_difference = tuple(realization.output_coordinates) + tuple(
        Fraction(value) for value in candidate.final_state
    )
    if len(initial_difference) != len(final_difference):
        raise RuntimeError("product difference realization has inconsistent dimensions")

    candidate_transitions = candidate.transition_map
    transitions = tuple(
        (
            action,
            _block_diagonal(
                realization.action_matrices[index],
                candidate_transitions[action],
            ),
        )
        for index, action in enumerate(source.actions)
    )
    return initial_difference, transitions, final_difference


def verify_weighted_equivalence(
    source: FiniteObservationSystem,
    outputs: Mapping[Hashable, object],
    candidate: RationalWFA,
    *,
    initial_state: Hashable,
) -> WeightedEquivalenceResult:
    """Prove all-word equivalence or return a shortest distinguishing word.

    The Ground must be finite, total, and deterministic. The selected scalar
    output must be exact rational data for every state. Equivalence is
    relative to the chosen initial state and the candidate's own initial row.
    No finite holdout or maximum word length is substituted for this proof.
    """
    if not isinstance(source, FiniteObservationSystem):
        raise TypeError("source must be a FiniteObservationSystem")
    if not isinstance(candidate, RationalWFA):
        raise TypeError("candidate must be a RationalWFA")
    if set(outputs) != set(source.states):
        raise ValueError("every Ground state must have exactly one scalar output")
    normalized_outputs = {
        state: _exact_scalar(outputs[state]) for state in source.states
    }

    initial, transitions, final = _prepare_difference_representation(
        source,
        normalized_outputs,
        candidate,
        initial_state,
    )

    def output_difference(row: Vector) -> Fraction:
        return _dot(row, final)

    initial_error = output_difference(initial)
    if initial_error != 0:
        word: tuple[Hashable, ...] = ()
        return WeightedEquivalenceResult(
            status=WeightedEquivalenceStatus.COUNTEREXAMPLE,
            initial_state=initial_state,
            counterexample=word,
            ground_output=_ground_value(source, normalized_outputs, initial_state, word),
            candidate_output=candidate.predict(word),
            reachable_difference_rank=0,
            explored_independent_vectors=0,
        )

    # The all-zero seed generates only zero successors, so the two systems
    # are equivalent without needing a nonzero basis vector.
    if not any(initial):
        return WeightedEquivalenceResult(
            status=WeightedEquivalenceStatus.EQUIVALENT,
            initial_state=initial_state,
            counterexample=None,
            ground_output=None,
            candidate_output=None,
            reachable_difference_rank=0,
            explored_independent_vectors=0,
        )

    basis: list[Vector] = [initial]
    queue = deque([(initial, ())])

    while queue:
        row, word = queue.popleft()
        for action, transition in transitions:
            successor = _row_times_matrix(row, transition)
            next_word = word + (action,)
            difference = output_difference(successor)
            # Inspect before dependence pruning so the first returned witness
            # is shortest by action-word length.
            if difference != 0:
                return WeightedEquivalenceResult(
                    status=WeightedEquivalenceStatus.COUNTEREXAMPLE,
                    initial_state=initial_state,
                    counterexample=next_word,
                    ground_output=_ground_value(
                        source, normalized_outputs, initial_state, next_word
                    ),
                    candidate_output=candidate.predict(next_word),
                    reachable_difference_rank=len(basis),
                    explored_independent_vectors=len(basis),
                )
            if _is_independent(basis, successor):
                basis.append(successor)
                queue.append((successor, next_word))

    return WeightedEquivalenceResult(
        status=WeightedEquivalenceStatus.EQUIVALENT,
        initial_state=initial_state,
        counterexample=None,
        ground_output=None,
        candidate_output=None,
        reachable_difference_rank=len(basis),
        explored_independent_vectors=len(basis),
    )


__all__ = [
    "WeightedEquivalenceResult",
    "WeightedEquivalenceStatus",
    "verify_weighted_equivalence",
]

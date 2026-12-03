"""Exact rational geometry of future-output residuals.

For a finite total deterministic Ground, each action word induces a scalar
output vector over the state set. The span of all such vectors is the
all-state Hankel column space. This module computes that space by exact
pullback closure and returns action matrices that intertwine the original
transition dynamics with the reduced residual coordinates.

Its Hankel rank may be strictly smaller than the number of Moore classes:
distinct future residual functions need not be linearly independent.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Hashable, Mapping, Sequence

from .quotient import FiniteObservationSystem, FutureObservationQuotient, minimize_future_observer

Matrix = tuple[tuple[Fraction, ...], ...]
Vector = tuple[Fraction, ...]


def _exact_scalar(value: object) -> Fraction:
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError("weighted outputs must be exact integers, Fractions, or rational strings")
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError("weighted output string must encode an exact rational") from error
    raise TypeError("weighted outputs must be exact integers, Fractions, or rational strings")


def _shape(matrix: Sequence[Sequence[Fraction]], *, ncols: int | None = None) -> tuple[int, int]:
    if not matrix:
        return 0, 0 if ncols is None else ncols
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError("matrix rows must have equal length")
    if ncols is not None and width != ncols:
        raise ValueError("matrix column count does not match the declared dimension")
    return len(matrix), width


def _transpose(matrix: Matrix, *, ncols: int | None = None) -> Matrix:
    rows, columns = _shape(matrix, ncols=ncols)
    if rows == 0:
        return tuple(() for _ in range(columns))
    return tuple(
        tuple(matrix[row][column] for row in range(rows))
        for column in range(columns)
    )


def _rref(
    matrix: Sequence[Sequence[Fraction]],
    *,
    ncols: int,
) -> tuple[Matrix, tuple[int, ...]]:
    rows = [list(row) for row in matrix]
    if any(len(row) != ncols for row in rows):
        raise ValueError("matrix rows must match the declared column count")
    pivots: list[int] = []
    pivot_row = 0
    for column in range(ncols):
        selected = next(
            (index for index in range(pivot_row, len(rows)) if rows[index][column] != 0),
            None,
        )
        if selected is None:
            continue
        rows[pivot_row], rows[selected] = rows[selected], rows[pivot_row]
        pivot = rows[pivot_row][column]
        rows[pivot_row] = [value / pivot for value in rows[pivot_row]]
        for index in range(len(rows)):
            if index == pivot_row:
                continue
            factor = rows[index][column]
            if factor:
                rows[index] = [
                    value - factor * basis_value
                    for value, basis_value in zip(rows[index], rows[pivot_row])
                ]
        pivots.append(column)
        pivot_row += 1
        if pivot_row == len(rows):
            break
    return tuple(tuple(row) for row in rows), tuple(pivots)


def _rank(matrix: Matrix, *, ncols: int) -> int:
    return len(_rref(matrix, ncols=ncols)[1])


def _row_basis(matrix: Matrix, *, ncols: int) -> Matrix:
    reduced, pivots = _rref(matrix, ncols=ncols)
    return tuple(reduced[index] for index in range(len(pivots)))


def _columns(matrix: Matrix) -> tuple[Vector, ...]:
    if not matrix:
        return ()
    width = len(matrix[0])
    return tuple(
        tuple(matrix[row][column] for row in range(len(matrix)))
        for column in range(width)
    )


def _column_basis(columns: Sequence[Sequence[Fraction]], row_count: int) -> Matrix:
    if any(len(column) != row_count for column in columns):
        raise ValueError("column vector has the wrong dimension")
    if not columns:
        return tuple(() for _ in range(row_count))
    row_form = _row_basis(
        tuple(tuple(Fraction(value) for value in column) for column in columns),
        ncols=row_count,
    )
    return _transpose(row_form, ncols=row_count)


def _matrix_vector(matrix: Matrix, vector: Sequence[Fraction]) -> Vector:
    _, columns = _shape(matrix, ncols=len(vector))
    return tuple(
        sum((row[index] * vector[index] for index in range(columns)), Fraction(0))
        for row in matrix
    )


def _matrix_multiply(
    left: Matrix,
    right: Matrix,
    *,
    right_ncols: int | None = None,
) -> Matrix:
    left_rows, inner = _shape(left)
    right_rows, right_columns = _shape(right, ncols=right_ncols)
    if inner != right_rows:
        raise ValueError("matrix dimensions do not compose")
    return tuple(
        tuple(
            sum(
                (left[row][index] * right[index][column] for index in range(inner)),
                Fraction(0),
            )
            for column in range(right_columns)
        )
        for row in range(left_rows)
    )


def _dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    if len(left) != len(right):
        raise ValueError("dot-product vectors must have equal length")
    return sum((a * b for a, b in zip(left, right)), Fraction(0))


def _solve_full_column_rank(matrix: Matrix, vector: Sequence[Fraction]) -> Vector | None:
    rows, columns = _shape(matrix, ncols=len(matrix[0]) if matrix else 0)
    if len(vector) != rows:
        raise ValueError("right-hand side length must equal matrix row count")
    if columns == 0:
        return () if all(value == 0 for value in vector) else None
    augmented = tuple(
        tuple(matrix[index]) + (Fraction(vector[index]),)
        for index in range(rows)
    )
    reduced, pivots = _rref(augmented, ncols=columns + 1)
    if columns in pivots or any(column not in pivots for column in range(columns)):
        return None
    solution = [Fraction(0) for _ in range(columns)]
    for row_index, pivot in enumerate(pivots):
        if pivot < columns:
            solution[pivot] = reduced[row_index][columns]
    candidate = tuple(solution)
    return candidate if _matrix_vector(matrix, candidate) == tuple(vector) else None


def _transition_pullback(
    source: FiniteObservationSystem,
    action: Hashable,
) -> Matrix:
    index = {state: position for position, state in enumerate(source.states)}
    n = len(source.states)
    rows = []
    for state in source.states:
        row = [Fraction(0) for _ in range(n)]
        row[index[source.transitions[(state, action)]]] = Fraction(1)
        rows.append(tuple(row))
    return tuple(rows)


def _realization_components(
    source: FiniteObservationSystem,
    outputs: Mapping[Hashable, object],
) -> tuple[
    tuple[Fraction, ...],
    FutureObservationQuotient,
    Matrix,
    tuple[Matrix, ...],
    Vector,
]:
    if not isinstance(source, FiniteObservationSystem):
        raise TypeError("source must be a FiniteObservationSystem")
    if not source.states:
        raise ValueError("weighted residual realization requires at least one state")
    if set(outputs) != set(source.states):
        raise ValueError("an exact scalar output is required for every source state")

    output_values = tuple(_exact_scalar(outputs[state]) for state in source.states)
    output_map = dict(zip(source.states, output_values))
    weighted_source = FiniteObservationSystem(
        states=source.states,
        actions=source.actions,
        transitions=source.transitions,
        observations=output_map,
    )
    state_quotient = minimize_future_observer(weighted_source)

    state_count = len(source.states)
    pullbacks = tuple(
        _transition_pullback(source, action)
        for action in source.actions
    )

    basis = _column_basis((output_values,), state_count)
    while True:
        old_columns = _columns(basis)
        candidates: list[Vector] = list(old_columns)
        for pullback in pullbacks:
            candidates.extend(_matrix_vector(pullback, column) for column in old_columns)
        refined = _column_basis(candidates, state_count)
        if len(_columns(refined)) == len(old_columns):
            basis = refined
            break
        basis = refined

    basis_columns = _columns(basis)
    dimension = len(basis_columns)
    output_coordinates = _solve_full_column_rank(basis, output_values)
    if output_coordinates is None:
        raise RuntimeError("output vector was lost during pullback closure")

    action_matrices: list[Matrix] = []
    for pullback in pullbacks:
        coordinate_columns: list[Vector] = []
        for column in basis_columns:
            image = _matrix_vector(pullback, column)
            coordinates = _solve_full_column_rank(basis, image)
            if coordinates is None:
                raise RuntimeError("pullback closure omitted an action image")
            coordinate_columns.append(coordinates)
        action_matrices.append(
            _transpose(tuple(coordinate_columns), ncols=dimension)
        )

    row_profiles = tuple(tuple(row) for row in basis)
    if len(set(row_profiles)) != state_quotient.state_count:
        raise RuntimeError("linear residual profiles disagree with the Moore quotient")
    for left_index, left_state in enumerate(source.states):
        for right_index in range(left_index + 1, state_count):
            right_state = source.states[right_index]
            same_profile = row_profiles[left_index] == row_profiles[right_index]
            same_moore_class = (
                state_quotient.block_of[left_state]
                == state_quotient.block_of[right_state]
            )
            if same_profile != same_moore_class:
                raise RuntimeError("linear residual partition disagrees with Moore blocks")

    if _rank(basis, ncols=dimension) != dimension:
        raise RuntimeError("constructed residual basis is not linearly independent")
    if dimension > state_quotient.state_count:
        raise RuntimeError("all-state Hankel rank exceeded the Moore class count")

    for pullback, action_matrix in zip(pullbacks, action_matrices):
        lhs = _matrix_multiply(pullback, basis, right_ncols=dimension)
        rhs = _matrix_multiply(basis, action_matrix, right_ncols=dimension)
        if lhs != rhs:
            raise RuntimeError("induced residual transition failed exact intertwining")

    if _matrix_vector(basis, output_coordinates) != output_values:
        raise RuntimeError("output vector failed exact residual reconstruction")

    return output_values, state_quotient, basis, tuple(action_matrices), output_coordinates


@dataclass(frozen=True, slots=True)
class WeightedResidualRealization:
    """Exact linear realization of all future-output residual functions."""

    states: tuple[Hashable, ...]
    actions: tuple[Hashable, ...]
    output_values: tuple[Fraction, ...]
    state_quotient: FutureObservationQuotient
    basis: Matrix
    action_matrices: tuple[Matrix, ...]
    output_coordinates: Vector

    @property
    def hankel_rank(self) -> int:
        return len(self.output_coordinates)

    @property
    def moore_state_count(self) -> int:
        return self.state_quotient.state_count

    @property
    def source_state_count(self) -> int:
        return len(self.states)

    @property
    def linear_dimension_gap(self) -> int:
        return self.moore_state_count - self.hankel_rank

    @property
    def strict_linear_reduction(self) -> bool:
        return self.hankel_rank < self.moore_state_count

    def residual_coordinates(self, state: Hashable) -> Vector:
        try:
            index = self.states.index(state)
        except ValueError as error:
            raise KeyError(state) from error
        return tuple(self.basis[index])

    def predict(self, state: Hashable, word: Sequence[Hashable] = ()) -> Fraction:
        coefficient = self.output_coordinates
        transitions = dict(zip(self.actions, self.action_matrices))
        for action in reversed(tuple(word)):
            if action not in transitions:
                raise ValueError(f"unknown action in word: {action!r}")
            coefficient = _matrix_vector(transitions[action], coefficient)
        return _dot(self.residual_coordinates(state), coefficient)

    def verify(
        self,
        source: FiniteObservationSystem,
        outputs: Mapping[Hashable, object],
    ) -> bool:
        """Independently rebuild the realization from the source and outputs."""
        try:
            expected = _realization_components(source, outputs)
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        output_values, quotient, basis, action_matrices, output_coordinates = expected
        return (
            source.states == self.states
            and source.actions == self.actions
            and output_values == self.output_values
            and quotient == self.state_quotient
            and basis == self.basis
            and action_matrices == self.action_matrices
            and output_coordinates == self.output_coordinates
            and len(self.basis) == len(self.states)
            and all(len(row) == self.hankel_rank for row in self.basis)
            and len(self.action_matrices) == len(self.actions)
            and self.hankel_rank <= self.moore_state_count <= self.source_state_count
        )


def weighted_residual_realization(
    source: FiniteObservationSystem,
    outputs: Mapping[Hashable, object],
) -> WeightedResidualRealization:
    """Construct and replay-check an exact rational future-output realization.

    Let beta(s)=outputs[s] and (T_a v)(s)=v(delta(s,a)). The returned basis B
    is the smallest column space containing beta and invariant under every T_a.
    Its exact induced matrices satisfy T_a B = B M_a and beta = B c.

    For all-state Hankel rank r and Moore quotient size q, r <= q <= |S|.
    The first inequality can be strict because distinct residual functions
    need not be linearly independent.
    """
    components = _realization_components(source, outputs)
    result = WeightedResidualRealization(
        states=source.states,
        actions=source.actions,
        output_values=components[0],
        state_quotient=components[1],
        basis=components[2],
        action_matrices=components[3],
        output_coordinates=components[4],
    )
    if not result.verify(source, outputs):
        raise RuntimeError("weighted residual realization failed exact replay")
    return result


__all__ = ["WeightedResidualRealization", "weighted_residual_realization"]

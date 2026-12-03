"""Exact affine observable quotients over prime fields.

A source state is a vector x in GF(p)^n. Each named action has an affine
law x' = A_a x + b_a, and the observer reads Hx. The implementation finds
the smallest row space containing H and closed under every pullback B A_a.

For the resulting basis B, it constructs matrices M_a and biases c_a with

    B A_a = M_a B
    c_a = B b_a
    H = D B

Thus z = Bx evolves exactly as z' = M_a z + c_a, while the original
observation is recovered as Hx = Dz. Biases are never discarded or silently
absorbed into a linear-only model.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence


MAX_AFFINE_PRIME = 2**31 - 1
MAX_AFFINE_DIMENSION = 256
MAX_AFFINE_OBSERVATIONS = 256
MAX_AFFINE_ACTIONS = 32

Vector = tuple[int, ...]
Matrix = tuple[tuple[int, ...], ...]


def _is_prime(value: int) -> bool:
    if type(value) is not int or value < 2 or value > MAX_AFFINE_PRIME:
        return False
    if value % 2 == 0:
        return value == 2
    divisor = 3
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 2
    return True


@dataclass(frozen=True, slots=True)
class PrimeField:
    """A bounded prime field whose values are canonical residues in [0,p)."""

    prime: int

    def __post_init__(self) -> None:
        if not _is_prime(self.prime):
            raise ValueError(
                f"prime must be prime and no greater than {MAX_AFFINE_PRIME}"
            )

    def coerce(self, value: object) -> int:
        if isinstance(value, bool) or isinstance(value, float):
            raise TypeError("finite-field scalars must be exact integers or rationals")
        if isinstance(value, int):
            rational = Fraction(value)
        elif isinstance(value, Fraction):
            rational = value
        elif isinstance(value, str):
            try:
                rational = Fraction(value)
            except (ValueError, ZeroDivisionError) as error:
                raise ValueError("scalar string must encode an exact rational") from error
        else:
            raise TypeError("finite-field scalars must be exact integers or rationals")
        denominator = rational.denominator % self.prime
        if denominator == 0:
            raise ZeroDivisionError(
                "rational denominator is not invertible in the selected prime field"
            )
        return (
            rational.numerator
            * pow(denominator, -1, self.prime)
        ) % self.prime

    def add(self, left: int, right: int) -> int:
        return (left + right) % self.prime

    def sub(self, left: int, right: int) -> int:
        return (left - right) % self.prime

    def mul(self, left: int, right: int) -> int:
        return (left * right) % self.prime

    def neg(self, value: int) -> int:
        return (-value) % self.prime


def _normalize_matrix(
    raw: Sequence[Sequence[object]],
    field: PrimeField,
    *,
    ncols: int | None = None,
    name: str = "matrix",
    max_rows: int = MAX_AFFINE_OBSERVATIONS,
) -> Matrix:
    if isinstance(raw, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of rows")
    rows: list[Vector] = []
    for row in raw:
        if isinstance(row, (str, bytes)):
            raise ValueError(f"{name} rows must be sequences of scalars")
        rows.append(tuple(field.coerce(value) for value in row))
    if len(rows) > max_rows:
        raise ValueError(f"{name} exceeds the {max_rows}-row limit")
    if rows:
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError(f"{name} rows must have equal length")
        if ncols is not None and width != ncols:
            raise ValueError(f"{name} must have exactly {ncols} columns")
    elif ncols is not None and ncols < 0:
        raise ValueError("column count must be non-negative")
    return tuple(rows)


def _rref(
    matrix: Matrix,
    field: PrimeField,
    *,
    ncols: int,
) -> tuple[Matrix, tuple[int, ...]]:
    rows = [list(row) for row in matrix]
    if any(len(row) != ncols for row in rows):
        raise ValueError("matrix rows do not match declared column count")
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
        inverse = pow(rows[pivot_row][column], -1, field.prime)
        rows[pivot_row] = [
            field.mul(value, inverse) for value in rows[pivot_row]
        ]
        for index in range(len(rows)):
            if index == pivot_row:
                continue
            factor = rows[index][column]
            if factor:
                rows[index] = [
                    field.sub(value, field.mul(factor, pivot_value))
                    for value, pivot_value in zip(rows[index], rows[pivot_row])
                ]
        pivots.append(column)
        pivot_row += 1
        if pivot_row == len(rows):
            break
    return tuple(tuple(row) for row in rows), tuple(pivots)


def _row_basis(
    matrix: Matrix,
    field: PrimeField,
    *,
    ncols: int,
) -> Matrix:
    reduced, pivots = _rref(matrix, field, ncols=ncols)
    return tuple(reduced[index] for index in range(len(pivots)))


def _row_coordinates(
    basis: Matrix,
    vector: Sequence[int],
    field: PrimeField,
    *,
    ncols: int,
) -> Vector | None:
    """Find c with c*basis=vector, exploiting the RREF pivot columns."""
    if len(vector) != ncols or any(not 0 <= value < field.prime for value in vector):
        raise ValueError("vector has the wrong dimension or non-canonical residues")
    pivots: list[int] = []
    for row in basis:
        if len(row) != ncols:
            raise ValueError("basis rows have inconsistent dimensions")
        pivot = next((index for index, value in enumerate(row) if value), None)
        if pivot is None:
            raise ValueError("basis must contain only non-zero rows")
        pivots.append(pivot)
    coordinates = tuple(vector[pivot] for pivot in pivots)
    reconstructed = [0] * ncols
    for coefficient, row in zip(coordinates, basis):
        for column, value in enumerate(row):
            reconstructed[column] = field.add(
                reconstructed[column], field.mul(coefficient, value)
            )
    return coordinates if tuple(reconstructed) == tuple(vector) else None


def _matrix_multiply(
    left: Matrix,
    right: Matrix,
    field: PrimeField,
    *,
    left_ncols: int,
    right_ncols: int,
) -> Matrix:
    if len(right) != left_ncols:
        raise ValueError("matrix dimensions do not compose")
    if any(len(row) != right_ncols for row in right):
        raise ValueError("right matrix has an invalid column count")
    if any(len(row) != left_ncols for row in left):
        raise ValueError("left matrix has an invalid column count")
    result: list[Vector] = []
    for row in left:
        output_row = []
        for column in range(right_ncols):
            value = 0
            for index in range(left_ncols):
                value = field.add(
                    value,
                    field.mul(row[index], right[index][column]),
                )
            output_row.append(value)
        result.append(tuple(output_row))
    return tuple(result)


def _matrix_vector(
    matrix: Matrix,
    vector: Sequence[int],
    field: PrimeField,
    *,
    ncols: int,
) -> Vector:
    if len(vector) != ncols:
        raise ValueError("vector dimension does not match matrix")
    if any(len(row) != ncols for row in matrix):
        raise ValueError("matrix has an invalid column count")
    result = []
    for row in matrix:
        value = 0
        for coefficient, coordinate in zip(row, vector):
            value = field.add(value, field.mul(coefficient, coordinate))
        result.append(value)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class AffineAction:
    """One immutable named affine update over a declared finite field."""

    name: str
    matrix: Matrix
    bias: Vector

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("action name must be a non-empty string")
        if isinstance(self.matrix, (str, bytes)):
            raise ValueError("action matrix must be a sequence of rows")
        rows = []
        for row in self.matrix:
            if isinstance(row, (str, bytes)):
                raise ValueError("action matrix rows must be sequences")
            rows.append(tuple(row))
        if isinstance(self.bias, (str, bytes)):
            raise ValueError("action bias must be a coordinate sequence")
        object.__setattr__(self, "matrix", tuple(rows))
        object.__setattr__(self, "bias", tuple(self.bias))


@dataclass(frozen=True, slots=True)
class AffineObservableQuotient:
    """Exact smallest linear observable row space for affine switching actions."""

    prime: int
    state_dimension: int
    observation_matrix: Matrix
    actions: tuple[AffineAction, ...]
    basis: Matrix
    quotient_actions: tuple[Matrix, ...]
    quotient_biases: tuple[Vector, ...]
    observation_decoder: Matrix
    closure_rounds: int

    @property
    def field(self) -> PrimeField:
        return PrimeField(self.prime)

    @property
    def observable_dimension(self) -> int:
        return len(self.basis)

    @property
    def observation_count(self) -> int:
        return len(self.observation_matrix)

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(action.name for action in self.actions)

    def project_state(self, state: Sequence[object]) -> Vector:
        field = self.field
        vector = tuple(field.coerce(value) for value in state)
        if len(vector) != self.state_dimension:
            raise ValueError("state dimension does not match affine Ground")
        return _matrix_vector(
            self.basis, vector, field, ncols=self.state_dimension
        )

    def decode_observation(self, quotient_state: Sequence[object]) -> Vector:
        field = self.field
        vector = tuple(field.coerce(value) for value in quotient_state)
        if len(vector) != self.observable_dimension:
            raise ValueError("quotient state dimension is incorrect")
        return _matrix_vector(
            self.observation_decoder,
            vector,
            field,
            ncols=self.observable_dimension,
        )

    def advance(
        self,
        action: str,
        quotient_state: Sequence[object],
    ) -> Vector:
        """Apply the exact reduced affine action z' = M_a z + B b_a."""
        try:
            index = self.action_names.index(action)
        except ValueError as error:
            raise KeyError(action) from error
        field = self.field
        vector = tuple(field.coerce(value) for value in quotient_state)
        if len(vector) != self.observable_dimension:
            raise ValueError("quotient state dimension is incorrect")
        linear = _matrix_vector(
            self.quotient_actions[index],
            vector,
            field,
            ncols=self.observable_dimension,
        )
        return tuple(
            field.add(value, bias)
            for value, bias in zip(linear, self.quotient_biases[index])
        )

    def advance_source(
        self,
        action: str,
        state: Sequence[object],
    ) -> Vector:
        """Apply the original affine action x' = A_a x + b_a."""
        try:
            index = self.action_names.index(action)
        except ValueError as error:
            raise KeyError(action) from error
        field = self.field
        vector = tuple(field.coerce(value) for value in state)
        if len(vector) != self.state_dimension:
            raise ValueError("source state dimension is incorrect")
        linear = _matrix_vector(
            self.actions[index].matrix,
            vector,
            field,
            ncols=self.state_dimension,
        )
        return tuple(
            field.add(value, bias)
            for value, bias in zip(linear, self.actions[index].bias)
        )

    def preserves_observations(
        self,
        rows: Sequence[Sequence[object]],
    ) -> bool:
        """Return whether every requested linear observation factors through B."""
        field = self.field
        normalized = _normalize_matrix(
            rows,
            field,
            ncols=self.state_dimension,
            name="required observation matrix",
        )
        return all(
            _row_coordinates(
                self.basis,
                row,
                field,
                ncols=self.state_dimension,
            ) is not None
            for row in normalized
        )

    def verify(self) -> bool:
        """Replay closure, decoder, action intertwining, and bias identities."""
        try:
            field = self.field
            if not _is_prime(self.prime):
                return False
            if not 1 <= self.state_dimension <= MAX_AFFINE_DIMENSION:
                return False
            if not 1 <= len(self.observation_matrix) <= MAX_AFFINE_OBSERVATIONS:
                return False
            if len(self.actions) > MAX_AFFINE_ACTIONS:
                return False
            if len(set(self.action_names)) != len(self.actions):
                return False
            if any(
                len(row) != self.state_dimension
                or any(type(value) is not int or not 0 <= value < self.prime for value in row)
                for row in self.observation_matrix
            ):
                return False
            if any(
                len(action.matrix) != self.state_dimension
                or any(
                    len(row) != self.state_dimension
                    or any(type(value) is not int or not 0 <= value < self.prime for value in row)
                    for row in action.matrix
                )
                or len(action.bias) != self.state_dimension
                or any(type(value) is not int or not 0 <= value < self.prime for value in action.bias)
                for action in self.actions
            ):
                return False
            if not 0 <= self.closure_rounds <= self.state_dimension + 1:
                return False

            expected_basis, expected_matrices, expected_biases, expected_decoder, rounds = (
                _construct_quotient(
                    self.observation_matrix,
                    self.actions,
                    field,
                    self.state_dimension,
                )
            )
            return (
                self.basis == expected_basis
                and self.quotient_actions == expected_matrices
                and self.quotient_biases == expected_biases
                and self.observation_decoder == expected_decoder
                and self.closure_rounds == rounds
                and len(self.basis) == self.observable_dimension
                and all(len(row) == self.state_dimension for row in self.basis)
                and len(self.quotient_actions) == len(self.actions)
                and len(self.quotient_biases) == len(self.actions)
                and len(self.observation_decoder) == self.observation_count
                and all(len(row) == self.observable_dimension for row in self.observation_decoder)
            )
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "structural-vision.affine-observable-quotient.v1",
            "prime": self.prime,
            "state_dimension": self.state_dimension,
            "observation_matrix": [list(row) for row in self.observation_matrix],
            "actions": [
                {
                    "name": action.name,
                    "matrix": [list(row) for row in action.matrix],
                    "bias": list(action.bias),
                }
                for action in self.actions
            ],
            "basis": [list(row) for row in self.basis],
            "quotient_actions": [
                [list(row) for row in matrix] for matrix in self.quotient_actions
            ],
            "quotient_biases": [list(row) for row in self.quotient_biases],
            "observation_decoder": [list(row) for row in self.observation_decoder],
            "closure_rounds": self.closure_rounds,
        }


def _construct_quotient(
    observation_matrix: Matrix,
    actions: tuple[AffineAction, ...],
    field: PrimeField,
    state_dimension: int,
) -> tuple[Matrix, tuple[Matrix, ...], tuple[Vector, ...], Matrix, int]:
    basis = _row_basis(
        observation_matrix, field, ncols=state_dimension
    )
    rounds = 0
    while True:
        expanded = list(basis)
        for action in actions:
            expanded.extend(
                _matrix_multiply(
                    basis,
                    action.matrix,
                    field,
                    left_ncols=state_dimension,
                    right_ncols=state_dimension,
                )
            )
        refined = _row_basis(
            tuple(expanded), field, ncols=state_dimension
        )
        rounds += 1
        if len(refined) == len(basis):
            basis = refined
            break
        basis = refined
        if rounds > state_dimension:
            raise RuntimeError("affine observable closure exceeded its rank bound")

    quotient_actions: list[Matrix] = []
    quotient_biases: list[Vector] = []
    for action in actions:
        pulled_back = _matrix_multiply(
            basis,
            action.matrix,
            field,
            left_ncols=state_dimension,
            right_ncols=state_dimension,
        )
        coefficients: list[Vector] = []
        for row in pulled_back:
            coordinates = _row_coordinates(
                basis,
                row,
                field,
                ncols=state_dimension,
            )
            if coordinates is None:
                raise RuntimeError("observable closure omitted an action pullback")
            coefficients.append(coordinates)
        quotient_actions.append(tuple(coefficients))
        quotient_biases.append(
            _matrix_vector(basis, action.bias, field, ncols=state_dimension)
        )

    decoder_rows: list[Vector] = []
    for row in observation_matrix:
        coordinates = _row_coordinates(
            basis,
            row,
            field,
            ncols=state_dimension,
        )
        if coordinates is None:
            raise RuntimeError("original observation was lost during quotient construction")
        decoder_rows.append(coordinates)

    return (
        basis,
        tuple(quotient_actions),
        tuple(quotient_biases),
        tuple(decoder_rows),
        rounds,
    )


def affine_observable_quotient(
    observation: Sequence[Sequence[object]],
    actions: Sequence[AffineAction],
    *,
    prime: int,
) -> AffineObservableQuotient:
    """Construct the exact smallest affine observable quotient over GF(prime).

    The quotient is the minimal pullback-closed *linear row space* generated by
    the declared sensor rows. Action-dependent affine biases are then projected
    through the same basis. This is not a finite-state enumeration: the source
    state space is GF(p)^n, represented by its matrices and bias vectors.
    """
    field = PrimeField(prime)
    if isinstance(observation, (str, bytes)):
        raise ValueError("observation must be a sequence of rows")
    if isinstance(actions, (str, bytes)):
        raise ValueError("actions must be a sequence of AffineAction values")
    action_tuple = tuple(actions)
    if len(action_tuple) > MAX_AFFINE_ACTIONS:
        raise ValueError(f"action count exceeds {MAX_AFFINE_ACTIONS}")
    if any(not isinstance(action, AffineAction) for action in action_tuple):
        raise TypeError("every action must be an AffineAction")
    if len(set(action.name for action in action_tuple)) != len(action_tuple):
        raise ValueError("action names must be unique")

    raw_observation = tuple(tuple(row) for row in observation)
    if not 1 <= len(raw_observation) <= MAX_AFFINE_OBSERVATIONS:
        raise ValueError(
            f"observation count must be within 1..{MAX_AFFINE_OBSERVATIONS}"
        )
    if not raw_observation:
        raise ValueError("at least one observation row is required")
    state_dimension = len(raw_observation[0])
    if not 1 <= state_dimension <= MAX_AFFINE_DIMENSION:
        raise ValueError(
            f"state dimension must be within 1..{MAX_AFFINE_DIMENSION}"
        )
    normalized_observation = _normalize_matrix(
        raw_observation,
        field,
        ncols=state_dimension,
        name="observation matrix",
    )
    normalized_actions: list[AffineAction] = []
    for action in action_tuple:
        matrix = _normalize_matrix(
            action.matrix,
            field,
            ncols=state_dimension,
            name=f"action {action.name} matrix",
            max_rows=MAX_AFFINE_DIMENSION,
        )
        if len(matrix) != state_dimension:
            raise ValueError(f"action {action.name} matrix must be square")
        bias = tuple(field.coerce(value) for value in action.bias)
        if len(bias) != state_dimension:
            raise ValueError(f"action {action.name} bias must have {state_dimension} coordinates")
        normalized_actions.append(AffineAction(action.name, matrix, bias))

    result_values = _construct_quotient(
        normalized_observation,
        tuple(normalized_actions),
        field,
        state_dimension,
    )
    result = AffineObservableQuotient(
        prime=prime,
        state_dimension=state_dimension,
        observation_matrix=normalized_observation,
        actions=tuple(normalized_actions),
        basis=result_values[0],
        quotient_actions=result_values[1],
        quotient_biases=result_values[2],
        observation_decoder=result_values[3],
        closure_rounds=result_values[4],
    )
    if not result.verify():
        raise RuntimeError("affine observable quotient failed exact replay")
    return result


__all__ = [
    "AffineAction",
    "AffineObservableQuotient",
    "MAX_AFFINE_ACTIONS",
    "MAX_AFFINE_DIMENSION",
    "MAX_AFFINE_OBSERVATIONS",
    "MAX_AFFINE_PRIME",
    "PrimeField",
    "affine_observable_quotient",
]

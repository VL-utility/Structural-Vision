"""Exact dual obstructions to affine observation factorization.

For a prime-field affine observer with closed row space B, a requested row r
is observable exactly when r lies in Row(B). If it does not, linear algebra
provides a direction v with

    B v = 0,       r v = 1.

The observer cannot distinguish x from x+v, while the requested row does.
A proposed additional sensor row c can resolve this particular obstruction
only if c v != 0. That pairing condition is necessary, not sufficient for
recovering every requested row; the complete subset planner remains the
authoritative sufficiency and optimality checker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .affine_observer import (
    AffineObservableQuotient,
    Matrix,
    PrimeField,
    Vector,
    _normalize_matrix,
    _rref,
)
from .contracts import canonical_digest


def _dot(left: Sequence[int], right: Sequence[int], field: PrimeField) -> int:
    if len(left) != len(right):
        raise ValueError("dot-product vectors must have equal length")
    total = 0
    for first, second in zip(left, right):
        total = field.add(total, field.mul(first, second))
    return total


def _basis_digest(quotient: AffineObservableQuotient) -> str:
    return canonical_digest(
        "structural-vision.affine-observer-basis.v1",
        {
            "prime": quotient.prime,
            "state_dimension": quotient.state_dimension,
            "basis": [list(row) for row in quotient.basis],
            "actions": [
                {
                    "name": action.name,
                    "matrix": [list(row) for row in action.matrix],
                    "bias": list(action.bias),
                }
                for action in quotient.actions
            ],
        },
    )


@dataclass(frozen=True, slots=True)
class AffineSensorAcquisitionConstraint:
    """Necessary measurement condition induced by an invisible state direction.

    At least one newly acquired linear sensor row must have nonzero pairing
    with invisible_direction to distinguish the specific state pair certified
    by the originating obstruction.
    """

    prime: int
    state_dimension: int
    target_row_index: int
    target_row: Vector
    invisible_direction: Vector
    basis_digest: str

    def __post_init__(self) -> None:
        PrimeField(self.prime)
        if type(self.state_dimension) is not int or self.state_dimension < 1:
            raise ValueError("state_dimension must be a positive integer")
        if type(self.target_row_index) is not int or self.target_row_index < 0:
            raise ValueError("target_row_index must be non-negative")
        if (
            len(self.target_row) != self.state_dimension
            or len(self.invisible_direction) != self.state_dimension
        ):
            raise ValueError("sensor constraint vectors have the wrong dimension")
        if any(type(value) is not int or not 0 <= value < self.prime for value in self.target_row):
            raise ValueError("target row must contain canonical field residues")
        if any(
            type(value) is not int or not 0 <= value < self.prime
            for value in self.invisible_direction
        ):
            raise ValueError("invisible direction must contain canonical field residues")
        if not any(self.invisible_direction):
            raise ValueError("invisible direction must be non-zero")

    def verify(self, quotient: AffineObservableQuotient) -> bool:
        if (
            quotient.prime != self.prime
            or quotient.state_dimension != self.state_dimension
            or _basis_digest(quotient) != self.basis_digest
        ):
            return False
        field = PrimeField(self.prime)
        return (
            all(
                _dot(row, self.invisible_direction, field) == 0
                for row in quotient.basis
            )
            and _dot(self.target_row, self.invisible_direction, field) == 1
            and bool(any(self.invisible_direction))
        )

    def satisfied_by_sensor_rows(
        self,
        rows: Sequence[Sequence[object]],
    ) -> bool:
        """Return whether at least one proposed row separates this state pair."""
        field = PrimeField(self.prime)
        normalized = _normalize_matrix(
            rows,
            field,
            ncols=self.state_dimension,
            name="candidate sensor rows",
        )
        return any(
            _dot(row, self.invisible_direction, field) != 0
            for row in normalized
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "structural-vision.affine-sensor-acquisition-constraint.v1",
            "prime": self.prime,
            "state_dimension": self.state_dimension,
            "target_row_index": self.target_row_index,
            "target_row": list(self.target_row),
            "invisible_direction": list(self.invisible_direction),
            "basis_digest": self.basis_digest,
            "condition": "exists-sensor-row-with-nonzero-pairing",
            "sufficiency": "necessary-for-this-obstruction-only",
        }


@dataclass(frozen=True, slots=True)
class AffineObservationObstruction:
    """A normalized exact witness that a target row does not factor through B."""

    prime: int
    state_dimension: int
    target_row_index: int
    target_row: Vector
    invisible_direction: Vector
    target_pairing: int
    basis_digest: str

    def __post_init__(self) -> None:
        PrimeField(self.prime)
        if type(self.target_row_index) is not int or self.target_row_index < 0:
            raise ValueError("target_row_index must be non-negative")
        if (
            len(self.target_row) != self.state_dimension
            or len(self.invisible_direction) != self.state_dimension
        ):
            raise ValueError("obstruction vectors must match state_dimension")
        if any(
            type(value) is not int or not 0 <= value < self.prime
            for value in self.target_row + self.invisible_direction
        ):
            raise ValueError("obstruction vectors must contain canonical field residues")
        if type(self.target_pairing) is not int or self.target_pairing != 1:
            raise ValueError("obstruction target pairing must be normalized to one")
        if (
            type(self.basis_digest) is not str
            or len(self.basis_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.basis_digest)
        ):
            raise ValueError("basis_digest must be a lowercase SHA-256 digest")

    @property
    def acquisition_constraint(self) -> AffineSensorAcquisitionConstraint:
        return AffineSensorAcquisitionConstraint(
            prime=self.prime,
            state_dimension=self.state_dimension,
            target_row_index=self.target_row_index,
            target_row=self.target_row,
            invisible_direction=self.invisible_direction,
            basis_digest=self.basis_digest,
        )

    def verify(self, quotient: AffineObservableQuotient) -> bool:
        if (
            quotient.prime != self.prime
            or quotient.state_dimension != self.state_dimension
            or _basis_digest(quotient) != self.basis_digest
        ):
            return False
        field = PrimeField(self.prime)
        return (
            all(
                _dot(row, self.invisible_direction, field) == 0
                for row in quotient.basis
            )
            and _dot(
                self.target_row, self.invisible_direction, field
            ) == self.target_pairing == 1
            and self.acquisition_constraint.verify(quotient)
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "structural-vision.affine-observation-obstruction.v1",
            "prime": self.prime,
            "state_dimension": self.state_dimension,
            "target_row_index": self.target_row_index,
            "target_row": list(self.target_row),
            "invisible_direction": list(self.invisible_direction),
            "target_pairing": self.target_pairing,
            "basis_digest": self.basis_digest,
            "acquisition_constraint": self.acquisition_constraint.to_dict(),
        }


def _kernel_basis(
    matrix: Matrix,
    field: PrimeField,
    *,
    ncols: int,
) -> tuple[Vector, ...]:
    """Return a deterministic free-column basis of the right kernel."""
    reduced, pivots = _rref(matrix, field, ncols=ncols)
    free_columns = tuple(
        column for column in range(ncols) if column not in pivots
    )
    vectors: list[Vector] = []
    for free in free_columns:
        vector = [0] * ncols
        vector[free] = 1
        for row_index, pivot in enumerate(pivots):
            vector[pivot] = field.neg(reduced[row_index][free])
        vectors.append(tuple(vector))
    return tuple(vectors)


def obstruct_affine_observations(
    quotient: AffineObservableQuotient,
    required_rows: Sequence[Sequence[object]],
) -> tuple[AffineObservationObstruction, ...]:
    """Return one exact dual witness for each requested row outside Row(B).

    Each witness is normalized so the requested row evaluates to one on the
    returned invisible direction. Rows already in Row(B) produce no witness.
    The quotient's action closure makes the direction invisible at every
    future time under the declared affine action family: affine biases cancel
    when comparing two source states.
    """
    if not isinstance(quotient, AffineObservableQuotient):
        raise TypeError("quotient must be an AffineObservableQuotient")
    if not quotient.verify():
        raise ValueError("affine observer quotient failed its own verification")
    field = quotient.field
    normalized = _normalize_matrix(
        required_rows,
        field,
        ncols=quotient.state_dimension,
        name="required observation matrix",
    )
    kernel = _kernel_basis(
        quotient.basis,
        field,
        ncols=quotient.state_dimension,
    )
    basis_digest = _basis_digest(quotient)
    result: list[AffineObservationObstruction] = []
    from .affine_observer import _row_coordinates
    for row_index, target_row in enumerate(normalized):
        if _row_coordinates(
            quotient.basis,
            target_row,
            field,
            ncols=quotient.state_dimension,
        ) is not None:
            continue
        witness: Vector | None = None
        for candidate in kernel:
            value = _dot(target_row, candidate, field)
            if value:
                inverse = pow(value, -1, field.prime)
                witness = tuple(
                    field.mul(coordinate, inverse) for coordinate in candidate
                )
                break
        if witness is None:
            raise RuntimeError("outside-row-space target had no nullspace separator")
        obstruction = AffineObservationObstruction(
            prime=quotient.prime,
            state_dimension=quotient.state_dimension,
            target_row_index=row_index,
            target_row=tuple(target_row),
            invisible_direction=witness,
            target_pairing=1,
            basis_digest=basis_digest,
        )
        if not obstruction.verify(quotient):
            raise RuntimeError("constructed affine observation obstruction failed replay")
        result.append(obstruction)
    return tuple(result)


__all__ = [
    "AffineObservationObstruction",
    "AffineSensorAcquisitionConstraint",
    "obstruct_affine_observations",
]

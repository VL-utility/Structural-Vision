"""Exact polynomial Koopman observer closure over finite prime fields.

For a polynomial action F and scalar observable h, the Koopman pullback is
U_F(h) = h o F. Pullback is linear on the finite-dimensional algebra of
polynomial functions on GF(p)^n, even when F is nonlinear.

Each polynomial function has a unique reduced representative with every
variable exponent in {0,...,p-1}; the reduction uses x_i^p = x_i. Starting
from requested observations, this module closes their span under every action
pullback. For basis observables phi_i, the result carries exact matrices M_a
and decoder D satisfying

    phi(F_a(x)) = M_a phi(x)
    h(x) = D phi(x).

This is an exact observer feature-space realization. Its dimension is the
rank of the invariant span of functions, not the number of observable state
classes; those are distinct geometric quantities. The implementation never
enumerates GF(p)^n, and refuses when declared feature, support, or work budgets
are exceeded.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence

from .affine_observer import PrimeField, Vector

MAX_POLYNOMIAL_PRIME = 257
MAX_POLYNOMIAL_STATE_DIMENSION = 64
MAX_POLYNOMIAL_ACTIONS = 16
MAX_POLYNOMIAL_OBSERVATIONS = 64

Monomial = tuple[int, ...]
Term = tuple[Monomial, int]
Matrix = tuple[tuple[int, ...], ...]


class PolynomialObserverRefused(ValueError):
    """A polynomial Ground exceeds or violates its exact declared contract."""


def _reduced_exponent(exponent: int, prime: int) -> int:
    if exponent == 0:
        return 0
    return 1 + ((exponent - 1) % (prime - 1))


def _same_ring(left: "Polynomial", right: "Polynomial") -> None:
    if left.prime != right.prime or left.state_dimension != right.state_dimension:
        raise ValueError("polynomials belong to different finite-field rings")


def _polynomial_memory_estimate(
    polynomials: Sequence["Polynomial"],
    matrices: Sequence[Matrix],
    state_dimension: int,
) -> int:
    """A deterministic encoded-structure estimate, not process RSS."""
    term_count = sum(len(poly.terms) for poly in polynomials)
    matrix_entries = sum(len(row) for matrix in matrices for row in matrix)
    return (
        term_count * (8 + 2 * state_dimension)
        + matrix_entries * 8
        + 64 * (len(polynomials) + len(matrices) + 1)
    )


@dataclass(frozen=True, slots=True)
class PolynomialObserverLimits:
    """Explicit refusal limits for exact symbolic closure."""

    max_features: int = 512
    max_work_units: int = 5_000_000
    max_terms_per_polynomial: int = 20_000
    max_total_basis_terms: int = 200_000
    max_closure_rounds: int = 513

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.max_closure_rounds < 1:
            raise ValueError("max_closure_rounds must be positive")

    def to_dict(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class _PolynomialWorkMeter:
    def __init__(self, limits: PolynomialObserverLimits) -> None:
        self.limits = limits
        self.work_units = 0

    def charge(self, amount: int) -> None:
        if amount < 0:
            raise RuntimeError("negative polynomial work charge")
        self.work_units += amount
        if self.work_units > self.limits.max_work_units:
            raise PolynomialObserverRefused(
                "polynomial work budget exhausted before exact closure"
            )


@dataclass(frozen=True, slots=True)
class Polynomial:
    """Canonical reduced polynomial function over GF(prime)^state_dimension.

    Terms are tuples of exponent-vector / coefficient pairs. Exponents are
    reduced by x^p=x, and coefficients are canonical prime-field residues.
    """

    prime: int
    state_dimension: int
    terms: tuple[Term, ...]

    def __post_init__(self) -> None:
        if (
            type(self.state_dimension) is not int
            or not 1 <= self.state_dimension <= MAX_POLYNOMIAL_STATE_DIMENSION
        ):
            raise ValueError(
                f"polynomial state dimension must be within "
                f"1..{MAX_POLYNOMIAL_STATE_DIMENSION}"
            )
        if type(self.prime) is not int or self.prime > MAX_POLYNOMIAL_PRIME:
            raise ValueError(
                f"polynomial prime must be no greater than {MAX_POLYNOMIAL_PRIME}"
            )
        field = PrimeField(self.prime)
        combined: dict[Monomial, int] = {}
        for exponent_vector, coefficient in self.terms:
            if isinstance(exponent_vector, (str, bytes)):
                raise ValueError("monomial exponents must be a coordinate sequence")
            exponents = tuple(exponent_vector)
            if len(exponents) != self.state_dimension:
                raise ValueError("monomial exponent vector has the wrong dimension")
            normalized: list[int] = []
            for exponent in exponents:
                if type(exponent) is not int or exponent < 0:
                    raise ValueError(
                        "monomial exponents must be non-negative exact integers"
                    )
                normalized.append(_reduced_exponent(exponent, self.prime))
            monomial = tuple(normalized)
            value = field.coerce(coefficient)
            combined[monomial] = field.add(combined.get(monomial, 0), value)
        canonical = tuple(
            (monomial, coefficient)
            for monomial, coefficient in sorted(combined.items())
            if coefficient
        )
        object.__setattr__(self, "terms", canonical)

    @classmethod
    def zero(cls, prime: int, state_dimension: int) -> "Polynomial":
        return cls(prime, state_dimension, ())

    @classmethod
    def one(cls, prime: int, state_dimension: int) -> "Polynomial":
        return cls.constant(prime, state_dimension, 1)

    @classmethod
    def constant(
        cls,
        prime: int,
        state_dimension: int,
        coefficient: object,
    ) -> "Polynomial":
        field = PrimeField(prime)
        value = field.coerce(coefficient)
        if not value:
            return cls.zero(prime, state_dimension)
        return cls(
            prime,
            state_dimension,
            (((0,) * state_dimension, value),),
        )

    @classmethod
    def variable(
        cls,
        prime: int,
        state_dimension: int,
        index: int,
    ) -> "Polynomial":
        if type(index) is not int or not 0 <= index < state_dimension:
            raise ValueError("variable index is outside the polynomial state dimension")
        exponents = [0] * state_dimension
        exponents[index] = 1
        return cls(prime, state_dimension, ((tuple(exponents), 1),))

    @classmethod
    def from_records(
        cls,
        prime: int,
        state_dimension: int,
        records: Sequence[Sequence[object]],
    ) -> "Polynomial":
        if isinstance(records, (str, bytes)):
            raise ValueError("polynomial records must be a sequence")
        terms: list[Term] = []
        field = PrimeField(prime)
        for index, record in enumerate(records):
            if isinstance(record, (str, bytes)) or len(record) != 2:
                raise ValueError(
                    f"polynomial term {index} must be [coefficient, exponent_vector]"
                )
            coefficient, raw_exponents = record
            if isinstance(raw_exponents, (str, bytes)):
                raise ValueError("monomial exponents must be a coordinate sequence")
            normalized_exponents: list[int] = []
            for exponent in raw_exponents:
                if isinstance(exponent, bool) or isinstance(exponent, float):
                    raise TypeError("monomial exponents must be exact non-negative integers")
                if isinstance(exponent, Fraction):
                    if exponent.denominator != 1:
                        raise ValueError("monomial exponents must be exact non-negative integers")
                    exponent = exponent.numerator
                if type(exponent) is not int or exponent < 0:
                    raise ValueError("monomial exponents must be exact non-negative integers")
                normalized_exponents.append(exponent)
            terms.append((tuple(normalized_exponents), field.coerce(coefficient)))
        return cls(prime, state_dimension, tuple(terms))

    @property
    def term_count(self) -> int:
        return len(self.terms)

    @property
    def is_zero(self) -> bool:
        return not self.terms

    def to_records(self) -> list[list[object]]:
        return [
            [coefficient, list(exponents)]
            for exponents, coefficient in self.terms
        ]

    def to_dict(self) -> dict[str, object]:
        return {
            "prime": self.prime,
            "state_dimension": self.state_dimension,
            "terms": self.to_records(),
        }

    def add(self, other: "Polynomial") -> "Polynomial":
        _same_ring(self, other)
        field = PrimeField(self.prime)
        values = dict(self.terms)
        for monomial, coefficient in other.terms:
            values[monomial] = field.add(values.get(monomial, 0), coefficient)
        return Polynomial(
            self.prime,
            self.state_dimension,
            tuple((monomial, coefficient) for monomial, coefficient in values.items()),
        )

    def scale(self, coefficient: object) -> "Polynomial":
        field = PrimeField(self.prime)
        scalar = field.coerce(coefficient)
        if not scalar:
            return Polynomial.zero(self.prime, self.state_dimension)
        return Polynomial(
            self.prime,
            self.state_dimension,
            tuple(
                (monomial, field.mul(value, scalar))
                for monomial, value in self.terms
            ),
        )

    def multiply(
        self,
        other: "Polynomial",
        *,
        meter: _PolynomialWorkMeter,
        limits: PolynomialObserverLimits,
    ) -> "Polynomial":
        _same_ring(self, other)
        if not self.terms or not other.terms:
            return Polynomial.zero(self.prime, self.state_dimension)
        meter.charge(len(self.terms) * len(other.terms))
        field = PrimeField(self.prime)
        values: dict[Monomial, int] = {}
        for left_exponents, left_coefficient in self.terms:
            for right_exponents, right_coefficient in other.terms:
                exponents = tuple(
                    _reduced_exponent(left + right, self.prime)
                    for left, right in zip(left_exponents, right_exponents)
                )
                coefficient = field.mul(left_coefficient, right_coefficient)
                values[exponents] = field.add(values.get(exponents, 0), coefficient)
        result = Polynomial(
            self.prime,
            self.state_dimension,
            tuple((monomial, coefficient) for monomial, coefficient in values.items()),
        )
        if result.term_count > limits.max_terms_per_polynomial:
            raise PolynomialObserverRefused(
                "polynomial support budget exhausted during multiplication"
            )
        return result

    def compose(
        self,
        coordinates: Sequence["Polynomial"],
        *,
        meter: _PolynomialWorkMeter,
        limits: PolynomialObserverLimits,
    ) -> "Polynomial":
        """Return self(coordinates[0],...,coordinates[n-1]) exactly."""
        substitutions = tuple(coordinates)
        if len(substitutions) != self.state_dimension:
            raise ValueError("polynomial action has the wrong coordinate count")
        for polynomial in substitutions:
            _same_ring(self, polynomial)
        result = Polynomial.zero(self.prime, self.state_dimension)
        for exponents, coefficient in self.terms:
            term = Polynomial.constant(
                self.prime, self.state_dimension, coefficient
            )
            for index, exponent in enumerate(exponents):
                for _ in range(exponent):
                    term = term.multiply(
                        substitutions[index], meter=meter, limits=limits
                    )
                    if term.is_zero:
                        break
                if term.is_zero:
                    break
            result = result.add(term)
            if result.term_count > limits.max_terms_per_polynomial:
                raise PolynomialObserverRefused(
                    "polynomial support budget exhausted during composition"
                )
        return result

    def evaluate(self, state: Sequence[object]) -> int:
        if isinstance(state, (str, bytes)):
            raise ValueError("polynomial state must be a coordinate sequence")
        if len(state) != self.state_dimension:
            raise ValueError("state coordinate count does not match polynomial")
        field = PrimeField(self.prime)
        vector = tuple(field.coerce(value) for value in state)
        total = 0
        for exponents, coefficient in self.terms:
            value = coefficient
            for coordinate, exponent in zip(vector, exponents):
                if exponent:
                    value = field.mul(
                        value, pow(coordinate, exponent, self.prime)
                    )
            total = field.add(total, value)
        return total


@dataclass(frozen=True, slots=True)
class PolynomialAction:
    """One named deterministic polynomial state transition."""

    name: str
    coordinates: tuple[Polynomial, ...]

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("polynomial action name must be non-empty")
        if isinstance(self.coordinates, (str, bytes)):
            raise ValueError("polynomial action coordinates must be a sequence")
        object.__setattr__(self, "coordinates", tuple(self.coordinates))


class _SparsePolynomialSpan:
    """Deterministic RREF basis for a function subspace using sparse monomials."""

    def __init__(
        self,
        prime: int,
        state_dimension: int,
        meter: _PolynomialWorkMeter,
    ) -> None:
        self.prime = prime
        self.state_dimension = state_dimension
        self.meter = meter
        self._rows: dict[Monomial, Polynomial] = {}

    @property
    def pivots(self) -> tuple[Monomial, ...]:
        return tuple(sorted(self._rows, reverse=True))

    @property
    def basis(self) -> tuple[Polynomial, ...]:
        return tuple(self._rows[pivot] for pivot in self.pivots)

    @property
    def dimension(self) -> int:
        return len(self._rows)

    @property
    def total_terms(self) -> int:
        return sum(poly.term_count for poly in self._rows.values())

    def _subtract_scaled(
        self,
        row: dict[Monomial, int],
        basis_row: Polynomial,
        factor: int,
    ) -> dict[Monomial, int]:
        if not factor:
            return row
        self.meter.charge(basis_row.term_count)
        field = PrimeField(self.prime)
        for monomial, coefficient in basis_row.terms:
            value = field.sub(
                row.get(monomial, 0),
                field.mul(factor, coefficient),
            )
            if value:
                row[monomial] = value
            else:
                row.pop(monomial, None)
        return row

    def add(self, polynomial: Polynomial) -> Polynomial | None:
        if (
            polynomial.prime != self.prime
            or polynomial.state_dimension != self.state_dimension
        ):
            raise ValueError("polynomial span received a different ring")
        row = dict(polynomial.terms)
        for pivot in self.pivots:
            factor = row.get(pivot, 0)
            if factor:
                row = self._subtract_scaled(row, self._rows[pivot], factor)
        if not row:
            return None
        field = PrimeField(self.prime)
        pivot = max(row)
        inverse = pow(row[pivot], -1, self.prime)
        normalized = {
            monomial: field.mul(coefficient, inverse)
            for monomial, coefficient in row.items()
        }
        new_row = Polynomial(
            self.prime,
            self.state_dimension,
            tuple(normalized.items()),
        )

        # Keep reduced row-echelon form by eliminating the new pivot from old rows.
        new_terms = dict(new_row.terms)
        for old_pivot, old_row in tuple(self._rows.items()):
            old_terms = dict(old_row.terms)
            factor = old_terms.get(pivot, 0)
            if factor:
                self.meter.charge(len(old_terms) + len(new_terms))
                keys = set(old_terms) | set(new_terms)
                updated = tuple(
                    (
                        monomial,
                        field.sub(
                            old_terms.get(monomial, 0),
                            field.mul(factor, new_terms.get(monomial, 0)),
                        ),
                    )
                    for monomial in keys
                )
                self._rows[old_pivot] = Polynomial(
                    self.prime, self.state_dimension, updated
                )
        self._rows[pivot] = new_row
        return new_row

    def coordinates(self, polynomial: Polynomial) -> Vector | None:
        if (
            polynomial.prime != self.prime
            or polynomial.state_dimension != self.state_dimension
        ):
            raise ValueError("coordinate query belongs to a different polynomial ring")
        row = dict(polynomial.terms)
        coefficients: dict[Monomial, int] = {}
        for pivot in self.pivots:
            factor = row.get(pivot, 0)
            coefficients[pivot] = factor
            if factor:
                row = self._subtract_scaled(row, self._rows[pivot], factor)
        if row:
            return None
        return tuple(coefficients[pivot] for pivot in self.pivots)


def _check_limits(
    span: _SparsePolynomialSpan,
    limits: PolynomialObserverLimits,
) -> None:
    if span.dimension > limits.max_features:
        raise PolynomialObserverRefused(
            "polynomial observer feature-rank budget exhausted"
        )
    if span.total_terms > limits.max_total_basis_terms:
        raise PolynomialObserverRefused(
            "polynomial observer total basis-support budget exhausted"
        )


@dataclass(frozen=True, slots=True)
class PolynomialObservableQuotient:
    """Minimal exact Koopman-invariant span generated by selected observations."""

    prime: int
    state_dimension: int
    observations: tuple[Polynomial, ...]
    actions: tuple[PolynomialAction, ...]
    basis: tuple[Polynomial, ...]
    action_matrices: tuple[Matrix, ...]
    observation_decoder: Matrix
    closure_rounds: int
    work_units: int
    limits: PolynomialObserverLimits

    @property
    def feature_dimension(self) -> int:
        return len(self.basis)

    @property
    def source_state_count(self) -> int:
        return self.prime ** self.state_dimension

    @property
    def total_basis_terms(self) -> int:
        return sum(poly.term_count for poly in self.basis)

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(action.name for action in self.actions)

    @property
    def memory_estimate_bytes(self) -> int:
        polynomials = self.observations + tuple(
            polynomial
            for action in self.actions
            for polynomial in action.coordinates
        ) + self.basis
        return _polynomial_memory_estimate(
            polynomials,
            self.action_matrices + (self.observation_decoder,),
            self.state_dimension,
        )

    def project_state(self, state: Sequence[object]) -> Vector:
        return tuple(poly.evaluate(state) for poly in self.basis)

    def source_step(self, action: str, state: Sequence[object]) -> Vector:
        try:
            index = self.action_names.index(action)
        except ValueError as error:
            raise KeyError(action) from error
        return tuple(
            coordinate.evaluate(state)
            for coordinate in self.actions[index].coordinates
        )

    def advance(self, action: str, feature_state: Sequence[object]) -> Vector:
        try:
            index = self.action_names.index(action)
        except ValueError as error:
            raise KeyError(action) from error
        field = PrimeField(self.prime)
        vector = tuple(field.coerce(value) for value in feature_state)
        if len(vector) != self.feature_dimension:
            raise ValueError("feature-state dimension is incorrect")
        matrix = self.action_matrices[index]
        result = []
        for row in matrix:
            total = 0
            for coefficient, value in zip(row, vector):
                total = field.add(total, field.mul(coefficient, value))
            result.append(total)
        return tuple(result)

    def decode_observations(self, feature_state: Sequence[object]) -> Vector:
        field = PrimeField(self.prime)
        vector = tuple(field.coerce(value) for value in feature_state)
        if len(vector) != self.feature_dimension:
            raise ValueError("feature-state dimension is incorrect")
        result = []
        for row in self.observation_decoder:
            total = 0
            for coefficient, value in zip(row, vector):
                total = field.add(total, field.mul(coefficient, value))
            result.append(total)
        return tuple(result)

    def predict(
        self,
        state: Sequence[object],
        word: Sequence[str] = (),
    ) -> Vector:
        features = self.project_state(state)
        for action in tuple(word):
            features = self.advance(action, features)
        return self.decode_observations(features)

    def verify_with_work(self) -> tuple[bool, int]:
        """Use a queue-based closure replay and direct polynomial identities."""
        try:
            if (
                type(self.work_units) is not int
                or self.work_units < 0
                or not isinstance(self.limits, PolynomialObserverLimits)
                or not 2 <= self.prime <= MAX_POLYNOMIAL_PRIME
                or not 1 <= self.state_dimension <= MAX_POLYNOMIAL_STATE_DIMENSION
                or not 1 <= len(self.observations) <= MAX_POLYNOMIAL_OBSERVATIONS
                or len(self.actions) > MAX_POLYNOMIAL_ACTIONS
                or len(self.observations) > MAX_POLYNOMIAL_OBSERVATIONS
                or len(self.basis) > self.limits.max_features
                or len(self.action_matrices) != len(self.actions)
                or len(self.observation_decoder) != len(self.observations)
            ):
                return False, 0
            PrimeField(self.prime)
            for polynomial in (
                self.observations
                + self.basis
                + tuple(
                    coordinate
                    for action in self.actions
                    for coordinate in action.coordinates
                )
            ):
                if (
                    polynomial.prime != self.prime
                    or polynomial.state_dimension != self.state_dimension
                    or polynomial.term_count > self.limits.max_terms_per_polynomial
                    or any(
                        type(coefficient) is not int
                        or not 0 <= coefficient < self.prime
                        or len(monomial) != self.state_dimension
                        or any(
                            type(exponent) is not int
                            or not 0 <= exponent < self.prime
                            for exponent in monomial
                        )
                        for monomial, coefficient in polynomial.terms
                    )
                ):
                    return False, 0
            if len(set(self.action_names)) != len(self.actions):
                return False, 0
            if any(
                len(action.coordinates) != self.state_dimension
                for action in self.actions
            ):
                return False, 0
            dimension = self.feature_dimension
            if any(
                len(matrix) != dimension
                or any(len(row) != dimension for row in matrix)
                for matrix in self.action_matrices
            ):
                return False, 0
            if any(
                len(row) != dimension
                for row in self.observation_decoder
            ):
                return False, 0

            meter = _PolynomialWorkMeter(self.limits)
            canonical_span = _SparsePolynomialSpan(
                self.prime, self.state_dimension, meter
            )
            for polynomial in self.basis:
                added = canonical_span.add(polynomial)
                if added is None:
                    return False, meter.work_units
            if canonical_span.basis != self.basis:
                return False, meter.work_units

            # Verify decoder rows by direct polynomial reconstruction.
            for observation, coefficients in zip(
                self.observations, self.observation_decoder
            ):
                reconstructed = Polynomial.zero(
                    self.prime, self.state_dimension
                )
                for coefficient, basis_polynomial in zip(coefficients, self.basis):
                    reconstructed = reconstructed.add(
                        basis_polynomial.scale(coefficient)
                    )
                if reconstructed != observation:
                    return False, meter.work_units

            # Verify each basis pullback against its declared action row.
            for action_index, action in enumerate(self.actions):
                for basis_index, polynomial in enumerate(self.basis):
                    pulled = polynomial.compose(
                        action.coordinates,
                        meter=meter,
                        limits=self.limits,
                    )
                    reconstructed = Polynomial.zero(
                        self.prime, self.state_dimension
                    )
                    for coefficient, basis_polynomial in zip(
                        self.action_matrices[action_index][basis_index],
                        self.basis,
                    ):
                        reconstructed = reconstructed.add(
                            basis_polynomial.scale(coefficient)
                        )
                    if reconstructed != pulled:
                        return False, meter.work_units

            # Queue-driven generation proves minimality of the closed span.
            generated = _SparsePolynomialSpan(
                self.prime, self.state_dimension, meter
            )
            queue: deque[Polynomial] = deque()
            for observation in self.observations:
                added = generated.add(observation)
                if added is not None:
                    queue.append(added)
                    _check_limits(generated, self.limits)
            while queue:
                current = queue.popleft()
                for action in self.actions:
                    pulled = current.compose(
                        action.coordinates,
                        meter=meter,
                        limits=self.limits,
                    )
                    added = generated.add(pulled)
                    if added is not None:
                        queue.append(added)
                        _check_limits(generated, self.limits)
            if generated.basis != self.basis:
                return False, meter.work_units
            if self.closure_rounds < 1 or self.closure_rounds > self.limits.max_closure_rounds:
                return False, meter.work_units
            if self.total_basis_terms > self.limits.max_total_basis_terms:
                return False, meter.work_units
            return True, meter.work_units
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False, 0

    def verify(self) -> bool:
        return self.verify_with_work()[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "structural-vision.polynomial-observer-quotient.v1",
            "prime": self.prime,
            "state_dimension": self.state_dimension,
            "source_state_count": str(self.source_state_count),
            "observations": [poly.to_dict() for poly in self.observations],
            "actions": [
                {
                    "name": action.name,
                    "coordinates": [poly.to_dict() for poly in action.coordinates],
                }
                for action in self.actions
            ],
            "basis": [poly.to_dict() for poly in self.basis],
            "action_matrices": [
                [list(row) for row in matrix] for matrix in self.action_matrices
            ],
            "observation_decoder": [
                list(row) for row in self.observation_decoder
            ],
            "feature_dimension": self.feature_dimension,
            "total_basis_terms": self.total_basis_terms,
            "closure_rounds": self.closure_rounds,
            "work_units": self.work_units,
            "limits": self.limits.to_dict(),
            "state_enumeration": "not-performed",
            "equivalence_scope": "all-finite-action-words",
        }


def build_polynomial_observer_quotient(
    observations: Sequence[Polynomial],
    actions: Sequence[PolynomialAction],
    *,
    prime: int,
    state_dimension: int,
    limits: PolynomialObserverLimits | None = None,
) -> PolynomialObservableQuotient:
    """Construct the exact action-closed span of selected polynomial functions."""
    selected_limits = limits or PolynomialObserverLimits()
    if not isinstance(selected_limits, PolynomialObserverLimits):
        raise TypeError("limits must be a PolynomialObserverLimits")
    if (
        type(state_dimension) is not int
        or not 1 <= state_dimension <= MAX_POLYNOMIAL_STATE_DIMENSION
    ):
        raise ValueError("state_dimension is outside the polynomial observer limit")
    PrimeField(prime)
    if isinstance(observations, (str, bytes)) or isinstance(actions, (str, bytes)):
        raise ValueError("observations and actions must be sequences")
    observation_values = tuple(observations)
    action_values = tuple(actions)
    if not 1 <= len(observation_values) <= MAX_POLYNOMIAL_OBSERVATIONS:
        raise ValueError(
            f"observation count must be within 1..{MAX_POLYNOMIAL_OBSERVATIONS}"
        )
    if len(action_values) > MAX_POLYNOMIAL_ACTIONS:
        raise ValueError(f"action count exceeds {MAX_POLYNOMIAL_ACTIONS}")
    if any(not isinstance(action, PolynomialAction) for action in action_values):
        raise TypeError("every action must be a PolynomialAction")
    if len({action.name for action in action_values}) != len(action_values):
        raise ValueError("polynomial action names must be unique")
    for polynomial in observation_values:
        if (
            not isinstance(polynomial, Polynomial)
            or polynomial.prime != prime
            or polynomial.state_dimension != state_dimension
        ):
            raise ValueError("observation polynomial belongs to a different ring")
        if polynomial.term_count > selected_limits.max_terms_per_polynomial:
            raise PolynomialObserverRefused("input observation support exceeds term budget")
    for action in action_values:
        if len(action.coordinates) != state_dimension or any(
            not isinstance(polynomial, Polynomial)
            or polynomial.prime != prime
            or polynomial.state_dimension != state_dimension
            or polynomial.term_count > selected_limits.max_terms_per_polynomial
            for polynomial in action.coordinates
        ):
            raise ValueError(f"action {action.name} coordinates do not match the Ground ring")

    meter = _PolynomialWorkMeter(selected_limits)
    span = _SparsePolynomialSpan(prime, state_dimension, meter)
    for polynomial in observation_values:
        span.add(polynomial)
        _check_limits(span, selected_limits)

    closure_rounds = 0
    while True:
        before = span.dimension
        snapshot = span.basis
        for polynomial in snapshot:
            for action in action_values:
                pulled = polynomial.compose(
                    action.coordinates,
                    meter=meter,
                    limits=selected_limits,
                )
                span.add(pulled)
                _check_limits(span, selected_limits)
        closure_rounds += 1
        if span.dimension == before:
            break
        if closure_rounds >= selected_limits.max_closure_rounds:
            raise PolynomialObserverRefused(
                "polynomial observer closure-round budget exhausted"
            )

    basis = span.basis
    action_matrices: list[Matrix] = []
    for action in action_values:
        matrix_rows: list[Vector] = []
        for polynomial in basis:
            pulled = polynomial.compose(
                action.coordinates,
                meter=meter,
                limits=selected_limits,
            )
            coordinates = span.coordinates(pulled)
            if coordinates is None:
                raise RuntimeError("polynomial observer closure omitted an action pullback")
            matrix_rows.append(coordinates)
        action_matrices.append(tuple(matrix_rows))

    decoder_rows: list[Vector] = []
    for observation in observation_values:
        coordinates = span.coordinates(observation)
        if coordinates is None:
            raise RuntimeError("polynomial observer basis lost a source observation")
        decoder_rows.append(coordinates)

    return PolynomialObservableQuotient(
        prime=prime,
        state_dimension=state_dimension,
        observations=observation_values,
        actions=action_values,
        basis=basis,
        action_matrices=tuple(action_matrices),
        observation_decoder=tuple(decoder_rows),
        closure_rounds=closure_rounds,
        work_units=meter.work_units,
        limits=selected_limits,
    )


__all__ = [
    "MAX_POLYNOMIAL_ACTIONS",
    "MAX_POLYNOMIAL_OBSERVATIONS",
    "MAX_POLYNOMIAL_PRIME",
    "MAX_POLYNOMIAL_STATE_DIMENSION",
    "Polynomial",
    "PolynomialAction",
    "PolynomialObservableQuotient",
    "PolynomialObserverLimits",
    "PolynomialObserverRefused",
    "build_polynomial_observer_quotient",
]

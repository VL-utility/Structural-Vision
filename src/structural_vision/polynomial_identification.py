"""Exact identification of bounded-degree polynomial actions from traces.

The learner does not infer an arbitrary nonlinear law from finite samples.
It solves an exact finite-field linear system for each action coordinate in a
declared reduced-monomial hypothesis class of bounded total degree.

If the design matrix has full column rank, the polynomial coordinate is
unique inside that class. Otherwise the result retains an exact affine family:
a particular sample-fitting polynomial plus a basis of nullspace directions.
Each nullspace direction is turned into a state at which an alternative law
differs from the candidate while agreeing with all supplied samples.

These are exact distinguishing inputs for the declared hypothesis class,
not claims about a physical process outside that class.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Sequence

from .affine_observer import PrimeField, _rref
from .polynomial_observer import (
    MAX_POLYNOMIAL_ACTIONS,
    MAX_POLYNOMIAL_PRIME,
    MAX_POLYNOMIAL_STATE_DIMENSION,
    Monomial,
    Polynomial,
    PolynomialAction,
)

MAX_POLYNOMIAL_IDENTIFICATION_SAMPLES = 4096
MAX_POLYNOMIAL_IDENTIFICATION_MONOMIALS = 4096


class PolynomialIdentificationRefused(ValueError):
    """A polynomial trace set or identification request is outside its contract."""


class PolynomialIdentificationStatus(StrEnum):
    UNIQUE = "unique-within-hypothesis-class"
    UNDERDETERMINED = "underdetermined"


@dataclass(frozen=True, slots=True)
class PolynomialIdentificationLimits:
    """Hard limits for exact trace interpolation and distinguishing inputs."""

    max_samples: int = 4096
    max_monomials: int = MAX_POLYNOMIAL_IDENTIFICATION_MONOMIALS
    max_work_units: int = 10_000_000
    max_witness_search_units: int = 2_000_000

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.max_monomials < 1:
            raise ValueError("max_monomials must be positive")

    def to_dict(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class PolynomialTransitionSample:
    """One observed input/output transition for a named source action."""

    action: str
    state: tuple[object, ...]
    next_state: tuple[object, ...]

    def __post_init__(self) -> None:
        if type(self.action) is not str or not self.action.strip():
            raise ValueError("sample action must be a non-empty string")
        if isinstance(self.state, (str, bytes)) or isinstance(self.next_state, (str, bytes)):
            raise ValueError("sample state vectors must be coordinate sequences")
        object.__setattr__(self, "state", tuple(self.state))
        object.__setattr__(self, "next_state", tuple(self.next_state))


@dataclass(frozen=True, slots=True)
class PolynomialDistinguishingQuery:
    """An input where one exact alternative coordinate law differs."""

    action: str
    coordinate_index: int
    state: tuple[int, ...]
    candidate_value: int
    alternative_value: int
    nullspace_index: int

    def __post_init__(self) -> None:
        if type(self.action) is not str or not self.action.strip():
            raise ValueError("query action must be a non-empty string")
        for name in ("coordinate_index", "candidate_value", "alternative_value", "nullspace_index"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.candidate_value == self.alternative_value:
            raise ValueError("distinguishing query must separate the candidate and alternative")

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "coordinate_index": self.coordinate_index,
            "state": list(self.state),
            "candidate_value": self.candidate_value,
            "alternative_value": self.alternative_value,
            "nullspace_index": self.nullspace_index,
        }



@dataclass(frozen=True, slots=True)
class PolynomialRecoveryQuery:
    """One input whose evaluations add an independent constraint on nullspace coefficients."""

    action: str
    coordinate_index: int
    state: tuple[int, ...]
    prime: int
    candidate_value: int
    nullspace_response: tuple[int, ...]
    query_index: int

    def __post_init__(self) -> None:
        if type(self.action) is not str or not self.action.strip():
            raise ValueError("query action must be a non-empty string")
        for name in ("coordinate_index", "prime", "candidate_value", "query_index"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.prime < 2:
            raise ValueError("query prime must be at least two")
        state = tuple(self.state)
        response = tuple(self.nullspace_response)
        if not response:
            raise ValueError("recovery query must evaluate at least one nullspace direction")
        if any(type(value) is not int or not 0 <= value < self.prime for value in state):
            raise ValueError("query state coordinates must be canonical prime-field residues")
        if not 0 <= self.candidate_value < self.prime:
            raise ValueError("candidate_value must be a canonical prime-field residue")
        if any(type(value) is not int or not 0 <= value < self.prime for value in response):
            raise ValueError("nullspace_response values must be canonical prime-field residues")
        if not any(response):
            raise ValueError("recovery query must constrain at least one nullspace direction")
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "nullspace_response", response)

    def predict(self, nullspace_coefficients: Sequence[int]) -> int:
        """Predict this coordinate's output for one coefficient choice in the affine family."""
        coefficients = tuple(nullspace_coefficients)
        if len(coefficients) != len(self.nullspace_response):
            raise ValueError("coefficient vector must match the nullspace dimension")
        if any(
            type(value) is not int or not 0 <= value < self.prime
            for value in coefficients
        ):
            raise ValueError("nullspace coefficients must be canonical prime-field residues")
        return (
            self.candidate_value
            + sum(
                coefficient * response
                for coefficient, response in zip(
                    coefficients, self.nullspace_response
                )
            )
        ) % self.prime

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "coordinate_index": self.coordinate_index,
            "state": list(self.state),
            "prime": self.prime,
            "candidate_value": self.candidate_value,
            "nullspace_response": list(self.nullspace_response),
            "query_index": self.query_index,
        }


@dataclass(frozen=True, slots=True)
class PolynomialCoordinateFit:
    """One coordinate's exact affine solution space in coefficient form."""

    candidate: Polynomial
    design_rank: int
    monomial_count: int
    nullspace_basis: tuple[Polynomial, ...]
    distinguishing_queries: tuple[PolynomialDistinguishingQuery, ...]
    recovery_queries: tuple[PolynomialRecoveryQuery, ...]

    @property
    def unique(self) -> bool:
        return not self.nullspace_basis

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate": self.candidate.to_dict(),
            "design_rank": self.design_rank,
            "monomial_count": self.monomial_count,
            "unique": self.unique,
            "nullspace_basis": [
                polynomial.to_dict() for polynomial in self.nullspace_basis
            ],
            "distinguishing_queries": [
                item.to_dict() for item in self.distinguishing_queries
            ],
            "recovery_queries": [
                item.to_dict() for item in self.recovery_queries
            ],
            "recovery_query_count": len(self.recovery_queries),
        }


@dataclass(frozen=True, slots=True)
class PolynomialActionIdentification:
    """Candidate map plus coordinate-wise uniqueness/ambiguity evidence."""

    action_name: str
    coordinates: tuple[PolynomialCoordinateFit, ...]

    @property
    def unique(self) -> bool:
        return all(fit.unique for fit in self.coordinates)

    @property
    def candidate_action(self) -> PolynomialAction:
        return PolynomialAction(
            self.action_name,
            tuple(fit.candidate for fit in self.coordinates),
        )

    @property
    def distinguishing_queries(self) -> tuple[PolynomialDistinguishingQuery, ...]:
        return tuple(
            query
            for fit in self.coordinates
            for query in fit.distinguishing_queries
        )

    @property
    def recovery_queries(self) -> tuple[PolynomialRecoveryQuery, ...]:
        return tuple(
            query
            for fit in self.coordinates
            for query in fit.recovery_queries
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "action_name": self.action_name,
            "unique": self.unique,
            "candidate_coordinates": [
                fit.to_dict() for fit in self.coordinates
            ],
            "recovery_queries": [
                query.to_dict() for query in self.recovery_queries
            ],
        }


class _IdentificationWork:
    def __init__(self, limits: PolynomialIdentificationLimits) -> None:
        self.limits = limits
        self.work_units = 0
        self.witness_units = 0

    def charge(self, amount: int) -> None:
        if amount < 0:
            raise RuntimeError("negative identification work charge")
        self.work_units += amount
        if self.work_units > self.limits.max_work_units:
            raise PolynomialIdentificationRefused(
                "polynomial trace identification work budget exhausted"
            )

    def witness_charge(self, amount: int) -> None:
        if amount < 0:
            raise RuntimeError("negative witness-search work charge")
        self.witness_units += amount
        self.charge(amount)
        if self.witness_units > self.limits.max_witness_search_units:
            raise PolynomialIdentificationRefused(
                "polynomial distinguishing-input search budget exhausted"
            )


def _monomial_basis(
    prime: int,
    state_dimension: int,
    max_total_degree: int,
    max_monomials: int,
) -> tuple[Monomial, ...]:
    """Enumerate reduced exponent vectors within the declared total degree."""
    result: list[Monomial] = []

    def visit(index: int, remaining: int, prefix: tuple[int, ...]) -> None:
        if index == state_dimension:
            result.append(prefix)
            if len(result) > max_monomials:
                raise PolynomialIdentificationRefused(
                    "polynomial hypothesis monomial budget exhausted"
                )
            return
        for exponent in range(min(prime - 1, remaining) + 1):
            visit(index + 1, remaining - exponent, prefix + (exponent,))

    visit(0, max_total_degree, ())
    return tuple(result)


def _evaluate_monomial(
    monomial: Monomial,
    state: Sequence[int],
    prime: int,
) -> int:
    value = 1
    for coordinate, exponent in zip(state, monomial):
        if exponent:
            value = (value * pow(coordinate, exponent, prime)) % prime
    return value


def _evaluate_terms(
    terms: Sequence[tuple[Monomial, int]],
    state: Sequence[int],
    prime: int,
) -> int:
    total = 0
    for monomial, coefficient in terms:
        total = (
            total
            + coefficient * _evaluate_monomial(monomial, state, prime)
        ) % prime
    return total


def _find_nonzero_input(
    polynomial: Polynomial,
    *,
    work: _IdentificationWork,
) -> tuple[int, ...]:
    """Construct x with polynomial(x) != 0 without enumerating GF(p)^n.

    The recursion fixes a prefix where a nonzero coefficient polynomial is
    nonzero, then searches the final coordinate. A nonzero univariate reduced
    polynomial has at most p-1 roots, so one of the p field values separates.
    """
    if polynomial.is_zero:
        raise ValueError("zero polynomial has no nonzero evaluation witness")
    prime = polynomial.prime
    state_dimension = polynomial.state_dimension

    def recurse(
        terms: tuple[tuple[Monomial, int], ...],
        dimension: int,
    ) -> tuple[int, ...] | None:
        work.witness_charge(len(terms))
        if dimension == 0:
            return () if _evaluate_terms(terms, (), prime) != 0 else None
        groups: dict[int, list[tuple[Monomial, int]]] = {}
        for monomial, coefficient in terms:
            prefix = monomial[:dimension - 1]
            exponent = monomial[dimension - 1]
            groups.setdefault(exponent, []).append((prefix, coefficient))
        for exponent in sorted(groups):
            coefficient_terms = tuple(groups[exponent])
            prefix_state = recurse(coefficient_terms, dimension - 1)
            if prefix_state is None:
                continue
            if _evaluate_terms(coefficient_terms, prefix_state, prime) == 0:
                continue
            for value in range(prime):
                work.witness_charge(len(terms))
                state = prefix_state + (value,)
                if _evaluate_terms(terms, state, prime) != 0:
                    return state
        return None

    witness = recurse(polynomial.terms, state_dimension)
    if witness is None:
        raise RuntimeError("nonzero reduced polynomial lacked an evaluation witness")
    return witness


def _nullspace(
    matrix: tuple[tuple[int, ...], ...],
    *,
    ncols: int,
    field: PrimeField,
) -> tuple[tuple[int, ...], ...]:
    reduced, pivots = _rref(matrix, field, ncols=ncols)
    free_columns = tuple(column for column in range(ncols) if column not in pivots)
    basis: list[tuple[int, ...]] = []
    for free in free_columns:
        vector = [0] * ncols
        vector[free] = 1
        for row_index, pivot in enumerate(pivots):
            vector[pivot] = field.neg(reduced[row_index][free])
        basis.append(tuple(vector))
    return tuple(basis)


def _recovery_query_basis(
    action_name: str,
    coordinate_index: int,
    candidate: Polynomial,
    nullspace_basis: tuple[Polynomial, ...],
    *,
    work: _IdentificationWork,
) -> tuple[PolynomialRecoveryQuery, ...]:
    """Construct a full-rank evaluation basis for the remaining coefficient ambiguity.

    If the current query-response matrix has a nonzero coefficient nullspace,
    combine its basis directions into one nonzero polynomial and find a state
    where that polynomial evaluates nonzero. The new response row is therefore
    independent of every previous row. Repeating this gives exactly one query
    per remaining coefficient degree of freedom without enumerating GF(p)^n.
    """
    nullity = len(nullspace_basis)
    if nullity == 0:
        return ()
    prime = candidate.prime
    field = PrimeField(prime)
    response_rows: list[tuple[int, ...]] = []
    queries: list[PolynomialRecoveryQuery] = []

    while len(queries) < nullity:
        work.charge(max(1, len(response_rows) * nullity * nullity))
        unresolved = _nullspace(
            tuple(response_rows),
            ncols=nullity,
            field=field,
        )
        if not unresolved:
            raise RuntimeError("recovery query basis closed before reaching nullspace dimension")
        combination = unresolved[0]
        separating_polynomial = Polynomial.zero(
            candidate.prime,
            candidate.state_dimension,
        )
        for coefficient, direction in zip(combination, nullspace_basis):
            if coefficient:
                separating_polynomial = separating_polynomial.add(
                    direction.scale(coefficient)
                )
        if separating_polynomial.is_zero:
            raise RuntimeError("nonzero nullspace combination produced the zero polynomial")

        state = _find_nonzero_input(separating_polynomial, work=work)
        response = tuple(
            direction.evaluate(state) for direction in nullspace_basis
        )
        separation = sum(
            coefficient * value
            for coefficient, value in zip(combination, response)
        ) % prime
        if not separation:
            raise RuntimeError("new recovery query failed to separate an unresolved coefficient direction")

        queries.append(
            PolynomialRecoveryQuery(
                action=action_name,
                coordinate_index=coordinate_index,
                state=state,
                prime=prime,
                candidate_value=candidate.evaluate(state),
                nullspace_response=response,
                query_index=len(queries),
            )
        )
        response_rows.append(response)

    if _nullspace(tuple(response_rows), ncols=nullity, field=field):
        raise RuntimeError("recovery query responses do not span the nullspace dual")
    return tuple(queries)


def _solve_particular(
    matrix: tuple[tuple[int, ...], ...],
    values: tuple[int, ...],
    *,
    ncols: int,
    field: PrimeField,
) -> tuple[int, ...]:
    augmented = tuple(
        tuple(row) + (values[index],)
        for index, row in enumerate(matrix)
    )
    reduced, pivots = _rref(augmented, field, ncols=ncols + 1)
    for row in reduced:
        if all(value == 0 for value in row[:ncols]) and row[ncols] != 0:
            raise PolynomialIdentificationRefused(
                "observed transitions are inconsistent with the polynomial hypothesis class"
            )
    if ncols in pivots:
        raise PolynomialIdentificationRefused(
            "observed transitions are inconsistent with the polynomial hypothesis class"
        )
    solution = [0] * ncols
    for row_index, pivot in enumerate(pivots):
        if pivot < ncols:
            solution[pivot] = reduced[row_index][ncols]
    return tuple(solution)


def identify_polynomial_actions(
    samples: Sequence[PolynomialTransitionSample],
    action_names: Sequence[str],
    *,
    prime: int,
    state_dimension: int,
    max_total_degree: int,
    limits: PolynomialIdentificationLimits | None = None,
) -> "PolynomialIdentificationResult":
    """Identify all declared action maps within a bounded reduced-polynomial class.

    UNIQUE means every output-coordinate coefficient vector is uniquely
    determined inside the exact hypothesis class. UNDERDETERMINED means at
    least one coordinate retains nonzero nullspace directions; each returned
    query distinguishes the particular candidate from one exact alternative
    while all supplied samples remain satisfied.
    """
    selected_limits = limits or PolynomialIdentificationLimits()
    if not isinstance(selected_limits, PolynomialIdentificationLimits):
        raise TypeError("limits must be a PolynomialIdentificationLimits")
    if type(prime) is not int or not 2 <= prime <= MAX_POLYNOMIAL_PRIME:
        raise ValueError("prime is outside the polynomial identification limit")
    field = PrimeField(prime)
    if (
        type(state_dimension) is not int
        or not 1 <= state_dimension <= MAX_POLYNOMIAL_STATE_DIMENSION
    ):
        raise ValueError("state_dimension is outside the polynomial identification limit")
    maximum_degree = state_dimension * (prime - 1)
    if (
        type(max_total_degree) is not int
        or not 0 <= max_total_degree <= maximum_degree
    ):
        raise ValueError("max_total_degree is outside the reduced-polynomial degree range")
    if isinstance(samples, (str, bytes)) or isinstance(action_names, (str, bytes)):
        raise ValueError("samples and action_names must be sequences")
    sample_values = tuple(samples)
    names = tuple(action_names)
    if len(sample_values) > selected_limits.max_samples:
        raise PolynomialIdentificationRefused("polynomial trace sample budget exhausted")
    if not 1 <= len(names) <= MAX_POLYNOMIAL_ACTIONS:
        raise ValueError(
            f"action_names must contain 1..{MAX_POLYNOMIAL_ACTIONS} entries"
        )
    if any(type(name) is not str or not name.strip() for name in names):
        raise ValueError("action names must be non-empty strings")
    if len(names) != len(set(names)):
        raise ValueError("action names must be unique")
    if any(not isinstance(sample, PolynomialTransitionSample) for sample in sample_values):
        raise TypeError("every sample must be a PolynomialTransitionSample")

    monomials = _monomial_basis(
        prime,
        state_dimension,
        max_total_degree,
        selected_limits.max_monomials,
    )
    if not monomials:
        raise RuntimeError("polynomial hypothesis class unexpectedly has no monomials")
    action_set = set(names)
    normalized_by_action: dict[str, list[tuple[tuple[int, ...], tuple[int, ...]]]] = {
        name: [] for name in names
    }
    for sample in sample_values:
        if sample.action not in action_set:
            raise ValueError(f"sample action {sample.action!r} is undeclared")
        if len(sample.state) != state_dimension or len(sample.next_state) != state_dimension:
            raise ValueError("sample state vectors must match state_dimension")
        state = tuple(field.coerce(value) for value in sample.state)
        next_state = tuple(field.coerce(value) for value in sample.next_state)
        normalized_by_action[sample.action].append((state, next_state))

    work = _IdentificationWork(selected_limits)
    fits_by_action: list[PolynomialActionIdentification] = []
    for action_name in names:
        records = normalized_by_action[action_name]
        matrix = tuple(
            tuple(
                _evaluate_monomial(monomial, state, prime)
                for monomial in monomials
            )
            for state, _next_state in records
        )
        work.charge(
            len(records) * len(monomials) * state_dimension
            + len(records) * len(monomials) * len(monomials)
        )
        kernel_vectors = _nullspace(
            matrix,
            ncols=len(monomials),
            field=field,
        )
        coordinate_fits: list[PolynomialCoordinateFit] = []
        for coordinate_index in range(state_dimension):
            observed_values = tuple(
                next_state[coordinate_index]
                for _state, next_state in records
            )
            particular = _solve_particular(
                matrix,
                observed_values,
                ncols=len(monomials),
                field=field,
            )
            candidate = Polynomial(
                prime,
                state_dimension,
                tuple(
                    (monomial, coefficient)
                    for monomial, coefficient in zip(monomials, particular)
                    if coefficient
                ),
            )
            null_polynomials = tuple(
                Polynomial(
                    prime,
                    state_dimension,
                    tuple(
                        (monomial, coefficient)
                        for monomial, coefficient in zip(monomials, vector)
                        if coefficient
                    ),
                )
                for vector in kernel_vectors
            )
            queries: list[PolynomialDistinguishingQuery] = []
            for null_index, direction in enumerate(null_polynomials):
                state = _find_nonzero_input(direction, work=work)
                alternative = candidate.add(direction)
                candidate_value = candidate.evaluate(state)
                alternative_value = alternative.evaluate(state)
                if candidate_value == alternative_value:
                    raise RuntimeError(
                        "nullspace direction failed to distinguish its exact alternative"
                    )
                if any(
                    candidate.evaluate(sample_state) != target
                    or alternative.evaluate(sample_state) != target
                    for sample_state, next_state in records
                    for target in (next_state[coordinate_index],)
                ):
                    raise RuntimeError(
                        "nullspace alternative does not preserve all observed samples"
                    )
                queries.append(
                    PolynomialDistinguishingQuery(
                        action=action_name,
                        coordinate_index=coordinate_index,
                        state=state,
                        candidate_value=candidate_value,
                        alternative_value=alternative_value,
                        nullspace_index=null_index,
                    )
                )
            recovery_queries = _recovery_query_basis(
                action_name,
                coordinate_index,
                candidate,
                null_polynomials,
                work=work,
            )
            coordinate_fits.append(
                PolynomialCoordinateFit(
                    candidate=candidate,
                    design_rank=len(monomials) - len(kernel_vectors),
                    monomial_count=len(monomials),
                    nullspace_basis=null_polynomials,
                    distinguishing_queries=tuple(queries),
                    recovery_queries=recovery_queries,
                )
            )
        fits_by_action.append(
            PolynomialActionIdentification(action_name, tuple(coordinate_fits))
        )

    return PolynomialIdentificationResult(
        prime=prime,
        state_dimension=state_dimension,
        max_total_degree=max_total_degree,
        monomials=monomials,
        action_fits=tuple(fits_by_action),
        sample_count=len(sample_values),
        work_units=work.work_units,
        witness_search_units=work.witness_units,
        limits=selected_limits,
    )


@dataclass(frozen=True, slots=True)
class PolynomialIdentificationResult:
    """Exact candidate action family and uniqueness/ambiguity certificates."""

    prime: int
    state_dimension: int
    max_total_degree: int
    monomials: tuple[Monomial, ...]
    action_fits: tuple[PolynomialActionIdentification, ...]
    sample_count: int
    work_units: int
    witness_search_units: int
    limits: PolynomialIdentificationLimits

    @property
    def status(self) -> PolynomialIdentificationStatus:
        return (
            PolynomialIdentificationStatus.UNIQUE
            if all(fit.unique for fit in self.action_fits)
            else PolynomialIdentificationStatus.UNDERDETERMINED
        )

    @property
    def unique(self) -> bool:
        return self.status is PolynomialIdentificationStatus.UNIQUE

    @property
    def candidate_actions(self) -> tuple[PolynomialAction, ...]:
        return tuple(fit.candidate_action for fit in self.action_fits)

    @property
    def distinguishing_queries(self) -> tuple[PolynomialDistinguishingQuery, ...]:
        return tuple(
            query
            for action in self.action_fits
            for query in action.distinguishing_queries
        )

    @property
    def recovery_queries(self) -> tuple[PolynomialRecoveryQuery, ...]:
        return tuple(
            query
            for action in self.action_fits
            for query in action.recovery_queries
        )

    def verify(
        self,
        samples: Sequence[PolynomialTransitionSample],
        action_names: Sequence[str],
    ) -> bool:
        try:
            replay = identify_polynomial_actions(
                samples,
                action_names,
                prime=self.prime,
                state_dimension=self.state_dimension,
                max_total_degree=self.max_total_degree,
                limits=self.limits,
            )
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        return self == replay

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "structural-vision.polynomial-action-identification.v1",
            "prime": self.prime,
            "state_dimension": self.state_dimension,
            "max_total_degree": self.max_total_degree,
            "monomials": [list(monomial) for monomial in self.monomials],
            "action_fits": [fit.to_dict() for fit in self.action_fits],
            "sample_count": self.sample_count,
            "status": self.status.value,
            "unique_within_hypothesis_class": self.unique,
            "candidate_actions": [
                {
                    "name": action.name,
                    "coordinates": [
                        polynomial.to_dict() for polynomial in action.coordinates
                    ],
                }
                for action in self.candidate_actions
            ],
            "distinguishing_queries": [
                query.to_dict() for query in self.distinguishing_queries
            ],
            "recovery_queries": [
                query.to_dict() for query in self.recovery_queries
            ],
            "recovery_query_count": len(self.recovery_queries),
            "work_units": self.work_units,
            "witness_search_units": self.witness_search_units,
            "limits": self.limits.to_dict(),
            "hypothesis_scope": "all-reduced-polynomials-of-declared-total-degree-or-less",
        }


__all__ = [
    "MAX_POLYNOMIAL_IDENTIFICATION_MONOMIALS",
    "MAX_POLYNOMIAL_IDENTIFICATION_SAMPLES",
    "PolynomialActionIdentification",
    "PolynomialCoordinateFit",
    "PolynomialDistinguishingQuery",
    "PolynomialIdentificationLimits",
    "PolynomialIdentificationRefused",
    "PolynomialIdentificationResult",
    "PolynomialIdentificationStatus",
    "PolynomialRecoveryQuery",
    "PolynomialTransitionSample",
    "identify_polynomial_actions",
]

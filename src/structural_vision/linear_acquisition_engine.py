"""Exact cost-ordered acquisition over direct sums of finite-field vector matroids.

Each candidate experiment contributes one row to exactly one action's response
matrix. A set of experiments is independent when its rows are independent in
every action block. The direct sum of these vector matroids is again a matroid;
the weighted greedy algorithm therefore returns a minimum-cost basis of the
declared candidate rows whenever they span every coefficient space.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence

from .affine_observer import PrimeField, _rref

MAX_LINEAR_ACQUISITION_CANDIDATES = 16_384
MAX_LINEAR_ACQUISITION_WORK_UNITS = 50_000_000


def _cost(value: object) -> Fraction:
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError("linear acquisition costs must be exact integers or rational values")
    if isinstance(value, (int, Fraction)):
        result = Fraction(value)
    elif isinstance(value, str):
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError("linear acquisition cost must encode an exact rational") from error
    else:
        raise TypeError("linear acquisition costs must be exact integers or rational values")
    if result < 0:
        raise ValueError("linear acquisition cost must be non-negative")
    return result


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _right_nullspace(
    rows: tuple[tuple[int, ...], ...],
    *,
    ncols: int,
    field: PrimeField,
) -> tuple[tuple[int, ...], ...]:
    """Return a canonical free-column basis of the right kernel."""
    reduced, pivots = _rref(rows, field, ncols=ncols)
    pivot_set = set(pivots)
    basis: list[tuple[int, ...]] = []
    for free in (column for column in range(ncols) if column not in pivot_set):
        vector = [0] * ncols
        vector[free] = 1
        for row_index, pivot in enumerate(pivots):
            vector[pivot] = field.neg(reduced[row_index][free])
        basis.append(tuple(vector))
    return tuple(basis)


@dataclass(frozen=True, slots=True)
class LinearAcquisitionCandidate:
    """One exact response row, attached to an action and an acquisition cost."""

    name: str
    action: str
    response: tuple[int, ...]
    cost: Fraction | int | str

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("candidate name must be non-empty")
        if type(self.action) is not str or not self.action.strip():
            raise ValueError("candidate action must be non-empty")
        response = tuple(self.response)
        if any(type(value) is not int or value < 0 for value in response):
            raise ValueError("response entries must be non-negative exact integers")
        object.__setattr__(self, "response", response)
        object.__setattr__(self, "cost", _cost(self.cost))

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "action": self.action,
            "response": list(self.response),
            "cost": _fraction_text(Fraction(self.cost)),
        }


@dataclass(frozen=True, slots=True)
class LinearAcquisitionStep:
    """One accepted query and its exact interaction with the unresolved kernel."""

    index: int
    candidate: LinearAcquisitionCandidate
    innovation_profile: tuple[int, ...]
    rank_before: int
    rank_after: int
    remaining_dimension: int
    unresolved_modes_before: tuple[tuple[int, ...], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "candidate": self.candidate.to_dict(),
            "innovation_profile": list(self.innovation_profile),
            "unresolved_modes_before": [
                list(vector) for vector in self.unresolved_modes_before
            ],
            "rank_before": self.rank_before,
            "rank_after": self.rank_after,
            "remaining_dimension": self.remaining_dimension,
        }


@dataclass(frozen=True, slots=True)
class LinearAcquisitionRedundancy:
    """A candidate row already spanned by cheaper or earlier tie-broken rows."""

    candidate: LinearAcquisitionCandidate
    rank_at_rejection: int

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate": self.candidate.to_dict(),
            "rank_at_rejection": self.rank_at_rejection,
            "reason": "response-row-is-in-the-span-of-previously-accepted-rows",
        }


@dataclass(frozen=True, slots=True)
class LinearActionAcquisitionInsight:
    """Final identified rank and the exact coefficient directions still hidden."""

    action: str
    coefficient_dimension: int
    rank: int
    selected_names: tuple[str, ...]
    remaining_nullspace_basis: tuple[tuple[int, ...], ...]

    @property
    def remaining_dimension(self) -> int:
        return len(self.remaining_nullspace_basis)

    @property
    def complete(self) -> bool:
        return self.rank == self.coefficient_dimension

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "coefficient_dimension": self.coefficient_dimension,
            "rank": self.rank,
            "remaining_dimension": self.remaining_dimension,
            "complete": self.complete,
            "selected_names": list(self.selected_names),
            "remaining_nullspace_basis": [
                list(vector) for vector in self.remaining_nullspace_basis
            ],
        }


@dataclass(frozen=True, slots=True)
class LinearAcquisitionEngineReport:
    """Replayable minimum-cost independent query basis over declared candidates."""

    prime: int
    coefficient_dimensions: tuple[tuple[str, int], ...]
    candidates: tuple[LinearAcquisitionCandidate, ...]
    steps: tuple[LinearAcquisitionStep, ...]
    redundant_candidates: tuple[LinearAcquisitionRedundancy, ...]
    action_insights: tuple[LinearActionAcquisitionInsight, ...]
    total_cost: Fraction
    work_units: int
    max_work_units: int

    @property
    def complete(self) -> bool:
        return all(item.complete for item in self.action_insights)

    @property
    def selected_names(self) -> tuple[str, ...]:
        return tuple(step.candidate.name for step in self.steps)

    @property
    def selected_candidates(self) -> tuple[LinearAcquisitionCandidate, ...]:
        return tuple(step.candidate for step in self.steps)

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)

    @property
    def selected_count(self) -> int:
        return len(self.steps)

    def verify(self) -> bool:
        """Re-run finite-field independence decisions and exact cost ordering."""
        try:
            replay = LinearAcquisitionEngine(
                self.prime,
                dict(self.coefficient_dimensions),
                max_candidates=max(1, len(self.candidates)),
                max_work_units=self.max_work_units,
            ).analyze(self.candidates)
        except (TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        return replay == self

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "structural-vision.linear-acquisition-insight.v1",
            "prime": self.prime,
            "coefficient_dimensions": [
                {"action": action, "dimension": dimension}
                for action, dimension in self.coefficient_dimensions
            ],
            "candidate_count": self.candidate_count,
            "selected_count": self.selected_count,
            "selected_names": list(self.selected_names),
            "complete": self.complete,
            "total_cost": _fraction_text(self.total_cost),
            "algorithm": "exact-weighted-direct-sum-linear-matroid-greedy",
            "optimality_scope": "minimum-cost-basis-within-declared-candidate-set",
            "work_units": self.work_units,
            "max_work_units": self.max_work_units,
            "steps": [item.to_dict() for item in self.steps],
            "redundant_candidates": [
                item.to_dict() for item in self.redundant_candidates
            ],
            "action_insights": [item.to_dict() for item in self.action_insights],
        }


class LinearAcquisitionEngine:
    """Construct a minimum-cost independent query basis by exact greedy rank growth.

    Candidate rows are partitioned by action, which gives a direct sum of
    represented linear matroids. Sorting by exact cost and retaining a row
    precisely when it pairs nontrivially with the current right kernel is the
    weighted matroid greedy algorithm. If the candidate rows span each action
    coefficient space, the accepted rows are a minimum-cost rank-complete set.
    """

    def __init__(
        self,
        prime: int,
        coefficient_dimensions: Mapping[str, int],
        *,
        max_candidates: int = MAX_LINEAR_ACQUISITION_CANDIDATES,
        max_work_units: int = MAX_LINEAR_ACQUISITION_WORK_UNITS,
    ) -> None:
        self.field = PrimeField(prime)
        if not isinstance(coefficient_dimensions, Mapping) or not coefficient_dimensions:
            raise ValueError("coefficient_dimensions must be a non-empty action mapping")
        dimensions: dict[str, int] = {}
        for action, dimension in coefficient_dimensions.items():
            if type(action) is not str or not action.strip():
                raise ValueError("coefficient-dimension action names must be non-empty")
            if type(dimension) is not int or dimension < 0:
                raise ValueError("coefficient dimensions must be non-negative exact integers")
            dimensions[action] = dimension
        if type(max_candidates) is not int or not 1 <= max_candidates <= MAX_LINEAR_ACQUISITION_CANDIDATES:
            raise ValueError("max_candidates is outside the supported exact-engine limit")
        if type(max_work_units) is not int or max_work_units < 1:
            raise ValueError("max_work_units must be a positive exact integer")
        self.coefficient_dimensions = tuple(sorted(dimensions.items()))
        self.max_candidates = max_candidates
        self.max_work_units = max_work_units

    def analyze(
        self,
        candidates: Sequence[LinearAcquisitionCandidate],
    ) -> LinearAcquisitionEngineReport:
        if isinstance(candidates, (str, bytes)):
            raise ValueError("candidates must be a sequence")
        supplied = tuple(candidates)
        if len(supplied) > self.max_candidates:
            raise ValueError("linear acquisition candidate limit exceeded")
        if any(not isinstance(item, LinearAcquisitionCandidate) for item in supplied):
            raise TypeError("every candidate must be a LinearAcquisitionCandidate")

        dimensions = dict(self.coefficient_dimensions)
        names: set[str] = set()
        normalized: list[LinearAcquisitionCandidate] = []
        for candidate in supplied:
            if candidate.name in names:
                raise ValueError("linear acquisition candidate names must be unique")
            names.add(candidate.name)
            if candidate.action not in dimensions:
                raise ValueError(f"candidate {candidate.name!r} names an undeclared action")
            dimension = dimensions[candidate.action]
            if len(candidate.response) != dimension:
                raise ValueError(f"candidate {candidate.name!r} response has the wrong dimension")
            if any(value >= self.field.prime for value in candidate.response):
                raise ValueError("response entries must be canonical prime-field residues")
            normalized.append(candidate)

        ordered = tuple(sorted(normalized, key=lambda item: (Fraction(item.cost), item.name)))
        rows: dict[str, list[tuple[int, ...]]] = {
            action: [] for action in dimensions
        }
        kernels: dict[str, tuple[tuple[int, ...], ...]] = {
            action: tuple(
                tuple(1 if row == column else 0 for column in range(dimension))
                for row in range(dimension)
            )
            for action, dimension in dimensions.items()
        }
        selected_names: dict[str, list[str]] = {
            action: [] for action in dimensions
        }
        steps: list[LinearAcquisitionStep] = []
        redundant: list[LinearAcquisitionRedundancy] = []
        total_cost = Fraction(0)
        work_units = 0

        for candidate in ordered:
            dimension = dimensions[candidate.action]
            kernel = kernels[candidate.action]
            profile = tuple(
                sum(
                    response_value * mode_value
                    for response_value, mode_value in zip(candidate.response, mode)
                ) % self.field.prime
                for mode in kernel
            )
            work_units += max(1, dimension) * max(1, len(kernel))
            if work_units > self.max_work_units:
                raise ValueError("linear acquisition exact-work budget exhausted")

            rank_before = dimension - len(kernel)
            if not any(profile):
                redundant.append(LinearAcquisitionRedundancy(candidate, rank_before))
                continue

            rows[candidate.action].append(candidate.response)
            _reduced, pivots = _rref(
                tuple(rows[candidate.action]),
                self.field,
                ncols=dimension,
            )
            rank_after = len(pivots)
            if rank_after != rank_before + 1:
                raise RuntimeError(
                    "nonzero unresolved-mode profile did not increase response rank by one"
                )
            kernels[candidate.action] = _right_nullspace(
                tuple(rows[candidate.action]),
                ncols=dimension,
                field=self.field,
            )
            selected_names[candidate.action].append(candidate.name)
            total_cost += Fraction(candidate.cost)
            steps.append(LinearAcquisitionStep(
                len(steps),
                candidate,
                profile,
                rank_before,
                rank_after,
                len(kernels[candidate.action]),
                kernel,
            ))
            work_units += (
                len(rows[candidate.action]) * max(1, dimension) ** 2
            )
            if work_units > self.max_work_units:
                raise ValueError("linear acquisition exact-work budget exhausted")

        insights: list[LinearActionAcquisitionInsight] = []
        for action, dimension in self.coefficient_dimensions:
            rank = dimension - len(kernels[action])
            insights.append(LinearActionAcquisitionInsight(
                action,
                dimension,
                rank,
                tuple(selected_names[action]),
                kernels[action],
            ))

        report = LinearAcquisitionEngineReport(
            prime=self.field.prime,
            coefficient_dimensions=self.coefficient_dimensions,
            candidates=tuple(sorted(normalized, key=lambda item: item.name)),
            steps=tuple(steps),
            redundant_candidates=tuple(redundant),
            action_insights=tuple(insights),
            total_cost=total_cost,
            work_units=work_units,
            max_work_units=self.max_work_units,
        )
        return report


__all__ = [
    "MAX_LINEAR_ACQUISITION_CANDIDATES",
    "MAX_LINEAR_ACQUISITION_WORK_UNITS",
    "LinearAcquisitionCandidate",
    "LinearAcquisitionEngine",
    "LinearAcquisitionEngineReport",
    "LinearAcquisitionRedundancy",
    "LinearAcquisitionStep",
    "LinearActionAcquisitionInsight",
]

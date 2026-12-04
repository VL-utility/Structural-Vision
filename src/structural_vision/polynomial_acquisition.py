"""Exact minimum-cost shared acquisition for polynomial transition Grounds.

One acquired (action, state) transition returns the complete successor vector.
Because all output coordinates for one action share the same input design
matrix, a single acquisition constrains every coordinate's coefficient
nullspace at once. The planner optimizes these shared action/state acquisitions
over a declared finite candidate set using exact finite-field rank and rational
costs.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping, Sequence

from .affine_observer import PrimeField, _matrix_multiply, _rref
from .polynomial_identification import PolynomialIdentificationResult

MAX_POLYNOMIAL_ACQUISITION_OPTIONS = 16


def _exact_cost(value: object) -> Fraction:
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError("acquisition costs must be exact integers or rational values")
    if isinstance(value, (int, Fraction)):
        result = Fraction(value)
    elif isinstance(value, str):
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError("acquisition cost string must encode an exact rational") from error
    else:
        raise TypeError("acquisition costs must be exact integers or rational values")
    if result < 0:
        raise ValueError("acquisition cost must be non-negative")
    return result


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _state_tuple(value: Sequence[object], name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a coordinate sequence")
    try:
        return tuple(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a coordinate sequence") from error


@dataclass(frozen=True, slots=True)
class PolynomialAcquisitionOption:
    """One candidate transition acquisition at a named action and input state."""

    name: str
    action: str
    state: tuple[object, ...]
    cost: Fraction | int | str

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("acquisition option name must be non-empty")
        if type(self.action) is not str or not self.action.strip():
            raise ValueError("acquisition option action must be non-empty")
        object.__setattr__(self, "state", _state_tuple(self.state, "acquisition option state"))
        object.__setattr__(self, "cost", _exact_cost(self.cost))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "action": self.action,
            "state": list(self.state),
            "cost": _fraction_text(Fraction(self.cost)),
        }


@dataclass(frozen=True, slots=True)
class PolynomialActionAcquisitionRank:
    """Rank evidence for one action's shared coefficient-nullspace recovery."""

    action: str
    output_coordinate_count: int
    nullity: int
    rank: int
    selected_acquisition_count: int
    acquisition_names: tuple[str, ...] = ()
    pivot_row_indices: tuple[int, ...] = ()
    left_inverse_matrix: tuple[tuple[int, ...], ...] = ()

    @property
    def complete(self) -> bool:
        return self.rank == self.nullity

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "output_coordinate_count": self.output_coordinate_count,
            "nullity": self.nullity,
            "rank": self.rank,
            "selected_acquisition_count": self.selected_acquisition_count,
            "acquisition_names": list(self.acquisition_names),
            "pivot_row_indices": list(self.pivot_row_indices),
            "left_inverse_matrix": [list(row) for row in self.left_inverse_matrix],
            "left_inverse_certificate_present": self.nullity == 0 or len(self.left_inverse_matrix) == self.nullity,
            "complete": self.complete,
        }


@dataclass(frozen=True, slots=True)
class PolynomialAcquisitionEvaluation:
    """One subset's exact cost and joint action-rank completion results."""

    option_names: tuple[str, ...]
    total_cost: Fraction
    within_budget: bool
    recovery_complete: bool
    action_ranks: tuple[PolynomialActionAcquisitionRank, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "option_names": list(self.option_names),
            "total_cost": _fraction_text(self.total_cost),
            "within_budget": self.within_budget,
            "recovery_complete": self.recovery_complete,
            "action_ranks": [item.to_dict() for item in self.action_ranks],
        }


@dataclass(frozen=True, slots=True)
class PolynomialAcquisitionSelection:
    """Exhaustive least-cost shared acquisition plan within a declared candidate set."""

    identification: PolynomialIdentificationResult
    options: tuple[PolynomialAcquisitionOption, ...]
    max_cost: Fraction | None
    selected_names: tuple[str, ...]
    total_cost: Fraction
    evaluations: tuple[PolynomialAcquisitionEvaluation, ...]
    search_work_units: int

    @property
    def searched_subsets(self) -> int:
        return len(self.evaluations)

    @property
    def selected_options(self) -> tuple[PolynomialAcquisitionOption, ...]:
        by_name = {option.name: option for option in self.options}
        return tuple(by_name[name] for name in self.selected_names)

    @property
    def selected_evaluation(self) -> PolynomialAcquisitionEvaluation:
        for evaluation in self.evaluations:
            if evaluation.option_names == self.selected_names:
                return evaluation
        raise RuntimeError("selected acquisition subset is absent from its search trace")

    @property
    def recovery_complete(self) -> bool:
        return self.selected_evaluation.recovery_complete

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "structural-vision.polynomial-shared-acquisition-selection.v1",
            "identification_digest": _identification_digest(self.identification),
            "prime": self.identification.prime,
            "state_dimension": self.identification.state_dimension,
            "action_names": [action.action_name for action in self.identification.action_fits],
            "options": [option.to_dict() for option in self.options],
            "max_cost": None if self.max_cost is None else _fraction_text(self.max_cost),
            "selected_names": list(self.selected_names),
            "selected_acquisitions": [option.to_dict() for option in self.selected_options],
            "total_cost": _fraction_text(self.total_cost),
            "recovery_complete": self.recovery_complete,
            "selected_action_ranks": [item.to_dict() for item in self.selected_evaluation.action_ranks],
            "searched_subsets": self.searched_subsets,
            "search_work_units": self.search_work_units,
            "search_method": "exhaustive-bounded-subset-enumeration",
            "optimality_scope": "declared-candidate-action-state-set-only",
        }

    def verify(self) -> bool:
        """Replay every candidate subset and verify the exact minimum-cost selection."""
        try:
            replay = _select_polynomial_acquisitions(
                self.identification, self.options, max_cost=self.max_cost
            )
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        return replay == self


def _identification_digest(identification: PolynomialIdentificationResult) -> str:
    from .contracts import canonical_digest
    return canonical_digest(
        "structural-vision.polynomial-identification.v1",
        identification.to_dict(),
    )


def _normalize_options(
    identification: PolynomialIdentificationResult,
    options: Sequence[PolynomialAcquisitionOption],
) -> tuple[PolynomialAcquisitionOption, ...]:
    if isinstance(options, (str, bytes)):
        raise ValueError("acquisition options must be a sequence")
    supplied = tuple(options)
    if len(supplied) > MAX_POLYNOMIAL_ACQUISITION_OPTIONS:
        raise ValueError(
            "polynomial acquisition option count exceeds exhaustive search limit "
            f"({MAX_POLYNOMIAL_ACQUISITION_OPTIONS})"
        )
    if any(not isinstance(option, PolynomialAcquisitionOption) for option in supplied):
        raise TypeError("every acquisition option must be a PolynomialAcquisitionOption")

    field = PrimeField(identification.prime)
    declared_actions = {action.action_name for action in identification.action_fits}
    names: set[str] = set()
    acquisitions: set[tuple[str, tuple[int, ...]]] = set()
    normalized: list[PolynomialAcquisitionOption] = []
    for option in supplied:
        if option.name in names:
            raise ValueError("acquisition option names must be unique")
        names.add(option.name)
        if option.action not in declared_actions:
            raise ValueError(f"acquisition option {option.name!r} names an undeclared action")
        if len(option.state) != identification.state_dimension:
            raise ValueError(f"acquisition option {option.name!r} state has the wrong dimension")
        state = tuple(field.coerce(value) for value in option.state)
        key = (option.action, state)
        if key in acquisitions:
            raise ValueError("one action/state transition may appear only once in the acquisition candidate set")
        acquisitions.add(key)
        normalized.append(PolynomialAcquisitionOption(option.name, option.action, state, option.cost))
    return tuple(sorted(normalized, key=lambda option: option.name))


def default_polynomial_acquisition_options(
    identification: PolynomialIdentificationResult,
    *,
    acquisition_costs: Mapping[tuple[str, tuple[int, ...]], object] | None = None,
    default_cost: Fraction | int | str = 1,
) -> tuple[PolynomialAcquisitionOption, ...]:
    """Deduplicate distinguishing and recovery states across output coordinates.

    Costs are keyed by (action_name, canonical_state_tuple). One transition
    acquisition returns the complete successor vector, so it is charged once
    regardless of the number of output coordinates.
    """
    if not isinstance(identification, PolynomialIdentificationResult):
        raise TypeError("identification must be a PolynomialIdentificationResult")
    fallback_cost = _exact_cost(default_cost)
    field = PrimeField(identification.prime)
    candidate_keys: set[tuple[str, tuple[int, ...]]] = set()
    for query in (*identification.distinguishing_queries, *identification.recovery_queries):
        state = tuple(field.coerce(value) for value in query.state)
        candidate_keys.add((query.action, state))

    costs: dict[tuple[str, tuple[int, ...]], Fraction] = {}
    if acquisition_costs is not None:
        if not isinstance(acquisition_costs, Mapping):
            raise TypeError("acquisition_costs must be a mapping")
        for raw_key, raw_cost in acquisition_costs.items():
            if not isinstance(raw_key, tuple) or len(raw_key) != 2 or type(raw_key[0]) is not str:
                raise ValueError("acquisition cost keys must be (action_name, state_tuple) pairs")
            state = _state_tuple(raw_key[1], "acquisition cost state")
            if len(state) != identification.state_dimension:
                raise ValueError("acquisition cost state has the wrong dimension")
            normalized_key = (raw_key[0], tuple(field.coerce(value) for value in state))
            if normalized_key not in candidate_keys:
                raise ValueError("acquisition cost was supplied for a state outside the generated witness candidate set")
            if normalized_key in costs:
                raise ValueError("duplicate normalized acquisition cost key")
            costs[normalized_key] = _exact_cost(raw_cost)

    options = []
    for action, state in sorted(candidate_keys):
        name = f"{action}@[{','.join(str(value) for value in state)}]"
        options.append(PolynomialAcquisitionOption(
            name, action, state, costs.get((action, state), fallback_cost)
        ))
    return _normalize_options(identification, options)


def _shared_action_nullspace(
    identification: PolynomialIdentificationResult,
) -> tuple[tuple[str, tuple[Any, ...], int], ...]:
    """Check the shared design-matrix invariant and return one basis per action."""
    result = []
    for action in identification.action_fits:
        if not action.coordinates:
            raise ValueError("identified action must have output-coordinate fits")
        first = action.coordinates[0].nullspace_basis
        for coordinate in action.coordinates[1:]:
            if coordinate.nullspace_basis != first:
                raise ValueError("output-coordinate nullspaces differ despite a shared input design matrix")
        for polynomial in first:
            if polynomial.prime != identification.prime or polynomial.state_dimension != identification.state_dimension:
                raise ValueError("coefficient nullspace polynomial has the wrong finite-field ring")
        result.append((action.action_name, first, len(action.coordinates)))
    return tuple(result)


def _pivot_row_left_inverse(
    rows: tuple[tuple[int, ...], ...],
    field: PrimeField,
    *,
    ncols: int,
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Construct L with L*R=I from exact independent rows of a full-rank R.

    Row indices are found as pivot columns of R^T. The selected square block
    is inverted by exact modular RREF, then embedded back into a k-by-m
    decoder over all acquired rows. Every matrix identity is checked before
    the witness is returned.
    """
    row_count = len(rows)
    if ncols == 0:
        return (), ()
    if row_count < ncols or any(len(row) != ncols for row in rows):
        raise ValueError("full-column-rank response has inconsistent dimensions")

    transpose = tuple(
        tuple(rows[row_index][column] for row_index in range(row_count))
        for column in range(ncols)
    )
    _reduced_transpose, pivot_rows = _rref(transpose, field, ncols=row_count)
    if len(pivot_rows) != ncols:
        raise RuntimeError("full-rank response did not yield enough independent pivot rows")

    square = tuple(rows[index] for index in pivot_rows)
    augmented = tuple(
        row + tuple(1 if row_index == column else 0 for column in range(ncols))
        for row_index, row in enumerate(square)
    )
    reduced_augmented, pivot_columns = _rref(
        augmented, field, ncols=2 * ncols
    )
    if pivot_columns != tuple(range(ncols)):
        raise RuntimeError("selected pivot-row block is not invertible")
    inverse = tuple(tuple(row[ncols:]) for row in reduced_augmented)
    identity = tuple(
        tuple(1 if row == column else 0 for column in range(ncols))
        for row in range(ncols)
    )
    if _matrix_multiply(
        inverse, square, field,
        left_ncols=ncols, right_ncols=ncols,
    ) != identity:
        raise RuntimeError("exact pivot-block inverse failed its identity check")

    decoder = [[0] * row_count for _ in range(ncols)]
    for selected_column, original_row in enumerate(pivot_rows):
        for coefficient_row in range(ncols):
            decoder[coefficient_row][original_row] = inverse[coefficient_row][selected_column]
    left_inverse = tuple(tuple(row) for row in decoder)
    if _matrix_multiply(
        left_inverse, rows, field,
        left_ncols=row_count, right_ncols=ncols,
    ) != identity:
        raise RuntimeError("constructed acquisition decoder does not satisfy L*R=I")

    return pivot_rows, left_inverse

def _rank_evaluation(
    identification: PolynomialIdentificationResult,
    selected: tuple[PolynomialAcquisitionOption, ...],
    *,
    include_certificate: bool = False,
) -> tuple[tuple[PolynomialActionAcquisitionRank, ...], int]:
    field = PrimeField(identification.prime)
    ranks = []
    work_units = 0
    for action_name, nullspace, coordinate_count in _shared_action_nullspace(identification):
        relevant = tuple(option for option in selected if option.action == action_name)
        nullity = len(nullspace)
        rows = tuple(
            tuple(polynomial.evaluate(option.state) for polynomial in nullspace)
            for option in relevant
        )
        if nullity:
            _reduced, pivots = _rref(rows, field, ncols=nullity)
            rank = len(pivots)
        else:
            rank = 0
        pivot_rows: tuple[int, ...] = ()
        left_inverse: tuple[tuple[int, ...], ...] = ()
        if include_certificate and rank == nullity:
            pivot_rows, left_inverse = _pivot_row_left_inverse(
                rows, field, ncols=nullity
            )
        ranks.append(PolynomialActionAcquisitionRank(
            action_name,
            coordinate_count,
            nullity,
            rank,
            len(relevant),
            tuple(option.name for option in relevant),
            pivot_rows,
            left_inverse,
        ))
        work_units += (
            len(relevant)
            * sum(max(1, len(poly.terms)) for poly in nullspace)
            * max(1, identification.state_dimension)
        )
        work_units += len(relevant) * max(1, nullity * nullity) + nullity**3
    return tuple(ranks), work_units


def _select_polynomial_acquisitions(
    identification: PolynomialIdentificationResult,
    options: Sequence[PolynomialAcquisitionOption],
    *,
    max_cost: Fraction | int | str | None,
) -> PolynomialAcquisitionSelection | None:
    if not isinstance(identification, PolynomialIdentificationResult):
        raise TypeError("identification must be a PolynomialIdentificationResult")
    _shared_action_nullspace(identification)
    normalized = _normalize_options(identification, options)
    budget = None if max_cost is None else _exact_cost(max_cost)

    evaluations = []
    best_key: tuple[Fraction, tuple[str, ...]] | None = None
    best_names: tuple[str, ...] | None = None
    for mask in range(1 << len(normalized)):
        selected = tuple(
            option for index, option in enumerate(normalized)
            if mask & (1 << index)
        )
        names = tuple(option.name for option in selected)
        cost = sum((Fraction(option.cost) for option in selected), Fraction(0))
        within_budget = budget is None or cost <= budget
        if not within_budget:
            evaluations.append(PolynomialAcquisitionEvaluation(
                names, cost, False, False, ()
            ))
            continue
        action_ranks, _rank_work = _rank_evaluation(identification, selected)
        complete = all(item.complete for item in action_ranks)
        evaluations.append(PolynomialAcquisitionEvaluation(
            names, cost, True, complete, action_ranks
        ))
        if complete:
            key = (cost, names)
            if best_key is None or key < best_key:
                best_key = key
                best_names = names

    if best_key is None or best_names is None:
        return None

    # Keep the exhaustive search trace compact. Only the winning subset needs
    # a decoder witness; non-winning subsets retain rank-only evidence.
    selected_for_certificate = tuple(
        option for option in normalized if option.name in best_names
    )
    certified_ranks, _certificate_work = _rank_evaluation(
        identification, selected_for_certificate, include_certificate=True
    )
    certified_evaluation = PolynomialAcquisitionEvaluation(
        best_names, best_key[0], True, True, certified_ranks
    )
    evaluations = [
        certified_evaluation if item.option_names == best_names else item
        for item in evaluations
    ]

    work_total = 0
    for evaluation in evaluations:
        if not evaluation.within_budget:
            work_total += 1
            continue
        selected = tuple(
            option for option in normalized if option.name in evaluation.option_names
        )
        _ranks, work = _rank_evaluation(identification, selected)
        work_total += 1 + work

    return PolynomialAcquisitionSelection(
        identification=identification,
        options=normalized,
        max_cost=budget,
        selected_names=best_names,
        total_cost=best_key[0],
        evaluations=tuple(evaluations),
        search_work_units=work_total,
    )


def minimum_cost_polynomial_acquisitions(
    identification: PolynomialIdentificationResult,
    options: Sequence[PolynomialAcquisitionOption] | None = None,
    *,
    acquisition_costs: Mapping[tuple[str, tuple[int, ...]], object] | None = None,
    default_cost: Fraction | int | str = 1,
    max_cost: Fraction | int | str | None = None,
) -> PolynomialAcquisitionSelection | None:
    """Minimize exact acquisition cost over a bounded declared candidate set.

    Default candidates are the deduplicated union of individual distinguishing
    states and rank-complete recovery states. Explicit options may add states,
    but optimality is scoped to that finite candidate set, not the entire
    carrier. One (action, state) transition returns every output coordinate.
    """
    if options is None:
        selected_options = default_polynomial_acquisition_options(
            identification,
            acquisition_costs=acquisition_costs,
            default_cost=default_cost,
        )
    else:
        if acquisition_costs is not None:
            raise ValueError("acquisition_costs may only be supplied when options are generated from witnesses")
        selected_options = tuple(options)
    result = _select_polynomial_acquisitions(
        identification, selected_options, max_cost=max_cost
    )
    if result is not None and not result.verify():
        raise RuntimeError("polynomial acquisition selection failed optimality replay")
    return result


__all__ = [
    "MAX_POLYNOMIAL_ACQUISITION_OPTIONS",
    "PolynomialAcquisitionEvaluation",
    "PolynomialAcquisitionOption",
    "PolynomialAcquisitionSelection",
    "PolynomialActionAcquisitionRank",
    "default_polynomial_acquisition_options",
    "minimum_cost_polynomial_acquisitions",
]

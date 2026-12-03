"""Exact least-cost sensor selection for affine observable quotients.

Each candidate sensor contributes linear observation rows. A subset is useful
when the affine observer formed from the Ground's existing observations plus
those sensor rows has an action-closed row space containing every required
target row. The optimizer exhaustively checks a bounded set of sensor subsets,
uses exact rational costs, and returns a replayable optimality trace.

This evaluates sensors by their future action closure, not merely by the
number of rows they initially expose.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from typing import Any, Sequence

from .affine_observer import (
    MAX_AFFINE_ACTIONS,
    MAX_AFFINE_DIMENSION,
    AffineAction,
    AffineObservableQuotient,
    PrimeField,
    _normalize_matrix,
    affine_observable_quotient,
)

MAX_AFFINE_SENSOR_OPTIONS = 16


def _exact_cost(value: object) -> Fraction:
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError("sensor costs must be exact integers or rational values")
    if isinstance(value, (int, Fraction)):
        result = Fraction(value)
    elif isinstance(value, str):
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError("sensor cost string must encode an exact rational") from error
    else:
        raise TypeError("sensor costs must be exact integers or rational values")
    if result < 0:
        raise ValueError("sensor cost must be non-negative")
    return result


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _sequence_rows(value: Sequence[Sequence[object]], name: str):
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of rows")
    rows = []
    for row in value:
        if isinstance(row, (str, bytes)):
            raise ValueError(f"{name} rows must be sequences")
        rows.append(tuple(row))
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class AffineSensorOption:
    """A named measurement option with exact linear rows and acquisition cost."""

    name: str
    observation_rows: tuple[tuple[object, ...], ...]
    cost: Fraction | int | str

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("sensor option name must be non-empty")
        rows = _sequence_rows(self.observation_rows, "sensor observation rows")
        if not rows:
            raise ValueError("sensor option must expose at least one observation row")
        object.__setattr__(self, "observation_rows", rows)
        object.__setattr__(self, "cost", _exact_cost(self.cost))


@dataclass(frozen=True, slots=True)
class SensorSubsetEvaluation:
    """One subset's exact cost, closure rank, and target-preservation result."""

    sensor_names: tuple[str, ...]
    total_cost: Fraction
    within_budget: bool
    target_preserved: bool
    observable_dimension: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor_names": list(self.sensor_names),
            "total_cost": _fraction_text(self.total_cost),
            "within_budget": self.within_budget,
            "target_preserved": self.target_preserved,
            "observable_dimension": self.observable_dimension,
        }


@dataclass(frozen=True, slots=True)
class AffineSensorSelection:
    """Least-cost sensor selection with a finite, replayable optimality trace."""

    prime: int
    state_dimension: int
    base_observation: tuple[tuple[int, ...], ...]
    required_observation: tuple[tuple[int, ...], ...]
    actions: tuple[AffineAction, ...]
    options: tuple[AffineSensorOption, ...]
    max_cost: Fraction | None
    selected_names: tuple[str, ...]
    total_cost: Fraction
    quotient: AffineObservableQuotient
    evaluations: tuple[SensorSubsetEvaluation, ...]

    @property
    def searched_subsets(self) -> int:
        return len(self.evaluations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "structural-vision.affine-sensor-selection.v1",
            "prime": self.prime,
            "state_dimension": self.state_dimension,
            "base_observation": [list(row) for row in self.base_observation],
            "required_observation": [list(row) for row in self.required_observation],
            "actions": [
                {
                    "name": action.name,
                    "matrix": [list(row) for row in action.matrix],
                    "bias": list(action.bias),
                }
                for action in self.actions
            ],
            "options": [
                {
                    "name": option.name,
                    "observation_rows": [
                        list(row) for row in option.observation_rows
                    ],
                    "cost": _fraction_text(Fraction(option.cost)),
                }
                for option in self.options
            ],
            "max_cost": (
                None if self.max_cost is None else _fraction_text(self.max_cost)
            ),
            "selected_names": list(self.selected_names),
            "total_cost": _fraction_text(self.total_cost),
            "quotient": self.quotient.to_dict(),
            "searched_subsets": self.searched_subsets,
            "evaluations": [evaluation.to_dict() for evaluation in self.evaluations],
        }

    def verify(self) -> bool:
        """Replay exhaustive subset search and compare the exact selected plan."""
        try:
            replay = _select_affine_sensors(
                self.prime,
                self.state_dimension,
                self.base_observation,
                self.actions,
                self.options,
                self.required_observation,
                max_cost=self.max_cost,
            )
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        return replay == self


def _normalize_options(
    options: Sequence[AffineSensorOption],
    field: PrimeField,
    state_dimension: int,
) -> tuple[AffineSensorOption, ...]:
    if isinstance(options, (str, bytes)):
        raise ValueError("sensor options must be a sequence")
    option_values = tuple(options)
    if len(option_values) > MAX_AFFINE_SENSOR_OPTIONS:
        raise ValueError(
            f"sensor option count exceeds exhaustive search limit "
            f"({MAX_AFFINE_SENSOR_OPTIONS})"
        )
    if any(not isinstance(option, AffineSensorOption) for option in option_values):
        raise TypeError("every sensor option must be an AffineSensorOption")
    names = tuple(option.name for option in option_values)
    if len(names) != len(set(names)):
        raise ValueError("sensor option names must be unique")

    normalized: list[AffineSensorOption] = []
    for option in option_values:
        rows = _normalize_matrix(
            option.observation_rows,
            field,
            ncols=state_dimension,
            name=f"sensor {option.name} observation matrix",
        )
        if not rows:
            raise ValueError(f"sensor {option.name} must expose at least one row")
        normalized.append(
            AffineSensorOption(option.name, rows, option.cost)
        )
    return tuple(sorted(normalized, key=lambda option: option.name))


def _select_affine_sensors(
    prime: int,
    state_dimension: int,
    base_observation: Sequence[Sequence[object]],
    actions: Sequence[AffineAction],
    options: Sequence[AffineSensorOption],
    required_observation: Sequence[Sequence[object]],
    *,
    max_cost: Fraction | int | str | None,
) -> AffineSensorSelection | None:
    field = PrimeField(prime)
    if not 1 <= state_dimension <= MAX_AFFINE_DIMENSION:
        raise ValueError("state_dimension is outside the affine observer limit")
    if len(actions) > MAX_AFFINE_ACTIONS:
        raise ValueError("action count exceeds the affine observer limit")
    base = _normalize_matrix(
        base_observation,
        field,
        ncols=state_dimension,
        name="base observation matrix",
    )
    required = _normalize_matrix(
        required_observation,
        field,
        ncols=state_dimension,
        name="required observation matrix",
    )
    if not required:
        raise ValueError("required observation matrix must contain at least one row")
    normalized_options = _normalize_options(options, field, state_dimension)
    budget = None if max_cost is None else _exact_cost(max_cost)

    evaluations: list[SensorSubsetEvaluation] = []
    best_key: tuple[Fraction, tuple[str, ...]] | None = None
    best_quotient: AffineObservableQuotient | None = None
    best_names: tuple[str, ...] | None = None

    option_count = len(normalized_options)
    for mask in range(1 << option_count):
        selected = tuple(
            option
            for index, option in enumerate(normalized_options)
            if mask & (1 << index)
        )
        names = tuple(option.name for option in selected)
        cost = sum((Fraction(option.cost) for option in selected), Fraction(0))
        within_budget = budget is None or cost <= budget
        if not within_budget:
            evaluations.append(
                SensorSubsetEvaluation(
                    names, cost, False, False, None
                )
            )
            continue

        combined = base + tuple(
            row
            for option in selected
            for row in option.observation_rows
        )
        quotient = affine_observable_quotient(
            combined,
            actions,
            prime=prime,
        )
        preserves = quotient.preserves_observations(required)
        evaluations.append(
            SensorSubsetEvaluation(
                names,
                cost,
                True,
                preserves,
                quotient.observable_dimension,
            )
        )
        if not preserves:
            continue
        key = (cost, names)
        if best_key is None or key < best_key:
            best_key = key
            best_names = names
            best_quotient = quotient

    if best_key is None or best_names is None or best_quotient is None:
        return None
    result = AffineSensorSelection(
        prime=prime,
        state_dimension=state_dimension,
        base_observation=base,
        required_observation=required,
        actions=tuple(actions),
        options=normalized_options,
        max_cost=budget,
        selected_names=best_names,
        total_cost=best_key[0],
        quotient=best_quotient,
        evaluations=tuple(evaluations),
    )
    return result


def minimum_cost_affine_sensors(
    *,
    prime: int,
    state_dimension: int,
    base_observation: Sequence[Sequence[object]],
    actions: Sequence[AffineAction],
    options: Sequence[AffineSensorOption],
    required_observation: Sequence[Sequence[object]],
    max_cost: Fraction | int | str | None = None,
) -> AffineSensorSelection | None:
    """Choose the least-cost sensor subset whose future closure recovers a target.

    Subsets are checked exactly and deterministically. Costs are rational,
    ties are resolved lexicographically by sensor names, and the exhaustive
    trace is independently replayable. The default limit is sixteen options
    (65,536 subsets); no greedy rank-per-cost approximation is substituted.
    """
    result = _select_affine_sensors(
        prime,
        state_dimension,
        base_observation,
        actions,
        options,
        required_observation,
        max_cost=max_cost,
    )
    if result is not None and not result.verify():
        raise RuntimeError("affine sensor selection failed optimality replay")
    return result


__all__ = [
    "MAX_AFFINE_SENSOR_OPTIONS",
    "AffineSensorOption",
    "AffineSensorSelection",
    "SensorSubsetEvaluation",
    "minimum_cost_affine_sensors",
]

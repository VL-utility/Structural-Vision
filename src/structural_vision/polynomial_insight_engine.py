"""Polynomial-specific active experiment discovery over exact finite fields.

The engine explores every state in a bounded finite carrier (or a caller's
candidate set), converts each state into its shared nullspace-response row,
and delegates cost/rank selection to LinearAcquisitionEngine. It reports which
unresolved coefficient modes each experiment separates, and reconstructs the
polynomial combinations that remain unobservable when the candidate set is
not rank-complete.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import Mapping, Sequence

from .affine_observer import PrimeField
from .linear_acquisition_engine import (
    LinearAcquisitionCandidate,
    LinearAcquisitionEngine,
    LinearAcquisitionEngineReport,
)
from .polynomial_acquisition import (
    MAX_POLYNOMIAL_ACQUISITION_OPTIONS,
    PolynomialAcquisitionOption,
    _exact_cost,
    _identification_digest,
    _shared_action_nullspace,
    minimum_cost_polynomial_acquisitions,
)
from .polynomial_identification import PolynomialIdentificationResult
from .polynomial_observer import Polynomial

MAX_POLYNOMIAL_INSIGHT_CARRIER_STATES = 4096
MAX_POLYNOMIAL_INSIGHT_CANDIDATES = 16_384


class PolynomialInsightRefused(ValueError):
    """A polynomial insight request exceeds its exact and declared work bounds."""


@dataclass(frozen=True, slots=True)
class PolynomialInsightStep:
    """One chosen state and its effect on all output-coordinate ambiguities."""

    index: int
    option: PolynomialAcquisitionOption
    response_vector: tuple[int, ...]
    innovation_profile: tuple[int, ...]
    rank_before: int
    rank_after: int
    remaining_dimension: int
    output_coordinate_count: int
    unresolved_coefficient_modes_before: tuple[tuple[int, ...], ...]
    unresolved_polynomial_modes_before: tuple[Polynomial, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "option": self.option.to_dict(),
            "response_vector": list(self.response_vector),
            "innovation_profile": list(self.innovation_profile),
            "unresolved_coefficient_modes_before": [
                list(vector) for vector in self.unresolved_coefficient_modes_before
            ],
            "unresolved_polynomial_modes_before": [
                polynomial.to_dict() for polynomial in self.unresolved_polynomial_modes_before
            ],
            "rank_before": self.rank_before,
            "rank_after": self.rank_after,
            "remaining_dimension": self.remaining_dimension,
            "output_coordinate_count": self.output_coordinate_count,
            "sharing": "one-transition-constrains-every-output-coordinate",
        }


@dataclass(frozen=True, slots=True)
class PolynomialInsightResidualMode:
    """A polynomial ambiguity still invisible to every selected experiment."""

    action: str
    coefficient_vector: tuple[int, ...]
    polynomial: Polynomial

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "coefficient_vector": list(self.coefficient_vector),
            "polynomial_direction": self.polynomial.to_dict(),
            "interpretation": "this-direction-still-agrees-with-all-selected-query-responses",
        }


@dataclass(frozen=True, slots=True)
class PolynomialAcquisitionInsightReport:
    """Replayable active-learning analysis over a polynomial identification."""

    identification: PolynomialIdentificationResult
    identification_digest: str
    candidate_generation: str
    carrier_size: int
    options: tuple[PolynomialAcquisitionOption, ...]
    linear_report: LinearAcquisitionEngineReport
    steps: tuple[PolynomialInsightStep, ...]
    residual_modes: tuple[PolynomialInsightResidualMode, ...]
    legacy_crosscheck: str
    max_carrier_states: int
    max_candidates: int
    max_work_units: int

    @property
    def complete(self) -> bool:
        return self.linear_report.complete

    @property
    def selected_options(self) -> tuple[PolynomialAcquisitionOption, ...]:
        return tuple(step.option for step in self.steps)

    @property
    def selected_names(self) -> tuple[str, ...]:
        return tuple(step.option.name for step in self.steps)

    @property
    def total_cost(self) -> Fraction:
        return self.linear_report.total_cost

    @property
    def candidate_count(self) -> int:
        return len(self.options)

    @property
    def redundant_options(self) -> tuple[PolynomialAcquisitionOption, ...]:
        by_name = {option.name: option for option in self.options}
        return tuple(
            by_name[item.candidate.name]
            for item in self.linear_report.redundant_candidates
        )

    def verify(self, identification: PolynomialIdentificationResult | None = None) -> bool:
        """Recompute response rows, greedy rank growth, residual modes and cross-checks."""
        source = self.identification if identification is None else identification
        if (
            not isinstance(source, PolynomialIdentificationResult)
            or _identification_digest(source) != self.identification_digest
            or source != self.identification
        ):
            return False
        try:
            action_bases = _shared_action_nullspace(source)
            field = PrimeField(source.prime)
            dimension_by_action = {
                action: len(basis) for action, basis, _count in action_bases
            }
            output_counts = {
                action: count for action, _basis, count in action_bases
            }
            if self.candidate_generation == "full-finite-carrier-enumeration":
                expected_carrier = source.prime ** source.state_dimension
                if (
                    expected_carrier != self.carrier_size
                    or expected_carrier > self.max_carrier_states
                ):
                    return False
                expected_keys = {
                    (action, tuple(state))
                    for action, basis, _count in action_bases
                    if basis
                    for state in product(range(source.prime), repeat=source.state_dimension)
                }
                actual_keys = {(option.action, option.state) for option in self.options}
                if actual_keys != expected_keys:
                    return False
                for option in self.options:
                    expected_name = option.action + "@[" + ",".join(str(value) for value in option.state) + "]"
                    if option.name != expected_name:
                        return False
            elif self.candidate_generation == "caller-declared-options":
                if self.carrier_size != 0:
                    return False
            else:
                return False

            if (
                self.max_carrier_states < 1
                or not 1 <= self.max_candidates <= MAX_POLYNOMIAL_INSIGHT_CANDIDATES
                or self.max_work_units < 1
                or len(self.options) > self.max_candidates
            ):
                return False
            if len({option.name for option in self.options}) != len(self.options):
                return False
            if len({(option.action, option.state) for option in self.options}) != len(self.options):
                return False
            linear_candidates = []
            for option in self.options:
                if option.action not in dimension_by_action:
                    return False
                if len(option.state) != source.state_dimension:
                    return False
                normalized_state = tuple(field.coerce(value) for value in option.state)
                if normalized_state != option.state:
                    return False
                basis = next(item[1] for item in action_bases if item[0] == option.action)
                response = tuple(polynomial.evaluate(option.state) for polynomial in basis)
                linear_candidates.append(LinearAcquisitionCandidate(
                    option.name, option.action, response, option.cost
                ))

            expected_linear = LinearAcquisitionEngine(
                source.prime,
                dimension_by_action,
                max_candidates=max(1, self.max_candidates),
                max_work_units=self.max_work_units,
            ).analyze(tuple(linear_candidates))
            if (
                self.candidate_generation == "full-finite-carrier-enumeration"
                and not expected_linear.complete
            ):
                return False
            if expected_linear != self.linear_report or not self.linear_report.verify():
                return False

            expected_steps = _build_steps(
                self.options, expected_linear, output_counts, action_bases
            )
            if expected_steps != self.steps:
                return False
            expected_residual = _build_residual_modes(action_bases, expected_linear)
            if expected_residual != self.residual_modes:
                return False

            selected_by_action: dict[str, list[PolynomialAcquisitionOption]] = {}
            for option in self.selected_options:
                selected_by_action.setdefault(option.action, []).append(option)
            for mode in self.residual_modes:
                for option in selected_by_action.get(mode.action, ()):
                    if mode.polynomial.evaluate(option.state) != 0:
                        return False

            if len(self.options) <= MAX_POLYNOMIAL_ACQUISITION_OPTIONS:
                legacy = minimum_cost_polynomial_acquisitions(
                    source, self.options
                )
                if self.complete:
                    if legacy is None or legacy.total_cost != self.total_cost:
                        return False
                    if self.legacy_crosscheck != "passed":
                        return False
                else:
                    if legacy is not None or self.legacy_crosscheck != "passed-infeasibility":
                        return False
            elif self.legacy_crosscheck != "not-run-candidate-set-exceeds-legacy-limit":
                return False
            return True
        except (KeyError, StopIteration, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False

    def to_dict(self) -> dict[str, object]:
        from .contracts.canonical import thaw_json
        return {
            "schema": "structural-vision.polynomial-acquisition-insight.v1",
            "identification_digest": self.identification_digest,
            "candidate_generation": self.candidate_generation,
            "carrier_size": self.carrier_size,
            "candidate_count": self.candidate_count,
            "selected_count": len(self.steps),
            "selected_names": list(self.selected_names),
            "complete": self.complete,
            "total_cost": f"{self.total_cost.numerator}/{self.total_cost.denominator}",
            "legacy_crosscheck": self.legacy_crosscheck,
            "optimality_scope": (
                "minimum-cost-basis-within-the-enumerated-finite-carrier"
                if self.candidate_generation == "full-finite-carrier-enumeration"
                else "minimum-cost-basis-within-caller-declared-candidates"
            ),
            "algorithm": "exact-weighted-direct-sum-linear-matroid-greedy",
            "steps": [item.to_dict() for item in self.steps],
            "redundant_options": [item.to_dict() for item in self.redundant_options],
            "residual_modes": [item.to_dict() for item in self.residual_modes],
            "linear_certificate": thaw_json(self.linear_report.to_dict()),
            "limits": {
                "max_carrier_states": self.max_carrier_states,
                "max_candidates": self.max_candidates,
                "max_work_units": self.max_work_units,
            },
        }


def _build_steps(
    options: Sequence[PolynomialAcquisitionOption],
    linear_report: LinearAcquisitionEngineReport,
    output_counts: Mapping[str, int],
    action_bases: Sequence[tuple[str, tuple[Polynomial, ...], int]],
) -> tuple[PolynomialInsightStep, ...]:
    by_name = {option.name: option for option in options}
    basis_by_action = {action: basis for action, basis, _count in action_bases}
    result = []
    for step in linear_report.steps:
        option = by_name[step.candidate.name]
        basis = basis_by_action[option.action]
        polynomial_modes = []
        for coefficients in step.unresolved_modes_before:
            if not basis:
                raise RuntimeError("zero-dimensional action cannot have a residual mode")
            polynomial = Polynomial.zero(linear_report.prime, basis[0].state_dimension)
            for coefficient, direction in zip(coefficients, basis):
                if coefficient:
                    polynomial = polynomial.add(direction.scale(coefficient))
            if polynomial.is_zero:
                raise RuntimeError("nonzero unresolved coefficient mode produced a zero polynomial")
            polynomial_modes.append(polynomial)
        result.append(PolynomialInsightStep(
            step.index,
            option,
            step.candidate.response,
            step.innovation_profile,
            step.rank_before,
            step.rank_after,
            step.remaining_dimension,
            output_counts[option.action],
            step.unresolved_modes_before,
            tuple(polynomial_modes),
        ))
    return tuple(result)


def _build_residual_modes(
    action_bases: Sequence[tuple[str, tuple[Polynomial, ...], int]],
    linear_report: LinearAcquisitionEngineReport,
) -> tuple[PolynomialInsightResidualMode, ...]:
    basis_by_action = {action: basis for action, basis, _count in action_bases}
    modes: list[PolynomialInsightResidualMode] = []
    for insight in linear_report.action_insights:
        basis = basis_by_action[insight.action]
        for coefficients in insight.remaining_nullspace_basis:
            if not basis:
                raise RuntimeError("zero-dimensional action cannot have a residual mode")
            polynomial = Polynomial.zero(
                linear_report.prime,
                basis[0].state_dimension,
            )
            for coefficient, direction in zip(coefficients, basis):
                if coefficient:
                    polynomial = polynomial.add(direction.scale(coefficient))
            if polynomial.is_zero:
                raise RuntimeError("nonzero coefficient mode produced the zero polynomial")
            modes.append(PolynomialInsightResidualMode(
                insight.action, coefficients, polynomial
            ))
    return tuple(modes)


class PolynomialInsightEngine:
    """Discover discriminating transition states and exact low-cost query bases.

    With no explicit options, every state in GF(p)^n is considered for each
    action that retains coefficient ambiguity. The carrier and candidate
    bounds are strict; this engine never silently samples or truncates a
    finite carrier. When explicit options are supplied, optimality is scoped
    to exactly those candidates.
    """

    def __init__(
        self,
        *,
        max_carrier_states: int = MAX_POLYNOMIAL_INSIGHT_CARRIER_STATES,
        max_candidates: int = MAX_POLYNOMIAL_INSIGHT_CANDIDATES,
        max_work_units: int = 50_000_000,
    ) -> None:
        for name, value in (
            ("max_carrier_states", max_carrier_states),
            ("max_candidates", max_candidates),
            ("max_work_units", max_work_units),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive exact integer")
        if max_candidates > MAX_POLYNOMIAL_INSIGHT_CANDIDATES:
            raise ValueError("max_candidates exceeds the supported polynomial insight limit")
        self.max_carrier_states = max_carrier_states
        self.max_candidates = max_candidates
        self.max_work_units = max_work_units

    def analyze(
        self,
        identification: PolynomialIdentificationResult,
        options: Sequence[PolynomialAcquisitionOption] | None = None,
        *,
        acquisition_costs: Mapping[tuple[str, tuple[int, ...]], object] | None = None,
        default_cost: Fraction | int | str = 1,
    ) -> PolynomialAcquisitionInsightReport:
        if not isinstance(identification, PolynomialIdentificationResult):
            raise TypeError("identification must be a PolynomialIdentificationResult")
        action_bases = _shared_action_nullspace(identification)
        dimensions = {action: len(basis) for action, basis, _count in action_bases}
        output_counts = {action: count for action, _basis, count in action_bases}
        field = PrimeField(identification.prime)

        if options is None:
            if acquisition_costs is not None and not isinstance(acquisition_costs, Mapping):
                raise TypeError("acquisition_costs must be a mapping")
            carrier_size = identification.prime ** identification.state_dimension
            if carrier_size > self.max_carrier_states:
                raise PolynomialInsightRefused(
                    "finite carrier exceeds max_carrier_states; supply a bounded explicit candidate set"
                )
            active_action_count = sum(1 for _action, basis, _count in action_bases if basis)
            if carrier_size * active_action_count > self.max_candidates:
                raise PolynomialInsightRefused(
                    "full-carrier action/state set exceeds max_candidates"
                )
            candidate_keys = {
                (action, tuple(state))
                for action, basis, _count in action_bases
                if basis
                for state in product(
                    range(identification.prime),
                    repeat=identification.state_dimension,
                )
            }
            if len(candidate_keys) > self.max_candidates:
                raise PolynomialInsightRefused(
                    "full-carrier action/state set exceeds max_candidates"
                )
            costs: dict[tuple[str, tuple[int, ...]], Fraction] = {}
            if acquisition_costs is not None:
                for raw_key, raw_cost in acquisition_costs.items():
                    if (
                        not isinstance(raw_key, tuple)
                        or len(raw_key) != 2
                        or type(raw_key[0]) is not str
                    ):
                        raise ValueError("acquisition cost keys must be (action_name, state_tuple) pairs")
                    raw_state = tuple(raw_key[1])
                    normalized_key = (
                        raw_key[0],
                        tuple(field.coerce(value) for value in raw_state),
                    )
                    if normalized_key not in candidate_keys:
                        raise ValueError("acquisition cost was supplied outside the enumerated carrier")
                    if normalized_key in costs:
                        raise ValueError("duplicate normalized acquisition cost key")
                    costs[normalized_key] = _exact_cost(raw_cost)
            fallback_cost = _exact_cost(default_cost)
            generated = tuple(
                PolynomialAcquisitionOption(
                    f"{action}@[{','.join(str(value) for value in state)}]",
                    action,
                    state,
                    costs.get((action, state), fallback_cost),
                )
                for action, state in sorted(candidate_keys)
            )
            candidate_generation = "full-finite-carrier-enumeration"
        else:
            if acquisition_costs is not None:
                raise ValueError("acquisition_costs is only valid for generated full-carrier candidates")
            if isinstance(options, (str, bytes)):
                raise ValueError("options must be a sequence")
            supplied = tuple(options)
            if len(supplied) > self.max_candidates:
                raise PolynomialInsightRefused("explicit candidate set exceeds max_candidates")
            if any(not isinstance(item, PolynomialAcquisitionOption) for item in supplied):
                raise TypeError("every option must be a PolynomialAcquisitionOption")
            names: set[str] = set()
            keys: set[tuple[str, tuple[int, ...]]] = set()
            normalized: list[PolynomialAcquisitionOption] = []
            for option in supplied:
                if option.name in names:
                    raise ValueError("candidate option names must be unique")
                names.add(option.name)
                if option.action not in dimensions:
                    raise ValueError(f"candidate option {option.name!r} names an undeclared action")
                if len(option.state) != identification.state_dimension:
                    raise ValueError(f"candidate option {option.name!r} state has the wrong dimension")
                state = tuple(field.coerce(value) for value in option.state)
                key = (option.action, state)
                if key in keys:
                    raise ValueError("one action/state transition may appear only once")
                keys.add(key)
                normalized.append(PolynomialAcquisitionOption(
                    option.name, option.action, state, option.cost
                ))
            generated = tuple(sorted(normalized, key=lambda item: item.name))
            carrier_size = 0
            candidate_generation = "caller-declared-options"

        linear_candidates = []
        for option in generated:
            basis = next(item[1] for item in action_bases if item[0] == option.action)
            response = tuple(polynomial.evaluate(option.state) for polynomial in basis)
            linear_candidates.append(LinearAcquisitionCandidate(
                option.name, option.action, response, option.cost
            ))

        try:
            linear_report = LinearAcquisitionEngine(
                identification.prime,
                dimensions,
                max_candidates=self.max_candidates,
                max_work_units=self.max_work_units,
            ).analyze(tuple(linear_candidates))
        except (TypeError, ValueError, RuntimeError, ZeroDivisionError) as error:
            raise PolynomialInsightRefused(f"finite-field acquisition analysis refused: {error}") from error

        if candidate_generation == "full-finite-carrier-enumeration" and not linear_report.complete:
            raise RuntimeError(
                "full reduced-polynomial carrier failed to separate a nonzero coefficient mode"
            )
        steps = _build_steps(generated, linear_report, output_counts, action_bases)
        residual_modes = _build_residual_modes(action_bases, linear_report)
        if len(generated) <= MAX_POLYNOMIAL_ACQUISITION_OPTIONS:
            legacy = minimum_cost_polynomial_acquisitions(
                identification, generated
            )
            if linear_report.complete:
                if legacy is None or legacy.total_cost != linear_report.total_cost:
                    raise RuntimeError("matroid greedy cost disagrees with exhaustive subset selection")
                crosscheck = "passed"
            else:
                if legacy is not None:
                    raise RuntimeError("matroid greedy incompleteness disagrees with exhaustive subset selection")
                crosscheck = "passed-infeasibility"
        else:
            crosscheck = "not-run-candidate-set-exceeds-legacy-limit"

        report = PolynomialAcquisitionInsightReport(
            identification=identification,
            identification_digest=_identification_digest(identification),
            candidate_generation=candidate_generation,
            carrier_size=carrier_size,
            options=tuple(generated),
            linear_report=linear_report,
            steps=steps,
            residual_modes=residual_modes,
            legacy_crosscheck=crosscheck,
            max_carrier_states=self.max_carrier_states,
            max_candidates=self.max_candidates,
            max_work_units=self.max_work_units,
        )
        if not report.verify():
            raise RuntimeError("polynomial insight report failed independent replay")
        return report


__all__ = [
    "MAX_POLYNOMIAL_INSIGHT_CARRIER_STATES",
    "MAX_POLYNOMIAL_INSIGHT_CANDIDATES",
    "PolynomialAcquisitionInsightReport",
    "PolynomialInsightEngine",
    "PolynomialInsightRefused",
    "PolynomialInsightResidualMode",
    "PolynomialInsightStep",
]

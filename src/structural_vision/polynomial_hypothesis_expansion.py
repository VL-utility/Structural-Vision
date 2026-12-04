"""Source-bound expansion of bounded-degree polynomial hypotheses."""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Mapping, Sequence

from .affine_observer import PrimeField, _rref
from .contracts import (
    EpistemicStatus, GroundSpec, ObserverIntention, ObservationReceipt,
    RealizerSpec, RepresentationRef, ResourceVector, canonical_bytes,
    canonical_digest,
)
from .contracts.canonical import freeze_mapping, thaw_json
from .data_ground import MAX_WINDOW
from .polynomial_acquisition import PolynomialAcquisitionOption
from .polynomial_identification import (
    PolynomialIdentificationResult, _IdentificationWork, _find_nonzero_input,
)
from .polynomial_insight_engine import (
    PolynomialAcquisitionInsightReport, PolynomialInsightEngine,
)
from .polynomial_insight_ground import (
    PolynomialAcquisitionInsightGroundResult, bind_polynomial_acquisition_insights,
)
from .polynomial_observer import Polynomial
from .polynomial_trace_ground import (
    PolynomialTraceGroundDocument, PolynomialTraceIdentificationResult,
)

POLYNOMIAL_HYPOTHESIS_EXPANSION_SCHEMA = (
    "structural-vision.polynomial-hypothesis-expansion.v1"
)


class PolynomialHypothesisExpansionRefused(ValueError):
    """A polynomial degree expansion is outside its source or resource contract."""


@dataclass(frozen=True, slots=True)
class PolynomialDegreeExpansionDirection:
    """One new nullspace direction outside the embedded lower-degree kernel."""

    direction_index: int
    polynomial: Polynomial
    distinguishing_state: tuple[int, ...]
    response_value: int
    base_candidate_values: tuple[int, ...]
    coordinate_alternatives: tuple[tuple[int, ...], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "direction_index": self.direction_index,
            "polynomial_direction": self.polynomial.to_dict(),
            "distinguishing_state": list(self.distinguishing_state),
            "response_value": self.response_value,
            "base_candidate_values": list(self.base_candidate_values),
            "coordinate_alternatives": [
                list(values) for values in self.coordinate_alternatives
            ],
            "all_coordinate_modes_separated": self.response_value != 0,
        }


@dataclass(frozen=True, slots=True)
class PolynomialActionDegreeExpansion:
    """The exact change in one action's nullspace when the degree rises."""

    action: str
    output_coordinate_count: int
    base_nullity: int
    expanded_nullity: int
    added_nullity: int
    directions: tuple[PolynomialDegreeExpansionDirection, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "output_coordinate_count": self.output_coordinate_count,
            "base_nullity": self.base_nullity,
            "expanded_nullity": self.expanded_nullity,
            "added_nullity": self.added_nullity,
            "directions": [item.to_dict() for item in self.directions],
        }


@dataclass(frozen=True, slots=True)
class PolynomialHypothesisExpansionReport:
    """Comparison of nested polynomial solution spaces and targeted queries."""

    base_degree: int
    expanded_degree: int
    base_monomials: tuple[tuple[int, ...], ...]
    expanded_monomials: tuple[tuple[int, ...], ...]
    newly_admitted_monomials: tuple[tuple[int, ...], ...]
    action_expansions: tuple[PolynomialActionDegreeExpansion, ...]
    expanded_identification: PolynomialIdentificationResult
    insight_report: PolynomialAcquisitionInsightReport

    @property
    def added_nullity(self) -> int:
        return sum(item.added_nullity for item in self.action_expansions)

    @property
    def distinguishing_states(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return tuple(
            (action.action, direction.distinguishing_state)
            for action in self.action_expansions
            for direction in action.directions
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": POLYNOMIAL_HYPOTHESIS_EXPANSION_SCHEMA,
            "base_degree": self.base_degree,
            "expanded_degree": self.expanded_degree,
            "base_monomials": [list(item) for item in self.base_monomials],
            "expanded_monomials": [list(item) for item in self.expanded_monomials],
            "newly_admitted_monomials": [
                list(item) for item in self.newly_admitted_monomials
            ],
            "action_expansions": [
                item.to_dict() for item in self.action_expansions
            ],
            "added_nullity": self.added_nullity,
            "distinguishing_states": [
                {"action": action, "state": list(state)}
                for action, state in self.distinguishing_states
            ],
            "expanded_identification_digest": canonical_digest(
                "structural-vision.polynomial-identification.v1",
                self.expanded_identification.to_dict(),
            ),
            "expanded_identification": self.expanded_identification.to_dict(),
            "insight_report": self.insight_report.to_dict(),
            "interpretation": (
                "new-nullspace-quotient-directions-are-polynomial-freedom-admitted-"
                "by-the-degree-expansion; they are not claims that the physical process has that degree"
            ),
        }


def _derived_document(
    document: PolynomialTraceGroundDocument,
    parent_identification: PolynomialTraceIdentificationResult,
    expanded_degree: int,
) -> PolynomialTraceGroundDocument:
    state_space = thaw_json(document.ground.state_space)
    state_space["maximum_total_degree"] = expanded_degree
    state_space["hypothesis_expansion_parent_ground_digest"] = document.ground.digest
    state_space["hypothesis_expansion_parent_identification_receipt_digest"] = (
        parent_identification.receipt.receipt_digest
    )
    evidence = thaw_json(document.ground.evidence)
    evidence["parent_ground_digest"] = document.ground.digest
    evidence["parent_identification_receipt_digest"] = (
        parent_identification.receipt.receipt_digest
    )
    evidence["hypothesis_expansion"] = "one-total-degree-step"
    ground = GroundSpec(
        ground_id=document.ground.ground_id,
        revision=f"{document.ground.revision}.degree-{expanded_degree}",
        language=document.ground.language,
        state_space=state_space,
        transitions=document.ground.transitions,
        invariants=document.ground.invariants,
        observers=document.ground.observers,
        cost_model=thaw_json(document.ground.cost_model),
        evidence=evidence,
    )
    return replace(
        document,
        max_total_degree=expanded_degree,
        ground=ground,
    )


def _coefficient_vector(polynomial: Polynomial, monomials) -> tuple[int, ...]:
    coefficients = dict(polynomial.terms)
    return tuple(coefficients.get(monomial, 0) for monomial in monomials)


def _matrix_rank(rows, *, ncols: int, field: PrimeField) -> int:
    _reduced, pivots = _rref(tuple(rows), field, ncols=ncols)
    return len(pivots)


def _degree_expansion_actions(
    base: PolynomialIdentificationResult,
    expanded: PolynomialIdentificationResult,
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[PolynomialActionDegreeExpansion, ...],
]:
    if base.prime != expanded.prime or base.state_dimension != expanded.state_dimension:
        raise RuntimeError("base and expanded identifications use different carriers")
    base_monomials = tuple(base.monomials)
    expanded_monomials = tuple(expanded.monomials)
    if not set(base_monomials).issubset(set(expanded_monomials)):
        raise RuntimeError("expanded monomial class does not contain the base class")
    base_set = set(base_monomials)
    new_monomials = tuple(
        item for item in expanded_monomials if item not in base_set
    )
    field = PrimeField(base.prime)
    work = _IdentificationWork(expanded.limits)
    expanded_by_name = {
        item.action_name: item for item in expanded.action_fits
    }
    actions: list[PolynomialActionDegreeExpansion] = []

    for base_action in base.action_fits:
        expanded_action = expanded_by_name[base_action.action_name]
        if (
            len(base_action.coordinates) != len(expanded_action.coordinates)
            or not base_action.coordinates
        ):
            raise RuntimeError("degree expansion changed an action's output coordinates")
        base_basis = base_action.coordinates[0].nullspace_basis
        expanded_basis = expanded_action.coordinates[0].nullspace_basis
        if any(
            fit.nullspace_basis != base_basis
            for fit in base_action.coordinates
        ) or any(
            fit.nullspace_basis != expanded_basis
            for fit in expanded_action.coordinates
        ):
            raise RuntimeError(
                "shared action design matrix produced inconsistent coordinate kernels"
            )

        old_vectors = tuple(
            _coefficient_vector(polynomial, expanded_monomials)
            for polynomial in base_basis
        )
        new_vectors = tuple(
            _coefficient_vector(polynomial, expanded_monomials)
            for polynomial in expanded_basis
        )
        old_rank = _matrix_rank(
            old_vectors, ncols=len(expanded_monomials), field=field
        )
        new_rank = _matrix_rank(
            new_vectors, ncols=len(expanded_monomials), field=field
        )
        if old_rank != len(base_basis) or new_rank != len(expanded_basis):
            raise RuntimeError("a reported nullspace basis is not independent")
        if _matrix_rank(
            old_vectors + new_vectors,
            ncols=len(expanded_monomials),
            field=field,
        ) != new_rank:
            raise RuntimeError(
                "base ambiguity is not included in the expanded nullspace"
            )

        combined = list(old_vectors)
        combined_rank = old_rank
        complement: list[Polynomial] = []
        for polynomial, vector in zip(expanded_basis, new_vectors):
            next_rank = _matrix_rank(
                tuple(combined) + (vector,),
                ncols=len(expanded_monomials),
                field=field,
            )
            if next_rank > combined_rank:
                complement.append(polynomial)
                combined.append(vector)
                combined_rank = next_rank
        expected_added = len(expanded_basis) - len(base_basis)
        if len(complement) != expected_added or combined_rank != new_rank:
            raise RuntimeError(
                "could not construct a complement for the new nullspace quotient"
            )

        directions: list[PolynomialDegreeExpansionDirection] = []
        for direction_index, polynomial in enumerate(complement):
            state = _find_nonzero_input(polynomial, work=work)
            delta = polynomial.evaluate(state)
            if delta == 0:
                raise RuntimeError(
                    "degree-expansion witness failed to separate its direction"
                )
            baseline = tuple(
                fit.candidate.evaluate(state)
                for fit in base_action.coordinates
            )
            alternatives = []
            for coordinate_index, value in enumerate(baseline):
                changed = list(baseline)
                changed[coordinate_index] = field.add(value, delta)
                alternatives.append(tuple(changed))
            directions.append(PolynomialDegreeExpansionDirection(
                direction_index,
                polynomial,
                state,
                delta,
                baseline,
                tuple(alternatives),
            ))
        actions.append(PolynomialActionDegreeExpansion(
            base_action.action_name,
            len(base_action.coordinates),
            len(base_basis),
            len(expanded_basis),
            expected_added,
            tuple(directions),
        ))
    return new_monomials, tuple(actions)


def _expansion_payload(
    document,
    base_result,
    expanded_document,
    expanded_result,
    report,
    insight_ground,
) -> dict[str, Any]:
    return {
        "schema": "structural-vision.polynomial-hypothesis-expansion-ground.v1",
        "source_ref_digest": document.data_ground.source.digest,
        "base_ground_ref": document.ground.ref.to_dict(),
        "expanded_ground_ref": expanded_document.ground.ref.to_dict(),
        "base_identification_receipt_digest": base_result.receipt.receipt_digest,
        "expanded_identification_receipt_digest": expanded_result.receipt.receipt_digest,
        "expansion_report": report.to_dict(),
        "insight_receipt_digest": insight_ground.receipt.receipt_digest,
        "actual_acquisition_performed": False,
        "claim_boundary": (
            "degree-expansion-freedom-is-relative-to-the-finite-field-reduced-polynomial-"
            "hypothesis-classes; proposed states are not physical measurements"
        ),
    }


def _expansion_request(
    document,
    base_result,
    expanded_document,
    expanded_result,
    report,
    insight_ground,
) -> dict[str, Any]:
    return {
        "kind": "one-step-polynomial-hypothesis-degree-expansion",
        "base_ground_digest": document.ground.digest,
        "expanded_ground_digest": expanded_document.ground.digest,
        "base_identification_receipt_digest": base_result.receipt.receipt_digest,
        "expanded_identification_receipt_digest": expanded_result.receipt.receipt_digest,
        "base_degree": document.max_total_degree,
        "expanded_degree": expanded_document.max_total_degree,
        "newly_admitted_monomials": [
            list(item) for item in report.newly_admitted_monomials
        ],
        "action_expansions": [
            item.to_dict() for item in report.action_expansions
        ],
        "insight_receipt_digest": insight_ground.receipt.receipt_digest,
        "objective": (
            "identify-new-nullspace-quotient-directions-and-propose-"
            "discriminating-transitions"
        ),
        "actual_acquisition_performed": False,
    }


def _expansion_witnesses(report, insight_ground):
    values = [
        canonical_digest(
            "structural-vision.polynomial-hypothesis-expansion-report.v1",
            report.to_dict(),
        ),
        insight_ground.receipt.receipt_digest,
    ]
    for action in report.action_expansions:
        for direction in action.directions:
            values.append(canonical_digest(
                "structural-vision.polynomial-degree-expansion-direction.v1",
                direction.to_dict(),
            ))
    return tuple(values)


@dataclass(frozen=True, slots=True)
class PolynomialHypothesisExpansionGroundResult:
    """Source-bound comparison of adjacent polynomial degree hypotheses."""

    source_observation: Any
    base_document: PolynomialTraceGroundDocument
    base_identification_result: PolynomialTraceIdentificationResult
    expanded_document: PolynomialTraceGroundDocument
    expanded_identification_result: PolynomialTraceIdentificationResult
    expansion_report: PolynomialHypothesisExpansionReport
    insight_ground_result: PolynomialAcquisitionInsightGroundResult
    intention: ObserverIntention
    representation: RepresentationRef
    receipt: ObservationReceipt
    result_payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "result_payload",
            freeze_mapping(self.result_payload, "result_payload"),
        )

    @property
    def added_nullity(self) -> int:
        return self.expansion_report.added_nullity

    @property
    def distinguishing_states(self):
        return self.expansion_report.distinguishing_states

    def verify(self, document: PolynomialTraceGroundDocument) -> bool:
        """Replay both identifications, the kernel quotient, insights, and receipt."""
        if not isinstance(document, PolynomialTraceGroundDocument):
            return False
        if (
            not self.base_identification_result.verify(document)
            or document.data_ground.digest != self.base_document.data_ground.digest
            or document.ground.digest != self.base_document.ground.digest
            or document.source_observation != self.source_observation
            or self.intention.ground.digest != document.ground.ref.digest
            or self.intention.subject.digest != document.data_ground.source.digest
            or self.intention.task != "analyze-polynomial-hypothesis-degree-expansion"
            or self.intention.coordinate_domain != f"GF({document.prime})^{document.state_dimension}"
            or self.intention.projection != ("complete-transition-law",)
            or self.intention.action_alphabet != document.action_names
            or self.intention.horizon is not None
            or self.intention.authority_requirements != (
                "verify-parent-polynomial-trace-identification",
                "increase-reduced-polynomial-total-degree-by-one",
                "compute-new-nullspace-quotient-directions",
                "construct-distinguishing-inputs-for-new-directions",
                "analyze-expanded-class-acquisition-insights",
            )
            or self.receipt.source.digest != document.data_ground.source.digest
            or self.receipt.ground.digest != document.ground.ref.digest
            or not self.receipt.resources.within(self.intention.budget)
            or self.receipt.intention.digest != self.intention.digest
        ):
            return False
        try:
            target_degree = document.max_total_degree + 1
            if target_degree > document.state_dimension * (document.prime - 1):
                return False
            expected_expanded_document = _derived_document(
                document, self.base_identification_result, target_degree
            )
            if (
                self.expanded_document.ground.digest
                != expected_expanded_document.ground.digest
                or self.expanded_document.data_ground.digest
                != expected_expanded_document.data_ground.digest
                or self.expanded_document.source_observation
                != expected_expanded_document.source_observation
            ):
                return False
            expected_expanded_identification = expected_expanded_document.identify(
                limits=self.base_identification_result.identification.limits
            )
            if (
                expected_expanded_identification.identification
                != self.expanded_identification_result.identification
                or self.expanded_identification_result.receipt.receipt_digest
                != expected_expanded_identification.receipt.receipt_digest
                or not expected_expanded_identification.verify(
                    expected_expanded_document
                )
            ):
                return False
            new_monomials, action_expansions = _degree_expansion_actions(
                self.base_identification_result.identification,
                expected_expanded_identification.identification,
            )
            if (
                self.expansion_report.base_degree != document.max_total_degree
                or self.expansion_report.expanded_degree != target_degree
                or self.expansion_report.base_monomials
                != tuple(self.base_identification_result.identification.monomials)
                or self.expansion_report.expanded_monomials
                != tuple(expected_expanded_identification.identification.monomials)
                or self.expansion_report.newly_admitted_monomials != new_monomials
                or self.expansion_report.action_expansions != action_expansions
                or self.expansion_report.expanded_identification
                != expected_expanded_identification.identification
            ):
                return False
            if (
                self.expansion_report.insight_report
                != self.insight_ground_result.insight_report
                or not self.insight_ground_result.verify(expected_expanded_document)
            ):
                return False
            if (
                self.insight_ground_result.identification_result.receipt.receipt_digest
                != expected_expanded_identification.receipt.receipt_digest
            ):
                return False
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False

        request = _expansion_request(
            document,
            self.base_identification_result,
            expected_expanded_document,
            expected_expanded_identification,
            self.expansion_report,
            self.insight_ground_result,
        )
        payload = _expansion_payload(
            document,
            self.base_identification_result,
            expected_expanded_document,
            expected_expanded_identification,
            self.expansion_report,
            self.insight_ground_result,
        )
        expected_representation = RepresentationRef.from_payload(
            "structural-vision.polynomial-hypothesis-degree-expansion",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "base_ground": document.ground.ref.to_dict(),
                "expanded_ground": expected_expanded_document.ground.ref.to_dict(),
                "base_identification_receipt_digest": (
                    self.base_identification_result.receipt.receipt_digest
                ),
                "expanded_identification_receipt_digest": (
                    expected_expanded_identification.receipt.receipt_digest
                ),
                "expansion_digest": canonical_digest(
                    "structural-vision.polynomial-hypothesis-expansion-report.v1",
                    self.expansion_report.to_dict(),
                ),
                "insight_receipt_digest": self.insight_ground_result.receipt.receipt_digest,
            },
        )
        memory_estimate = len(canonical_bytes(payload))
        work = (
            self.base_identification_result.identification.work_units
            + expected_expanded_identification.identification.work_units
            + self.insight_ground_result.receipt.resources.compute_ops
            + sum(
                max(1, len(direction.polynomial.terms))
                for action in self.expansion_report.action_expansions
                for direction in action.directions
            )
        )
        expected_metadata = {
            "base_degree": document.max_total_degree,
            "expanded_degree": expected_expanded_document.max_total_degree,
            "base_nullity_total": sum(
                item.base_nullity for item in self.expansion_report.action_expansions
            ),
            "expanded_nullity_total": sum(
                item.expanded_nullity for item in self.expansion_report.action_expansions
            ),
            "added_nullity": self.expansion_report.added_nullity,
            "new_direction_count": sum(
                len(item.directions) for item in self.expansion_report.action_expansions
            ),
            "proposed_distinguishing_state_count": len(
                set(self.expansion_report.distinguishing_states)
            ),
            "insight_complete": self.insight_ground_result.complete,
            "memory_estimate_bytes": memory_estimate,
            "memory_estimate_semantics": (
                "deterministic-serialized-artifact-size-proxy-not-process-rss"
            ),
            "work_units": work,
            "actual_acquisition_performed": False,
        }
        expected_status = (
            EpistemicStatus.INDETERMINATE
            if any(item.expanded_nullity for item in self.expansion_report.action_expansions)
            else EpistemicStatus.EXACT
        )
        return (
            self.representation.digest == expected_representation.digest
            and self.receipt.representation.digest == expected_representation.digest
            and thaw_json(self.intention.observation) == request
            and self.receipt.status is expected_status
            and self.receipt.evidence_scope
            == (
                "source-bound-adjacent-degree-hypothesis-expansion;"
                "new-nullspace-quotient-directions;"
                "discriminating-transition-proposals;"
                "no-acquisition-executed"
            )
            and self.receipt.output_digest
            == canonical_digest(
                "structural-vision.polynomial-hypothesis-expansion-output.v1",
                payload,
            )
            and self.receipt.witnesses
            == _expansion_witnesses(self.expansion_report, self.insight_ground_result)
            and thaw_json(self.result_payload) == payload
            and thaw_json(self.receipt.metadata) == expected_metadata
            and self.receipt.resources.compute_ops == work
            and self.receipt.resources.verification_ops == work
            and self.receipt.resources.memory_bytes == memory_estimate
            and self.receipt.resources.bytes_read == len(document.data_ground.data)
            and self.receipt.realizer.numerical_semantics
            == "exact-finite-field-polynomial-hypothesis-expansion"
            and self.receipt.verify()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "structural-vision.polynomial-hypothesis-expansion-ground-result.v1",
            "source": self.receipt.source.to_dict(),
            "representation": self.representation.to_dict(),
            "base_ground": self.base_document.ground.ref.to_dict(),
            "expanded_ground": self.expanded_document.ground.ref.to_dict(),
            "base_identification": self.base_identification_result.to_dict(),
            "expanded_identification": self.expanded_identification_result.to_dict(),
            "expansion_report": self.expansion_report.to_dict(),
            "insight_ground_result": self.insight_ground_result.to_dict(),
            "receipt": self.receipt.to_dict(),
            "result_payload": thaw_json(self.result_payload),
        }


class PolynomialHypothesisExpansionEngine:
    """Advance a polynomial hypothesis by one degree and expose new ambiguity."""

    def __init__(
        self,
        *,
        max_carrier_states: int = 4096,
        max_candidates: int = 16_384,
        max_work_units: int = 50_000_000,
    ) -> None:
        self.insight_engine = PolynomialInsightEngine(
            max_carrier_states=max_carrier_states,
            max_candidates=max_candidates,
            max_work_units=max_work_units,
        )

    def analyze(
        self,
        document: PolynomialTraceGroundDocument,
        base_identification: PolynomialTraceIdentificationResult,
        options: Sequence[PolynomialAcquisitionOption] | None = None,
        *,
        acquisition_costs: Mapping[tuple[str, tuple[int, ...]], object] | None = None,
        default_cost: Fraction | int | str = 1,
        budget: ResourceVector | None = None,
    ) -> PolynomialHypothesisExpansionGroundResult:
        if not isinstance(document, PolynomialTraceGroundDocument):
            raise PolynomialHypothesisExpansionRefused(
                "expansion requires a PolynomialTraceGroundDocument"
            )
        if (
            not isinstance(base_identification, PolynomialTraceIdentificationResult)
            or not base_identification.verify(document)
        ):
            raise PolynomialHypothesisExpansionRefused(
                "base identification does not verify against the source Ground"
            )
        target_degree = document.max_total_degree + 1
        if target_degree > document.state_dimension * (document.prime - 1):
            raise PolynomialHypothesisExpansionRefused(
                "base hypothesis already has maximum reduced total degree"
            )
        started = time.perf_counter_ns()
        try:
            expanded_document = _derived_document(
                document, base_identification, target_degree
            )
            expanded_identification = expanded_document.identify(
                limits=base_identification.identification.limits
            )
            new_monomials, action_expansions = _degree_expansion_actions(
                base_identification.identification,
                expanded_identification.identification,
            )
            insight_report = self.insight_engine.analyze(
                expanded_identification.identification,
                options,
                acquisition_costs=acquisition_costs,
                default_cost=default_cost,
            )
            insight_ground = bind_polynomial_acquisition_insights(
                expanded_document,
                expanded_identification,
                insight_report,
            )
        except (TypeError, ValueError, RuntimeError, ZeroDivisionError) as error:
            raise PolynomialHypothesisExpansionRefused(
                f"degree expansion refused: {error}"
            ) from error

        report = PolynomialHypothesisExpansionReport(
            document.max_total_degree,
            target_degree,
            tuple(base_identification.identification.monomials),
            tuple(expanded_identification.identification.monomials),
            new_monomials,
            action_expansions,
            expanded_identification.identification,
            insight_report,
        )
        request = _expansion_request(
            document,
            base_identification,
            expanded_document,
            expanded_identification,
            report,
            insight_ground,
        )
        payload = _expansion_payload(
            document,
            base_identification,
            expanded_document,
            expanded_identification,
            report,
            insight_ground,
        )
        representation = RepresentationRef.from_payload(
            "structural-vision.polynomial-hypothesis-degree-expansion",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "base_ground": document.ground.ref.to_dict(),
                "expanded_ground": expanded_document.ground.ref.to_dict(),
                "base_identification_receipt_digest": (
                    base_identification.receipt.receipt_digest
                ),
                "expanded_identification_receipt_digest": (
                    expanded_identification.receipt.receipt_digest
                ),
                "expansion_digest": canonical_digest(
                    "structural-vision.polynomial-hypothesis-expansion-report.v1",
                    report.to_dict(),
                ),
                "insight_receipt_digest": insight_ground.receipt.receipt_digest,
            },
        )
        work = (
            base_identification.identification.work_units
            + expanded_identification.identification.work_units
            + insight_ground.receipt.resources.compute_ops
            + sum(
                max(1, len(direction.polynomial.terms))
                for action in action_expansions
                for direction in action.directions
            )
        )
        memory_estimate = len(canonical_bytes(payload))
        budget_value = budget or ResourceVector(
            latency_ns=120_000_000_000,
            compute_ops=50_000_000,
            memory_bytes=64 * 1024 * 1024,
            bytes_read=MAX_WINDOW,
            verification_ops=50_000_000,
        )
        resources = ResourceVector(
            latency_ns=time.perf_counter_ns() - started,
            compute_ops=work,
            verification_ops=work,
            memory_bytes=memory_estimate,
            bytes_read=len(document.data_ground.data),
        )
        if not resources.within(budget_value):
            raise PolynomialHypothesisExpansionRefused(
                "hypothesis expansion exceeded its resource budget"
            )
        authority = (
            "verify-parent-polynomial-trace-identification",
            "increase-reduced-polynomial-total-degree-by-one",
            "compute-new-nullspace-quotient-directions",
            "construct-distinguishing-inputs-for-new-directions",
            "analyze-expanded-class-acquisition-insights",
        )
        intention = ObserverIntention(
            ground=document.ground.ref,
            subject=document.data_ground.source,
            task="analyze-polynomial-hypothesis-degree-expansion",
            observation=request,
            coordinate_domain=f"GF({document.prime})^{document.state_dimension}",
            projection=("complete-transition-law",),
            action_alphabet=document.action_names,
            horizon=None,
            budget=budget_value,
            authority_requirements=authority,
        )
        capabilities = (
            "nested-reduced-polynomial-hypothesis-comparison",
            "exact-nullspace-quotient-decomposition",
            "nonzero-polynomial-distinguishing-inputs",
            "source-bound-expanded-identification",
            "source-bound-expanded-acquisition-insights",
        )
        realizer = RealizerSpec(
            "structural-vision.python-polynomial-hypothesis-expansion",
            "1",
            capabilities,
            numerical_semantics="exact-finite-field-polynomial-hypothesis-expansion",
            evidence_tier="local",
        )
        status = (
            EpistemicStatus.INDETERMINATE
            if any(item.expanded_nullity for item in action_expansions)
            else EpistemicStatus.EXACT
        )
        receipt = ObservationReceipt(
            source=document.data_ground.source,
            representation=representation,
            ground=document.ground.ref,
            intention=intention,
            realizer=realizer,
            status=status,
            output_digest=canonical_digest(
                "structural-vision.polynomial-hypothesis-expansion-output.v1",
                payload,
            ),
            evidence_scope=(
                "source-bound-adjacent-degree-hypothesis-expansion;"
                "new-nullspace-quotient-directions;"
                "discriminating-transition-proposals;"
                "no-acquisition-executed"
            ),
            witnesses=_expansion_witnesses(report, insight_ground),
            resources=resources,
            metadata={
                "base_degree": document.max_total_degree,
                "expanded_degree": target_degree,
                "base_nullity_total": sum(
                    item.base_nullity for item in action_expansions
                ),
                "expanded_nullity_total": sum(
                    item.expanded_nullity for item in action_expansions
                ),
                "added_nullity": report.added_nullity,
                "new_direction_count": sum(
                    len(item.directions) for item in action_expansions
                ),
                "proposed_distinguishing_state_count": len(
                    set(report.distinguishing_states)
                ),
                "insight_complete": insight_report.complete,
                "memory_estimate_bytes": memory_estimate,
                "memory_estimate_semantics": (
                    "deterministic-serialized-artifact-size-proxy-not-process-rss"
                ),
                "work_units": work,
                "actual_acquisition_performed": False,
            },
        )
        result = PolynomialHypothesisExpansionGroundResult(
            document.source_observation,
            document,
            base_identification,
            expanded_document,
            expanded_identification,
            report,
            insight_ground,
            intention,
            representation,
            receipt,
            payload,
        )
        if not result.verify(document):
            raise RuntimeError(
                "polynomial hypothesis expansion failed source-bound replay"
            )
        return result


__all__ = [
    "POLYNOMIAL_HYPOTHESIS_EXPANSION_SCHEMA",
    "PolynomialHypothesisExpansionRefused",
    "PolynomialDegreeExpansionDirection",
    "PolynomialActionDegreeExpansion",
    "PolynomialHypothesisExpansionReport",
    "PolynomialHypothesisExpansionGroundResult",
    "PolynomialHypothesisExpansionEngine",
]

"""Source-bound traversal of a nested polynomial hypothesis frontier."""
from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping, Sequence

from .contracts import (
    EpistemicStatus, ObserverIntention, ObservationReceipt, RealizerSpec,
    RepresentationRef, ResourceVector, canonical_bytes, canonical_digest,
)
from .contracts.canonical import freeze_mapping, thaw_json
from .data_ground import MAX_WINDOW
from .polynomial_acquisition import PolynomialAcquisitionOption
from .polynomial_hypothesis_expansion import (
    PolynomialHypothesisExpansionEngine,
    PolynomialHypothesisExpansionGroundResult,
)
from .polynomial_trace_ground import (
    PolynomialTraceGroundDocument,
    PolynomialTraceIdentificationResult,
)


POLYNOMIAL_HYPOTHESIS_FRONTIER_SCHEMA = (
    "structural-vision.polynomial-hypothesis-frontier.v1"
)


class PolynomialHypothesisFrontierRefused(ValueError):
    """A polynomial frontier traversal is outside its source or resource contract."""


@dataclass(frozen=True, slots=True)
class PolynomialHypothesisFrontierStep:
    """A compact, receipt-bound summary of one adjacent-degree expansion."""

    base_degree: int
    expanded_degree: int
    added_nullity: int
    action_nullities: tuple[tuple[str, int, int], ...]
    distinguishing_states: tuple[tuple[str, tuple[int, ...]], ...]
    insight_complete: bool
    expansion_receipt_digest: str
    insight_receipt_digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "base_degree": self.base_degree,
            "expanded_degree": self.expanded_degree,
            "added_nullity": self.added_nullity,
            "action_nullities": [
                {
                    "action": action,
                    "base_nullity": base,
                    "expanded_nullity": expanded,
                }
                for action, base, expanded in self.action_nullities
            ],
            "distinguishing_states": [
                {"action": action, "state": list(state)}
                for action, state in self.distinguishing_states
            ],
            "insight_complete": self.insight_complete,
            "expansion_receipt_digest": self.expansion_receipt_digest,
            "insight_receipt_digest": self.insight_receipt_digest,
        }


@dataclass(frozen=True, slots=True)
class PolynomialHypothesisFrontierReport:
    """The complete adjacent-degree path and its explicit stopping condition."""

    base_degree: int
    maximum_degree: int
    terminal_degree: int
    max_degree_steps: int
    stop_reason: str
    steps: tuple[PolynomialHypothesisFrontierStep, ...]

    @property
    def complete(self) -> bool:
        return self.terminal_degree == self.maximum_degree

    @property
    def added_nullity(self) -> int:
        return sum(step.added_nullity for step in self.steps)

    @property
    def distinguishing_states(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return tuple(
            state for step in self.steps for state in step.distinguishing_states
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": POLYNOMIAL_HYPOTHESIS_FRONTIER_SCHEMA,
            "base_degree": self.base_degree,
            "maximum_reduced_degree": self.maximum_degree,
            "terminal_degree": self.terminal_degree,
            "max_degree_steps": self.max_degree_steps,
            "stop_reason": self.stop_reason,
            "complete": self.complete,
            "step_count": len(self.steps),
            "total_added_nullity": self.added_nullity,
            "distinguishing_state_count": len(set(self.distinguishing_states)),
            "steps": [step.to_dict() for step in self.steps],
            "interpretation": (
                "each adjacent step compares nested finite-field reduced-polynomial "
                "classes; added nullity is newly admitted transition freedom, not "
                "evidence that the physical process has that degree"
            ),
        }


def _step_summary(
    expansion: PolynomialHypothesisExpansionGroundResult,
) -> PolynomialHypothesisFrontierStep:
    report = expansion.expansion_report
    return PolynomialHypothesisFrontierStep(
        base_degree=report.base_degree,
        expanded_degree=report.expanded_degree,
        added_nullity=report.added_nullity,
        action_nullities=tuple(
            (item.action, item.base_nullity, item.expanded_nullity)
            for item in report.action_expansions
        ),
        distinguishing_states=report.distinguishing_states,
        insight_complete=expansion.insight_ground_result.complete,
        expansion_receipt_digest=expansion.receipt.receipt_digest,
        insight_receipt_digest=expansion.insight_ground_result.receipt.receipt_digest,
    )


def _make_report(
    base_degree: int,
    maximum_degree: int,
    terminal_degree: int,
    max_degree_steps: int,
    expansions: Sequence[PolynomialHypothesisExpansionGroundResult],
) -> PolynomialHypothesisFrontierReport:
    stop_reason = (
        "maximum-reduced-degree-reached"
        if terminal_degree == maximum_degree
        else "maximum-expansion-steps-reached"
    )
    return PolynomialHypothesisFrontierReport(
        base_degree,
        maximum_degree,
        terminal_degree,
        max_degree_steps,
        stop_reason,
        tuple(_step_summary(item) for item in expansions),
    )


def _frontier_payload(
    document: PolynomialTraceGroundDocument,
    base_identification: PolynomialTraceIdentificationResult,
    terminal_document: PolynomialTraceGroundDocument,
    terminal_identification: PolynomialTraceIdentificationResult,
    report: PolynomialHypothesisFrontierReport,
) -> dict[str, Any]:
    return {
        "schema": "structural-vision.polynomial-hypothesis-frontier-ground.v1",
        "source_ref_digest": document.data_ground.source.digest,
        "base_ground_ref": document.ground.ref.to_dict(),
        "terminal_ground_ref": terminal_document.ground.ref.to_dict(),
        "base_identification_receipt_digest": (
            base_identification.receipt.receipt_digest
        ),
        "terminal_identification_receipt_digest": (
            terminal_identification.receipt.receipt_digest
        ),
        "frontier_report": report.to_dict(),
        "actual_acquisition_performed": False,
        "claim_boundary": (
            "source-bound traversal of adjacent finite-field reduced-polynomial "
            "hypothesis classes; proposed distinguishing states are not "
            "physical measurements or hardware attestations"
        ),
    }


def _frontier_request(
    document: PolynomialTraceGroundDocument,
    base_identification: PolynomialTraceIdentificationResult,
    report: PolynomialHypothesisFrontierReport,
) -> dict[str, Any]:
    return {
        "kind": "iterative-polynomial-hypothesis-frontier",
        "base_ground_digest": document.ground.digest,
        "base_identification_receipt_digest": base_identification.receipt.receipt_digest,
        "base_degree": report.base_degree,
        "maximum_reduced_degree": report.maximum_degree,
        "max_degree_steps": report.max_degree_steps,
        "completed_step_receipts": [
            step.expansion_receipt_digest for step in report.steps
        ],
        "terminal_degree": report.terminal_degree,
        "stop_reason": report.stop_reason,
        "objective": (
            "traverse-adjacent-hypothesis-classes-and-record-new-nullspace-quotients"
        ),
        "actual_acquisition_performed": False,
    }


def _frontier_witnesses(
    base_identification: PolynomialTraceIdentificationResult,
    terminal_identification: PolynomialTraceIdentificationResult,
    report: PolynomialHypothesisFrontierReport,
) -> tuple[str, ...]:
    values = (
        base_identification.receipt.receipt_digest,
        *(step.expansion_receipt_digest for step in report.steps),
        *(step.insight_receipt_digest for step in report.steps),
        terminal_identification.receipt.receipt_digest,
        canonical_digest(
            "structural-vision.polynomial-hypothesis-frontier-report.v1",
            report.to_dict(),
        ),
    )
    # The empty frontier has the same base and terminal identification receipt.
    # Preserve witness order while satisfying the receipt's uniqueness contract.
    return tuple(dict.fromkeys(values))


def _terminal_nullity(
    identification: PolynomialTraceIdentificationResult,
) -> int:
    return sum(
        len(action.coordinates[0].nullspace_basis)
        for action in identification.identification.action_fits
        if action.coordinates
    )


@dataclass(frozen=True, slots=True)
class PolynomialHypothesisFrontierGroundResult:
    """A source-bound, replayable path through adjacent degree hypotheses."""

    source_observation: Any
    base_document: PolynomialTraceGroundDocument
    base_identification_result: PolynomialTraceIdentificationResult
    terminal_document: PolynomialTraceGroundDocument
    terminal_identification_result: PolynomialTraceIdentificationResult
    expansions: tuple[PolynomialHypothesisExpansionGroundResult, ...]
    frontier_report: PolynomialHypothesisFrontierReport
    intention: ObserverIntention
    representation: RepresentationRef
    receipt: ObservationReceipt
    result_payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "result_payload", freeze_mapping(self.result_payload, "result_payload")
        )

    @property
    def complete(self) -> bool:
        return self.frontier_report.complete

    @property
    def added_nullity(self) -> int:
        return self.frontier_report.added_nullity

    @property
    def distinguishing_states(self):
        return self.frontier_report.distinguishing_states

    @property
    def terminal_nullity(self) -> int:
        return _terminal_nullity(self.terminal_identification_result)

    def verify(self, document: PolynomialTraceGroundDocument) -> bool:
        """Replay every adjacent expansion and the aggregate provenance chain."""
        if not isinstance(document, PolynomialTraceGroundDocument):
            return False
        if (
            not self.base_identification_result.verify(document)
            or self.base_document.data_ground.digest != document.data_ground.digest
            or self.base_document.ground.digest != document.ground.digest
            or self.source_observation != document.source_observation
            or self.intention.ground.digest != document.ground.ref.digest
            or self.intention.subject.digest != document.data_ground.source.digest
            or self.intention.task != "analyze-polynomial-hypothesis-frontier"
            or self.intention.coordinate_domain != f"GF({document.prime})^{document.state_dimension}"
            or self.intention.projection != ("complete-transition-law",)
            or self.intention.action_alphabet != document.action_names
            or self.intention.horizon is not None
            or self.receipt.source.digest != document.data_ground.source.digest
            or self.receipt.ground.digest != document.ground.ref.digest
            or self.receipt.intention.digest != self.intention.digest
        ):
            return False
        try:
            maximum_degree = document.state_dimension * (document.prime - 1)
            cursor_document = document
            cursor_identification = self.base_identification_result
            if (
                self.frontier_report.base_degree != document.max_total_degree
                or self.frontier_report.maximum_degree != maximum_degree
                or self.frontier_report.max_degree_steps < 1
                or len(self.expansions) > self.frontier_report.max_degree_steps
            ):
                return False
            for expansion in self.expansions:
                if (
                    expansion.base_identification_result.receipt.receipt_digest
                    != cursor_identification.receipt.receipt_digest
                    or expansion.base_document.ground.digest != cursor_document.ground.digest
                    or not expansion.verify(cursor_document)
                ):
                    return False
                cursor_document = expansion.expanded_document
                cursor_identification = expansion.expanded_identification_result
            if (
                self.terminal_document.ground.digest != cursor_document.ground.digest
                or self.terminal_document.data_ground.digest != cursor_document.data_ground.digest
                or self.terminal_identification_result.receipt.receipt_digest
                != cursor_identification.receipt.receipt_digest
                or self.terminal_document.max_total_degree
                != self.frontier_report.terminal_degree
            ):
                return False
            expected_report = _make_report(
                document.max_total_degree,
                maximum_degree,
                cursor_document.max_total_degree,
                self.frontier_report.max_degree_steps,
                self.expansions,
            )
            if expected_report != self.frontier_report:
                return False
            if (
                cursor_document.max_total_degree < maximum_degree
                and len(self.expansions) != self.frontier_report.max_degree_steps
            ):
                return False
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False

        request = _frontier_request(document, self.base_identification_result, self.frontier_report)
        payload = _frontier_payload(
            document,
            self.base_identification_result,
            cursor_document,
            cursor_identification,
            self.frontier_report,
        )
        expected_representation = RepresentationRef.from_payload(
            "structural-vision.polynomial-hypothesis-frontier",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "base_ground": document.ground.ref.to_dict(),
                "terminal_ground": cursor_document.ground.ref.to_dict(),
                "base_identification_receipt_digest": (
                    self.base_identification_result.receipt.receipt_digest
                ),
                "terminal_identification_receipt_digest": (
                    cursor_identification.receipt.receipt_digest
                ),
                "frontier_digest": canonical_digest(
                    "structural-vision.polynomial-hypothesis-frontier-report.v1",
                    self.frontier_report.to_dict(),
                ),
            },
        )
        work = sum(item.receipt.resources.compute_ops for item in self.expansions)
        verification_work = sum(
            item.receipt.resources.verification_ops for item in self.expansions
        )
        bytes_read = sum(item.receipt.resources.bytes_read for item in self.expansions)
        memory_estimate = len(canonical_bytes(payload))
        minimum_latency = sum(
            item.receipt.resources.latency_ns for item in self.expansions
        )
        expected_status = (
            EpistemicStatus.EXACT
            if self.frontier_report.complete and cursor_identification.unique
            else EpistemicStatus.INDETERMINATE
        )
        return (
            self.representation.digest == expected_representation.digest
            and self.receipt.representation.digest == expected_representation.digest
            and thaw_json(self.intention.observation) == request
            and self.receipt.status is expected_status
            and self.receipt.evidence_scope
            == (
                "source-bound-iterative-adjacent-degree-hypothesis-frontier;"
                "new-nullspace-quotient-directions;"
                "discriminating-transition-proposals;"
                "no-acquisition-executed"
            )
            and self.receipt.output_digest
            == canonical_digest("structural-vision.polynomial-hypothesis-frontier-output.v1", payload)
            and self.receipt.witnesses
            == _frontier_witnesses(
                self.base_identification_result,
                cursor_identification,
                self.frontier_report,
            )
            and thaw_json(self.result_payload) == payload
            and self.receipt.resources.compute_ops == work
            and self.receipt.resources.verification_ops == verification_work
            and self.receipt.resources.bytes_read == bytes_read
            and self.receipt.resources.memory_bytes == memory_estimate
            and self.receipt.resources.latency_ns >= minimum_latency
            and self.receipt.resources.within(self.intention.budget)
            and thaw_json(self.receipt.metadata)
            == {
                "base_degree": document.max_total_degree,
                "maximum_reduced_degree": maximum_degree,
                "terminal_degree": cursor_document.max_total_degree,
                "step_count": len(self.expansions),
                "stop_reason": self.frontier_report.stop_reason,
                "total_added_nullity": self.frontier_report.added_nullity,
                "terminal_nullity": _terminal_nullity(cursor_identification),
                "distinguishing_state_count": len(
                    set(self.frontier_report.distinguishing_states)
                ),
                "all_step_insights_complete": all(
                    item.insight_complete for item in self.frontier_report.steps
                ),
                "memory_estimate_bytes": memory_estimate,
                "memory_estimate_semantics": (
                    "deterministic-serialized-artifact-size-proxy-not-process-rss"
                ),
                "actual_acquisition_performed": False,
            }
            and self.receipt.realizer.numerical_semantics
            == "exact-finite-field-polynomial-hypothesis-frontier"
            and self.receipt.verify()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "structural-vision.polynomial-hypothesis-frontier-ground-result.v1",
            "source": self.receipt.source.to_dict(),
            "representation": self.representation.to_dict(),
            "base_ground": self.base_document.ground.ref.to_dict(),
            "terminal_ground": self.terminal_document.ground.ref.to_dict(),
            "base_identification": self.base_identification_result.to_dict(),
            "terminal_identification": self.terminal_identification_result.to_dict(),
            "expansions": [item.to_dict() for item in self.expansions],
            "frontier_report": self.frontier_report.to_dict(),
            "receipt": self.receipt.to_dict(),
            "result_payload": thaw_json(self.result_payload),
        }


class PolynomialHypothesisFrontierEngine:
    """Traverse every adjacent degree up to a budgeted reduced-degree frontier.

    Each edge is produced by PolynomialHypothesisExpansionEngine and retains its
    own source-bound identification, quotient witnesses, and acquisition insight
    receipt. The aggregate result binds the entire parent chain to the original
    SourceRef. No proposed acquisition is executed.
    """

    def __init__(
        self,
        *,
        max_degree_steps: int = 32,
        max_carrier_states: int = 4096,
        max_candidates: int = 16_384,
        max_work_units: int = 50_000_000,
    ) -> None:
        if type(max_degree_steps) is not int or max_degree_steps < 1:
            raise ValueError("max_degree_steps must be a positive exact integer")
        self.max_degree_steps = max_degree_steps
        self.expansion_engine = PolynomialHypothesisExpansionEngine(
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
    ) -> PolynomialHypothesisFrontierGroundResult:
        if not isinstance(document, PolynomialTraceGroundDocument):
            raise PolynomialHypothesisFrontierRefused(
                "frontier traversal requires a PolynomialTraceGroundDocument"
            )
        if (
            not isinstance(base_identification, PolynomialTraceIdentificationResult)
            or not base_identification.verify(document)
        ):
            raise PolynomialHypothesisFrontierRefused(
                "base identification does not verify against the source Ground"
            )
        maximum_degree = document.state_dimension * (document.prime - 1)
        if document.max_total_degree > maximum_degree:
            raise PolynomialHypothesisFrontierRefused(
                "base degree exceeds the maximum reduced-polynomial degree"
            )
        started = time.perf_counter_ns()
        cursor_document = document
        cursor_identification = base_identification
        expansions: list[PolynomialHypothesisExpansionGroundResult] = []
        try:
            while (
                cursor_document.max_total_degree < maximum_degree
                and len(expansions) < self.max_degree_steps
            ):
                expansion = self.expansion_engine.analyze(
                    cursor_document,
                    cursor_identification,
                    options,
                    acquisition_costs=acquisition_costs,
                    default_cost=default_cost,
                    budget=budget,
                )
                expansions.append(expansion)
                cursor_document = expansion.expanded_document
                cursor_identification = expansion.expanded_identification_result
        except (TypeError, ValueError, RuntimeError, ZeroDivisionError) as error:
            raise PolynomialHypothesisFrontierRefused(
                f"hypothesis frontier traversal refused: {error}"
            ) from error

        report = _make_report(
            document.max_total_degree,
            maximum_degree,
            cursor_document.max_total_degree,
            self.max_degree_steps,
            expansions,
        )
        request = _frontier_request(document, base_identification, report)
        payload = _frontier_payload(
            document, base_identification, cursor_document, cursor_identification, report
        )
        representation = RepresentationRef.from_payload(
            "structural-vision.polynomial-hypothesis-frontier",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "base_ground": document.ground.ref.to_dict(),
                "terminal_ground": cursor_document.ground.ref.to_dict(),
                "base_identification_receipt_digest": base_identification.receipt.receipt_digest,
                "terminal_identification_receipt_digest": cursor_identification.receipt.receipt_digest,
                "frontier_digest": canonical_digest(
                    "structural-vision.polynomial-hypothesis-frontier-report.v1",
                    report.to_dict(),
                ),
            },
        )
        work = sum(item.receipt.resources.compute_ops for item in expansions)
        verification_work = sum(
            item.receipt.resources.verification_ops for item in expansions
        )
        bytes_read = sum(item.receipt.resources.bytes_read for item in expansions)
        memory_estimate = len(canonical_bytes(payload))
        default_budget = ResourceVector(
            latency_ns=120_000_000_000 * self.max_degree_steps,
            compute_ops=50_000_000 * self.max_degree_steps,
            memory_bytes=64 * 1024 * 1024,
            bytes_read=MAX_WINDOW * self.max_degree_steps,
            verification_ops=50_000_000 * self.max_degree_steps,
        )
        budget_value = budget or default_budget
        resources = ResourceVector(
            latency_ns=time.perf_counter_ns() - started,
            compute_ops=work,
            verification_ops=verification_work,
            memory_bytes=memory_estimate,
            bytes_read=bytes_read,
        )
        if not resources.within(budget_value):
            raise PolynomialHypothesisFrontierRefused(
                "hypothesis frontier traversal exceeded its aggregate resource budget"
            )
        authority = (
            "verify-parent-polynomial-trace-identification",
            "traverse-adjacent-reduced-polynomial-degree-classes",
            "compute-each-new-nullspace-quotient",
            "retain-distinguishing-inputs-and-acquisition-insights",
            "bind-the-complete-parent-chain-to-the-source",
        )
        intention = ObserverIntention(
            ground=document.ground.ref,
            subject=document.data_ground.source,
            task="analyze-polynomial-hypothesis-frontier",
            observation=request,
            coordinate_domain=f"GF({document.prime})^{document.state_dimension}",
            projection=("complete-transition-law",),
            action_alphabet=document.action_names,
            horizon=None,
            budget=budget_value,
            authority_requirements=authority,
        )
        realizer = RealizerSpec(
            "structural-vision.python-polynomial-hypothesis-frontier",
            "1",
            (
                "iterative-adjacent-degree-expansion",
                "source-bound-identification-parent-chain",
                "nullspace-quotient-direction-accounting",
                "distinguishing-input-proposals",
                "nested-weighted-acquisition-insight-receipts",
            ),
            numerical_semantics="exact-finite-field-polynomial-hypothesis-frontier",
            evidence_tier="local",
        )
        status = (
            EpistemicStatus.EXACT
            if report.complete and cursor_identification.unique
            else EpistemicStatus.INDETERMINATE
        )
        receipt = ObservationReceipt(
            source=document.data_ground.source,
            representation=representation,
            ground=document.ground.ref,
            intention=intention,
            realizer=realizer,
            status=status,
            output_digest=canonical_digest(
                "structural-vision.polynomial-hypothesis-frontier-output.v1", payload
            ),
            evidence_scope=(
                "source-bound-iterative-adjacent-degree-hypothesis-frontier;"
                "new-nullspace-quotient-directions;"
                "discriminating-transition-proposals;"
                "no-acquisition-executed"
            ),
            witnesses=_frontier_witnesses(
                base_identification, cursor_identification, report
            ),
            resources=resources,
            metadata={
                "base_degree": document.max_total_degree,
                "maximum_reduced_degree": maximum_degree,
                "terminal_degree": cursor_document.max_total_degree,
                "step_count": len(expansions),
                "stop_reason": report.stop_reason,
                "total_added_nullity": report.added_nullity,
                "terminal_nullity": _terminal_nullity(cursor_identification),
                "distinguishing_state_count": len(set(report.distinguishing_states)),
                "all_step_insights_complete": all(
                    item.insight_complete for item in report.steps
                ),
                "memory_estimate_bytes": memory_estimate,
                "memory_estimate_semantics": (
                    "deterministic-serialized-artifact-size-proxy-not-process-rss"
                ),
                "actual_acquisition_performed": False,
            },
        )
        result = PolynomialHypothesisFrontierGroundResult(
            source_observation=document.source_observation,
            base_document=document,
            base_identification_result=base_identification,
            terminal_document=cursor_document,
            terminal_identification_result=cursor_identification,
            expansions=tuple(expansions),
            frontier_report=report,
            intention=intention,
            representation=representation,
            receipt=receipt,
            result_payload=payload,
        )
        if not result.verify(document):
            raise RuntimeError("polynomial hypothesis frontier failed source-bound replay")
        return result


__all__ = [
    "POLYNOMIAL_HYPOTHESIS_FRONTIER_SCHEMA",
    "PolynomialHypothesisFrontierRefused",
    "PolynomialHypothesisFrontierStep",
    "PolynomialHypothesisFrontierReport",
    "PolynomialHypothesisFrontierGroundResult",
    "PolynomialHypothesisFrontierEngine",
]

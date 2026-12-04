"""Source-bound receipts for polynomial acquisition-insight reports."""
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
from .polynomial_insight_engine import (
    PolynomialAcquisitionInsightReport, PolynomialInsightEngine,
)
from .polynomial_trace_ground import (
    PolynomialTraceGroundDocument, PolynomialTraceIdentificationResult,
)


class PolynomialInsightGroundRefused(ValueError):
    """A polynomial insight report cannot be bound to the supplied source Ground."""


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _request(document, identification, report) -> dict[str, Any]:
    return {
        "kind": "source-bound-polynomial-acquisition-insight",
        "parent_identification_receipt_digest": identification.receipt.receipt_digest,
        "parent_identification_representation_digest": identification.representation.digest,
        "prime": document.prime,
        "state_dimension": document.state_dimension,
        "base_total_degree": document.max_total_degree,
        "action_names": list(document.action_names),
        "candidate_generation": report.candidate_generation,
        "candidate_options": [option.to_dict() for option in report.options],
        "selected_names": list(report.selected_names),
        "complete": report.complete,
        "total_cost": _fraction_text(report.total_cost),
        "algorithm": "exact-weighted-direct-sum-linear-matroid-greedy",
        "optimality_scope": (
            "minimum-cost-basis-within-the-enumerated-finite-carrier"
            if report.candidate_generation == "full-finite-carrier-enumeration"
            else "minimum-cost-basis-within-caller-declared-candidates"
        ),
        "insight_report_digest": canonical_digest(
            "structural-vision.polynomial-acquisition-insight.v1", report.to_dict()
        ),
        "actual_acquisition_performed": False,
    }


def _payload(document, identification, report) -> dict[str, Any]:
    return {
        "schema": "structural-vision.polynomial-acquisition-insight-ground.v1",
        "source_ref_digest": document.data_ground.source.digest,
        "data_ground_digest": document.data_ground.digest,
        "ground_ref": document.ground.ref.to_dict(),
        "parent_identification_receipt_digest": identification.receipt.receipt_digest,
        "insight_report": report.to_dict(),
        "actual_acquisition_performed": False,
        "claim_boundary": (
            "exact-insight-and-optimality-are-relative-to-the-declared-polynomial-"
            "hypothesis-class-and-declared-candidate-set; no measurement was executed"
        ),
    }


def _work_estimate(report: PolynomialAcquisitionInsightReport) -> int:
    evaluation_work = 0
    for action in report.identification.action_fits:
        if not action.coordinates:
            continue
        basis = action.coordinates[0].nullspace_basis
        evaluation_work += (
            sum(max(1, len(polynomial.terms)) for polynomial in basis)
            * max(1, report.identification.state_dimension)
            * sum(1 for option in report.options if option.action == action.action_name)
        )
    return report.linear_report.work_units + evaluation_work


def _memory_estimate(report: PolynomialAcquisitionInsightReport) -> int:
    return len(canonical_bytes(report.to_dict()))


def _witnesses(report: PolynomialAcquisitionInsightReport) -> tuple[str, ...]:
    values = [
        canonical_digest(
            "structural-vision.polynomial-acquisition-insight-report.v1",
            report.to_dict(),
        ),
        canonical_digest(
            "structural-vision.polynomial-linear-acquisition-certificate.v1",
            report.linear_report.to_dict(),
        ),
    ]
    values.extend(
        canonical_digest(
            "structural-vision.polynomial-insight-residual-mode.v1",
            mode.to_dict(),
        )
        for mode in report.residual_modes
    )
    return tuple(values)


def _replay_report(report, identification):
    engine = PolynomialInsightEngine(
        max_carrier_states=report.max_carrier_states,
        max_candidates=report.max_candidates,
        max_work_units=report.max_work_units,
    )
    if report.candidate_generation == "full-finite-carrier-enumeration":
        costs = {
            (option.action, option.state): option.cost
            for option in report.options
        }
        return engine.analyze(
            identification, acquisition_costs=costs, default_cost=0
        )
    return engine.analyze(identification, report.options)


@dataclass(frozen=True, slots=True)
class PolynomialAcquisitionInsightGroundResult:
    """A replayable insight report bound to its trace source and parent identification."""

    source_observation: Any
    document_ground: PolynomialTraceGroundDocument
    identification_result: PolynomialTraceIdentificationResult
    insight_report: PolynomialAcquisitionInsightReport
    intention: ObserverIntention
    representation: RepresentationRef
    receipt: ObservationReceipt
    result_payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "result_payload", freeze_mapping(self.result_payload, "result_payload"))

    @property
    def complete(self) -> bool:
        return self.insight_report.complete

    @property
    def selected_options(self) -> tuple[PolynomialAcquisitionOption, ...]:
        return self.insight_report.selected_options

    def verify(self, document: PolynomialTraceGroundDocument) -> bool:
        """Verify parent source evidence, insight replay, and receipt identities."""
        if not isinstance(document, PolynomialTraceGroundDocument):
            return False
        if (
            not self.identification_result.verify(document)
            or document.data_ground.digest != self.document_ground.data_ground.digest
            or document.data_ground.source.digest != self.receipt.source.digest
            or document.lens_view.digest != self.document_ground.lens_view.digest
            or document.source_observation != self.source_observation
            or document.ground.ref.digest != self.receipt.ground.digest
            or self.intention.task != "discover-polynomial-acquisition-insights"
            or self.intention.ground.digest != document.ground.ref.digest
            or self.intention.subject.digest != document.data_ground.source.digest
            or self.intention.coordinate_domain != f"GF({document.prime})^{document.state_dimension}"
            or self.intention.projection != ("complete-transition-law",)
            or self.intention.action_alphabet != document.action_names
            or self.intention.horizon is not None
            or self.intention.authority_requirements != (
                "read-source-bound-polynomial-identification",
                "replay-exact-candidate-response-rows",
                "select-minimum-cost-independent-acquisitions",
                "preserve-unresolved-polynomial-modes",
            )
            or self.receipt.source.digest != document.data_ground.source.digest
            or self.receipt.ground.digest != document.ground.ref.digest
            or not self.receipt.resources.within(self.intention.budget)
            or self.receipt.intention.digest != self.intention.digest
        ):
            return False
        try:
            replay = _replay_report(
                self.insight_report, self.identification_result.identification
            )
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        if replay != self.insight_report or not replay.verify():
            return False
        request = _request(document, self.identification_result, replay)
        payload = _payload(document, self.identification_result, replay)
        expected_representation = RepresentationRef.from_payload(
            "structural-vision.polynomial-acquisition-insight",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "lens": document.lens_view.contract.to_dict(),
                "parent_identification_receipt_digest": self.identification_result.receipt.receipt_digest,
                "insight_digest": request["insight_report_digest"],
            },
        )
        memory_estimate = _memory_estimate(replay)
        work = _work_estimate(replay)
        expected_metadata = {
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "max_total_degree": document.max_total_degree,
            "candidate_generation": replay.candidate_generation,
            "candidate_count": replay.candidate_count,
            "selected_count": len(replay.selected_names),
            "selected_names": list(replay.selected_names),
            "remaining_mode_count": len(replay.residual_modes),
            "total_declared_cost": _fraction_text(replay.total_cost),
            "work_units": work,
            "memory_estimate_bytes": memory_estimate,
            "memory_estimate_semantics": "deterministic-serialized-artifact-size-proxy-not-process-rss",
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": ["latency_ns", "compute_ops", "verification_ops", "memory_bytes", "bytes_read"],
            "actual_acquisition_performed": False,
        }
        expected_status = EpistemicStatus.EXACT if replay.complete else EpistemicStatus.INDETERMINATE
        return (
            self.representation.digest == expected_representation.digest
            and self.receipt.representation.digest == expected_representation.digest
            and thaw_json(self.intention.observation) == request
            and self.receipt.status is expected_status
            and self.receipt.evidence_scope == "source-bound-polynomial-identification;exact-weighted-acquisition-insight;no-acquisition-executed"
            and self.receipt.output_digest == canonical_digest(
                "structural-vision.polynomial-acquisition-insight-ground-output.v1", payload
            )
            and self.receipt.witnesses == _witnesses(replay)
            and thaw_json(self.result_payload) == payload
            and thaw_json(self.receipt.metadata) == expected_metadata
            and self.receipt.resources.compute_ops == work
            and self.receipt.resources.verification_ops == work
            and self.receipt.resources.memory_bytes == memory_estimate
            and self.receipt.resources.bytes_read == len(document.data_ground.data)
            and self.receipt.realizer.numerical_semantics == "exact-finite-field-and-rational-cost"
            and {
                "exact-weighted-linear-matroid-selection",
                "polynomial-nullspace-response-analysis",
                "shared-action-state-transition-acquisition",
                "independent-insight-report-replay",
            }.issubset(set(self.receipt.realizer.capabilities))
            and self.receipt.verify()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "structural-vision.polynomial-acquisition-insight-ground-result.v1",
            "source": self.receipt.source.to_dict(),
            "representation": self.representation.to_dict(),
            "ground": self.receipt.ground.to_dict(),
            "intention": self.intention.to_dict(),
            "insight_report": self.insight_report.to_dict(),
            "receipt": self.receipt.to_dict(),
            "result_payload": thaw_json(self.result_payload),
        }


def bind_polynomial_acquisition_insights(
    document: PolynomialTraceGroundDocument,
    identification: PolynomialTraceIdentificationResult,
    insight_report: PolynomialAcquisitionInsightReport,
    *,
    budget: ResourceVector | None = None,
    realizer: RealizerSpec | None = None,
) -> PolynomialAcquisitionInsightGroundResult:
    """Bind a previously computed and replayable insight report to a trace Ground."""
    if not isinstance(document, PolynomialTraceGroundDocument):
        raise PolynomialInsightGroundRefused("binding requires a PolynomialTraceGroundDocument")
    if not isinstance(identification, PolynomialTraceIdentificationResult):
        raise PolynomialInsightGroundRefused("binding requires a source-bound identification result")
    if not identification.verify(document):
        raise PolynomialInsightGroundRefused("parent identification does not verify against the source Ground")
    if not isinstance(insight_report, PolynomialAcquisitionInsightReport) or not insight_report.verify(identification.identification):
        raise PolynomialInsightGroundRefused("insight report does not replay against the parent identification")
    request = _request(document, identification, insight_report)
    payload = _payload(document, identification, insight_report)
    representation = RepresentationRef.from_payload(
        "structural-vision.polynomial-acquisition-insight",
        "1",
        {
            "source": document.data_ground.source.to_dict(),
            "lens": document.lens_view.contract.to_dict(),
            "parent_identification_receipt_digest": identification.receipt.receipt_digest,
            "insight_digest": request["insight_report_digest"],
        },
    )
    memory_estimate = _memory_estimate(insight_report)
    work = _work_estimate(insight_report)
    budget_value = budget or ResourceVector(
        latency_ns=120_000_000_000, compute_ops=50_000_000,
        memory_bytes=64 * 1024 * 1024, bytes_read=MAX_WINDOW,
        verification_ops=50_000_000,
    )
    if not isinstance(budget_value, ResourceVector):
        raise PolynomialInsightGroundRefused("budget must be a ResourceVector")
    started = time.perf_counter_ns()
    resources = ResourceVector(
        latency_ns=time.perf_counter_ns() - started,
        compute_ops=work, verification_ops=work,
        memory_bytes=memory_estimate, bytes_read=len(document.data_ground.data),
    )
    if not resources.within(budget_value):
        raise PolynomialInsightGroundRefused("insight report exceeded its declared resource budget")
    authority = (
        "read-source-bound-polynomial-identification",
        "replay-exact-candidate-response-rows",
        "select-minimum-cost-independent-acquisitions",
        "preserve-unresolved-polynomial-modes",
    )
    intention = ObserverIntention(
        ground=document.ground.ref,
        subject=document.data_ground.source,
        task="discover-polynomial-acquisition-insights",
        observation=request,
        coordinate_domain=f"GF({document.prime})^{document.state_dimension}",
        projection=("complete-transition-law",),
        action_alphabet=document.action_names,
        horizon=None,
        budget=budget_value,
        authority_requirements=authority,
    )
    capabilities = (
        "exact-weighted-linear-matroid-selection",
        "polynomial-nullspace-response-analysis",
        "shared-action-state-transition-acquisition",
        "independent-insight-report-replay",
    )
    realizer_value = realizer or RealizerSpec(
        "structural-vision.python-polynomial-insight-engine", "1", capabilities,
        numerical_semantics="exact-finite-field-and-rational-cost", evidence_tier="local",
    )
    if (
        realizer_value.numerical_semantics != "exact-finite-field-and-rational-cost"
        or not set(capabilities).issubset(set(realizer_value.capabilities))
    ):
        raise PolynomialInsightGroundRefused("realizer omits exact polynomial-insight capabilities")
    status = EpistemicStatus.EXACT if insight_report.complete else EpistemicStatus.INDETERMINATE
    receipt = ObservationReceipt(
        source=document.data_ground.source,
        representation=representation,
        ground=document.ground.ref,
        intention=intention,
        realizer=realizer_value,
        status=status,
        output_digest=canonical_digest("structural-vision.polynomial-acquisition-insight-ground-output.v1", payload),
        evidence_scope="source-bound-polynomial-identification;exact-weighted-acquisition-insight;no-acquisition-executed",
        witnesses=_witnesses(insight_report),
        resources=resources,
        metadata={
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "max_total_degree": document.max_total_degree,
            "candidate_generation": insight_report.candidate_generation,
            "candidate_count": insight_report.candidate_count,
            "selected_count": len(insight_report.selected_names),
            "selected_names": list(insight_report.selected_names),
            "remaining_mode_count": len(insight_report.residual_modes),
            "total_declared_cost": _fraction_text(insight_report.total_cost),
            "work_units": work,
            "memory_estimate_bytes": memory_estimate,
            "memory_estimate_semantics": "deterministic-serialized-artifact-size-proxy-not-process-rss",
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": ["latency_ns", "compute_ops", "verification_ops", "memory_bytes", "bytes_read"],
            "actual_acquisition_performed": False,
        },
    )
    result = PolynomialAcquisitionInsightGroundResult(
        document.source_observation, document, identification, insight_report,
        intention, representation, receipt, payload,
    )
    if not result.verify(document):
        raise RuntimeError("source-bound polynomial insight report failed receipt replay")
    return result


__all__ = [
    "PolynomialInsightGroundRefused",
    "PolynomialAcquisitionInsightGroundResult",
    "bind_polynomial_acquisition_insights",
]

"""Source-bound receipts for shared polynomial transition acquisition plans."""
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
from .polynomial_acquisition import (
    PolynomialAcquisitionOption, PolynomialAcquisitionSelection,
    minimum_cost_polynomial_acquisitions,
)
from .polynomial_trace_ground import (
    PolynomialTraceGroundDocument, PolynomialTraceIdentificationResult,
)


class PolynomialAcquisitionPlanRefused(ValueError):
    """A source-grounded polynomial acquisition request is invalid or over budget."""


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _intention_observation(document, identification, selection) -> dict[str, Any]:
    return {
        "kind": "minimum-cost-shared-polynomial-transition-acquisition",
        "identification_receipt_digest": identification.receipt.receipt_digest,
        "identification_representation_digest": identification.representation.digest,
        "prime": document.prime,
        "state_dimension": document.state_dimension,
        "action_names": list(document.action_names),
        "candidate_options": [option.to_dict() for option in selection.options],
        "max_cost": None if selection.max_cost is None else _fraction_text(selection.max_cost),
        "objective": "minimum-total-declared-action-state-acquisition-cost",
        "tie_break": "lexicographic-acquisition-option-name-tuple",
        "search": "exhaustive-bounded-subset-enumeration",
        "rank_requirement": "full-coefficient-nullspace-rank-for-every-action",
        "sharing_semantics": "one-action-state-transition-returns-all-output-coordinates",
        "optimality_scope": "declared-candidate-action-state-set-only",
    }


def _plan_payload(document, identification, selection) -> dict[str, Any]:
    return {
        "schema": "structural-vision.polynomial-shared-acquisition-plan.v1",
        "source_ref_digest": document.data_ground.source.digest,
        "trace_ground_ref": document.ground.ref.to_dict(),
        "identification_receipt_digest": identification.receipt.receipt_digest,
        "selection": selection.to_dict(),
        "selected_acquisition_count": len(selection.selected_names),
        "total_declared_acquisition_cost": _fraction_text(selection.total_cost),
        "search_method": "exhaustive-bounded-subset-enumeration",
        "search_is_heuristic": False,
        "optimality_scope": "declared-candidate-action-state-set-only",
        "actual_acquisition_performed": False,
    }


def _plan_witnesses(selection: PolynomialAcquisitionSelection) -> tuple[str, ...]:
    trace = [evaluation.to_dict() for evaluation in selection.evaluations]
    return (
        canonical_digest("structural-vision.polynomial-acquisition-optimality-trace.v1", trace),
        canonical_digest(
            "structural-vision.polynomial-acquisition-selected-rank-proof.v1",
            selection.selected_evaluation.to_dict(),
        ),
    )


def _memory_estimate(selection: PolynomialAcquisitionSelection) -> int:
    return len(canonical_bytes(selection.to_dict()))


@dataclass(frozen=True, slots=True)
class PolynomialAcquisitionPlanResult:
    """A source-bound exact minimum-cost plan; it does not claim execution."""

    source_observation: Any
    document_ground: PolynomialTraceGroundDocument
    identification_result: PolynomialTraceIdentificationResult
    intention: ObserverIntention
    representation: RepresentationRef
    selection: PolynomialAcquisitionSelection
    receipt: ObservationReceipt
    result_payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "result_payload", freeze_mapping(self.result_payload, "result_payload"))

    @property
    def selected_names(self) -> tuple[str, ...]:
        return self.selection.selected_names

    @property
    def selected_acquisitions(self) -> tuple[PolynomialAcquisitionOption, ...]:
        return self.selection.selected_options

    @property
    def total_cost(self) -> Fraction:
        return self.selection.total_cost

    @property
    def recovery_complete(self) -> bool:
        return self.selection.recovery_complete

    def verify(self, document: PolynomialTraceGroundDocument) -> bool:
        """Replay source identification, every candidate subset, and receipt identities."""
        if not isinstance(document, PolynomialTraceGroundDocument):
            return False
        if (
            not self.identification_result.verify(document)
            or document.data_ground.source.digest != self.receipt.source.digest
            or document.data_ground.digest != self.document_ground.data_ground.digest
            or document.data_ground.source.digest != self.document_ground.data_ground.source.digest
            or document.lens_view.digest != self.document_ground.lens_view.digest
            or document.source_observation != self.source_observation
            or document.ground.ref.digest != self.receipt.ground.digest
            or document.ground.ref.digest != self.intention.ground.digest
            or document.data_ground.source.digest != self.intention.subject.digest
            or self.intention.task != "plan-minimum-cost-polynomial-acquisitions"
            or self.intention.coordinate_domain != f"GF({document.prime})^{document.state_dimension}"
            or self.intention.projection != ("complete-transition-law",)
            or self.intention.action_alphabet != document.action_names
            or self.intention.horizon is not None
            or self.intention.authority_requirements != (
                "read-source-trace",
                "enumerate-candidate-action-state-acquisitions",
                "minimize-declared-acquisition-cost",
                "complete-all-output-coordinate-coefficient-ranks",
            )
            or thaw_json(self.intention.observation)
            != _intention_observation(document, self.identification_result, self.selection)
            or self.receipt.intention.digest != self.intention.digest
            or self.receipt.status is not EpistemicStatus.EXACT
            or self.receipt.realizer.numerical_semantics != "exact-finite-field-and-rational-cost"
            or not {
                "exhaustive-polynomial-acquisition-subset-search",
                "shared-action-state-transition-acquisition",
                "exact-prime-field-nullspace-rank",
                "independent-acquisition-optimality-replay",
            }.issubset(set(self.receipt.realizer.capabilities))
            or not self.receipt.resources.within(self.intention.budget)
        ):
            return False
        try:
            replay = minimum_cost_polynomial_acquisitions(
                self.identification_result.identification,
                self.selection.options,
                max_cost=self.selection.max_cost,
            )
        except (TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        if replay != self.selection:
            return False

        payload = _plan_payload(document, self.identification_result, replay)
        expected_representation = RepresentationRef.from_payload(
            "structural-vision.polynomial-minimum-cost-shared-acquisition",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "lens": document.lens_view.contract.to_dict(),
                "identification_receipt_digest": self.identification_result.receipt.receipt_digest,
                "plan_digest": canonical_digest(
                    "structural-vision.polynomial-shared-acquisition-plan.v1",
                    replay.to_dict(),
                ),
            },
        )
        memory_estimate = _memory_estimate(replay)
        expected_metadata = {
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "action_count": len(document.action_names),
            "candidate_acquisition_count": len(replay.options),
            "selected_acquisition_count": len(replay.selected_names),
            "selected_acquisition_names": list(replay.selected_names),
            "total_declared_acquisition_cost": _fraction_text(replay.total_cost),
            "searched_subsets": replay.searched_subsets,
            "search_work_units": replay.search_work_units,
            "output_coordinates_per_transition": document.state_dimension,
            "selected_action_ranks": [item.to_dict() for item in replay.selected_evaluation.action_ranks],
            "memory_estimate_bytes": memory_estimate,
            "memory_estimate_semantics": "deterministic-serialized-artifact-size-proxy-not-process-rss",
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": [
                "latency_ns", "compute_ops", "verification_ops", "memory_bytes", "bytes_read"
            ],
            "actual_acquisition_performed": False,
            "optimality_scope": "declared-candidate-action-state-set-only",
        }
        return (
            thaw_json(self.result_payload) == payload
            and self.representation.digest == expected_representation.digest
            and self.receipt.representation.digest == expected_representation.digest
            and self.receipt.output_digest == canonical_digest(
                "structural-vision.polynomial-shared-acquisition-output.v1", payload
            )
            and self.receipt.evidence_scope == (
                "source-bound-polynomial-trace-identification;"
                "exhaustive-candidate-action-state-subset-search;"
                "all-output-coordinate-ranks-complete;"
                "minimum-declared-cost-within-candidate-set"
            )
            and self.receipt.witnesses == _plan_witnesses(replay)
            and thaw_json(self.receipt.metadata) == expected_metadata
            and self.receipt.resources.compute_ops == replay.search_work_units
            and self.receipt.resources.verification_ops == replay.search_work_units
            and self.receipt.resources.memory_bytes == memory_estimate
            and self.receipt.resources.bytes_read == len(document.data_ground.data)
            and self.receipt.verify()
        )

    def reconcile_observations(
        self,
        document: PolynomialTraceGroundDocument,
        measured_samples: Sequence[Any],
        **kwargs: Any,
    ):
        """Append caller-supplied returned transitions and rerun identification."""
        from .polynomial_acquisition_reconciliation import (
            reconcile_polynomial_trace_acquisitions,
        )

        return reconcile_polynomial_trace_acquisitions(
            document, self, measured_samples, **kwargs
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "structural-vision.polynomial-shared-acquisition-plan-result.v1",
            "source": self.receipt.source.to_dict(),
            "representation": self.representation.to_dict(),
            "ground": self.receipt.ground.to_dict(),
            "intention": self.intention.to_dict(),
            "selection": self.selection.to_dict(),
            "receipt": self.receipt.to_dict(),
            "result_payload": thaw_json(self.result_payload),
        }


def plan_polynomial_trace_acquisitions(
    document: PolynomialTraceGroundDocument,
    identification: PolynomialTraceIdentificationResult,
    options: Sequence[PolynomialAcquisitionOption] | None = None,
    *,
    acquisition_costs: Mapping[tuple[str, tuple[int, ...]], object] | None = None,
    default_cost: Fraction | int | str = 1,
    max_cost: Fraction | int | str | None = None,
    budget: ResourceVector | None = None,
    realizer: RealizerSpec | None = None,
    intention: ObserverIntention | None = None,
) -> PolynomialAcquisitionPlanResult | None:
    """Create a source-bound shared action/state plan without executing measurements."""
    if not isinstance(document, PolynomialTraceGroundDocument):
        raise PolynomialAcquisitionPlanRefused("planning requires a PolynomialTraceGroundDocument")
    if not isinstance(identification, PolynomialTraceIdentificationResult):
        raise PolynomialAcquisitionPlanRefused("planning requires a PolynomialTraceIdentificationResult")
    if not identification.verify(document):
        raise PolynomialAcquisitionPlanRefused("identification result does not verify against the supplied source Ground")

    try:
        selection = minimum_cost_polynomial_acquisitions(
            identification.identification,
            options,
            acquisition_costs=acquisition_costs,
            default_cost=default_cost,
            max_cost=max_cost,
        )
    except (TypeError, ValueError, RuntimeError, ZeroDivisionError) as error:
        raise PolynomialAcquisitionPlanRefused(f"polynomial acquisition selection refused: {error}") from error
    if selection is None:
        return None

    default_budget = ResourceVector(
        latency_ns=120_000_000_000,
        compute_ops=50_000_000,
        memory_bytes=64 * 1024 * 1024,
        bytes_read=MAX_WINDOW,
        verification_ops=50_000_000,
    )
    if intention is not None:
        if not isinstance(intention, ObserverIntention):
            raise PolynomialAcquisitionPlanRefused("intention must be an ObserverIntention")
        if budget is not None and budget.digest != intention.budget.digest:
            raise PolynomialAcquisitionPlanRefused("explicit budget differs from supplied intention budget")
        budget_value = intention.budget
    else:
        budget_value = budget or default_budget

    started = time.perf_counter_ns()
    payload = _plan_payload(document, identification, selection)
    memory_estimate = _memory_estimate(selection)
    resources = ResourceVector(
        latency_ns=time.perf_counter_ns() - started,
        compute_ops=selection.search_work_units,
        memory_bytes=memory_estimate,
        bytes_read=len(document.data_ground.data),
        verification_ops=selection.search_work_units,
    )
    if not resources.within(budget_value):
        raise PolynomialAcquisitionPlanRefused("polynomial acquisition plan exceeded its declared resource budget")

    request = _intention_observation(document, identification, selection)
    authority = (
        "read-source-trace",
        "enumerate-candidate-action-state-acquisitions",
        "minimize-declared-acquisition-cost",
        "complete-all-output-coordinate-coefficient-ranks",
    )
    if intention is not None and (
        intention.ground.digest != document.ground.ref.digest
        or intention.subject.digest != document.data_ground.source.digest
        or intention.task != "plan-minimum-cost-polynomial-acquisitions"
        or intention.coordinate_domain != f"GF({document.prime})^{document.state_dimension}"
        or intention.projection != ("complete-transition-law",)
        or intention.action_alphabet != document.action_names
        or intention.horizon is not None
        or intention.authority_requirements != authority
        or thaw_json(intention.observation) != request
    ):
        raise PolynomialAcquisitionPlanRefused("ObserverIntention does not match this polynomial acquisition plan")

    intention_value = intention or ObserverIntention(
        ground=document.ground.ref,
        subject=document.data_ground.source,
        task="plan-minimum-cost-polynomial-acquisitions",
        observation=request,
        coordinate_domain=f"GF({document.prime})^{document.state_dimension}",
        projection=("complete-transition-law",),
        action_alphabet=document.action_names,
        horizon=None,
        budget=budget_value,
        authority_requirements=authority,
    )
    representation = RepresentationRef.from_payload(
        "structural-vision.polynomial-minimum-cost-shared-acquisition",
        "1",
        {
            "source": document.data_ground.source.to_dict(),
            "lens": document.lens_view.contract.to_dict(),
            "identification_receipt_digest": identification.receipt.receipt_digest,
            "plan_digest": canonical_digest(
                "structural-vision.polynomial-shared-acquisition-plan.v1",
                selection.to_dict(),
            ),
        },
    )
    capabilities = (
        "exhaustive-polynomial-acquisition-subset-search",
        "shared-action-state-transition-acquisition",
        "exact-prime-field-nullspace-rank",
        "independent-acquisition-optimality-replay",
    )
    if realizer is not None and (
        not set(capabilities).issubset(set(realizer.capabilities))
        or realizer.numerical_semantics != "exact-finite-field-and-rational-cost"
    ):
        raise PolynomialAcquisitionPlanRefused("supplied realizer omits shared polynomial acquisition capabilities")
    realizer_value = realizer or RealizerSpec(
        "structural-vision.python-shared-polynomial-acquisition",
        "1",
        capabilities,
        numerical_semantics="exact-finite-field-and-rational-cost",
        evidence_tier="local",
    )
    receipt = ObservationReceipt(
        source=document.data_ground.source,
        representation=representation,
        ground=document.ground.ref,
        intention=intention_value,
        realizer=realizer_value,
        status=EpistemicStatus.EXACT,
        output_digest=canonical_digest("structural-vision.polynomial-shared-acquisition-output.v1", payload),
        evidence_scope=(
            "source-bound-polynomial-trace-identification;"
            "exhaustive-candidate-action-state-subset-search;"
            "all-output-coordinate-ranks-complete;"
            "minimum-declared-cost-within-candidate-set"
        ),
        witnesses=_plan_witnesses(selection),
        resources=resources,
        metadata={
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "action_count": len(document.action_names),
            "candidate_acquisition_count": len(selection.options),
            "selected_acquisition_count": len(selection.selected_names),
            "selected_acquisition_names": list(selection.selected_names),
            "total_declared_acquisition_cost": _fraction_text(selection.total_cost),
            "searched_subsets": selection.searched_subsets,
            "search_work_units": selection.search_work_units,
            "output_coordinates_per_transition": document.state_dimension,
            "selected_action_ranks": [item.to_dict() for item in selection.selected_evaluation.action_ranks],
            "memory_estimate_bytes": memory_estimate,
            "memory_estimate_semantics": "deterministic-serialized-artifact-size-proxy-not-process-rss",
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": [
                "latency_ns", "compute_ops", "verification_ops", "memory_bytes", "bytes_read"
            ],
            "actual_acquisition_performed": False,
            "optimality_scope": "declared-candidate-action-state-set-only",
        },
    )
    result = PolynomialAcquisitionPlanResult(
        source_observation=document.source_observation,
        document_ground=document,
        identification_result=identification,
        intention=intention_value,
        representation=representation,
        selection=selection,
        receipt=receipt,
        result_payload=payload,
    )
    if not result.verify(document):
        raise RuntimeError("polynomial acquisition plan failed source/optimality replay")
    return result


__all__ = [
    "PolynomialAcquisitionPlanRefused",
    "PolynomialAcquisitionPlanResult",
    "plan_polynomial_trace_acquisitions",
]

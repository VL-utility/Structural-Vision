"""Append-only reconciliation of receiver-supplied polynomial transitions.

This module does not acquire measurements or authenticate hardware. It accepts
transition observations supplied by a caller, checks that they correspond to
the exact action/state requests in a source-bound acquisition plan, appends
them to a new immutable trace Ground, and reruns exact polynomial
identification. Provenance explicitly preserves the unverified-input boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Mapping

from .affine_observer import PrimeField
from .contracts import (
    EpistemicStatus,
    ObserverIntention,
    ObservationReceipt,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    canonical_bytes,
    canonical_digest,
)
from .contracts.canonical import freeze_mapping, thaw_json
from .data_ground import DataGround
from .polynomial_acquisition_ground import PolynomialAcquisitionPlanResult
from .polynomial_identification import PolynomialTransitionSample
from .polynomial_trace_ground import (
    POLYNOMIAL_TRACE_GROUND_SCHEMA,
    PolynomialTraceGroundDocument,
    PolynomialTraceIdentificationResult,
)

POLYNOMIAL_ACQUISITION_RECONCILIATION_SCHEMA = (
    "structural-vision.polynomial-acquisition-reconciliation.v1"
)
_REALIZER_ID = "structural-vision.polynomial-acquisition-reconciler"
_REALIZER_CAPABILITIES = (
    "source-bound-acquisition-plan-validation",
    "exact-prime-field-observation-normalization",
    "append-only-polynomial-trace-reconciliation",
    "deterministic-polynomial-identification-replay",
    "explicit-unverified-observation-provenance",
)
_AUTHORITY_REQUIREMENTS = (
    "verify-parent-polynomial-trace-identification",
    "verify-shared-polynomial-acquisition-plan",
    "validate-returned-action-state-pairs",
    "append-receiver-supplied-transition-observations",
    "rerun-exact-polynomial-trace-identification",
)


class PolynomialAcquisitionReconciliationRefused(ValueError):
    """An observation batch does not satisfy its acquisition plan or budget."""


def _sample_dict(sample: PolynomialTransitionSample) -> dict[str, Any]:
    return {
        "action": sample.action,
        "state": list(sample.state),
        "next_state": list(sample.next_state),
    }


def _normalize_observations(
    document: PolynomialTraceGroundDocument,
    plan: PolynomialAcquisitionPlanResult,
    measured_samples: Sequence[PolynomialTransitionSample],
    *,
    allow_partial: bool,
) -> tuple[PolynomialTransitionSample, ...]:
    if type(allow_partial) is not bool:
        raise PolynomialAcquisitionReconciliationRefused(
            "allow_partial must be a boolean"
        )
    if isinstance(measured_samples, (str, bytes)) or not isinstance(
        measured_samples, Sequence
    ):
        raise PolynomialAcquisitionReconciliationRefused(
            "measured_samples must be a sequence of PolynomialTransitionSample values"
        )
    supplied = tuple(measured_samples)
    if not supplied:
        raise PolynomialAcquisitionReconciliationRefused(
            "at least one returned transition observation is required"
        )
    if not plan.selected_acquisitions:
        raise PolynomialAcquisitionReconciliationRefused(
            "the acquisition plan selected no transitions; no reconciliation is required"
        )

    field = PrimeField(document.prime)
    expected: set[tuple[str, tuple[int, ...]]] = set()
    for option in plan.selected_acquisitions:
        state = tuple(field.coerce(value) for value in option.state)
        expected.add((option.action, state))

    observed: dict[tuple[str, tuple[int, ...]], PolynomialTransitionSample] = {}
    for index, sample in enumerate(supplied):
        if not isinstance(sample, PolynomialTransitionSample):
            raise PolynomialAcquisitionReconciliationRefused(
                f"observation {index} must be a PolynomialTransitionSample"
            )
        if sample.action not in document.action_names:
            raise PolynomialAcquisitionReconciliationRefused(
                f"observation {index} names an undeclared action"
            )
        if (
            len(sample.state) != document.state_dimension
            or len(sample.next_state) != document.state_dimension
        ):
            raise PolynomialAcquisitionReconciliationRefused(
                f"observation {index} state vectors must match state_dimension"
            )
        try:
            state = tuple(field.coerce(value) for value in sample.state)
            next_state = tuple(field.coerce(value) for value in sample.next_state)
        except (TypeError, ValueError, ZeroDivisionError) as error:
            raise PolynomialAcquisitionReconciliationRefused(
                f"observation {index} contains an invalid exact prime-field scalar: {error}"
            ) from error

        key = (sample.action, state)
        if key in observed:
            raise PolynomialAcquisitionReconciliationRefused(
                f"duplicate returned action/state transition {key!r}"
            )
        if key not in expected:
            raise PolynomialAcquisitionReconciliationRefused(
                f"returned action/state transition {key!r} was not selected by the plan"
            )
        observed[key] = PolynomialTransitionSample(sample.action, state, next_state)

    missing = expected - set(observed)
    if missing and not allow_partial:
        raise PolynomialAcquisitionReconciliationRefused(
            f"observation batch is incomplete; {len(missing)} selected acquisition(s) are missing"
        )
    return tuple(observed[key] for key in sorted(observed))


def _batch_payload(
    observations: Sequence[PolynomialTransitionSample],
) -> list[dict[str, Any]]:
    return [_sample_dict(sample) for sample in observations]


def _pending_options(
    plan: PolynomialAcquisitionPlanResult,
    observations: Sequence[PolynomialTransitionSample],
    prime: int,
) -> tuple[dict[str, Any], ...]:
    observed = {(sample.action, tuple(sample.state)) for sample in observations}
    field = PrimeField(prime)
    return tuple(
        option.to_dict()
        for option in plan.selected_acquisitions
        if (option.action, tuple(field.coerce(value) for value in option.state))
        not in observed
    )


def _build_reconciled_document(
    document: PolynomialTraceGroundDocument,
    plan: PolynomialAcquisitionPlanResult,
    observations: Sequence[PolynomialTransitionSample],
) -> tuple[PolynomialTraceGroundDocument, str, list[dict[str, Any]]]:
    batch = _batch_payload(observations)
    batch_digest = canonical_digest(
        "structural-vision.polynomial-acquisition-observation-batch.v1",
        batch,
    )
    revision = f"{document.ground.revision}.reconciled-{batch_digest[:12]}"
    ground_id = f"{document.ground.ground_id}-reconciled-{batch_digest[:12]}"
    original_samples = [_sample_dict(sample) for sample in document.samples]
    payload = {
        "schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
        "ground_id": ground_id,
        "revision": revision,
        "prime": document.prime,
        "state_dimension": document.state_dimension,
        "max_total_degree": document.max_total_degree,
        "action_names": list(document.action_names),
        "samples": original_samples + batch,
    }
    raw = canonical_bytes(payload)
    provenance = {
        "derivation": "append-only-polynomial-acquisition-observation-reconciliation",
        "parent_source_ref": document.data_ground.source.to_dict(),
        "parent_source_ref_digest": document.data_ground.source.digest,
        "parent_ground_ref": document.ground.ref.to_dict(),
        "parent_identification_receipt_digest": (
            plan.identification_result.receipt.receipt_digest
        ),
        "acquisition_plan_receipt_digest": plan.receipt.receipt_digest,
        "acquisition_plan_selection_digest": canonical_digest(
            "structural-vision.polynomial-shared-acquisition-selection.v1",
            plan.selection.to_dict(),
        ),
        "observation_batch_digest": batch_digest,
        "observation_origin": "caller-supplied-transition-assertions",
        "external_observation_authentication": "not-performed",
        "physical_acquisition_performed_by_reconciler": False,
        "append_semantics": "original-samples-preserved;new-samples-appended",
        "external_model_truth_claim": False,
    }
    derived = DataGround.from_bytes(
        raw,
        source_id=f"{document.data_ground.source.source_id}:reconciled-traces",
        revision=revision,
        provenance=provenance,
    )
    return PolynomialTraceGroundDocument.from_data_ground(derived), batch_digest, batch


def _result_payload(
    document: PolynomialTraceGroundDocument,
    plan: PolynomialAcquisitionPlanResult,
    reconciled_document: PolynomialTraceGroundDocument,
    updated_identification: PolynomialTraceIdentificationResult,
    observations: Sequence[PolynomialTransitionSample],
    batch_digest: str,
    allow_partial: bool,
) -> dict[str, Any]:
    pending = _pending_options(plan, observations, document.prime)
    return {
        "schema": POLYNOMIAL_ACQUISITION_RECONCILIATION_SCHEMA,
        "parent_source_ref_digest": document.data_ground.source.digest,
        "parent_ground_ref": document.ground.ref.to_dict(),
        "parent_identification_receipt_digest": (
            plan.identification_result.receipt.receipt_digest
        ),
        "acquisition_plan_receipt_digest": plan.receipt.receipt_digest,
        "acquisition_plan_selection_digest": canonical_digest(
            "structural-vision.polynomial-shared-acquisition-selection.v1",
            plan.selection.to_dict(),
        ),
        "observation_batch_digest": batch_digest,
        "received_observation_count": len(observations),
        "selected_acquisition_count": len(plan.selected_acquisitions),
        "pending_acquisitions": list(pending),
        "complete": not pending,
        "allow_partial": allow_partial,
        "appended_source_ref": reconciled_document.data_ground.source.to_dict(),
        "appended_source_ref_digest": reconciled_document.data_ground.source.digest,
        "reconciled_ground_ref": reconciled_document.ground.ref.to_dict(),
        "updated_identification_receipt_digest": (
            updated_identification.receipt.receipt_digest
        ),
        "updated_unique_within_hypothesis_class": updated_identification.unique,
        "observation_origin": "caller-supplied-transition-assertions",
        "external_observation_authentication": "not-performed",
        "physical_acquisition_authentication": "not-established",
        "claim_boundary": (
            "exact-reconciliation-of-submitted-transition-records;"
            "no-independent-hardware-attestation-or-external-model-truth-claim"
        ),
    }


def _intention_observation(
    document: PolynomialTraceGroundDocument,
    plan: PolynomialAcquisitionPlanResult,
    observations: Sequence[PolynomialTransitionSample],
    batch_digest: str,
    allow_partial: bool,
    pending: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "kind": "append-only-polynomial-acquisition-observation-reconciliation",
        "parent_source_ref_digest": document.data_ground.source.digest,
        "parent_identification_receipt_digest": (
            plan.identification_result.receipt.receipt_digest
        ),
        "acquisition_plan_receipt_digest": plan.receipt.receipt_digest,
        "observation_batch_digest": batch_digest,
        "received_observation_count": len(observations),
        "selected_acquisition_count": len(plan.selected_acquisitions),
        "pending_acquisitions": [dict(item) for item in pending],
        "allow_partial": allow_partial,
        "coordinate_domain": f"GF({document.prime})^{document.state_dimension}",
        "observation_origin": "caller-supplied-transition-assertions",
        "external_observation_authentication": "not-performed",
    }


def _resources(
    document: PolynomialTraceGroundDocument,
    reconciled_document: PolynomialTraceGroundDocument,
    updated_identification: PolynomialTraceIdentificationResult,
    observations: Sequence[PolynomialTransitionSample],
    payload: Mapping[str, Any],
) -> ResourceVector:
    work = (
        updated_identification.identification.work_units
        + len(observations) * max(1, 2 * document.state_dimension)
    )
    return ResourceVector(
        latency_ns=0,
        compute_ops=work,
        memory_bytes=len(canonical_bytes(payload)),
        bytes_read=(
            len(document.data_ground.data)
            + len(reconciled_document.data_ground.data)
        ),
        verification_ops=work,
    )


def _witnesses(
    batch_digest: str,
    document: PolynomialTraceGroundDocument,
    plan: PolynomialAcquisitionPlanResult,
    updated_identification: PolynomialTraceIdentificationResult,
) -> tuple[str, ...]:
    return (
        batch_digest,
        canonical_digest(
            "structural-vision.polynomial-acquisition-plan-parent-binding.v1",
            {
                "parent_source_ref_digest": document.data_ground.source.digest,
                "parent_identification_receipt_digest": (
                    plan.identification_result.receipt.receipt_digest
                ),
                "acquisition_plan_receipt_digest": plan.receipt.receipt_digest,
            },
        ),
        canonical_digest(
            "structural-vision.polynomial-acquisition-updated-identification.v1",
            updated_identification.to_dict(),
        ),
    )


def _make_receipt(
    document: PolynomialTraceGroundDocument,
    plan: PolynomialAcquisitionPlanResult,
    reconciled_document: PolynomialTraceGroundDocument,
    updated_identification: PolynomialTraceIdentificationResult,
    observations: Sequence[PolynomialTransitionSample],
    batch_digest: str,
    allow_partial: bool,
    payload: Mapping[str, Any],
    budget: ResourceVector,
) -> tuple[ObserverIntention, RepresentationRef, ObservationReceipt]:
    pending = _pending_options(plan, observations, document.prime)
    request = _intention_observation(
        document, plan, observations, batch_digest, allow_partial, pending
    )
    intention = ObserverIntention(
        ground=reconciled_document.ground.ref,
        subject=reconciled_document.data_ground.source,
        task="reconcile-polynomial-transition-acquisitions",
        observation=request,
        coordinate_domain=f"GF({document.prime})^{document.state_dimension}",
        projection=document.action_names,
        action_alphabet=document.action_names,
        horizon=None,
        budget=budget,
        authority_requirements=_AUTHORITY_REQUIREMENTS,
    )
    representation = RepresentationRef.from_payload(
        "structural-vision.polynomial-acquisition-observation-reconciliation",
        "1",
        {
            "parent_source_ref": document.data_ground.source.to_dict(),
            "parent_identification_receipt_digest": (
                plan.identification_result.receipt.receipt_digest
            ),
            "acquisition_plan_receipt_digest": plan.receipt.receipt_digest,
            "observation_batch_digest": batch_digest,
            "reconciled_source_ref": (
                reconciled_document.data_ground.source.to_dict()
            ),
            "updated_identification_receipt_digest": (
                updated_identification.receipt.receipt_digest
            ),
        },
    )
    realizer = RealizerSpec(
        _REALIZER_ID,
        "1",
        _REALIZER_CAPABILITIES,
        numerical_semantics="exact-prime-field-observation-reconciliation",
        evidence_tier="unverified-caller-supplied-observation-assertions",
    )
    resources = _resources(
        document, reconciled_document, updated_identification, observations, payload
    )
    if not resources.within(budget):
        raise PolynomialAcquisitionReconciliationRefused(
            "observation reconciliation exceeded its declared resource budget"
        )
    status = (
        EpistemicStatus.EXACT
        if updated_identification.unique
        else EpistemicStatus.INDETERMINATE
    )
    receipt = ObservationReceipt(
        source=reconciled_document.data_ground.source,
        representation=representation,
        ground=reconciled_document.ground.ref,
        intention=intention,
        realizer=realizer,
        status=status,
        output_digest=canonical_digest(
            "structural-vision.polynomial-acquisition-reconciliation-output.v1",
            thaw_json(payload),
        ),
        evidence_scope=(
            "append-only-polynomial-trace-reconciliation;"
            "exact-prime-field-normalization;"
            "caller-supplied-observation-assertions-not-authenticated;"
            "source-and-plan-bound"
        ),
        witnesses=_witnesses(
            batch_digest, document, plan, updated_identification
        ),
        resources=resources,
        metadata={
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "received_observation_count": len(observations),
            "selected_acquisition_count": len(plan.selected_acquisitions),
            "pending_acquisition_count": len(
                _pending_options(plan, observations, document.prime)
            ),
            "complete": not pending,
            "updated_unique_within_hypothesis_class": (
                updated_identification.unique
            ),
            "observation_origin": "caller-supplied-transition-assertions",
            "external_observation_authentication": "not-performed",
            "physical_acquisition_authentication": "not-established",
            "resource_accounting": (
                "deterministic-compute-and-serialized-size-estimates;"
                "latency-not-measured"
            ),
            "budget_enforced_dimensions": [
                "compute_ops",
                "verification_ops",
                "memory_bytes",
                "bytes_read",
            ],
            "external_model_truth_claim": False,
        },
    )
    return intention, representation, receipt


@dataclass(frozen=True, slots=True)
class PolynomialAcquisitionReconciliationResult:
    """Append-only trace update and replayable receipt for returned observations."""

    parent_document: PolynomialTraceGroundDocument
    plan: PolynomialAcquisitionPlanResult
    reconciled_document: PolynomialTraceGroundDocument
    observations: tuple[PolynomialTransitionSample, ...]
    updated_identification: PolynomialTraceIdentificationResult
    allow_partial: bool
    intention: ObserverIntention
    representation: RepresentationRef
    receipt: ObservationReceipt
    result_payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "observations", tuple(self.observations))
        object.__setattr__(
            self, "result_payload", freeze_mapping(self.result_payload, "result_payload")
        )

    @property
    def complete(self) -> bool:
        return not bool(thaw_json(self.result_payload).get("pending_acquisitions"))

    @property
    def pending_acquisitions(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(thaw_json(self.result_payload).get("pending_acquisitions", ()))

    @property
    def unique(self) -> bool:
        return self.updated_identification.unique

    def verify(
        self,
        document: PolynomialTraceGroundDocument,
        plan: PolynomialAcquisitionPlanResult,
    ) -> bool:
        """Rebuild the appended source, replay identification, and verify the receipt."""
        if (
            not isinstance(document, PolynomialTraceGroundDocument)
            or not isinstance(plan, PolynomialAcquisitionPlanResult)
        ):
            return False
        if (
            document.data_ground.source.digest
            != self.parent_document.data_ground.source.digest
            or document.ground.ref.digest != self.parent_document.ground.ref.digest
            or plan.receipt.receipt_digest != self.plan.receipt.receipt_digest
            or not plan.verify(document)
            or not self.plan.verify(document)
            or not self.updated_identification.verify(self.reconciled_document)
            or self.allow_partial is not self.intention.observation.get("allow_partial")
        ):
            return False
        try:
            normalized = _normalize_observations(
                document, plan, self.observations, allow_partial=self.allow_partial
            )
            if normalized != self.observations:
                return False
            rebuilt, batch_digest, _batch = _build_reconciled_document(
                document, plan, normalized
            )
            if (
                rebuilt.data_ground.digest != self.reconciled_document.data_ground.digest
                or rebuilt.data_ground.source.digest
                != self.reconciled_document.data_ground.source.digest
                or rebuilt.ground.ref.digest != self.reconciled_document.ground.ref.digest
            ):
                return False
            pending = _pending_options(plan, normalized, document.prime)
            payload = _result_payload(
                document,
                plan,
                rebuilt,
                self.updated_identification,
                normalized,
                batch_digest,
                self.allow_partial,
            )
            intention_request = _intention_observation(
                document, plan, normalized, batch_digest,
                self.allow_partial, pending
            )
            resources = _resources(
                document, rebuilt, self.updated_identification, normalized, payload
            )
            expected_intention = ObserverIntention(
                ground=rebuilt.ground.ref,
                subject=rebuilt.data_ground.source,
                task="reconcile-polynomial-transition-acquisitions",
                observation=intention_request,
                coordinate_domain=f"GF({document.prime})^{document.state_dimension}",
                projection=document.action_names,
                action_alphabet=document.action_names,
                horizon=None,
                budget=self.intention.budget,
                authority_requirements=_AUTHORITY_REQUIREMENTS,
            )
            expected_representation = RepresentationRef.from_payload(
                "structural-vision.polynomial-acquisition-observation-reconciliation",
                "1",
                {
                    "parent_source_ref": document.data_ground.source.to_dict(),
                    "parent_identification_receipt_digest": (
                        plan.identification_result.receipt.receipt_digest
                    ),
                    "acquisition_plan_receipt_digest": plan.receipt.receipt_digest,
                    "observation_batch_digest": batch_digest,
                    "reconciled_source_ref": rebuilt.data_ground.source.to_dict(),
                    "updated_identification_receipt_digest": (
                        self.updated_identification.receipt.receipt_digest
                    ),
                },
            )
            expected_status = (
                EpistemicStatus.EXACT
                if self.updated_identification.unique
                else EpistemicStatus.INDETERMINATE
            )
            expected_metadata = {
                "prime": document.prime,
                "state_dimension": document.state_dimension,
                "received_observation_count": len(normalized),
                "selected_acquisition_count": len(plan.selected_acquisitions),
                "pending_acquisition_count": len(pending),
                "complete": not pending,
                "updated_unique_within_hypothesis_class": (
                    self.updated_identification.unique
                ),
                "observation_origin": "caller-supplied-transition-assertions",
                "external_observation_authentication": "not-performed",
                "physical_acquisition_authentication": "not-established",
                "resource_accounting": (
                    "deterministic-compute-and-serialized-size-estimates;"
                    "latency-not-measured"
                ),
                "budget_enforced_dimensions": [
                    "compute_ops", "verification_ops", "memory_bytes", "bytes_read"
                ],
                "external_model_truth_claim": False,
            }
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        return (
            thaw_json(self.result_payload) == payload
            and self.intention.digest == expected_intention.digest
            and self.representation.digest == expected_representation.digest
            and self.receipt.source.digest == rebuilt.data_ground.source.digest
            and self.receipt.ground.digest == rebuilt.ground.ref.digest
            and self.receipt.intention.digest == expected_intention.digest
            and self.receipt.representation.digest == expected_representation.digest
            and self.receipt.realizer.to_dict() == RealizerSpec(
                _REALIZER_ID, "1", _REALIZER_CAPABILITIES,
                numerical_semantics="exact-prime-field-observation-reconciliation",
                evidence_tier="unverified-caller-supplied-observation-assertions",
            ).to_dict()
            and self.receipt.status is expected_status
            and self.receipt.evidence_scope == (
                "append-only-polynomial-trace-reconciliation;"
                "exact-prime-field-normalization;"
                "caller-supplied-observation-assertions-not-authenticated;"
                "source-and-plan-bound"
            )
            and self.receipt.output_digest == canonical_digest(
                "structural-vision.polynomial-acquisition-reconciliation-output.v1",
                payload,
            )
            and self.receipt.witnesses == _witnesses(
                batch_digest, document, plan, self.updated_identification
            )
            and thaw_json(self.receipt.metadata) == expected_metadata
            and self.receipt.resources == resources
            and resources.within(self.intention.budget)
            and self.receipt.verify()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "structural-vision.polynomial-acquisition-reconciliation-result.v1",
            "parent_source_ref": self.parent_document.data_ground.source.to_dict(),
            "acquisition_plan_receipt_digest": self.plan.receipt.receipt_digest,
            "observations": [_sample_dict(item) for item in self.observations],
            "reconciled_source_ref": self.reconciled_document.data_ground.source.to_dict(),
            "updated_identification": self.updated_identification.to_dict(),
            "intention": self.intention.to_dict(),
            "representation": self.representation.to_dict(),
            "receipt": self.receipt.to_dict(),
            "result_payload": thaw_json(self.result_payload),
        }


def reconcile_polynomial_trace_acquisitions(
    document: PolynomialTraceGroundDocument,
    plan: PolynomialAcquisitionPlanResult,
    measured_samples: Sequence[PolynomialTransitionSample],
    *,
    allow_partial: bool = False,
    budget: ResourceVector | None = None,
) -> PolynomialAcquisitionReconciliationResult:
    """Validate returned observations and append them to a new trace Ground.

    The function never invokes a realizer or hardware. Its inputs are explicit
    caller-supplied transition assertions. By default every selected plan
    request must be represented exactly once. With allow_partial=True, any
    non-empty subset of selected requests is accepted and the remainder is
    preserved as pending work in the result.
    """
    if not isinstance(document, PolynomialTraceGroundDocument):
        raise PolynomialAcquisitionReconciliationRefused(
            "reconciliation requires a PolynomialTraceGroundDocument"
        )
    if not isinstance(plan, PolynomialAcquisitionPlanResult):
        raise PolynomialAcquisitionReconciliationRefused(
            "reconciliation requires a PolynomialAcquisitionPlanResult"
        )
    if not plan.verify(document):
        raise PolynomialAcquisitionReconciliationRefused(
            "acquisition plan does not verify against the supplied parent trace Ground"
        )
    try:
        observations = _normalize_observations(
            document, plan, measured_samples, allow_partial=allow_partial
        )
        reconciled_document, batch_digest, _batch = _build_reconciled_document(
            document, plan, observations
        )
        budget_value = budget or plan.intention.budget
        if not isinstance(budget_value, ResourceVector):
            raise PolynomialAcquisitionReconciliationRefused(
                "budget must be a ResourceVector"
            )
        updated_identification = reconciled_document.identify(
            limits=plan.identification_result.identification.limits,
            budget=budget_value,
        )
    except PolynomialAcquisitionReconciliationRefused:
        raise
    except (TypeError, ValueError, RuntimeError, ZeroDivisionError) as error:
        raise PolynomialAcquisitionReconciliationRefused(
            f"returned observations could not be reconciled: {error}"
        ) from error

    payload = _result_payload(
        document,
        plan,
        reconciled_document,
        updated_identification,
        observations,
        batch_digest,
        allow_partial,
    )
    pending = _pending_options(plan, observations, document.prime)
    resources = _resources(
        document, reconciled_document, updated_identification, observations, payload
    )
    if not resources.within(budget_value):
        raise PolynomialAcquisitionReconciliationRefused(
            "observation reconciliation exceeded its declared resource budget"
        )
    intention, representation, receipt = _make_receipt(
        document,
        plan,
        reconciled_document,
        updated_identification,
        observations,
        batch_digest,
        allow_partial,
        payload,
        budget_value,
    )
    result = PolynomialAcquisitionReconciliationResult(
        parent_document=document,
        plan=plan,
        reconciled_document=reconciled_document,
        observations=observations,
        updated_identification=updated_identification,
        allow_partial=allow_partial,
        intention=intention,
        representation=representation,
        receipt=receipt,
        result_payload=payload,
    )
    if not result.verify(document, plan):
        raise RuntimeError(
            "polynomial acquisition observation reconciliation failed source/receipt replay"
        )
    return result


__all__ = [
    "POLYNOMIAL_ACQUISITION_RECONCILIATION_SCHEMA",
    "PolynomialAcquisitionReconciliationRefused",
    "PolynomialAcquisitionReconciliationResult",
    "reconcile_polynomial_trace_acquisitions",
]

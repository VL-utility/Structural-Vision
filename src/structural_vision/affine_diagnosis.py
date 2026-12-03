"""Source-bound exact diagnoses for missing affine observations."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .affine_ground import AffineGroundDocument, AffineGroundRefused
from .affine_observer import affine_observable_quotient
from .affine_obstruction import (
    AffineObservationObstruction,
    AffineSensorAcquisitionConstraint,
    obstruct_affine_observations,
)
from .contracts import (
    EpistemicStatus,
    ObserverIntention,
    ObservationReceipt,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    canonical_digest,
)
from .contracts.canonical import freeze_mapping, thaw_json
from .data_ground import MAX_WINDOW
from .models import Observation


def _observation_request(document: AffineGroundDocument, rows: tuple[tuple[int, ...], ...]) -> dict[str, Any]:
    return {
        "kind": "affine-observability-diagnosis",
        "prime": document.prime,
        "state_dimension": document.state_dimension,
        "required_observation": [list(row) for row in rows],
        "closure": "all-finite-words-over-declared-actions",
        "obstruction": "right-kernel-state-difference",
        "semantics": "exact-prime-field",
    }


def _witnesses(
    obstructions: Sequence[AffineObservationObstruction],
) -> tuple[str, ...]:
    return tuple(
        canonical_digest(
            "structural-vision.affine-observation-obstruction.v1",
            obstruction.to_dict(),
        )
        for obstruction in obstructions
    )


def _diagnosis_payload(
    document: AffineGroundDocument,
    rows: tuple[tuple[int, ...], ...],
    quotient: Any,
    obstructions: tuple[AffineObservationObstruction, ...],
) -> dict[str, Any]:
    return {
        "schema": "structural-vision.affine-observability-diagnosis.v1",
        "source_ref_digest": document.data_ground.source.digest,
        "ground_ref": document.ground.ref.to_dict(),
        "prime": document.prime,
        "state_dimension": document.state_dimension,
        "required_observation": [list(row) for row in rows],
        "quotient_digest": canonical_digest(
            "structural-vision.affine-observer-quotient.v1",
            quotient.to_dict(),
        ),
        "required_rows_preserved": len(obstructions) == 0,
        "obstruction_count": len(obstructions),
        "obstructions": [item.to_dict() for item in obstructions],
        "acquisition_constraints": [
            item.acquisition_constraint.to_dict() for item in obstructions
        ],
        "constraint_scope": "each-condition-is-necessary-for-its-witnessed-state-pair",
    }


@dataclass(frozen=True, slots=True)
class AffineObservabilityDiagnosis:
    """Exact row-factorization result with source-bound dual witnesses."""

    source_observation: Observation
    document_ground: AffineGroundDocument
    required_observation: tuple[tuple[int, ...], ...]
    quotient: Any
    obstructions: tuple[AffineObservationObstruction, ...]
    intention: ObserverIntention
    representation: RepresentationRef
    receipt: ObservationReceipt
    result_payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "result_payload", freeze_mapping(self.result_payload, "result_payload")
        )

    @property
    def required_rows_preserved(self) -> bool:
        return not self.obstructions

    @property
    def acquisition_constraints(self) -> tuple[AffineSensorAcquisitionConstraint, ...]:
        return tuple(item.acquisition_constraint for item in self.obstructions)

    def verify(self, document: AffineGroundDocument) -> bool:
        """Rebuild the quotient and every dual witness from the source Ground."""
        if not isinstance(document, AffineGroundDocument):
            return False
        if (
            document.data_ground.digest != self.document_ground.data_ground.digest
            or document.data_ground.source.digest != self.receipt.source.digest
            or document.data_ground.source.digest != self.document_ground.data_ground.source.digest
            or document.lens_view.digest != self.document_ground.lens_view.digest
            or document.source_observation != self.source_observation
            or document.ground.ref.digest != self.receipt.ground.digest
            or document.ground.ref.digest != self.intention.ground.digest
            or document.data_ground.source.digest != self.intention.subject.digest
            or self.intention.task != "diagnose-affine-observability"
            or self.intention.coordinate_domain
            != f"GF({document.prime})^{document.state_dimension}.affine-action-word.v1"
            or self.intention.projection != ("requested-observation",)
            or self.intention.action_alphabet != document.action_names
            or self.intention.horizon is not None
            or self.intention.authority_requirements != (
                "read-source",
                "construct-exact-affine-observer-quotient",
                "produce-dual-nonfactorization-witnesses",
            )
            or thaw_json(self.intention.observation)
            != _observation_request(document, self.required_observation)
            or self.receipt.intention.digest != self.intention.digest
            or self.receipt.status is not EpistemicStatus.EXACT
            or self.receipt.realizer.numerical_semantics != "exact-finite-field"
            or not {
                "prime-field-observer-closure",
                "exact-right-kernel-obstruction",
                "target-row-nonfactorization",
                "sensor-acquisition-constraint",
                "independent-obstruction-replay",
            }.issubset(set(self.receipt.realizer.capabilities))
            or not self.receipt.resources.within(self.intention.budget)
        ):
            return False
        try:
            quotient = affine_observable_quotient(
                document.observation_matrix,
                document.actions,
                prime=document.prime,
            )
            obstructions = obstruct_affine_observations(
                quotient, self.required_observation
            )
        except (TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        if quotient != self.quotient or obstructions != self.obstructions:
            return False
        expected_payload = _diagnosis_payload(
            document,
            self.required_observation,
            quotient,
            obstructions,
        )
        expected_representation = RepresentationRef.from_payload(
            "structural-vision.affine-observability-diagnosis",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "lens": document.lens_view.contract.to_dict(),
                "request": _observation_request(document, self.required_observation),
                "quotient_digest": expected_payload["quotient_digest"],
            },
        )
        expected_metadata = {
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "required_row_count": len(self.required_observation),
            "preserved_row_count": len(self.required_observation) - len(obstructions),
            "obstruction_count": len(obstructions),
            "acquisition_constraint_count": len(obstructions),
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": ["latency_ns", "bytes_read"],
        }
        return (
            thaw_json(self.result_payload) == expected_payload
            and self.representation.digest == expected_representation.digest
            and self.receipt.representation.digest == expected_representation.digest
            and self.receipt.output_digest
            == canonical_digest(
                "structural-vision.affine-observability-diagnosis-output.v1",
                expected_payload,
            )
            and self.receipt.evidence_scope
            == "complete-affine-prime-field-ground;exact-row-factorization-diagnosis;all-finite-action-words"
            and self.receipt.witnesses == _witnesses(obstructions)
            and thaw_json(self.receipt.metadata) == expected_metadata
            and self.receipt.verify()
        )


def diagnose_affine_observations(
    document: AffineGroundDocument,
    required_observation: Sequence[Sequence[object]],
    *,
    budget: ResourceVector | None = None,
    realizer: RealizerSpec | None = None,
    intention: ObserverIntention | None = None,
) -> AffineObservabilityDiagnosis:
    """Diagnose which requested affine observations the current Ground omits.

    For each non-factorable row, return a canonical state difference v such
    that every current/future observer row annihilates v but the requested
    row pairs to one. The associated sensor condition states what any added
    measurement must do to distinguish this particular pair. All conditions
    together are diagnostic necessities; a complete sensor set is still
    checked with the exact subset-selection algorithm.
    """
    if not isinstance(document, AffineGroundDocument):
        raise AffineGroundRefused("affine observability diagnosis requires an AffineGroundDocument")
    if isinstance(required_observation, (str, bytes)):
        raise AffineGroundRefused("required_observation must be a sequence of rows")
    from .affine_observer import _normalize_matrix

    try:
        rows = _normalize_matrix(
            required_observation,
            document.ground_field,
            ncols=document.state_dimension,
            name="required observation matrix",
        )
    except AttributeError:
        # AffineGroundDocument exposes its canonical prime-field contract
        # through the parsed prime; instantiate the field directly.
        from .affine_observer import PrimeField
        try:
            rows = _normalize_matrix(
                required_observation,
                PrimeField(document.prime),
                ncols=document.state_dimension,
                name="required observation matrix",
            )
        except (TypeError, ValueError, ZeroDivisionError) as error:
            raise AffineGroundRefused(f"required observation matrix is invalid: {error}") from error
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise AffineGroundRefused(f"required observation matrix is invalid: {error}") from error
    if not rows:
        raise AffineGroundRefused("required observation matrix must contain at least one row")

    default_budget = ResourceVector(
        latency_ns=60_000_000_000,
        compute_ops=10_000_000,
        memory_bytes=64 * 1024 * 1024,
        bytes_read=MAX_WINDOW,
        communication_bytes=0,
        verification_ops=10_000_000,
        recovery_ops=1_000_000,
    )
    expected_observation = _observation_request(document, rows)
    if intention is not None:
        if not isinstance(intention, ObserverIntention):
            raise AffineGroundRefused("intention must be an ObserverIntention")
        if budget is not None and budget.digest != intention.budget.digest:
            raise AffineGroundRefused("explicit budget differs from supplied intention budget")
        if (
            intention.ground.digest != document.ground.ref.digest
            or intention.subject.digest != document.data_ground.source.digest
            or intention.task != "diagnose-affine-observability"
            or intention.coordinate_domain
            != f"GF({document.prime})^{document.state_dimension}.affine-action-word.v1"
            or intention.projection != ("requested-observation",)
            or intention.action_alphabet != document.action_names
            or intention.horizon is not None
            or intention.authority_requirements != (
                "read-source",
                "construct-exact-affine-observer-quotient",
                "produce-dual-nonfactorization-witnesses",
            )
            or thaw_json(intention.observation) != expected_observation
        ):
            raise AffineGroundRefused("ObserverIntention does not match this affine diagnosis")
        budget_value = intention.budget
    else:
        budget_value = budget or default_budget
    if len(document.data_ground.data) > budget_value.bytes_read:
        raise AffineGroundRefused("observed source exceeds the intention byte-read budget")

    started = time.perf_counter_ns()
    quotient = document.observe_affine().quotient
    try:
        obstructions = obstruct_affine_observations(quotient, rows)
    except (TypeError, ValueError, RuntimeError, ZeroDivisionError) as error:
        raise AffineGroundRefused(f"affine obstruction construction failed: {error}") from error
    payload = _diagnosis_payload(document, rows, quotient, obstructions)
    output_digest = canonical_digest(
        "structural-vision.affine-observability-diagnosis-output.v1",
        payload,
    )
    representation = RepresentationRef.from_payload(
        "structural-vision.affine-observability-diagnosis",
        "1",
        {
            "source": document.data_ground.source.to_dict(),
            "lens": document.lens_view.contract.to_dict(),
            "request": expected_observation,
            "quotient_digest": payload["quotient_digest"],
        },
    )
    intention_value = intention or ObserverIntention(
        ground=document.ground.ref,
        subject=document.data_ground.source,
        task="diagnose-affine-observability",
        observation=expected_observation,
        coordinate_domain=f"GF({document.prime})^{document.state_dimension}.affine-action-word.v1",
        projection=("requested-observation",),
        action_alphabet=document.action_names,
        horizon=None,
        budget=budget_value,
        authority_requirements=(
            "read-source",
            "construct-exact-affine-observer-quotient",
            "produce-dual-nonfactorization-witnesses",
        ),
    )
    elapsed = time.perf_counter_ns() - started
    resources = ResourceVector(
        latency_ns=elapsed,
        bytes_read=len(document.data_ground.data),
    )
    if not resources.within(budget_value):
        raise AffineGroundRefused("affine observability diagnosis exceeded its resource budget")

    capabilities = (
        "prime-field-observer-closure",
        "exact-right-kernel-obstruction",
        "target-row-nonfactorization",
        "sensor-acquisition-constraint",
        "independent-obstruction-replay",
    )
    if realizer is not None and (
        not set(capabilities).issubset(set(realizer.capabilities))
        or realizer.numerical_semantics != "exact-finite-field"
    ):
        raise AffineGroundRefused("supplied realizer omits exact affine diagnosis capabilities")
    realizer_value = realizer or RealizerSpec(
        "structural-vision.python-affine-obstruction",
        "1",
        capabilities,
        numerical_semantics="exact-finite-field",
        evidence_tier="local",
    )
    receipt = ObservationReceipt(
        source=document.data_ground.source,
        representation=representation,
        ground=document.ground.ref,
        intention=intention_value,
        realizer=realizer_value,
        status=EpistemicStatus.EXACT,
        output_digest=output_digest,
        evidence_scope=(
            "complete-affine-prime-field-ground;"
            "exact-row-factorization-diagnosis;"
            "all-finite-action-words"
        ),
        witnesses=_witnesses(obstructions),
        resources=resources,
        metadata={
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "required_row_count": len(rows),
            "preserved_row_count": len(rows) - len(obstructions),
            "obstruction_count": len(obstructions),
            "acquisition_constraint_count": len(obstructions),
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": ["latency_ns", "bytes_read"],
        },
    )
    result = AffineObservabilityDiagnosis(
        source_observation=document.source_observation,
        document_ground=document,
        required_observation=rows,
        quotient=quotient,
        obstructions=obstructions,
        intention=intention_value,
        representation=representation,
        receipt=receipt,
        result_payload=payload,
    )
    if not result.verify(document):
        raise RuntimeError("affine observability diagnosis failed independent source replay")
    return result


__all__ = [
    "AffineObservabilityDiagnosis",
    "diagnose_affine_observations",
]

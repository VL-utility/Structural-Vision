"""Source-bound exact weighted residual observations for finite Grounds."""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping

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
from .finite_observer import FiniteGroundDocument, FiniteGroundRefused
from .models import Observation
from .quotient import FiniteObservationSystem
from .data_ground import LensView
from .weighted_observer import WeightedResidualRealization, weighted_residual_realization


@dataclass(frozen=True, slots=True)
class FiniteWeightedObserverResult:
    """Weighted residual geometry tied to its source Ground and intention."""

    source_observation: Observation
    lens_view: LensView
    ground: Any
    field: str
    intention: ObserverIntention
    system: FiniteObservationSystem
    output_values: tuple[Fraction, ...]
    realization: WeightedResidualRealization
    receipt: ObservationReceipt
    result_payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "result_payload", freeze_mapping(self.result_payload, "result_payload")
        )

    @property
    def hankel_rank(self) -> int:
        return self.realization.hankel_rank

    @property
    def moore_state_count(self) -> int:
        return self.realization.moore_state_count

    def verify(self, document: FiniteGroundDocument) -> bool:
        """Re-derive the selected scalar field from the source-bound lens view."""
        if not isinstance(document, FiniteGroundDocument):
            return False
        if (
            document.data_ground.source.digest != self.receipt.source.digest
            or document.data_ground.source.digest != self.lens_view.source.digest
            or document.lens_view.digest != self.lens_view.digest
            or document.source_observation != self.source_observation
            or document.ground.digest != self.ground.digest
            or self.receipt.ground.digest != document.ground.ref.digest
            or self.receipt.intention.digest != self.intention.digest
            or self.intention.ground.digest != document.ground.ref.digest
            or self.intention.subject.digest != document.data_ground.source.digest
            or self.intention.task != "realize-weighted-future-residual"
            or self.intention.projection != (self.field,)
            or self.intention.action_alphabet != document.actions
            or self.intention.coordinate_domain != "finite-action-word.v1"
            or self.intention.horizon is not None
            or thaw_json(self.intention.observation) != {
                "kind": "weighted-future-residual",
                "field": self.field,
                "semantics": "exact-rational",
                "equivalence": "all-finite-action-words",
            }
            or self.receipt.status is not EpistemicStatus.EXACT
        ):
            return False
        if self.field not in document.output_fields:
            return False
        outputs = {
            state: document.outputs[state][self.field]
            for state in document.states
        }
        expected_system = FiniteObservationSystem(
            states=document.states,
            actions=document.actions,
            transitions={
                (state, action): document.transitions[state][action]
                for state in document.states
                for action in document.actions
            },
            observations={state: "weighted-output" for state in document.states},
        )
        if expected_system != self.system:
            return False
        if not self.realization.verify(expected_system, outputs):
            return False
        if self.output_values != self.realization.output_values:
            return False

        weight_records = [
            [state, _rational_text(value)]
            for state, value in zip(document.states, self.realization.output_values)
        ]
        action_matrix_records = [
            [action, [[_rational_text(value) for value in row] for row in matrix]]
            for action, matrix in zip(document.actions, self.realization.action_matrices)
        ]
        expected_payload = {
            "schema": "structural-vision.weighted-residual-result.v1",
            "source_ref_digest": document.data_ground.source.digest,
            "ground_ref": document.ground.ref.to_dict(),
            "field": self.field,
            "weight_values": weight_records,
            "moore_blocks": [
                [state, self.realization.state_quotient.block_of[state]]
                for state in document.states
            ],
            "moore_representatives": list(self.realization.state_quotient.representatives),
            "hankel_basis": [
                [_rational_text(value) for value in row]
                for row in self.realization.basis
            ],
            "action_matrices": action_matrix_records,
            "output_coordinates": [
                _rational_text(value) for value in self.realization.output_coordinates
            ],
            "hankel_rank": self.realization.hankel_rank,
            "moore_state_count": self.realization.moore_state_count,
            "linear_dimension_gap": self.realization.linear_dimension_gap,
        }
        expected_representation = RepresentationRef.from_payload(
            "structural-vision.weighted-future-residuals",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "lens": document.lens_view.contract.to_dict(),
                "field": self.field,
                "weight_values": weight_records,
                "semantics": "exact-rational-all-future",
            },
        )
        return (
            thaw_json(self.result_payload) == expected_payload
            and self.receipt.representation.digest == expected_representation.digest
            and self.receipt.verify()
            and self.receipt.output_digest
            == canonical_digest(
                "structural-vision.weighted-residual-output.v1", expected_payload
            )
        )


def _rational_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def observe_weighted_field(
    document: FiniteGroundDocument,
    field: str,
    *,
    budget: ResourceVector | None = None,
    realizer: RealizerSpec | None = None,
    intention: ObserverIntention | None = None,
) -> FiniteWeightedObserverResult:
    """Build an all-word exact rational residual realization for one Ground field.

    The selected JSON field must be a scalar integer, exact rational, or
    rational string in every state. JSON decimal tokens arrive as Fractions
    through DataGround's exact JSON lens. Binary floating-point values are
    refused by the mathematical realizer.
    """
    if not isinstance(document, FiniteGroundDocument):
        raise FiniteGroundRefused("weighted observation requires a FiniteGroundDocument")
    if type(field) is not str or field not in document.output_fields:
        raise FiniteGroundRefused("weighted output field must be declared by the finite Ground")

    outputs = {state: document.outputs[state][field] for state in document.states}
    system = FiniteObservationSystem(
        states=document.states,
        actions=document.actions,
        transitions={
            (state, action): document.transitions[state][action]
            for state in document.states
            for action in document.actions
        },
        observations={state: "weighted-output" for state in document.states},
    )

    expected_observation = {
        "kind": "weighted-future-residual",
        "field": field,
        "semantics": "exact-rational",
        "equivalence": "all-finite-action-words",
    }
    default_budget = ResourceVector(
        latency_ns=60_000_000_000,
        compute_ops=10_000_000,
        memory_bytes=64 * 1024 * 1024,
        bytes_read=65_536,
        communication_bytes=0,
        verification_ops=10_000_000,
        recovery_ops=1_000_000,
    )

    if intention is not None:
        if not isinstance(intention, ObserverIntention):
            raise FiniteGroundRefused("intention must be an ObserverIntention")
        if budget is not None and budget.digest != intention.budget.digest:
            raise FiniteGroundRefused("explicit budget differs from the supplied intention budget")
        if (
            intention.ground.digest != document.ground.ref.digest
            or intention.subject.digest != document.data_ground.source.digest
            or intention.task != "realize-weighted-future-residual"
            or thaw_json(intention.observation) != expected_observation
            or intention.coordinate_domain != "finite-action-word.v1"
            or intention.projection != (field,)
            or intention.action_alphabet != document.actions
            or intention.horizon is not None
        ):
            raise FiniteGroundRefused(
                "ObserverIntention does not match this Ground's weighted output field"
            )
        budget_value = intention.budget
    else:
        budget_value = budget or default_budget

    if len(document.data_ground.data) > budget_value.bytes_read:
        raise FiniteGroundRefused("observed source exceeds the intention byte-read budget")

    started = time.perf_counter_ns()
    try:
        realization = weighted_residual_realization(system, outputs)
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise FiniteGroundRefused(f"weighted field is not an exact rational scalar: {error}") from error

    output_values = realization.output_values
    weight_records = [
        [state, _rational_text(value)]
        for state, value in zip(document.states, output_values)
    ]
    action_matrix_records = [
        [action, [[_rational_text(value) for value in row] for row in matrix]]
        for action, matrix in zip(document.actions, realization.action_matrices)
    ]
    result_payload = {
        "schema": "structural-vision.weighted-residual-result.v1",
        "source_ref_digest": document.data_ground.source.digest,
        "ground_ref": document.ground.ref.to_dict(),
        "field": field,
        "weight_values": weight_records,
        "moore_blocks": [
            [state, realization.state_quotient.block_of[state]]
            for state in document.states
        ],
        "moore_representatives": list(realization.state_quotient.representatives),
        "hankel_basis": [
            [_rational_text(value) for value in row]
            for row in realization.basis
        ],
        "action_matrices": action_matrix_records,
        "output_coordinates": [
            _rational_text(value) for value in realization.output_coordinates
        ],
        "hankel_rank": realization.hankel_rank,
        "moore_state_count": realization.moore_state_count,
        "linear_dimension_gap": realization.linear_dimension_gap,
    }
    output_digest = canonical_digest(
        "structural-vision.weighted-residual-output.v1", result_payload
    )

    representation = RepresentationRef.from_payload(
        "structural-vision.weighted-future-residuals",
        "1",
        {
            "source": document.data_ground.source.to_dict(),
            "lens": document.lens_view.contract.to_dict(),
            "field": field,
            "weight_values": weight_records,
            "semantics": "exact-rational-all-future",
        },
    )
    intention_value = intention or ObserverIntention(
        ground=document.ground.ref,
        subject=document.data_ground.source,
        task="realize-weighted-future-residual",
        observation=expected_observation,
        coordinate_domain="finite-action-word.v1",
        projection=(field,),
        action_alphabet=document.actions,
        horizon=None,
        budget=budget_value,
        authority_requirements=(
            "read-source",
            "form-exact-rational-weighted-realization",
        ),
    )

    elapsed = time.perf_counter_ns() - started
    resources = ResourceVector(
        latency_ns=elapsed,
        bytes_read=len(document.data_ground.data),
    )
    if not resources.within(budget_value):
        raise FiniteGroundRefused("weighted observer execution exceeded the declared resource budget")

    realizer_value = realizer or RealizerSpec(
        "structural-vision.python-exact-rational",
        "1",
        (
            "all-state-hankel-pullback-closure",
            "minimal-moore-future-quotient",
            "exact-action-intertwining",
            "exact-output-reconstruction",
            "independent-realization-replay",
        ),
        numerical_semantics="exact-rational",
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
            "complete-finite-total-deterministic-system;"
            "exact-rational-scalar-output;"
            "all-finite-action-words"
        ),
        witnesses=(),
        resources=resources,
        metadata={
            "state_count": len(document.states),
            "action_count": len(document.actions),
            "hankel_rank": realization.hankel_rank,
            "moore_state_count": realization.moore_state_count,
            "linear_dimension_gap": realization.linear_dimension_gap,
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": ["latency_ns", "bytes_read"],
        },
    )
    result = FiniteWeightedObserverResult(
        source_observation=document.source_observation,
        lens_view=document.lens_view,
        ground=document.ground,
        field=field,
        intention=intention_value,
        system=system,
        output_values=output_values,
        realization=realization,
        receipt=receipt,
        result_payload=result_payload,
    )
    if not result.verify(document):
        raise RuntimeError("weighted Ground observer failed independent result verification")
    return result


__all__ = ["FiniteWeightedObserverResult", "observe_weighted_field"]

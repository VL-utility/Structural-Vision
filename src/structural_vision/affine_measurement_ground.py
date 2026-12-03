"""Source-bound, receipt-backed affine sensor acquisition planning."""

from __future__ import annotations

import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Mapping, Sequence

from .affine_ground import AffineGroundDocument, AffineGroundRefused
from .affine_measurement import (
    AffineSensorOption,
    AffineSensorSelection,
    minimum_cost_affine_sensors,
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


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _option_records(options: Sequence[AffineSensorOption]) -> list[dict[str, Any]]:
    return [
        {
            "name": option.name,
            "observation_rows": [
                list(row) for row in option.observation_rows
            ],
            "cost": _fraction_text(Fraction(option.cost)),
        }
        for option in options
    ]


def _measurement_payload(
    document: AffineGroundDocument,
    selection: AffineSensorSelection,
) -> dict[str, Any]:
    return {
        "schema": "structural-vision.affine-measurement-plan.v1",
        "source_ref_digest": document.data_ground.source.digest,
        "ground_ref": document.ground.ref.to_dict(),
        "selection": selection.to_dict(),
        "selected_sensor_count": len(selection.selected_names),
        "total_declared_sensor_cost": _fraction_text(selection.total_cost),
        "search_method": "exhaustive-bounded-subset-enumeration",
        "search_is_heuristic": False,
    }


def _selection_witnesses(
    selection: AffineSensorSelection,
) -> tuple[str, ...]:
    trace = [evaluation.to_dict() for evaluation in selection.evaluations]
    return (
        canonical_digest(
            "structural-vision.affine-sensor-optimality-trace.v1",
            trace,
        ),
        canonical_digest(
            "structural-vision.affine-sensor-selected-plan.v1",
            {
                "selected_names": list(selection.selected_names),
                "total_cost": _fraction_text(selection.total_cost),
                "quotient": selection.quotient.to_dict(),
            },
        ),
    )


def _intention_observation(
    document: AffineGroundDocument,
    selection: AffineSensorSelection,
) -> dict[str, Any]:
    return {
        "kind": "minimum-cost-affine-sensor-selection",
        "prime": document.prime,
        "state_dimension": document.state_dimension,
        "required_observation": [
            list(row) for row in selection.required_observation
        ],
        "sensor_options": _option_records(selection.options),
        "max_cost": (
            None if selection.max_cost is None
            else _fraction_text(selection.max_cost)
        ),
        "objective": "minimum-total-declared-cost",
        "tie_break": "lexicographic-sensor-name-tuple",
        "search": "exhaustive-bounded-subset-enumeration",
        "closure_semantics": "all-declared-affine-actions",
    }


@dataclass(frozen=True, slots=True)
class AffineMeasurementPlanResult:
    """An exact minimum-cost measurement plan bound to an affine Ground."""

    source_observation: Observation
    document_ground: AffineGroundDocument
    intention: ObserverIntention
    representation: RepresentationRef
    selection: AffineSensorSelection
    receipt: ObservationReceipt
    result_payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "result_payload",
            freeze_mapping(self.result_payload, "result_payload"),
        )

    @property
    def selected_names(self) -> tuple[str, ...]:
        return self.selection.selected_names

    @property
    def total_cost(self) -> Fraction:
        return self.selection.total_cost

    def verify(self, document: AffineGroundDocument) -> bool:
        """Rebuild the candidate search and verify the source-bound receipt."""
        if not isinstance(document, AffineGroundDocument):
            return False
        if (
            document.data_ground.source.digest != self.receipt.source.digest
            or document.data_ground.digest != self.document_ground.data_ground.digest
            or document.data_ground.source.digest != self.document_ground.data_ground.source.digest
            or document.lens_view.digest != self.document_ground.lens_view.digest
            or document.source_observation != self.source_observation
            or document.ground.ref.digest != self.receipt.ground.digest
            or document.ground.ref.digest != self.intention.ground.digest
            or document.data_ground.source.digest != self.intention.subject.digest
            or self.intention.task != "select-minimum-cost-affine-sensors"
            or self.intention.coordinate_domain != f"GF({document.prime})^{document.state_dimension}.affine-action-word.v1"
            or self.intention.projection != ("required-observation",)
            or self.intention.action_alphabet != document.action_names
            or self.intention.horizon is not None
            or self.intention.authority_requirements != (
                "read-source",
                "enumerate-candidate-sensor-subsets",
                "select-minimum-acquisition-cost-observer",
            )
            or thaw_json(self.intention.observation)
            != _intention_observation(document, self.selection)
            or self.receipt.status is not EpistemicStatus.EXACT
            or self.receipt.realizer.numerical_semantics
            != "exact-finite-field-and-rational-cost"
            or not {
                "exhaustive-affine-sensor-subset-search",
                "exact-prime-field-observer-closure",
                "target-observation-factorization",
                "independent-optimality-replay",
            }.issubset(set(self.receipt.realizer.capabilities))
            or not self.receipt.resources.within(self.intention.budget)
        ):
            return False

        try:
            replay = minimum_cost_affine_sensors(
                prime=document.prime,
                state_dimension=document.state_dimension,
                base_observation=document.observation_matrix,
                actions=document.actions,
                options=self.selection.options,
                required_observation=self.selection.required_observation,
                max_cost=self.selection.max_cost,
            )
        except (TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        if replay != self.selection:
            return False

        payload = _measurement_payload(document, replay)
        expected_representation = RepresentationRef.from_payload(
            "structural-vision.affine-minimum-cost-sensor-plan",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "lens": document.lens_view.contract.to_dict(),
                "plan_digest": canonical_digest(
                    "structural-vision.affine-measurement-plan.v1",
                    replay.to_dict(),
                ),
            },
        )
        return (
            thaw_json(self.result_payload) == payload
            and self.representation.digest == expected_representation.digest
            and self.receipt.representation.digest == expected_representation.digest
            and self.receipt.output_digest
            == canonical_digest(
                "structural-vision.affine-measurement-output.v1", payload
            )
            and self.receipt.evidence_scope
            == (
                "complete-affine-prime-field-ground;"
                "exhaustive-candidate-subset-search;"
                "minimum-declared-sensor-cost;"
                "target-observation-preserved"
            )
            and self.receipt.witnesses == _selection_witnesses(replay)
            and thaw_json(self.receipt.metadata) == {
                "prime": document.prime,
                "state_dimension": document.state_dimension,
                "candidate_sensor_count": len(replay.options),
                "selected_sensor_count": len(replay.selected_names),
                "selected_sensor_names": list(replay.selected_names),
                "total_declared_sensor_cost": _fraction_text(replay.total_cost),
                "searched_subsets": replay.searched_subsets,
                "observable_dimension": replay.quotient.observable_dimension,
                "dimension_reduction": (
                    document.state_dimension - replay.quotient.observable_dimension
                ),
                "measured_resource_dimensions": ["latency_ns", "bytes_read"],
                "budget_enforced_dimensions": ["latency_ns", "bytes_read"],
            }
            and self.receipt.verify()
        )


def plan_affine_sensor_selection(
    document: AffineGroundDocument,
    options: Sequence[AffineSensorOption],
    required_observation: Sequence[Sequence[object]],
    *,
    max_cost: Fraction | int | str | None = None,
    budget: ResourceVector | None = None,
    realizer: RealizerSpec | None = None,
    intention: ObserverIntention | None = None,
) -> AffineMeasurementPlanResult | None:
    """Return the least-cost candidate sensor set that recovers the target.

    This plans acquisition; it does not claim the selected sensor has already
    been read. Candidate rows and costs are supplied inputs. The exact planner
    exhaustively checks all bounded subsets and a separate replay verifies
    optimality against the same candidate set and affine Ground.
    """
    if not isinstance(document, AffineGroundDocument):
        raise AffineGroundRefused("sensor planning requires an AffineGroundDocument")

    default_budget = ResourceVector(
        latency_ns=60_000_000_000,
        compute_ops=10_000_000,
        memory_bytes=64 * 1024 * 1024,
        bytes_read=MAX_WINDOW,
        communication_bytes=0,
        verification_ops=10_000_000,
        recovery_ops=1_000_000,
    )
    try:
        selection = minimum_cost_affine_sensors(
            prime=document.prime,
            state_dimension=document.state_dimension,
            base_observation=document.observation_matrix,
            actions=document.actions,
            options=options,
            required_observation=required_observation,
            max_cost=max_cost,
        )
    except (TypeError, ValueError, RuntimeError, ZeroDivisionError) as error:
        raise AffineGroundRefused(f"affine sensor selection refused: {error}") from error

    if selection is None:
        return None

    if intention is not None:
        if not isinstance(intention, ObserverIntention):
            raise AffineGroundRefused("intention must be an ObserverIntention")
        if budget is not None and budget.digest != intention.budget.digest:
            raise AffineGroundRefused("explicit budget differs from supplied intention budget")
        if (
            intention.ground.digest != document.ground.ref.digest
            or intention.subject.digest != document.data_ground.source.digest
            or intention.task != "select-minimum-cost-affine-sensors"
            or intention.coordinate_domain
            != f"GF({document.prime})^{document.state_dimension}.affine-action-word.v1"
            or intention.projection != ("required-observation",)
            or intention.action_alphabet != document.action_names
            or intention.horizon is not None
            or intention.authority_requirements != (
                "read-source",
                "enumerate-candidate-sensor-subsets",
                "select-minimum-acquisition-cost-observer",
            )
            or thaw_json(intention.observation)
            != _intention_observation(document, selection)
        ):
            raise AffineGroundRefused(
                "ObserverIntention does not match this affine sensor selection"
            )
        budget_value = intention.budget
    else:
        budget_value = budget or default_budget

    if len(document.data_ground.data) > budget_value.bytes_read:
        raise AffineGroundRefused("observed source exceeds the intention byte-read budget")

    started = time.perf_counter_ns()
    payload = _measurement_payload(document, selection)
    output_digest = canonical_digest(
        "structural-vision.affine-measurement-output.v1", payload
    )
    representation = RepresentationRef.from_payload(
        "structural-vision.affine-minimum-cost-sensor-plan",
        "1",
        {
            "source": document.data_ground.source.to_dict(),
            "lens": document.lens_view.contract.to_dict(),
            "plan_digest": canonical_digest(
                "structural-vision.affine-measurement-plan.v1",
                selection.to_dict(),
            ),
        },
    )
    intention_value = intention or ObserverIntention(
        ground=document.ground.ref,
        subject=document.data_ground.source,
        task="select-minimum-cost-affine-sensors",
        observation=_intention_observation(document, selection),
        coordinate_domain=f"GF({document.prime})^{document.state_dimension}.affine-action-word.v1",
        projection=("required-observation",),
        action_alphabet=document.action_names,
        horizon=None,
        budget=budget_value,
        authority_requirements=(
            "read-source",
            "enumerate-candidate-sensor-subsets",
            "select-minimum-acquisition-cost-observer",
        ),
    )

    elapsed = time.perf_counter_ns() - started
    resources = ResourceVector(
        latency_ns=elapsed,
        bytes_read=len(document.data_ground.data),
    )
    if not resources.within(budget_value):
        raise AffineGroundRefused("affine sensor selection exceeded the declared resource budget")

    capabilities = (
        "exhaustive-affine-sensor-subset-search",
        "exact-prime-field-observer-closure",
        "target-observation-factorization",
        "independent-optimality-replay",
    )
    if realizer is not None and (
        not set(capabilities).issubset(set(realizer.capabilities))
        or realizer.numerical_semantics != "exact-finite-field-and-rational-cost"
    ):
        raise AffineGroundRefused("supplied realizer omits required affine sensor planning capabilities")
    realizer_value = realizer or RealizerSpec(
        "structural-vision.python-exact-affine-sensor-planner",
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
        output_digest=output_digest,
        evidence_scope=(
            "complete-affine-prime-field-ground;"
            "exhaustive-candidate-subset-search;"
            "minimum-declared-sensor-cost;"
            "target-observation-preserved"
        ),
        witnesses=_selection_witnesses(selection),
        resources=resources,
        metadata={
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "candidate_sensor_count": len(selection.options),
            "selected_sensor_count": len(selection.selected_names),
            "selected_sensor_names": list(selection.selected_names),
            "total_declared_sensor_cost": _fraction_text(selection.total_cost),
            "searched_subsets": selection.searched_subsets,
            "observable_dimension": selection.quotient.observable_dimension,
            "dimension_reduction": (
                document.state_dimension - selection.quotient.observable_dimension
            ),
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": ["latency_ns", "bytes_read"],
        },
    )
    result = AffineMeasurementPlanResult(
        source_observation=document.source_observation,
        document_ground=document,
        intention=intention_value,
        representation=representation,
        selection=selection,
        receipt=receipt,
        result_payload=payload,
    )
    if not result.verify(document):
        raise RuntimeError("affine sensor plan failed independent source/optimality replay")
    return result


__all__ = [
    "AffineMeasurementPlanResult",
    "plan_affine_sensor_selection",
]

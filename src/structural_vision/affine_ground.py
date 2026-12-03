"""Source-bound affine Grounds and exact prime-field observer receipts."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Mapping

from .affine_observer import (
    AffineAction,
    AffineObservableQuotient,
    MAX_AFFINE_ACTIONS,
    MAX_AFFINE_DIMENSION,
    MAX_AFFINE_OBSERVATIONS,
    PrimeField,
    affine_observable_quotient,
)
from .contracts import (
    EpistemicStatus,
    GroundRef,
    GroundSpec,
    ObserverIntention,
    ObservationReceipt,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    canonical_digest,
)
from .contracts.canonical import ContractError, freeze_mapping, thaw_json
from .data_ground import MAX_WINDOW, DataGround, DataLens, LensView
from .models import Observation


AFFINE_GROUND_SCHEMA = "structural-vision.affine-ground.v1"


class AffineGroundRefused(ValueError):
    """An affine Ground declaration or observer request is invalid."""


def _exact_integer(value: Any, name: str) -> int:
    if type(value) is int:
        return value
    from fractions import Fraction
    if isinstance(value, Fraction) and value.denominator == 1:
        return value.numerator
    raise AffineGroundRefused(f"{name} must be an exact integer")


def _sequence(value: Any, name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise AffineGroundRefused(f"{name} must be a sequence")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class AffineGroundDocument:
    """A source-linked algebraic Ground over the full vector space GF(p)^n."""

    data_ground: DataGround
    source_observation: Observation
    lens_view: LensView
    ground: GroundSpec
    prime: int
    state_dimension: int
    observation_matrix: tuple[tuple[Any, ...], ...]
    actions: tuple[AffineAction, ...]

    @classmethod
    def from_data_ground(cls, data_ground: DataGround) -> "AffineGroundDocument":
        if not isinstance(data_ground, DataGround):
            raise AffineGroundRefused("affine Ground construction requires a DataGround")
        try:
            source_observation = data_ground.to_observation()
            lens_view = data_ground.interpret(DataLens("json"))
        except (TypeError, ValueError) as error:
            raise AffineGroundRefused(f"could not interpret affine Ground JSON: {error}") from error

        payload = lens_view.value
        if not isinstance(payload, Mapping):
            raise AffineGroundRefused("affine Ground JSON root must be an object")
        required = {
            "schema",
            "ground_id",
            "revision",
            "prime",
            "state_dimension",
            "observation",
            "actions",
        }
        if set(payload) != required:
            raise AffineGroundRefused("affine Ground fields must match the declared schema exactly")
        if payload.get("schema") != AFFINE_GROUND_SCHEMA:
            raise AffineGroundRefused(f"expected schema {AFFINE_GROUND_SCHEMA!r}")

        ground_id = payload.get("ground_id")
        revision = payload.get("revision")
        if type(ground_id) is not str or not ground_id.strip():
            raise AffineGroundRefused("ground_id must be a non-empty string")
        if type(revision) is not str or not revision.strip():
            raise AffineGroundRefused("revision must be a non-empty string")

        prime = _exact_integer(payload.get("prime"), "prime")
        state_dimension = _exact_integer(
            payload.get("state_dimension"), "state_dimension"
        )
        if not 1 <= state_dimension <= MAX_AFFINE_DIMENSION:
            raise AffineGroundRefused(
                f"state_dimension must be within 1..{MAX_AFFINE_DIMENSION}"
            )
        try:
            field = PrimeField(prime)
        except (TypeError, ValueError) as error:
            raise AffineGroundRefused(f"invalid prime field: {error}") from error

        raw_observation = _sequence(payload.get("observation"), "observation")
        if not 1 <= len(raw_observation) <= MAX_AFFINE_OBSERVATIONS:
            raise AffineGroundRefused("observation row count is outside its declared limit")
        observation: list[tuple[Any, ...]] = []
        for index, raw_row in enumerate(raw_observation):
            observation.append(
                _sequence(raw_row, f"observation row {index}")
            )
        if any(len(row) != state_dimension for row in observation):
            raise AffineGroundRefused("every observation row must match state_dimension")

        raw_actions = _sequence(payload.get("actions"), "actions")
        if len(raw_actions) > MAX_AFFINE_ACTIONS:
            raise AffineGroundRefused(
                f"action count exceeds {MAX_AFFINE_ACTIONS}"
            )
        actions: list[AffineAction] = []
        for index, item in enumerate(raw_actions):
            if not isinstance(item, Mapping) or set(item) != {"name", "matrix", "bias"}:
                raise AffineGroundRefused(
                    f"action {index} must contain exactly name, matrix, and bias"
                )
            name = item.get("name")
            if type(name) is not str or not name.strip():
                raise AffineGroundRefused(f"action {index} name must be non-empty")
            raw_matrix = _sequence(item.get("matrix"), f"action {name} matrix")
            matrix = tuple(
                _sequence(row, f"action {name} matrix row {row_index}")
                for row_index, row in enumerate(raw_matrix)
            )
            raw_bias = _sequence(item.get("bias"), f"action {name} bias")
            if len(matrix) != state_dimension or any(
                len(row) != state_dimension for row in matrix
            ):
                raise AffineGroundRefused(
                    f"action {name} matrix must be square with state_dimension rows and columns"
                )
            if len(raw_bias) != state_dimension:
                raise AffineGroundRefused(
                    f"action {name} bias must match state_dimension"
                )
            actions.append(AffineAction(name, matrix, raw_bias))

        if len({action.name for action in actions}) != len(actions):
            raise AffineGroundRefused("action names must be unique")
        try:
            normalized = affine_observable_quotient(
                observation,
                tuple(actions),
                prime=prime,
            )
        except (TypeError, ValueError, ZeroDivisionError, RuntimeError) as error:
            raise AffineGroundRefused(f"affine Ground algebra is invalid: {error}") from error

        ground = GroundSpec(
            ground_id=ground_id,
            revision=revision,
            language="structural-vision.affine-prime-field.v1",
            state_space={
                "carrier": f"GF({prime})^{state_dimension}",
                "prime": prime,
                "dimension": state_dimension,
                "observation_rows": len(normalized.observation_matrix),
                "action_names": list(normalized.action_names),
                "finite_state_count": str(prime**state_dimension),
                "explicit_state_enumeration": False,
            },
            transitions=("total-named-affine-action-family",),
            invariants=(
                "prime-field-vector-space",
                "square-action-matrices",
                "action-bias-total",
                "observer-pullback-closure",
            ),
            observers=("declared-linear-observation-matrix",),
            cost_model={
                "method": "exact-finite-field-row-space-closure",
                "maximum_state_dimension": MAX_AFFINE_DIMENSION,
                "maximum_action_count": MAX_AFFINE_ACTIONS,
            },
            evidence={
                "source_ref_digest": data_ground.source.digest,
                "data_ground_digest": data_ground.digest,
                "lens_view_digest": lens_view.digest,
                "source_scope": data_ground.source.scope.value,
                "affine_ground_schema": AFFINE_GROUND_SCHEMA,
            },
        )
        return cls(
            data_ground=data_ground,
            source_observation=source_observation,
            lens_view=lens_view,
            ground=ground,
            prime=prime,
            state_dimension=state_dimension,
            observation_matrix=normalized.observation_matrix,
            actions=normalized.actions,
        )

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(action.name for action in self.actions)

    def observe_affine(
        self,
        *,
        budget: ResourceVector | None = None,
        realizer: RealizerSpec | None = None,
        intention: ObserverIntention | None = None,
    ) -> "AffineObserverResult":
        return observe_affine_ground(
            self,
            budget=budget,
            realizer=realizer,
            intention=intention,
        )


def _affine_witnesses(
    quotient: AffineObservableQuotient,
) -> tuple[str, ...]:
    basis = [list(row) for row in quotient.basis]
    digests: list[str] = []
    for action, reduced, reduced_bias in zip(
        quotient.actions,
        quotient.quotient_actions,
        quotient.quotient_biases,
    ):
        lhs = {
            "basis": basis,
            "action_matrix": [list(row) for row in action.matrix],
            "product": "B*A",
        }
        rhs = {
            "quotient_action": [list(row) for row in reduced],
            "basis": basis,
            "product": "M*B",
        }
        digests.append(
            canonical_digest(
                "structural-vision.affine-observer-intertwining.v1",
                {
                    "action": action.name,
                    "left": lhs,
                    "right": rhs,
                },
            )
        )
        digests.append(
            canonical_digest(
                "structural-vision.affine-observer-bias.v1",
                {
                    "action": action.name,
                    "source_bias": list(action.bias),
                    "basis": basis,
                    "quotient_bias": list(reduced_bias),
                },
            )
        )
    digests.append(
        canonical_digest(
            "structural-vision.affine-observer-decoder.v1",
            {
                "observation": [list(row) for row in quotient.observation_matrix],
                "decoder": [list(row) for row in quotient.observation_decoder],
                "basis": basis,
            },
        )
    )
    return tuple(digests)


def _affine_result_payload(
    document: AffineGroundDocument,
    quotient: AffineObservableQuotient,
) -> dict[str, Any]:
    return {
        "schema": "structural-vision.affine-observer-result.v1",
        "source_ref_digest": document.data_ground.source.digest,
        "ground_ref": document.ground.ref.to_dict(),
        "quotient": quotient.to_dict(),
        "observable_dimension": quotient.observable_dimension,
        "source_dimension": quotient.state_dimension,
        "dimension_reduction": (
            quotient.state_dimension - quotient.observable_dimension
        ),
        "bias_semantics": "quotient_bias=Basis*SourceBias",
        "transition_semantics": "z'=QuotientAction*z+QuotientBias",
        "decoder_semantics": "SourceObservation=Decoder*z",
    }


@dataclass(frozen=True, slots=True)
class AffineObserverResult:
    """Exact prime-field quotient tied to source evidence and an intention."""

    data_ground: DataGround
    source_observation: Observation
    lens_view: LensView
    ground: GroundSpec
    intention: ObserverIntention
    representation: RepresentationRef
    quotient: AffineObservableQuotient
    receipt: ObservationReceipt
    result_payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "result_payload",
            freeze_mapping(self.result_payload, "result_payload"),
        )

    @property
    def observable_dimension(self) -> int:
        return self.quotient.observable_dimension

    @property
    def dimension_reduction(self) -> int:
        return self.quotient.state_dimension - self.observable_dimension

    def verify(self, document: AffineGroundDocument) -> bool:
        """Rebuild the quotient from the source-linked affine Ground."""
        if not isinstance(document, AffineGroundDocument):
            return False
        expected_observation = {
            "kind": "affine-observable-quotient",
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "observation_matrix_digest": canonical_digest(
                "structural-vision.affine-observation-matrix.v1",
                [list(row) for row in document.observation_matrix],
            ),
            "action_names": list(document.action_names),
            "semantics": "exact-prime-field-affine",
        }
        if (
            document.data_ground.source.digest != self.receipt.source.digest
            or document.data_ground.source.digest != self.lens_view.source.digest
            or document.lens_view.digest != self.lens_view.digest
            or document.source_observation != self.source_observation
            or document.ground.digest != self.ground.digest
            or document.ground.ref.digest != self.intention.ground.digest
            or document.data_ground.source.digest != self.intention.subject.digest
            or self.receipt.intention.digest != self.intention.digest
            or self.intention.task != "construct-affine-observable-quotient"
            or self.intention.coordinate_domain != f"GF({document.prime})^{document.state_dimension}.affine-action-word.v1"
            or self.intention.projection != ("linear-observation",)
            or self.intention.action_alphabet != document.action_names
            or self.intention.horizon is not None
            or self.intention.authority_requirements != (
                "read-source",
                "construct-exact-affine-observer-quotient",
            )
            or thaw_json(self.intention.observation) != expected_observation
            or self.receipt.status is not EpistemicStatus.EXACT
            or self.receipt.realizer.numerical_semantics != "exact-finite-field"
            or not {
                "prime-field-observable-row-closure",
                "affine-action-intertwining",
                "affine-bias-projection",
                "observation-decoder",
                "independent-affine-quotient-replay",
            }.issubset(set(self.receipt.realizer.capabilities))
            or self.data_ground.digest != document.data_ground.digest
            or self.data_ground.source.digest != document.data_ground.source.digest
            or not self.receipt.resources.within(self.intention.budget)
        ):
            return False
        try:
            expected_quotient = affine_observable_quotient(
                document.observation_matrix,
                document.actions,
                prime=document.prime,
            )
        except (TypeError, ValueError, ZeroDivisionError, RuntimeError):
            return False
        if expected_quotient != self.quotient:
            return False

        expected_payload = _affine_result_payload(document, expected_quotient)
        expected_representation = RepresentationRef.from_payload(
            "structural-vision.affine-observable-quotient",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "lens": document.lens_view.contract.to_dict(),
                "quotient_digest": canonical_digest(
                    "structural-vision.affine-observer-quotient.v1",
                    expected_quotient.to_dict(),
                ),
            },
        )
        return (
            thaw_json(self.result_payload) == expected_payload
            and self.representation.digest == expected_representation.digest
            and self.receipt.representation.digest == expected_representation.digest
            and self.receipt.output_digest
            == canonical_digest(
                "structural-vision.affine-observer-output.v1",
                expected_payload,
            )
            and self.receipt.evidence_scope
            == "complete-affine-prime-field-ground;exact-observable-quotient;all-action-steps"
            and self.receipt.witnesses == _affine_witnesses(expected_quotient)
            and thaw_json(self.receipt.metadata) == {
                "prime": document.prime,
                "source_dimension": document.state_dimension,
                "observation_count": len(document.observation_matrix),
                "action_count": len(document.actions),
                "observable_dimension": expected_quotient.observable_dimension,
                "dimension_reduction": (
                    document.state_dimension - expected_quotient.observable_dimension
                ),
                "closure_rounds": expected_quotient.closure_rounds,
                "measured_resource_dimensions": ["latency_ns", "bytes_read"],
                "budget_enforced_dimensions": ["latency_ns", "bytes_read"],
            }
            and self.receipt.verify()
        )


def observe_affine_ground(
    document: AffineGroundDocument,
    *,
    budget: ResourceVector | None = None,
    realizer: RealizerSpec | None = None,
    intention: ObserverIntention | None = None,
) -> AffineObserverResult:
    """Construct and receipt an exact affine observer for one algebraic Ground."""
    if not isinstance(document, AffineGroundDocument):
        raise AffineGroundRefused("affine observation requires an AffineGroundDocument")

    default_budget = ResourceVector(
        latency_ns=60_000_000_000,
        compute_ops=10_000_000,
        memory_bytes=64 * 1024 * 1024,
        bytes_read=MAX_WINDOW,
        communication_bytes=0,
        verification_ops=10_000_000,
        recovery_ops=1_000_000,
    )
    expected_observation = {
        "kind": "affine-observable-quotient",
        "prime": document.prime,
        "state_dimension": document.state_dimension,
        "observation_matrix_digest": canonical_digest(
            "structural-vision.affine-observation-matrix.v1",
            [list(row) for row in document.observation_matrix],
        ),
        "action_names": list(document.action_names),
        "semantics": "exact-prime-field-affine",
    }
    if intention is not None:
        if not isinstance(intention, ObserverIntention):
            raise AffineGroundRefused("intention must be an ObserverIntention")
        if budget is not None and budget.digest != intention.budget.digest:
            raise AffineGroundRefused("explicit budget differs from supplied intention budget")
        if (
            intention.ground.digest != document.ground.ref.digest
            or intention.subject.digest != document.data_ground.source.digest
            or intention.task != "construct-affine-observable-quotient"
            or intention.coordinate_domain != f"GF({document.prime})^{document.state_dimension}.affine-action-word.v1"
            or intention.projection != ("linear-observation",)
            or intention.action_alphabet != document.action_names
            or intention.horizon is not None
            or intention.authority_requirements != (
                "read-source",
                "construct-exact-affine-observer-quotient",
            )
            or thaw_json(intention.observation) != expected_observation
        ):
            raise AffineGroundRefused("ObserverIntention does not match this affine Ground")
        budget_value = intention.budget
    else:
        budget_value = budget or default_budget

    if len(document.data_ground.data) > budget_value.bytes_read:
        raise AffineGroundRefused("observed source exceeds the intention byte-read budget")

    started = time.perf_counter_ns()
    try:
        quotient = affine_observable_quotient(
            document.observation_matrix,
            document.actions,
            prime=document.prime,
        )
    except (TypeError, ValueError, ZeroDivisionError, RuntimeError) as error:
        raise AffineGroundRefused(f"affine observer quotient failed: {error}") from error
    result_payload = _affine_result_payload(document, quotient)
    output_digest = canonical_digest(
        "structural-vision.affine-observer-output.v1", result_payload
    )
    representation = RepresentationRef.from_payload(
        "structural-vision.affine-observable-quotient",
        "1",
        {
            "source": document.data_ground.source.to_dict(),
            "lens": document.lens_view.contract.to_dict(),
            "quotient_digest": canonical_digest(
                "structural-vision.affine-observer-quotient.v1",
                quotient.to_dict(),
            ),
        },
    )
    intention_value = intention or ObserverIntention(
        ground=document.ground.ref,
        subject=document.data_ground.source,
        task="construct-affine-observable-quotient",
        observation=expected_observation,
        coordinate_domain=f"GF({document.prime})^{document.state_dimension}.affine-action-word.v1",
        projection=("linear-observation",),
        action_alphabet=document.action_names,
        horizon=None,
        budget=budget_value,
        authority_requirements=(
            "read-source",
            "construct-exact-affine-observer-quotient",
        ),
    )
    elapsed = time.perf_counter_ns() - started
    resources = ResourceVector(
        latency_ns=elapsed,
        bytes_read=len(document.data_ground.data),
    )
    if not resources.within(budget_value):
        raise AffineGroundRefused("affine observer execution exceeded the declared resource budget")

    capabilities = (
        "prime-field-observable-row-closure",
        "affine-action-intertwining",
        "affine-bias-projection",
        "observation-decoder",
        "independent-affine-quotient-replay",
    )
    if realizer is not None and (
        not set(capabilities).issubset(set(realizer.capabilities))
        or realizer.numerical_semantics != "exact-finite-field"
    ):
        raise AffineGroundRefused("supplied realizer does not declare the exact affine-observer contract")
    realizer_value = realizer or RealizerSpec(
        "structural-vision.python-prime-field",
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
            "exact-observable-quotient;"
            "all-action-steps"
        ),
        witnesses=_affine_witnesses(quotient),
        resources=resources,
        metadata={
            "prime": document.prime,
            "source_dimension": document.state_dimension,
            "observation_count": len(document.observation_matrix),
            "action_count": len(document.actions),
            "observable_dimension": quotient.observable_dimension,
            "dimension_reduction": (
                document.state_dimension - quotient.observable_dimension
            ),
            "closure_rounds": quotient.closure_rounds,
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": ["latency_ns", "bytes_read"],
        },
    )
    result = AffineObserverResult(
        data_ground=document.data_ground,
        source_observation=document.source_observation,
        lens_view=document.lens_view,
        ground=document.ground,
        intention=intention_value,
        representation=representation,
        quotient=quotient,
        receipt=receipt,
        result_payload=result_payload,
    )
    if not result.verify(document):
        raise RuntimeError("affine observer result failed independent source replay")
    return result


__all__ = [
    "AFFINE_GROUND_SCHEMA",
    "AffineGroundDocument",
    "AffineGroundRefused",
    "AffineObserverResult",
    "observe_affine_ground",
]


    def plan_affine_sensors(
        self,
        options,
        required_observation,
        *,
        max_cost=None,
        budget: ResourceVector | None = None,
        realizer: RealizerSpec | None = None,
        intention: ObserverIntention | None = None,
    ):
        """Plan the least-cost candidate sensor set that recovers the target map."""
        from .affine_measurement_ground import plan_affine_sensor_selection

        return plan_affine_sensor_selection(
            self,
            options,
            required_observation,
            max_cost=max_cost,
            budget=budget,
            realizer=realizer,
            intention=intention,
        )


    def plan_affine_sensors(
        self,
        options,
        required_observation,
        *,
        max_cost=None,
        budget: ResourceVector | None = None,
        realizer: RealizerSpec | None = None,
        intention: ObserverIntention | None = None,
    ):
        """Plan the least-cost candidate sensor set that recovers the target."""
        from .affine_measurement_ground import plan_affine_sensor_selection

        return plan_affine_sensor_selection(
            self,
            options,
            required_observation,
            max_cost=max_cost,
            budget=budget,
            realizer=realizer,
            intention=intention,
        )

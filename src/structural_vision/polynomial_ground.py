"""Source-bound polynomial Grounds and exact Koopman observer receipts."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import time
from typing import Any, Mapping, Sequence

from .contracts import (
    EpistemicStatus,
    GroundSpec,
    ObserverIntention,
    ObservationReceipt,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    canonical_digest,
)
from .contracts.canonical import freeze_mapping, thaw_json
from .data_ground import MAX_WINDOW, DataGround, DataLens, LensView
from .models import Observation
from .polynomial_observer import (
    MAX_POLYNOMIAL_ACTIONS,
    MAX_POLYNOMIAL_OBSERVATIONS,
    MAX_POLYNOMIAL_PRIME,
    MAX_POLYNOMIAL_STATE_DIMENSION,
    Polynomial,
    PolynomialAction,
    PolynomialObservableQuotient,
    PolynomialObserverLimits,
    PolynomialObserverRefused,
    build_polynomial_observer_quotient,
)

POLYNOMIAL_GROUND_SCHEMA = "structural-vision.polynomial-ground.v1"


class PolynomialGroundRefused(ValueError):
    """A polynomial Ground declaration or observer request is invalid."""


def _sequence(value: Any, name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise PolynomialGroundRefused(f"{name} must be a sequence")
    return tuple(value)


def _exact_integer(value: Any, name: str) -> int:
    if type(value) is int:
        return value
    if isinstance(value, Fraction) and value.denominator == 1:
        return value.numerator
    raise PolynomialGroundRefused(f"{name} must be an exact integer")


@dataclass(frozen=True, slots=True)
class PolynomialGroundDocument:
    """A source-linked nonlinear Ground over the full carrier GF(p)^n.

    Polynomial maps are declared as coordinate functions. The source state
    space is never enumerated when an observer is constructed.
    """

    data_ground: DataGround
    source_observation: Observation
    lens_view: LensView
    ground: GroundSpec
    prime: int
    state_dimension: int
    observation_names: tuple[str, ...]
    observations: tuple[Polynomial, ...]
    actions: tuple[PolynomialAction, ...]

    @classmethod
    def from_data_ground(cls, data_ground: DataGround) -> "PolynomialGroundDocument":
        if not isinstance(data_ground, DataGround):
            raise PolynomialGroundRefused(
                "polynomial Ground construction requires a DataGround"
            )
        try:
            source_observation = data_ground.to_observation()
            lens_view = data_ground.interpret(DataLens("json"))
        except (TypeError, ValueError) as error:
            raise PolynomialGroundRefused(
                f"could not interpret polynomial Ground JSON: {error}"
            ) from error

        payload = lens_view.value
        if not isinstance(payload, Mapping):
            raise PolynomialGroundRefused("polynomial Ground JSON root must be an object")
        required = {
            "schema",
            "ground_id",
            "revision",
            "prime",
            "state_dimension",
            "observations",
            "actions",
        }
        if set(payload) != required:
            raise PolynomialGroundRefused(
                "polynomial Ground fields must match the declared schema exactly"
            )
        if payload.get("schema") != POLYNOMIAL_GROUND_SCHEMA:
            raise PolynomialGroundRefused(
                f"expected schema {POLYNOMIAL_GROUND_SCHEMA!r}"
            )

        ground_id = payload.get("ground_id")
        revision = payload.get("revision")
        if type(ground_id) is not str or not ground_id.strip():
            raise PolynomialGroundRefused("ground_id must be a non-empty string")
        if type(revision) is not str or not revision.strip():
            raise PolynomialGroundRefused("revision must be a non-empty string")

        prime = _exact_integer(payload.get("prime"), "prime")
        state_dimension = _exact_integer(
            payload.get("state_dimension"), "state_dimension"
        )
        if not 2 <= prime <= MAX_POLYNOMIAL_PRIME:
            raise PolynomialGroundRefused(
                f"prime must be within 2..{MAX_POLYNOMIAL_PRIME}"
            )
        if not 1 <= state_dimension <= MAX_POLYNOMIAL_STATE_DIMENSION:
            raise PolynomialGroundRefused(
                "state_dimension is outside the polynomial Ground limit"
            )

        try:
            raw_observations = _sequence(
                payload.get("observations"), "observations"
            )
            if not 1 <= len(raw_observations) <= MAX_POLYNOMIAL_OBSERVATIONS:
                raise PolynomialGroundRefused(
                    f"observation count must be within 1..{MAX_POLYNOMIAL_OBSERVATIONS}"
                )
            names: list[str] = []
            observations: list[Polynomial] = []
            for index, item in enumerate(raw_observations):
                if not isinstance(item, Mapping) or set(item) != {"name", "polynomial"}:
                    raise PolynomialGroundRefused(
                        f"observation {index} must contain exactly name and polynomial"
                    )
                name = item.get("name")
                if type(name) is not str or not name.strip():
                    raise PolynomialGroundRefused(
                        f"observation {index} name must be non-empty"
                    )
                if name in names:
                    raise PolynomialGroundRefused("observation names must be unique")
                polynomial = Polynomial.from_records(
                    prime,
                    state_dimension,
                    _sequence(item.get("polynomial"), f"observation {name} polynomial"),
                )
                names.append(name)
                observations.append(polynomial)

            raw_actions = _sequence(payload.get("actions"), "actions")
            if len(raw_actions) > MAX_POLYNOMIAL_ACTIONS:
                raise PolynomialGroundRefused(
                    f"action count exceeds {MAX_POLYNOMIAL_ACTIONS}"
                )
            actions: list[PolynomialAction] = []
            for index, item in enumerate(raw_actions):
                if not isinstance(item, Mapping) or set(item) != {"name", "coordinates"}:
                    raise PolynomialGroundRefused(
                        f"action {index} must contain exactly name and coordinates"
                    )
                name = item.get("name")
                if type(name) is not str or not name.strip():
                    raise PolynomialGroundRefused(
                        f"action {index} name must be non-empty"
                    )
                coordinates_raw = _sequence(
                    item.get("coordinates"), f"action {name} coordinates"
                )
                if len(coordinates_raw) != state_dimension:
                    raise PolynomialGroundRefused(
                        f"action {name} must declare exactly {state_dimension} coordinate functions"
                    )
                coordinates = tuple(
                    Polynomial.from_records(
                        prime,
                        state_dimension,
                        _sequence(
                            records,
                            f"action {name} coordinate {coordinate_index}",
                        ),
                    )
                    for coordinate_index, records in enumerate(coordinates_raw)
                )
                actions.append(PolynomialAction(name, coordinates))

            if len({action.name for action in actions}) != len(actions):
                raise PolynomialGroundRefused("action names must be unique")
        except PolynomialGroundRefused:
            raise
        except (TypeError, ValueError, ZeroDivisionError) as error:
            raise PolynomialGroundRefused(
                f"polynomial Ground declaration is invalid: {error}"
            ) from error

        ground = GroundSpec(
            ground_id=ground_id,
            revision=revision,
            language="structural-vision.reduced-polynomial-prime-field.v1",
            state_space={
                "carrier": f"GF({prime})^{state_dimension}",
                "prime": prime,
                "dimension": state_dimension,
                "finite_state_count": str(prime**state_dimension),
                "explicit_state_enumeration": False,
                "function_algebra": (
                    f"GF({prime})[x_0,...,x_{state_dimension - 1}]"
                    f"/(x_i^{prime}-x_i)"
                ),
                "observation_names": names,
                "action_names": [action.name for action in actions],
            },
            transitions=("total-polynomial-coordinate-maps",),
            invariants=(
                "prime-field-vector-space-carrier",
                "reduced-polynomial-function-representatives",
                "coordinate-map-totality",
                "koopman-pullback-linearity",
            ),
            observers=tuple(f"polynomial:{name}" for name in names),
            cost_model={
                "method": "exact-sparse-polynomial-koopman-closure",
                "maximum_prime": MAX_POLYNOMIAL_PRIME,
                "maximum_state_dimension": MAX_POLYNOMIAL_STATE_DIMENSION,
                "maximum_action_count": MAX_POLYNOMIAL_ACTIONS,
                "maximum_observation_count": MAX_POLYNOMIAL_OBSERVATIONS,
            },
            evidence={
                "source_ref_digest": data_ground.source.digest,
                "data_ground_digest": data_ground.digest,
                "lens_view_digest": lens_view.digest,
                "source_scope": data_ground.source.scope.value,
                "polynomial_ground_schema": POLYNOMIAL_GROUND_SCHEMA,
            },
        )
        return cls(
            data_ground=data_ground,
            source_observation=source_observation,
            lens_view=lens_view,
            ground=ground,
            prime=prime,
            state_dimension=state_dimension,
            observation_names=tuple(names),
            observations=tuple(observations),
            actions=tuple(actions),
        )

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(action.name for action in self.actions)

    def observe_polynomial(
        self,
        observations: Sequence[str] | None = None,
        *,
        limits: PolynomialObserverLimits | None = None,
        budget: ResourceVector | None = None,
        realizer: RealizerSpec | None = None,
        intention: ObserverIntention | None = None,
    ) -> "PolynomialObserverResult":
        return observe_polynomial_ground(
            self,
            observations,
            limits=limits,
            budget=budget,
            realizer=realizer,
            intention=intention,
        )


def _polynomial_request(
    document: PolynomialGroundDocument,
    selected_names: tuple[str, ...],
    limits: PolynomialObserverLimits,
) -> dict[str, Any]:
    return {
        "kind": "polynomial-koopman-observer-quotient",
        "prime": document.prime,
        "state_dimension": document.state_dimension,
        "observations": list(selected_names),
        "closure": "all-finite-action-words",
        "representation": "canonical-reduced-polynomial-functions",
        "limits": limits.to_dict(),
    }


def _quotient_witnesses(
    quotient: PolynomialObservableQuotient,
) -> tuple[str, ...]:
    basis = [
        polynomial.to_dict()
        for polynomial in quotient.basis
    ]
    action_witnesses = []
    for action, matrix in zip(quotient.actions, quotient.action_matrices):
        action_witnesses.append(
            canonical_digest(
                "structural-vision.polynomial-koopman-action.v1",
                {
                    "action": action.name,
                    "coordinate_polynomials": [
                        item.to_dict() for item in action.coordinates
                    ],
                    "basis": basis,
                    "matrix": [list(row) for row in matrix],
                },
            )
        )
    return (
        canonical_digest(
            "structural-vision.polynomial-koopman-basis.v1",
            {
                "prime": quotient.prime,
                "state_dimension": quotient.state_dimension,
                "basis": basis,
            },
        ),
        *action_witnesses,
        canonical_digest(
            "structural-vision.polynomial-koopman-decoder.v1",
            {
                "observations": [
                    item.to_dict() for item in quotient.observations
                ],
                "decoder": [list(row) for row in quotient.observation_decoder],
            },
        ),
    )


def _result_payload(
    document: PolynomialGroundDocument,
    selected_names: tuple[str, ...],
    quotient: PolynomialObservableQuotient,
    verification_work_units: int,
) -> dict[str, Any]:
    return {
        "schema": "structural-vision.polynomial-observer-result.v1",
        "source_ref_digest": document.data_ground.source.digest,
        "ground_ref": document.ground.ref.to_dict(),
        "selected_observations": list(selected_names),
        "quotient": quotient.to_dict(),
        "verification_work_units": verification_work_units,
        "memory_estimate_bytes": quotient.memory_estimate_bytes,
        "memory_estimate_semantics": "deterministic-encoded-structure-estimate-not-process-rss",
    }


@dataclass(frozen=True, slots=True)
class PolynomialObserverResult:
    """Exact Koopman observer quotient bound to source, Ground, and intention."""

    data_ground: DataGround
    source_observation: Observation
    lens_view: LensView
    ground: GroundSpec
    selected_observations: tuple[str, ...]
    quotient: PolynomialObservableQuotient
    verification_work_units: int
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
    def feature_dimension(self) -> int:
        return self.quotient.feature_dimension

    @property
    def source_state_count(self) -> int:
        return self.quotient.source_state_count

    def verify(self, document: PolynomialGroundDocument) -> bool:
        """Re-derive the selected observations and replay the complete closure."""
        if not isinstance(document, PolynomialGroundDocument):
            return False
        expected_request = _polynomial_request(
            document, self.selected_observations, self.quotient.limits
        )
        if (
            document.data_ground.digest != self.data_ground.digest
            or document.data_ground.source.digest != self.receipt.source.digest
            or document.data_ground.source.digest != self.data_ground.source.digest
            or document.lens_view.digest != self.lens_view.digest
            or document.source_observation != self.source_observation
            or document.ground.digest != self.ground.digest
            or document.ground.ref.digest != self.receipt.ground.digest
            or document.ground.ref.digest != self.intention.ground.digest
            or document.data_ground.source.digest != self.intention.subject.digest
            or self.intention.task != "construct-polynomial-observer-quotient"
            or self.intention.coordinate_domain
            != f"GF({document.prime})^{document.state_dimension}.reduced-polynomial-functions.v1"
            or self.intention.projection != self.selected_observations
            or self.intention.action_alphabet != document.action_names
            or self.intention.horizon is not None
            or self.intention.authority_requirements != (
                "read-source",
                "construct-exact-polynomial-koopman-observer",
                "verify-action-closed-feature-span",
            )
            or thaw_json(self.intention.observation) != expected_request
            or self.receipt.intention.digest != self.intention.digest
            or self.receipt.status is not EpistemicStatus.EXACT
            or self.receipt.realizer.numerical_semantics != "exact-finite-field-polynomial"
            or not {
                "finite-prime-field-polynomial-function-algebra",
                "exact-polynomial-action-pullback",
                "minimal-koopman-observer-span",
                "action-matrix-intertwining",
                "observation-decoder",
                "independent-closure-replay",
            }.issubset(set(self.receipt.realizer.capabilities))
            or not self.receipt.resources.within(self.intention.budget)
        ):
            return False
        if any(name not in document.observation_names for name in self.selected_observations):
            return False
        observation_index = {
            name: index for index, name in enumerate(document.observation_names)
        }
        selected_polynomials = tuple(
            document.observations[observation_index[name]]
            for name in self.selected_observations
        )
        try:
            expected = build_polynomial_observer_quotient(
                selected_polynomials,
                document.actions,
                prime=document.prime,
                state_dimension=document.state_dimension,
                limits=self.quotient.limits,
            )
            valid, verify_work = expected.verify_with_work()
        except (TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False
        if not valid or expected != self.quotient:
            return False
        if verify_work != self.verification_work_units:
            return False

        expected_payload = _result_payload(
            document,
            self.selected_observations,
            expected,
            verify_work,
        )
        expected_representation = RepresentationRef.from_payload(
            "structural-vision.polynomial-koopman-observer",
            "1",
            {
                "source": document.data_ground.source.to_dict(),
                "lens": document.lens_view.contract.to_dict(),
                "request": expected_request,
                "quotient_digest": canonical_digest(
                    "structural-vision.polynomial-koopman-quotient.v1",
                    expected.to_dict(),
                ),
            },
        )
        expected_metadata = {
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "source_state_count": str(document.prime ** document.state_dimension),
            "selected_observation_count": len(self.selected_observations),
            "action_count": len(document.actions),
            "feature_dimension": expected.feature_dimension,
            "total_basis_terms": expected.total_basis_terms,
            "construction_work_units": expected.work_units,
            "verification_work_units": verify_work,
            "closure_rounds": expected.closure_rounds,
            "memory_estimate_bytes": expected.memory_estimate_bytes,
            "memory_estimate_semantics": "deterministic-encoded-structure-estimate-not-process-rss",
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": [
                "latency_ns",
                "compute_ops",
                "verification_ops",
                "memory_bytes",
                "bytes_read",
            ],
        }
        return (
            thaw_json(self.result_payload) == expected_payload
            and self.representation.digest == expected_representation.digest
            and self.receipt.representation.digest == expected_representation.digest
            and self.receipt.output_digest
            == canonical_digest(
                "structural-vision.polynomial-observer-output.v1",
                expected_payload,
            )
            and self.receipt.evidence_scope
            == "complete-finite-prime-field-polynomial-ground;minimal-koopman-observer-span;all-finite-action-words"
            and self.receipt.witnesses == _quotient_witnesses(expected)
            and thaw_json(self.receipt.metadata) == expected_metadata
            and self.receipt.verify()
        )


def observe_polynomial_ground(
    document: PolynomialGroundDocument,
    observations: Sequence[str] | None = None,
    *,
    limits: PolynomialObserverLimits | None = None,
    budget: ResourceVector | None = None,
    realizer: RealizerSpec | None = None,
    intention: ObserverIntention | None = None,
) -> PolynomialObserverResult:
    """Construct a source-bound exact Koopman observer for selected functions."""
    if not isinstance(document, PolynomialGroundDocument):
        raise PolynomialGroundRefused(
            "polynomial observation requires a PolynomialGroundDocument"
        )
    if observations is None:
        selected_names = document.observation_names
    else:
        selected_names = _sequence(observations, "selected observations")
    if (
        not selected_names
        or any(type(name) is not str or name not in document.observation_names for name in selected_names)
        or len(selected_names) != len(set(selected_names))
    ):
        raise PolynomialGroundRefused(
            "selected observations must be unique declared observation names"
        )
    limits_value = limits or PolynomialObserverLimits()
    if not isinstance(limits_value, PolynomialObserverLimits):
        raise PolynomialGroundRefused("limits must be a PolynomialObserverLimits")
    expected_request = _polynomial_request(document, selected_names, limits_value)

    default_budget = ResourceVector(
        latency_ns=60_000_000_000,
        compute_ops=limits_value.max_work_units,
        memory_bytes=64 * 1024 * 1024,
        bytes_read=MAX_WINDOW,
        communication_bytes=0,
        verification_ops=limits_value.max_work_units,
        recovery_ops=1_000_000,
    )
    if intention is not None:
        if not isinstance(intention, ObserverIntention):
            raise PolynomialGroundRefused("intention must be an ObserverIntention")
        if budget is not None and budget.digest != intention.budget.digest:
            raise PolynomialGroundRefused(
                "explicit budget differs from supplied intention budget"
            )
        if (
            intention.ground.digest != document.ground.ref.digest
            or intention.subject.digest != document.data_ground.source.digest
            or intention.task != "construct-polynomial-observer-quotient"
            or intention.coordinate_domain
            != f"GF({document.prime})^{document.state_dimension}.reduced-polynomial-functions.v1"
            or intention.projection != selected_names
            or intention.action_alphabet != document.action_names
            or intention.horizon is not None
            or intention.authority_requirements != (
                "read-source",
                "construct-exact-polynomial-koopman-observer",
                "verify-action-closed-feature-span",
            )
            or thaw_json(intention.observation) != expected_request
        ):
            raise PolynomialGroundRefused(
                "ObserverIntention does not match this polynomial Ground request"
            )
        budget_value = intention.budget
    else:
        budget_value = budget or default_budget
    if len(document.data_ground.data) > budget_value.bytes_read:
        raise PolynomialGroundRefused(
            "observed source exceeds the intention byte-read budget"
        )

    index = {name: position for position, name in enumerate(document.observation_names)}
    selected_polynomials = tuple(
        document.observations[index[name]] for name in selected_names
    )
    started = time.perf_counter_ns()
    try:
        quotient = build_polynomial_observer_quotient(
            selected_polynomials,
            document.actions,
            prime=document.prime,
            state_dimension=document.state_dimension,
            limits=limits_value,
        )
        valid, verification_work = quotient.verify_with_work()
        if not valid:
            raise RuntimeError("polynomial quotient failed independent closure replay")
    except (TypeError, ValueError, RuntimeError, ZeroDivisionError) as error:
        raise PolynomialGroundRefused(
            f"polynomial Koopman observer refused: {error}"
        ) from error

    payload = _result_payload(
        document,
        selected_names,
        quotient,
        verification_work,
    )
    representation = RepresentationRef.from_payload(
        "structural-vision.polynomial-koopman-observer",
        "1",
        {
            "source": document.data_ground.source.to_dict(),
            "lens": document.lens_view.contract.to_dict(),
            "request": expected_request,
            "quotient_digest": canonical_digest(
                "structural-vision.polynomial-koopman-quotient.v1",
                quotient.to_dict(),
            ),
        },
    )
    intention_value = intention or ObserverIntention(
        ground=document.ground.ref,
        subject=document.data_ground.source,
        task="construct-polynomial-observer-quotient",
        observation=expected_request,
        coordinate_domain=f"GF({document.prime})^{document.state_dimension}.reduced-polynomial-functions.v1",
        projection=selected_names,
        action_alphabet=document.action_names,
        horizon=None,
        budget=budget_value,
        authority_requirements=(
            "read-source",
            "construct-exact-polynomial-koopman-observer",
            "verify-action-closed-feature-span",
        ),
    )

    elapsed = time.perf_counter_ns() - started
    memory_estimate = quotient.memory_estimate_bytes
    resources = ResourceVector(
        latency_ns=elapsed,
        compute_ops=quotient.work_units,
        memory_bytes=memory_estimate,
        bytes_read=len(document.data_ground.data),
        verification_ops=verification_work,
    )
    if not resources.within(budget_value):
        raise PolynomialGroundRefused(
            "polynomial observer exceeded the declared compute, verification, memory, or I/O budget"
        )

    capabilities = (
        "finite-prime-field-polynomial-function-algebra",
        "exact-polynomial-action-pullback",
        "minimal-koopman-observer-span",
        "action-matrix-intertwining",
        "observation-decoder",
        "independent-closure-replay",
    )
    if realizer is not None and (
        not set(capabilities).issubset(set(realizer.capabilities))
        or realizer.numerical_semantics != "exact-finite-field-polynomial"
    ):
        raise PolynomialGroundRefused(
            "supplied realizer omits exact polynomial observer capabilities"
        )
    realizer_value = realizer or RealizerSpec(
        "structural-vision.python-polynomial-koopman",
        "1",
        capabilities,
        numerical_semantics="exact-finite-field-polynomial",
        evidence_tier="local",
    )
    receipt = ObservationReceipt(
        source=document.data_ground.source,
        representation=representation,
        ground=document.ground.ref,
        intention=intention_value,
        realizer=realizer_value,
        status=EpistemicStatus.EXACT,
        output_digest=canonical_digest(
            "structural-vision.polynomial-observer-output.v1",
            payload,
        ),
        evidence_scope=(
            "complete-finite-prime-field-polynomial-ground;"
            "minimal-koopman-observer-span;"
            "all-finite-action-words"
        ),
        witnesses=_quotient_witnesses(quotient),
        resources=resources,
        metadata={
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "source_state_count": str(document.prime ** document.state_dimension),
            "selected_observation_count": len(selected_names),
            "action_count": len(document.actions),
            "feature_dimension": quotient.feature_dimension,
            "total_basis_terms": quotient.total_basis_terms,
            "construction_work_units": quotient.work_units,
            "verification_work_units": verification_work,
            "closure_rounds": quotient.closure_rounds,
            "memory_estimate_bytes": memory_estimate,
            "memory_estimate_semantics": "deterministic-encoded-structure-estimate-not-process-rss",
            "measured_resource_dimensions": ["latency_ns", "bytes_read"],
            "budget_enforced_dimensions": [
                "latency_ns",
                "compute_ops",
                "verification_ops",
                "memory_bytes",
                "bytes_read",
            ],
        },
    )
    result = PolynomialObserverResult(
        data_ground=document.data_ground,
        source_observation=document.source_observation,
        lens_view=document.lens_view,
        ground=document.ground,
        selected_observations=selected_names,
        quotient=quotient,
        verification_work_units=verification_work,
        intention=intention_value,
        representation=representation,
        receipt=receipt,
        result_payload=payload,
    )
    if not result.verify(document):
        raise RuntimeError("polynomial observer result failed independent source replay")
    return result


__all__ = [
    "POLYNOMIAL_GROUND_SCHEMA",
    "PolynomialGroundDocument",
    "PolynomialGroundRefused",
    "PolynomialObserverResult",
    "observe_polynomial_ground",
]

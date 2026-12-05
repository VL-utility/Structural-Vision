"""Source-bound polynomial transition identification from exact trace evidence.

The Ground describes a bounded-degree hypothesis class over a finite prime
field. The identification result describes the complete affine family of
polynomial action laws that agree with the admitted samples. A unique result
is unique only inside that declared class; it is not a proof that the class
faithfully models an external physical process.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    canonical_bytes,
    canonical_digest,
)
from .contracts.canonical import freeze_mapping, thaw_json
from .data_ground import MAX_WINDOW, DataGround, DataLens, LensView
from .models import Observation
from .polynomial_identification import (
    MAX_POLYNOMIAL_IDENTIFICATION_SAMPLES,
    PolynomialIdentificationLimits,
    PolynomialIdentificationRefused,
    PolynomialIdentificationResult,
    PolynomialTransitionSample,
    identify_polynomial_actions,
)
from .polynomial_observer import (
    MAX_POLYNOMIAL_ACTIONS,
    MAX_POLYNOMIAL_PRIME,
    MAX_POLYNOMIAL_STATE_DIMENSION,
    PrimeField,
    PolynomialAction,
)

POLYNOMIAL_TRACE_GROUND_SCHEMA = "structural-vision.polynomial-trace-ground.v1"
POLYNOMIAL_TRACE_RESULT_SCHEMA = "structural-vision.polynomial-trace-identification-result.v1"
_IDENTIFICATION_CAPABILITIES = (
    "exact-prime-field-trace-interpolation",
    "bounded-degree-polynomial-hypothesis-class",
    "complete-affine-coefficient-solution-family",
    "nullspace-based-distinguishing-inputs",
    "rank-complete-nullspace-recovery-query-basis",
    "deterministic-identification-replay",
)


class PolynomialTraceGroundRefused(ValueError):
    """A trace Ground, identification request, or candidate materialization is invalid."""


def _sequence(value: Any, name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise PolynomialTraceGroundRefused(f"{name} must be a sequence")
    return tuple(value)


def _exact_integer(value: Any, name: str) -> int:
    if type(value) is int:
        return value
    # DataGround's strict JSON lens preserves all JSON numbers as exact Fractions.
    from fractions import Fraction

    if isinstance(value, Fraction) and value.denominator == 1:
        return value.numerator
    raise PolynomialTraceGroundRefused(f"{name} must be an exact integer")


def _default_budget() -> ResourceVector:
    return ResourceVector(
        latency_ns=120_000_000_000,
        compute_ops=20_000_000,
        memory_bytes=64 * 1024 * 1024,
        bytes_read=MAX_WINDOW,
        verification_ops=20_000_000,
    )


def _request_payload(
    document: "PolynomialTraceGroundDocument",
    limits: PolynomialIdentificationLimits,
) -> dict[str, Any]:
    return {
        "kind": "exact-polynomial-transition-identification",
        "prime": document.prime,
        "state_dimension": document.state_dimension,
        "max_total_degree": document.max_total_degree,
        "action_names": list(document.action_names),
        "sample_count": len(document.samples),
        "hypothesis_scope": "all-reduced-polynomials-of-declared-total-degree-or-less",
        "solution_contract": "complete-affine-family-with-distinguishing-inputs",
        "limits": limits.to_dict(),
    }


def _evidence_scope(document: "PolynomialTraceGroundDocument") -> str:
    return (
        "admitted-source-transition-traces;"
        "exact-prime-field-arithmetic;"
        f"reduced-polynomial-total-degree-at-most-{document.max_total_degree};"
        "uniqueness-relative-to-declared-hypothesis-class"
    )


def _witnesses(
    identification: PolynomialIdentificationResult,
) -> tuple[str, ...]:
    distinguishing = tuple(
        canonical_digest(
            "structural-vision.polynomial-trace-distinguishing-query.v1",
            query.to_dict(),
        )
        for query in identification.distinguishing_queries
    )
    recovery = tuple(
        canonical_digest(
            "structural-vision.polynomial-trace-recovery-query.v1",
            query.to_dict(),
        )
        for query in identification.recovery_queries
    )
    return distinguishing + recovery


def _memory_estimate(identification: PolynomialIdentificationResult) -> int:
    # This is a deterministic serialized-artifact proxy, not process RSS.
    return len(canonical_bytes(identification.to_dict()))


def _result_payload(
    document: "PolynomialTraceGroundDocument",
    identification: PolynomialIdentificationResult,
    verification_work_units: int,
) -> dict[str, Any]:
    return {
        "schema": POLYNOMIAL_TRACE_RESULT_SCHEMA,
        "source_ref_digest": document.data_ground.source.digest,
        "data_ground_digest": document.data_ground.digest,
        "lens_view_digest": document.lens_view.digest,
        "ground_ref": document.ground.ref.to_dict(),
        "identification": identification.to_dict(),
        "verification_work_units": verification_work_units,
        "memory_estimate_bytes": _memory_estimate(identification),
        "memory_estimate_semantics": (
            "deterministic-serialized-artifact-size-proxy-not-process-rss"
        ),
        "claim_boundary": (
            "exactness-and-uniqueness-are-relative-to-the-admitted-traces-"
            "and-declared-polynomial-hypothesis-class"
        ),
    }


def _receipt_metadata(
    document: "PolynomialTraceGroundDocument",
    identification: PolynomialIdentificationResult,
    verification_work_units: int,
    memory_estimate_bytes: int,
) -> dict[str, Any]:
    return {
        "prime": document.prime,
        "state_dimension": document.state_dimension,
        "max_total_degree": document.max_total_degree,
        "action_count": len(document.action_names),
        "sample_count": len(document.samples),
        "monomial_count": len(identification.monomials),
        "coordinate_design_ranks": {
            action.action_name: [fit.design_rank for fit in action.coordinates]
            for action in identification.action_fits
        },
        "coordinate_nullities": {
            action.action_name: [
                len(fit.nullspace_basis) for fit in action.coordinates
            ]
            for action in identification.action_fits
        },
        "unique_within_hypothesis_class": identification.unique,
        "distinguishing_query_count": len(identification.distinguishing_queries),
        "recovery_query_count": len(identification.recovery_queries),
        "construction_work_units": identification.work_units,
        "witness_search_work_units": identification.witness_search_units,
        "verification_work_units": verification_work_units,
        "memory_estimate_bytes": memory_estimate_bytes,
        "memory_estimate_semantics": (
            "deterministic-serialized-artifact-size-proxy-not-process-rss"
        ),
        "measured_resource_dimensions": ["latency_ns", "bytes_read"],
        "budget_enforced_dimensions": [
            "latency_ns",
            "compute_ops",
            "verification_ops",
            "memory_bytes",
            "bytes_read",
        ],
        "source_scope": document.data_ground.source.scope.value,
        "claim_boundary": (
            "a-unique-fit-does-not-establish-that-the-declared-hypothesis-class-"
            "contains-the-true-external-system"
        ),
    }


@dataclass(frozen=True, slots=True)
class PolynomialTraceGroundDocument:
    """A source-linked transition sample set and declared polynomial hypothesis class."""

    data_ground: DataGround
    source_observation: Observation
    lens_view: LensView
    ground: GroundSpec
    prime: int
    state_dimension: int
    max_total_degree: int
    action_names: tuple[str, ...]
    samples: tuple[PolynomialTransitionSample, ...]

    @classmethod
    def from_data_ground(
        cls,
        data_ground: DataGround,
    ) -> "PolynomialTraceGroundDocument":
        if not isinstance(data_ground, DataGround):
            raise PolynomialTraceGroundRefused(
                "polynomial trace Ground construction requires a DataGround"
            )
        try:
            source_observation = data_ground.to_observation()
            lens_view = data_ground.interpret(DataLens("json"))
        except (TypeError, ValueError) as error:
            raise PolynomialTraceGroundRefused(
                f"could not interpret polynomial trace JSON: {error}"
            ) from error

        payload = lens_view.value
        if not isinstance(payload, Mapping):
            raise PolynomialTraceGroundRefused(
                "polynomial trace JSON root must be an object"
            )
        required = {
            "schema",
            "ground_id",
            "revision",
            "prime",
            "state_dimension",
            "max_total_degree",
            "action_names",
            "samples",
        }
        if set(payload) != required:
            raise PolynomialTraceGroundRefused(
                "polynomial trace Ground fields must match the schema exactly"
            )
        if payload.get("schema") != POLYNOMIAL_TRACE_GROUND_SCHEMA:
            raise PolynomialTraceGroundRefused(
                f"expected schema {POLYNOMIAL_TRACE_GROUND_SCHEMA!r}"
            )

        ground_id = payload.get("ground_id")
        revision = payload.get("revision")
        if type(ground_id) is not str or not ground_id.strip():
            raise PolynomialTraceGroundRefused(
                "ground_id must be a non-empty string"
            )
        if type(revision) is not str or not revision.strip():
            raise PolynomialTraceGroundRefused(
                "revision must be a non-empty string"
            )

        prime = _exact_integer(payload.get("prime"), "prime")
        state_dimension = _exact_integer(
            payload.get("state_dimension"), "state_dimension"
        )
        max_total_degree = _exact_integer(
            payload.get("max_total_degree"), "max_total_degree"
        )
        try:
            field = PrimeField(prime)
        except (TypeError, ValueError) as error:
            raise PolynomialTraceGroundRefused(
                f"prime must be within 2..{MAX_POLYNOMIAL_PRIME} and prime"
            ) from error
        if not 1 <= state_dimension <= MAX_POLYNOMIAL_STATE_DIMENSION:
            raise PolynomialTraceGroundRefused(
                "state_dimension is outside the polynomial trace Ground limit"
            )
        if not 0 <= max_total_degree <= state_dimension * (prime - 1):
            raise PolynomialTraceGroundRefused(
                "max_total_degree is outside the reduced-polynomial degree range"
            )

        raw_actions = _sequence(payload.get("action_names"), "action_names")
        if not 1 <= len(raw_actions) <= MAX_POLYNOMIAL_ACTIONS:
            raise PolynomialTraceGroundRefused(
                f"action_names must contain 1..{MAX_POLYNOMIAL_ACTIONS} entries"
            )
        if any(type(name) is not str or not name.strip() for name in raw_actions):
            raise PolynomialTraceGroundRefused(
                "action_names must contain non-empty strings"
            )
        action_names = tuple(raw_actions)
        if len(action_names) != len(set(action_names)):
            raise PolynomialTraceGroundRefused("action_names must be unique")

        raw_samples = _sequence(payload.get("samples"), "samples")
        if len(raw_samples) > MAX_POLYNOMIAL_IDENTIFICATION_SAMPLES:
            raise PolynomialTraceGroundRefused(
                "polynomial trace sample count exceeds the admission limit"
            )
        samples: list[PolynomialTransitionSample] = []
        action_set = set(action_names)
        for index, raw in enumerate(raw_samples):
            if not isinstance(raw, Mapping) or set(raw) != {
                "action",
                "state",
                "next_state",
            }:
                raise PolynomialTraceGroundRefused(
                    f"sample {index} must contain exactly action, state, and next_state"
                )
            action = raw.get("action")
            if type(action) is not str or action not in action_set:
                raise PolynomialTraceGroundRefused(
                    f"sample {index} names an undeclared action"
                )
            state_values = _sequence(raw.get("state"), f"sample {index} state")
            next_values = _sequence(
                raw.get("next_state"), f"sample {index} next_state"
            )
            if (
                len(state_values) != state_dimension
                or len(next_values) != state_dimension
            ):
                raise PolynomialTraceGroundRefused(
                    f"sample {index} state vectors must match state_dimension"
                )
            try:
                state = tuple(field.coerce(value) for value in state_values)
                next_state = tuple(
                    field.coerce(value) for value in next_values
                )
                samples.append(
                    PolynomialTransitionSample(action, state, next_state)
                )
            except (TypeError, ValueError, ZeroDivisionError) as error:
                raise PolynomialTraceGroundRefused(
                    f"sample {index} contains an invalid exact prime-field scalar: {error}"
                ) from error

        observers = tuple(
            f"transition-coordinate:{action}:{coordinate}"
            for action in action_names
            for coordinate in range(state_dimension)
        )
        ground = GroundSpec(
            ground_id=ground_id,
            revision=revision,
            language="structural-vision.polynomial-trace-hypothesis.v1",
            state_space={
                "carrier": f"GF({prime})^{state_dimension}",
                "prime": prime,
                "dimension": state_dimension,
                "finite_state_count": str(prime**state_dimension),
                "explicit_state_enumeration": False,
                "hypothesis": "reduced-polynomial-coordinate-maps",
                "maximum_total_degree": max_total_degree,
                "action_names": list(action_names),
            },
            transitions=action_names,
            invariants=(
                "prime-field-vector-space-carrier",
                "reduced-monomial-exponents",
                "declared-total-degree-bound",
                "source-traces-are-sample-evidence-not-a-complete-system-proof",
            ),
            observers=observers,
            cost_model={
                "method": "exact-finite-field-polynomial-trace-identification",
                "maximum_prime": MAX_POLYNOMIAL_PRIME,
                "maximum_state_dimension": MAX_POLYNOMIAL_STATE_DIMENSION,
                "maximum_action_count": MAX_POLYNOMIAL_ACTIONS,
                "maximum_sample_count": MAX_POLYNOMIAL_IDENTIFICATION_SAMPLES,
            },
            evidence={
                "source_ref_digest": data_ground.source.digest,
                "data_ground_digest": data_ground.digest,
                "lens_view_digest": lens_view.digest,
                "source_scope": data_ground.source.scope.value,
                "polynomial_trace_schema": POLYNOMIAL_TRACE_GROUND_SCHEMA,
                "sample_count": len(samples),
            },
        )
        return cls(
            data_ground=data_ground,
            source_observation=source_observation,
            lens_view=lens_view,
            ground=ground,
            prime=prime,
            state_dimension=state_dimension,
            max_total_degree=max_total_degree,
            action_names=action_names,
            samples=tuple(samples),
        )

    def identify(
        self,
        *,
        limits: PolynomialIdentificationLimits | None = None,
        budget: ResourceVector | None = None,
    ) -> "PolynomialTraceIdentificationResult":
        return identify_polynomial_trace_ground(
            self,
            limits=limits,
            budget=budget,
        )


@dataclass(frozen=True, slots=True)
class PolynomialTraceIdentificationResult:
    """Complete trace-fit solution family, source-bound intention, and receipt."""

    data_ground: DataGround
    source_observation: Observation
    lens_view: LensView
    ground: GroundSpec
    identification: PolynomialIdentificationResult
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
    def unique(self) -> bool:
        return self.identification.unique

    @property
    def status(self) -> EpistemicStatus:
        return (
            EpistemicStatus.EXACT
            if self.identification.unique
            else EpistemicStatus.INDETERMINATE
        )

    @property
    def candidate_actions(self) -> tuple[PolynomialAction, ...]:
        return self.identification.candidate_actions

    @property
    def distinguishing_queries(self):
        return self.identification.distinguishing_queries

    @property
    def recovery_queries(self):
        return self.identification.recovery_queries

    def verify(self, document: PolynomialTraceGroundDocument) -> bool:
        """Reconstruct the exact solution family and verify every bound identity."""
        if not isinstance(document, PolynomialTraceGroundDocument):
            return False
        try:
            expected_request = _request_payload(
                document, self.identification.limits
            )
            expected_identification = identify_polynomial_actions(
                document.samples,
                document.action_names,
                prime=document.prime,
                state_dimension=document.state_dimension,
                max_total_degree=document.max_total_degree,
                limits=self.identification.limits,
            )
            verification_work = expected_identification.work_units
            if (
                expected_identification != self.identification
                or not expected_identification.verify(
                    document.samples, document.action_names
                )
            ):
                return False
            expected_payload = _result_payload(
                document, expected_identification, verification_work
            )
            expected_representation = RepresentationRef.from_payload(
                "structural-vision.polynomial-trace-identification",
                "1",
                {
                    "source": document.data_ground.source.to_dict(),
                    "lens": document.lens_view.contract.to_dict(),
                    "request": expected_request,
                    "identification_digest": canonical_digest(
                        "structural-vision.polynomial-identification.v1",
                        expected_identification.to_dict(),
                    ),
                },
            )
            memory_estimate = _memory_estimate(expected_identification)
            expected_metadata = _receipt_metadata(
                document,
                expected_identification,
                verification_work,
                memory_estimate,
            )
            expected_status = (
                EpistemicStatus.EXACT
                if expected_identification.unique
                else EpistemicStatus.INDETERMINATE
            )
        except (KeyError, TypeError, ValueError, RuntimeError, ZeroDivisionError):
            return False

        return (
            self.data_ground.digest == document.data_ground.digest
            and self.source_observation == document.source_observation
            and self.lens_view.digest == document.lens_view.digest
            and self.ground.digest == document.ground.digest
            and self.identification.prime == document.prime
            and self.identification.state_dimension == document.state_dimension
            and self.intention.ground.digest == document.ground.ref.digest
            and self.intention.subject.digest == document.data_ground.source.digest
            and self.intention.task == "identify-polynomial-actions-from-traces"
            and self.intention.coordinate_domain
            == f"GF({document.prime})^{document.state_dimension}"
            and self.intention.projection == document.action_names
            and self.intention.action_alphabet == document.action_names
            and self.intention.horizon is None
            and thaw_json(self.intention.observation) == expected_request
            and self.receipt.intention.digest == self.intention.digest
            and self.receipt.source.digest == document.data_ground.source.digest
            and self.receipt.ground.digest == document.ground.ref.digest
            and self.receipt.representation.digest == expected_representation.digest
            and self.representation.digest == expected_representation.digest
            and self.receipt.status is expected_status
            and self.receipt.evidence_scope == _evidence_scope(document)
            and self.receipt.witnesses == _witnesses(expected_identification)
            and self.receipt.output_digest
            == canonical_digest(
                "structural-vision.polynomial-trace-identification-output.v1",
                expected_payload,
            )
            and thaw_json(self.result_payload) == expected_payload
            and thaw_json(self.receipt.metadata) == expected_metadata
            and self.receipt.realizer.numerical_semantics
            == "exact-finite-field-polynomial-identification"
            and set(_IDENTIFICATION_CAPABILITIES).issubset(
                set(self.receipt.realizer.capabilities)
            )
            and self.receipt.resources.compute_ops
            == expected_identification.work_units
            and self.receipt.resources.verification_ops == verification_work
            and self.receipt.resources.bytes_read == len(document.data_ground.data)
            and self.receipt.resources.memory_bytes == memory_estimate
            and self.receipt.resources.within(self.intention.budget)
            and self.receipt.verify()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": POLYNOMIAL_TRACE_RESULT_SCHEMA,
            "source": self.receipt.source.to_dict(),
            "representation": self.representation.to_dict(),
            "ground": self.receipt.ground.to_dict(),
            "intention": self.intention.to_dict(),
            "status": self.status.value,
            "identification": self.identification.to_dict(),
            "result_payload": thaw_json(self.result_payload),
            "receipt": self.receipt.to_dict(),
        }

    def plan_acquisitions(
        self,
        document: PolynomialTraceGroundDocument,
        options=None,
        **kwargs: Any,
    ):
        """Plan minimum-cost shared action/state measurements for remaining ambiguity."""
        from .polynomial_acquisition_ground import plan_polynomial_trace_acquisitions

        return plan_polynomial_trace_acquisitions(
            document,
            self,
            options,
            **kwargs,
        )

    def discover_acquisition_insights(
        self,
        document: PolynomialTraceGroundDocument,
        options=None,
        **kwargs: Any,
    ):
        """Bind exact weighted acquisition insights to this trace SourceRef."""
        from .polynomial_insight_ground import bind_polynomial_acquisition_insights
        from .polynomial_insight_engine import PolynomialInsightEngine

        engine = kwargs.pop("engine", None) or PolynomialInsightEngine()
        if options is None:
            report = engine.analyze(
                self.identification,
                acquisition_costs=kwargs.pop("acquisition_costs", None),
                default_cost=kwargs.pop("default_cost", 1),
            )
        else:
            if "acquisition_costs" in kwargs or "default_cost" in kwargs:
                raise ValueError("acquisition_costs/default_cost require generated full-carrier options")
            report = engine.analyze(self.identification, options)
        return bind_polynomial_acquisition_insights(
            document, self, report, **kwargs
        )

    def expand_hypothesis_degree(
        self,
        document: PolynomialTraceGroundDocument,
        options=None,
        **kwargs: Any,
    ):
        """Expand this trace fit by one polynomial degree and discover new modes."""
        from .polynomial_hypothesis_expansion import PolynomialHypothesisExpansionEngine
        engine = kwargs.pop("engine", None) or PolynomialHypothesisExpansionEngine()
        return engine.analyze(document, self, options, **kwargs)

    def expand_hypothesis_frontier(
        self,
        document: PolynomialTraceGroundDocument,
        options=None,
        **kwargs: Any,
    ):
        """Traverse adjacent degree classes through the maximum reduced degree."""
        from .polynomial_hypothesis_frontier import PolynomialHypothesisFrontierEngine
        engine = kwargs.pop("engine", None) or PolynomialHypothesisFrontierEngine()
        return engine.analyze(document, self, options, **kwargs)
    def build_candidate_ground(
        self,
        document: PolynomialTraceGroundDocument,
        *,
        ground_id: str | None = None,
        revision: str | None = None,
    ):
        """Materialize a PolynomialGround only when the hypothesis-class fit is unique.

        The generated DataGround carries the original source reference and this
        identification receipt in its provenance. A downstream observer receipt
        therefore has an explicit derivation chain back to the measured traces.
        """
        if not self.verify(document):
            raise PolynomialTraceGroundRefused(
                "cannot materialize a candidate from an invalid identification result"
            )
        if not self.unique:
            raise PolynomialTraceGroundRefused(
                "cannot materialize one transition law: trace identification is underdetermined"
            )

        from .polynomial_ground import (
            POLYNOMIAL_GROUND_SCHEMA,
            PolynomialGroundDocument,
        )

        observations = []
        for coordinate in range(document.state_dimension):
            exponents = [0] * document.state_dimension
            exponents[coordinate] = 1
            observations.append(
                {
                    "name": f"x{coordinate}",
                    "polynomial": [[1, exponents]],
                }
            )
        actions = [
            {
                "name": action.name,
                "coordinates": [
                    polynomial.to_records()
                    for polynomial in action.coordinates
                ],
            }
            for action in self.candidate_actions
        ]
        identified_ground_id = ground_id or (
            f"{document.ground.ground_id}-identified-"
            f"{self.representation.content_digest[:12]}"
        )
        identified_revision = revision or f"{document.ground.revision}.identified"
        payload = {
            "schema": POLYNOMIAL_GROUND_SCHEMA,
            "ground_id": identified_ground_id,
            "revision": identified_revision,
            "prime": document.prime,
            "state_dimension": document.state_dimension,
            "observations": observations,
            "actions": actions,
        }
        raw = canonical_bytes(payload)
        derived_data_ground = DataGround.from_bytes(
            raw,
            source_id=f"{document.data_ground.source.source_id}:identified-model",
            revision=identified_revision,
            provenance={
                "derivation": "unique-bounded-degree-polynomial-trace-identification",
                "parent_source_ref": document.data_ground.source.to_dict(),
                "parent_source_ref_digest": document.data_ground.source.digest,
                "parent_ground_ref": document.ground.ref.to_dict(),
                "identification_representation_digest": self.representation.digest,
                "identification_receipt_digest": self.receipt.receipt_digest,
                "hypothesis_scope": (
                    "all-reduced-polynomials-of-declared-total-degree-or-less"
                ),
                "uniqueness_claim": "unique-within-declared-hypothesis-class",
                "external_model_truth_claim": False,
            },
        )
        return PolynomialGroundDocument.from_data_ground(derived_data_ground)

    def observe_candidate(
        self,
        document: PolynomialTraceGroundDocument,
        observations: Sequence[str] | None = None,
        **kwargs: Any,
    ):
        """Identify, materialize, and reduce the unique candidate model."""
        candidate = self.build_candidate_ground(document)
        return candidate.observe_polynomial(observations, **kwargs)


def identify_polynomial_trace_ground(
    document: PolynomialTraceGroundDocument,
    *,
    limits: PolynomialIdentificationLimits | None = None,
    budget: ResourceVector | None = None,
) -> PolynomialTraceIdentificationResult:
    """Identify the exact affine family of action laws compatible with source traces."""
    if not isinstance(document, PolynomialTraceGroundDocument):
        raise TypeError("document must be a PolynomialTraceGroundDocument")
    selected_limits = limits or PolynomialIdentificationLimits()
    if not isinstance(selected_limits, PolynomialIdentificationLimits):
        raise TypeError("limits must be a PolynomialIdentificationLimits")
    budget_value = budget or _default_budget()
    if not isinstance(budget_value, ResourceVector):
        raise TypeError("budget must be a ResourceVector")

    started = time.perf_counter_ns()
    try:
        identification = identify_polynomial_actions(
            document.samples,
            document.action_names,
            prime=document.prime,
            state_dimension=document.state_dimension,
            max_total_degree=document.max_total_degree,
            limits=selected_limits,
        )
        verification_work = identification.work_units
        if not identification.verify(document.samples, document.action_names):
            raise PolynomialTraceGroundRefused(
                "exact polynomial trace identification failed deterministic replay"
            )
    except PolynomialIdentificationRefused as error:
        raise PolynomialTraceGroundRefused(str(error)) from error

    request = _request_payload(document, selected_limits)
    payload = _result_payload(document, identification, verification_work)
    representation = RepresentationRef.from_payload(
        "structural-vision.polynomial-trace-identification",
        "1",
        {
            "source": document.data_ground.source.to_dict(),
            "lens": document.lens_view.contract.to_dict(),
            "request": request,
            "identification_digest": canonical_digest(
                "structural-vision.polynomial-identification.v1",
                identification.to_dict(),
            ),
        },
    )
    memory_estimate = _memory_estimate(identification)
    resources = ResourceVector(
        latency_ns=time.perf_counter_ns() - started,
        compute_ops=identification.work_units,
        memory_bytes=memory_estimate,
        bytes_read=len(document.data_ground.data),
        verification_ops=verification_work,
    )
    if not resources.within(budget_value):
        raise PolynomialTraceGroundRefused(
            "polynomial trace identification exceeded its declared resource budget"
        )

    intention = ObserverIntention(
        ground=document.ground.ref,
        subject=document.data_ground.source,
        task="identify-polynomial-actions-from-traces",
        observation=request,
        coordinate_domain=f"GF({document.prime})^{document.state_dimension}",
        projection=document.action_names,
        action_alphabet=document.action_names,
        horizon=None,
        budget=budget_value,
        authority_requirements=(
            "read-source",
            "solve-declared-polynomial-hypothesis-class",
            "verify-exact-trace-fit",
            "produce-distinguishing-inputs-for-ambiguity",
        ),
    )
    realizer = RealizerSpec(
        "structural-vision.python-polynomial-trace-identification",
        "1",
        _IDENTIFICATION_CAPABILITIES,
        numerical_semantics="exact-finite-field-polynomial-identification",
        evidence_tier="local",
    )
    status = (
        EpistemicStatus.EXACT
        if identification.unique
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
            "structural-vision.polynomial-trace-identification-output.v1",
            payload,
        ),
        evidence_scope=_evidence_scope(document),
        witnesses=_witnesses(identification),
        resources=resources,
        metadata=_receipt_metadata(
            document,
            identification,
            verification_work,
            memory_estimate,
        ),
    )
    return PolynomialTraceIdentificationResult(
        data_ground=document.data_ground,
        source_observation=document.source_observation,
        lens_view=document.lens_view,
        ground=document.ground,
        identification=identification,
        verification_work_units=verification_work,
        intention=intention,
        representation=representation,
        receipt=receipt,
        result_payload=payload,
    )


__all__ = [
    "POLYNOMIAL_TRACE_GROUND_SCHEMA",
    "POLYNOMIAL_TRACE_RESULT_SCHEMA",
    "PolynomialTraceGroundDocument",
    "PolynomialTraceGroundRefused",
    "PolynomialTraceIdentificationResult",
    "identify_polynomial_trace_ground",
]

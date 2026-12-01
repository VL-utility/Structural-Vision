"""Realizer contracts, Pareto-feasible selection, and verified execution reports."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import time
from typing import Any, Protocol, runtime_checkable

from .contracts import (
    ContractError,
    ObservationReceipt,
    ObserverIntention,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    canonical_bytes,
    canonical_digest,
)
from .contracts.canonical import freeze_mapping, thaw_json
from .data_ground import DataGround, _value_json
from .finite_observer import (
    FiniteGroundDocument,
    FiniteGroundRefused,
)
from .quotient import FiniteObservationSystem


DEFAULT_COST_PREFERENCE = (
    "latency_ns",
    "compute_ops",
    "memory_bytes",
    "bytes_read",
    "verification_ops",
    "communication_bytes",
    "recovery_ops",
)


class RealizationError(RuntimeError):
    """Base class for realizer selection or execution failures."""


class RealizerSelectionError(RealizationError):
    """No registered realizer satisfies the requested operation and cost budget."""


class RealizerVerificationError(RealizationError):
    """A realizer result failed independent contract or output verification."""


@dataclass(frozen=True, slots=True)
class VerifierSpec:
    """Identity of a verifier bound to one exact realizer implementation."""

    verifier_id: str
    revision: str
    realizer_digest: str
    capabilities: tuple[str, ...]

    SCHEMA = "structural-vision.verifier-spec.v1"

    def __post_init__(self) -> None:
        for value, name in (
            (self.verifier_id, "verifier_id"),
            (self.revision, "revision"),
        ):
            if type(value) is not str or not value.strip():
                raise ContractError(f"{name} must be a non-empty string")
        if (
            type(self.realizer_digest) is not str
            or len(self.realizer_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.realizer_digest)
        ):
            raise ContractError("realizer_digest must be a lowercase SHA-256 digest")
        if isinstance(self.capabilities, (str, bytes)):
            raise ContractError("verifier capabilities must be a sequence of labels")
        capabilities = tuple(self.capabilities)
        if (
            not capabilities
            or any(type(item) is not str or not item.strip() for item in capabilities)
            or len(capabilities) != len(set(capabilities))
        ):
            raise ContractError("verifier capabilities must be unique non-empty labels")
        object.__setattr__(self, "capabilities", capabilities)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "verifier_id": self.verifier_id,
            "revision": self.revision,
            "realizer_digest": self.realizer_digest,
            "capabilities": list(self.capabilities),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())


@dataclass(frozen=True, slots=True)
class RealizationRequest:
    """A source-bound request for one operation under one observer intention."""

    operation: str
    data_ground: DataGround
    intention: ObserverIntention

    SCHEMA = "structural-vision.realization-request.v1"

    def __post_init__(self) -> None:
        if type(self.operation) is not str or not self.operation.strip():
            raise ContractError("operation must be a non-empty string")
        if not isinstance(self.data_ground, DataGround):
            raise ContractError("data_ground must be a DataGround")
        if not isinstance(self.intention, ObserverIntention):
            raise ContractError("intention must be an ObserverIntention")
        if self.data_ground.source.digest != self.intention.subject.digest:
            raise ContractError("request DataGround and intention subject identities differ")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "operation": self.operation,
            "data_ground": {
                "source": self.data_ground.source.to_dict(),
                "digest": self.data_ground.digest,
            },
            "intention": self.intention.to_dict(),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())


@dataclass(frozen=True, slots=True)
class RealizationResponse:
    """Backend output, its content digest, and the receipt for the execution."""

    request_digest: str
    realizer: RealizerSpec
    output_payload: Mapping[str, Any]
    output_digest_domain: str
    output_digest: str
    measured_resources: ResourceVector
    receipt: ObservationReceipt

    def __post_init__(self) -> None:
        for digest, name in (
            (self.request_digest, "request_digest"),
            (self.output_digest, "output_digest"),
        ):
            if (
                type(digest) is not str
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ContractError(f"{name} must be a lowercase SHA-256 digest")
        if not isinstance(self.realizer, RealizerSpec):
            raise ContractError("realizer must be a RealizerSpec")
        if not isinstance(self.output_payload, Mapping):
            raise ContractError("output_payload must be a mapping")
        if type(self.output_digest_domain) is not str or not self.output_digest_domain.strip():
            raise ContractError("output_digest_domain must be a non-empty string")
        if not isinstance(self.measured_resources, ResourceVector):
            raise ContractError("measured_resources must be a ResourceVector")
        if not isinstance(self.receipt, ObservationReceipt) or not self.receipt.verify():
            raise ContractError("response must carry a valid ObservationReceipt")
        object.__setattr__(
            self, "output_payload", freeze_mapping(self.output_payload, "output_payload")
        )
        expected = canonical_digest(self.output_digest_domain, thaw_json(self.output_payload))
        if self.output_digest != expected:
            raise ContractError("output_digest does not match output_payload")
        if self.receipt.output_digest != self.output_digest:
            raise ContractError("receipt output digest differs from response output")
        if self.receipt.realizer.digest != self.realizer.digest:
            raise ContractError("receipt realizer identity differs from response realizer")
        if self.receipt.resources != self.measured_resources:
            raise ContractError("receipt resource vector differs from measured resources")

    def verify(self) -> bool:
        expected = canonical_digest(self.output_digest_domain, thaw_json(self.output_payload))
        return (
            self.output_digest == expected
            and self.receipt.verify()
            and self.receipt.output_digest == self.output_digest
            and self.receipt.realizer.digest == self.realizer.digest
            and self.receipt.resources == self.measured_resources
        )


@runtime_checkable
class Realizer(Protocol):
    """Backend contract for feasibility, cost, execution, and independent verification."""

    @property
    def spec(self) -> RealizerSpec:
        ...

    def supports(self, request: RealizationRequest) -> bool:
        ...

    def estimate(self, request: RealizationRequest) -> ResourceVector:
        ...

    def execute(self, request: RealizationRequest) -> RealizationResponse:
        ...

    def checkpoint(self) -> Mapping[str, Any]:
        ...

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        ...

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        ...


@runtime_checkable
class RealizerVerifier(Protocol):
    """Verification authority registered separately from the executing realizer."""

    @property
    def spec(self) -> VerifierSpec:
        ...

    def supports(self, realizer: RealizerSpec, request: RealizationRequest) -> bool:
        ...

    def verify(self, request: RealizationRequest, response: RealizationResponse) -> bool:
        ...

    def checkpoint(self) -> Mapping[str, Any]:
        ...

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        ...

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        ...


@dataclass(frozen=True, slots=True)
class RealizerCandidate:
    """One realizer that supports the operation and fits the declared resource budget."""

    spec: RealizerSpec
    estimated_resources: ResourceVector


@dataclass(frozen=True, slots=True)
class RealizerSelection:
    """Feasible candidates, Pareto frontier, and the deterministically selected backend."""

    request_digest: str
    feasible: tuple[RealizerCandidate, ...]
    pareto_frontier: tuple[RealizerCandidate, ...]
    selected: RealizerCandidate
    preference: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RealizationReport:
    """Verified execution result and separately measured verifier time."""

    selection: RealizerSelection
    response: RealizationResponse
    verifier: VerifierSpec
    verification_latency_ns: int

    def __post_init__(self) -> None:
        if type(self.verification_latency_ns) is not int or self.verification_latency_ns < 0:
            raise ContractError("verification_latency_ns must be a non-negative integer")
        if self.response.request_digest != self.selection.request_digest:
            raise ContractError("response request identity differs from selected request")
        if self.response.realizer.digest != self.selection.selected.spec.digest:
            raise ContractError("response realizer differs from selected backend")
        if self.verifier.realizer_digest != self.response.realizer.digest:
            raise ContractError("verifier is not bound to the selected realizer")
        if not self.response.verify():
            raise ContractError("response integrity verification failed")
        total_latency = (
            self.response.measured_resources.latency_ns + self.verification_latency_ns
        )
        if total_latency > self.response.receipt.intention.budget.latency_ns:
            raise ContractError("execution and verification latency exceed the intention budget")


class RealizerRegistry:
    """Select compatible realizers and require a separately registered verifier."""

    CHECKPOINT_SCHEMA = "structural-vision.realizer-registry-checkpoint.v1"

    def __init__(self) -> None:
        self._realizers: dict[str, Realizer] = {}
        self._verifiers: dict[str, RealizerVerifier] = {}
        self._verifier_for_realizer: dict[str, str] = {}

    def register(
        self,
        realizer: Realizer,
        *,
        verifier: RealizerVerifier | None = None,
    ) -> None:
        if not isinstance(realizer, Realizer):
            raise ContractError("realizer must implement the Structural Vision Realizer protocol")
        spec = realizer.spec
        if not isinstance(spec, RealizerSpec):
            raise ContractError("realizer.spec must be a RealizerSpec")
        if spec.digest in self._realizers:
            raise ContractError("realizer identity is already registered")
        verifier_spec = None
        if verifier is not None:
            if not isinstance(verifier, RealizerVerifier):
                raise ContractError("verifier must implement the Structural Vision RealizerVerifier protocol")
            verifier_spec = verifier.spec
            if not isinstance(verifier_spec, VerifierSpec):
                raise ContractError("verifier.spec must be a VerifierSpec")
            if verifier_spec.realizer_digest != spec.digest:
                raise ContractError("verifier is not bound to the realizer being registered")
            if verifier_spec.digest in self._verifiers:
                raise ContractError("verifier identity is already registered")
            if spec.digest in self._verifier_for_realizer:
                raise ContractError("a verifier is already bound to this realizer")
        self._realizers[spec.digest] = realizer
        if verifier is not None and verifier_spec is not None:
            self._verifiers[verifier_spec.digest] = verifier
            self._verifier_for_realizer[spec.digest] = verifier_spec.digest

    def register_verifier(self, verifier: RealizerVerifier) -> None:
        if not isinstance(verifier, RealizerVerifier):
            raise ContractError("verifier must implement the Structural Vision RealizerVerifier protocol")
        spec = verifier.spec
        if not isinstance(spec, VerifierSpec):
            raise ContractError("verifier.spec must be a VerifierSpec")
        if spec.digest in self._verifiers:
            raise ContractError("verifier identity is already registered")
        if spec.realizer_digest not in self._realizers:
            raise ContractError("verifier must bind an already registered realizer")
        if spec.realizer_digest in self._verifier_for_realizer:
            raise ContractError("a verifier is already bound to this realizer")
        self._verifiers[spec.digest] = verifier
        self._verifier_for_realizer[spec.realizer_digest] = spec.digest

    @staticmethod
    def _dominates(left: ResourceVector, right: ResourceVector) -> bool:
        names = tuple(left.__dataclass_fields__)
        return (
            all(getattr(left, name) <= getattr(right, name) for name in names)
            and any(getattr(left, name) < getattr(right, name) for name in names)
        )

    @classmethod
    def _pareto(
        cls, candidates: tuple[RealizerCandidate, ...]
    ) -> tuple[RealizerCandidate, ...]:
        return tuple(
            candidate
            for candidate in candidates
            if not any(
                cls._dominates(other.estimated_resources, candidate.estimated_resources)
                for other in candidates
                if other.spec.digest != candidate.spec.digest
            )
        )

    def checkpoint(self) -> dict[str, Any]:
        """Collect backend and verifier state under their immutable identities."""
        realizer_snapshots: dict[str, Any] = {}
        for digest, realizer in sorted(self._realizers.items()):
            snapshot = realizer.checkpoint()
            if not isinstance(snapshot, Mapping):
                raise ContractError("realizer checkpoint must be a mapping")
            realizer_snapshots[digest] = dict(snapshot)

        verifier_snapshots: dict[str, Any] = {}
        for digest, verifier in sorted(self._verifiers.items()):
            snapshot = verifier.checkpoint()
            if not isinstance(snapshot, Mapping):
                raise ContractError("verifier checkpoint must be a mapping")
            verifier_snapshots[digest] = dict(snapshot)

        body = {
            "schema": self.CHECKPOINT_SCHEMA,
            "realizers": realizer_snapshots,
            "verifiers": verifier_snapshots,
            "bindings": dict(sorted(self._verifier_for_realizer.items())),
        }
        return {
            **body,
            "checkpoint_digest": canonical_digest(self.CHECKPOINT_SCHEMA, body),
        }

    def restore(self, checkpoint: Mapping[str, Any]) -> None:
        """Validate every backend and verifier snapshot before restoring any state."""
        expected_fields = {
            "schema", "realizers", "verifiers", "bindings", "checkpoint_digest"
        }
        if not isinstance(checkpoint, Mapping) or set(checkpoint) != expected_fields:
            raise RealizationError("realizer registry checkpoint fields are invalid")
        body = {key: checkpoint[key] for key in expected_fields if key != "checkpoint_digest"}
        if (
            checkpoint["schema"] != self.CHECKPOINT_SCHEMA
            or checkpoint["checkpoint_digest"] != canonical_digest(self.CHECKPOINT_SCHEMA, body)
        ):
            raise RealizationError("realizer registry checkpoint digest mismatch")

        realizer_snapshots = checkpoint["realizers"]
        verifier_snapshots = checkpoint["verifiers"]
        bindings = checkpoint["bindings"]
        if not isinstance(realizer_snapshots, Mapping) or set(realizer_snapshots) != set(self._realizers):
            raise RealizationError("realizer registry identities differ from checkpoint")
        if not isinstance(verifier_snapshots, Mapping) or set(verifier_snapshots) != set(self._verifiers):
            raise RealizationError("verifier registry identities differ from checkpoint")
        if not isinstance(bindings, Mapping) or dict(bindings) != self._verifier_for_realizer:
            raise RealizationError("realizer/verifier bindings differ from checkpoint")

        for digest, realizer in sorted(self._realizers.items()):
            snapshot = realizer_snapshots[digest]
            if (
                not isinstance(snapshot, Mapping)
                or realizer.validate_checkpoint(snapshot) is not True
            ):
                raise RealizationError(
                    f"realizer {realizer.spec.realizer_id!r} rejected its checkpoint"
                )
        for digest, verifier in sorted(self._verifiers.items()):
            snapshot = verifier_snapshots[digest]
            if (
                not isinstance(snapshot, Mapping)
                or verifier.validate_checkpoint(snapshot) is not True
            ):
                raise RealizationError(
                    f"verifier {verifier.spec.verifier_id!r} rejected its checkpoint"
                )

        for digest, realizer in sorted(self._realizers.items()):
            realizer.restore(realizer_snapshots[digest])
        for digest, verifier in sorted(self._verifiers.items()):
            verifier.restore(verifier_snapshots[digest])

    def select(
        self,
        request: RealizationRequest,
        *,
        preference: tuple[str, ...] = DEFAULT_COST_PREFERENCE,
    ) -> RealizerSelection:
        if not isinstance(request, RealizationRequest):
            raise ContractError("request must be a RealizationRequest")
        preference = tuple(preference)
        dimensions = set(ResourceVector.__dataclass_fields__)
        if not preference or len(preference) != len(set(preference)) or not set(preference) <= dimensions:
            raise ContractError("preference must be a unique sequence of ResourceVector dimensions")

        feasible: list[RealizerCandidate] = []
        for realizer in self._realizers.values():
            spec = realizer.spec
            if request.operation not in spec.capabilities:
                continue
            if realizer.supports(request) is not True:
                continue
            estimate = realizer.estimate(request)
            if not isinstance(estimate, ResourceVector):
                raise ContractError("realizer estimate must be a ResourceVector")
            if estimate.within(request.intention.budget):
                feasible.append(RealizerCandidate(spec, estimate))

        if not feasible:
            raise RealizerSelectionError(
                f"no registered realizer supports {request.operation!r} within the intention budget"
            )
        feasible_tuple = tuple(sorted(feasible, key=lambda item: item.spec.digest))
        frontier = self._pareto(feasible_tuple)
        ordered = sorted(
            frontier,
            key=lambda item: (
                tuple(getattr(item.estimated_resources, dimension) for dimension in preference),
                item.spec.digest,
            ),
        )
        return RealizerSelection(
            request_digest=request.digest,
            feasible=feasible_tuple,
            pareto_frontier=tuple(ordered),
            selected=ordered[0],
            preference=preference,
        )

    def realize(
        self,
        request: RealizationRequest,
        *,
        preference: tuple[str, ...] = DEFAULT_COST_PREFERENCE,
    ) -> RealizationReport:
        selection = self.select(request, preference=preference)
        realizer_digest = selection.selected.spec.digest
        realizer = self._realizers[realizer_digest]
        verifier_digest = self._verifier_for_realizer.get(realizer_digest)
        if verifier_digest is None:
            raise RealizerVerificationError(
                "selected realizer has no independently registered verifier"
            )
        verifier = self._verifiers[verifier_digest]
        if verifier.spec.realizer_digest != realizer_digest:
            raise RealizerVerificationError("registered verifier identity is bound to another realizer")
        if request.operation not in verifier.spec.capabilities:
            raise RealizerVerificationError("independent verifier does not declare the requested operation")
        if verifier.supports(realizer.spec, request) is not True:
            raise RealizerVerificationError("independent verifier does not support this request/backend pair")

        response = realizer.execute(request)
        if not isinstance(response, RealizationResponse):
            raise RealizerVerificationError("realizer did not return a RealizationResponse")
        if response.request_digest != request.digest:
            raise RealizerVerificationError("response request digest mismatch")
        if response.realizer.digest != realizer_digest:
            raise RealizerVerificationError("response realizer identity mismatch")
        if response.receipt.source.digest != request.data_ground.source.digest:
            raise RealizerVerificationError("receipt source identity mismatch")
        if response.receipt.intention.digest != request.intention.digest:
            raise RealizerVerificationError("receipt intention identity mismatch")
        if response.receipt.ground.digest != request.intention.ground.digest:
            raise RealizerVerificationError("receipt Ground identity mismatch")
        if not response.measured_resources.within(request.intention.budget):
            raise RealizerVerificationError("measured resources exceed the intention budget")
        if not response.verify():
            raise RealizerVerificationError("response content digest or receipt is invalid")

        started = time.perf_counter_ns()
        try:
            verified = verifier.verify(request, response)
        except Exception as exc:
            raise RealizerVerificationError("independent verifier raised an error") from exc
        verification_latency = time.perf_counter_ns() - started
        if verified is not True:
            reason = getattr(verifier, "last_failure", None)
            suffix = f": {reason}" if reason else ""
            raise RealizerVerificationError("independent verifier rejected the result" + suffix)

        try:
            return RealizationReport(
                selection=selection,
                response=response,
                verifier=verifier.spec,
                verification_latency_ns=verification_latency,
            )
        except ContractError as exc:
            raise RealizerVerificationError(str(exc)) from exc


class PythonFiniteObserverRealizer:
    """Reference realizer for exact future-observation quotients over finite Grounds."""

    OPERATION = "finite-observer.quotient.v1"

    def __init__(self) -> None:
        self._spec = RealizerSpec(
            "structural-vision.python-finite-observer",
            "1",
            (self.OPERATION,),
            numerical_semantics="exact-discrete",
            evidence_tier="local",
        )

    @property
    def spec(self) -> RealizerSpec:
        return self._spec

    def _document(self, request: RealizationRequest) -> FiniteGroundDocument:
        try:
            document = FiniteGroundDocument.from_data_ground(request.data_ground)
        except (FiniteGroundRefused, ValueError) as exc:
            raise RealizationError("finite observer realizer requires an admitted finite Ground") from exc
        return document

    def supports(self, request: RealizationRequest) -> bool:
        try:
            document = self._document(request)
        except RealizationError:
            return False
        intention = request.intention
        return (
            intention.subject.digest == request.data_ground.source.digest
            and intention.ground.digest == document.ground.ref.digest
            and intention.projection
            and set(intention.projection) <= set(document.output_fields)
            and intention.action_alphabet == document.actions
            and intention.coordinate_domain == "finite-action-word.v1"
            and intention.horizon is None
            and intention.observation.get("kind") == "finite-future-observation"
            and tuple(intention.observation.get("fields", ())) == intention.projection
            and intention.observation.get("equivalence") == "all-finite-action-words"
        )

    def estimate(self, request: RealizationRequest) -> ResourceVector:
        document = self._document(request)
        state_count = len(document.states)
        action_count = len(document.actions)
        pair_count = state_count * state_count
        # Upper bound for refinement plus pairwise product-state witness searches.
        compute_ops = pair_count * pair_count * action_count + pair_count * action_count
        return ResourceVector(
            compute_ops=compute_ops,
            memory_bytes=pair_count * 64 + state_count * action_count * 16,
            bytes_read=len(request.data_ground.data),
            verification_ops=compute_ops,
        )

    def execute(self, request: RealizationRequest) -> RealizationResponse:
        document = self._document(request)
        result = document.observe(
            request.intention.projection,
            realizer=self.spec,
            intention=request.intention,
        )
        output_payload = result.quotient_payload
        output_digest = canonical_digest(
            "structural-vision.finite-observer-output.v1",
            thaw_json(output_payload),
        )
        return RealizationResponse(
            request_digest=request.digest,
            realizer=self.spec,
            output_payload=output_payload,
            output_digest_domain="structural-vision.finite-observer-output.v1",
            output_digest=output_digest,
            measured_resources=result.receipt.resources,
            receipt=result.receipt,
        )

    def checkpoint(self) -> Mapping[str, Any]:
        return {
            "schema": "structural-vision.python-finite-observer-checkpoint.v1",
            "realizer_digest": self.spec.digest,
            "state": "stateless",
        }

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        return (
            set(snapshot) == {"schema", "realizer_digest", "state"}
            and snapshot.get("schema") == "structural-vision.python-finite-observer-checkpoint.v1"
            and snapshot.get("realizer_digest") == self.spec.digest
            and snapshot.get("state") == "stateless"
        )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        if not self.validate_checkpoint(snapshot):
            raise RealizationError("Python finite observer checkpoint identity mismatch")


class PythonFiniteObserverVerifier:
    """Independent replay verifier for the Python finite-observer realizer."""

    def __init__(self, realizer: PythonFiniteObserverRealizer) -> None:
        self.last_failure: str | None = None
        if not isinstance(realizer, PythonFiniteObserverRealizer):
            raise ContractError("Python verifier requires a PythonFiniteObserverRealizer")
        self._realizer_spec = realizer.spec
        self._spec = VerifierSpec(
            verifier_id="structural-vision.python-finite-observer-replay-verifier",
            revision="1",
            realizer_digest=realizer.spec.digest,
            capabilities=(PythonFiniteObserverRealizer.OPERATION,),
        )

    @property
    def spec(self) -> VerifierSpec:
        return self._spec

    def supports(self, realizer: RealizerSpec, request: RealizationRequest) -> bool:
        if realizer.digest != self._realizer_spec.digest:
            return False
        if request.operation not in self.spec.capabilities:
            return False
        try:
            document = FiniteGroundDocument.from_data_ground(request.data_ground)
        except (FiniteGroundRefused, ValueError):
            return False
        intention = request.intention
        expected_observation = {
            "kind": "finite-future-observation",
            "fields": list(intention.projection),
            "equivalence": "all-finite-action-words",
        }
        return (
            intention.subject.digest == request.data_ground.source.digest
            and intention.ground.digest == document.ground.ref.digest
            and bool(intention.projection)
            and set(intention.projection) <= set(document.output_fields)
            and intention.action_alphabet == document.actions
            and intention.coordinate_domain == "finite-action-word.v1"
            and intention.horizon is None
            and thaw_json(intention.observation) == expected_observation
        )

    @staticmethod
    def _shortest_distinguishing_word(
        system: FiniteObservationSystem,
        left: str,
        right: str,
    ) -> tuple[str, ...] | None:
        """Independent BFS over product states; returns the shortest output witness."""
        from collections import deque

        if system.observations[left] != system.observations[right]:
            return ()
        queue = deque([(left, right, ())])
        visited = {(left, right)}
        while queue:
            current_left, current_right, word = queue.popleft()
            if system.observations[current_left] != system.observations[current_right]:
                return word
            for action in system.actions:
                next_left = system.transitions[(current_left, action)]
                next_right = system.transitions[(current_right, action)]
                pair = (next_left, next_right)
                if pair not in visited:
                    visited.add(pair)
                    queue.append((next_left, next_right, (*word, action)))
        return None

    def _reject(self, reason: str) -> bool:
        self.last_failure = reason
        return False

    def verify(self, request: RealizationRequest, response: RealizationResponse) -> bool:
        self.last_failure = None
        if not self.supports(response.realizer, request):
            return self._reject("request/backend pair unsupported")
        if response.request_digest != request.digest:
            return self._reject("request digest mismatch")
        if (
            response.receipt.intention.digest != request.intention.digest
            or response.receipt.source.digest != request.data_ground.source.digest
            or response.receipt.ground.digest != request.intention.ground.digest
            or response.receipt.status.value != "exact"
        ):
            return self._reject("receipt identity/status mismatch")
        try:
            document = FiniteGroundDocument.from_data_ground(request.data_ground)
            payload = thaw_json(response.output_payload)
            required = {
                "schema", "source_ref_digest", "ground_ref", "projection",
                "block_of", "representatives", "observations", "transitions",
                "actions", "refinement_rounds", "state_count", "register_width",
            }
            if not isinstance(payload, dict) or set(payload) != required:
                return self._reject("output schema fields mismatch")
            if payload["schema"] != "structural-vision.finite-observer-result.v1":
                return self._reject("output schema identifier mismatch")
            if payload["source_ref_digest"] != request.data_ground.source.digest:
                return self._reject("source digest mismatch")
            if payload["ground_ref"] != document.ground.ref.to_dict():
                return self._reject("Ground reference mismatch")
            if payload["projection"] != list(request.intention.projection):
                return self._reject("projection mismatch")
            if payload["actions"] != list(document.actions):
                return self._reject("action alphabet mismatch")
            state_count = payload["state_count"]
            representatives = payload["representatives"]
            block_rows = payload["block_of"]
            if type(state_count) is not int or state_count < 1:
                return self._reject("state count invalid")
            if not isinstance(representatives, list) or len(representatives) != state_count:
                return self._reject("representative count mismatch")
            if not isinstance(block_rows, list) or len(block_rows) != len(document.states):
                return self._reject("block row count mismatch")
            block_of: dict[str, int] = {}
            for row in block_rows:
                if (
                    not isinstance(row, list)
                    or len(row) != 2
                    or type(row[0]) is not str
                    or type(row[1]) is not int
                    or row[0] in block_of
                    or not 0 <= row[1] < state_count
                ):
                    return self._reject("malformed block mapping row")
                block_of[row[0]] = row[1]
            if set(block_of) != set(document.states):
                return self._reject("block mapping does not cover source states")
            if set(block_of.values()) != set(range(state_count)):
                return self._reject("block IDs are not contiguous")

            expected_representatives = []
            for block in range(state_count):
                members = [state for state in document.states if block_of[state] == block]
                if not members:
                    return self._reject(f"empty quotient block {block}")
                # The quotient builder's canonical representative is the
                # final source-order member assigned to each block.
                expected_representatives.append(members[-1])
                selected_outputs = {
                    tuple(
                        canonical_bytes(_value_json(document.outputs[state][field]))
                        for field in request.intention.projection
                    )
                    for state in members
                }
                if len(selected_outputs) != 1:
                    return self._reject(f"output disagreement within quotient block {block}")
                for state in members:
                    for action in document.actions:
                        target_block = block_of[document.transitions[state][action]]
                        if target_block != block_of[document.transitions[members[-1]][action]]:
                            return self._reject(f"transition congruence failure in block {block}")
            if representatives != expected_representatives:
                return self._reject("representative ordering or identity mismatch")

            projected = {
                state: canonical_bytes([
                    _value_json(document.outputs[state][field])
                    for field in request.intention.projection
                ]).decode("utf-8")
                for state in document.states
            }
            system = FiniteObservationSystem(
                states=document.states,
                actions=document.actions,
                transitions={
                    (state, action): document.transitions[state][action]
                    for state in document.states
                    for action in document.actions
                },
                observations=projected,
            )
            expected_observations = [projected[state] for state in representatives]
            if payload["observations"] != expected_observations:
                return self._reject("quotient observation vector mismatch")
            transitions = payload["transitions"]
            if (
                not isinstance(transitions, list)
                or len(transitions) != state_count
                or any(not isinstance(row, list) or len(row) != len(document.actions) for row in transitions)
            ):
                return self._reject("quotient transition matrix shape mismatch")
            for block, representative in enumerate(representatives):
                expected_row = [
                    block_of[document.transitions[representative][action]]
                    for action in document.actions
                ]
                if transitions[block] != expected_row:
                    return self._reject(f"quotient transition row mismatch for block {block}")

            width = max(0, (state_count - 1).bit_length())
            if type(payload["register_width"]) is not int or payload["register_width"] != width:
                return self._reject("register width mismatch")
            if type(payload["refinement_rounds"]) is not int or payload["refinement_rounds"] < 0:
                return self._reject("refinement round count invalid")

            expected_witnesses = []
            for left_index, left in enumerate(representatives):
                for right in representatives[left_index + 1:]:
                    word = self._shortest_distinguishing_word(system, left, right)
                    if word is None:
                        return self._reject(f"quotient blocks {left!r} and {right!r} lack a distinguishing word")
                    expected_witnesses.append(canonical_digest(
                        "structural-vision.distinguishing-word.v1",
                        {"left": left, "right": right, "word": list(word)},
                    ))
            if tuple(expected_witnesses) != response.receipt.witnesses:
                return self._reject("distinguishing witness sequence mismatch")

            expected_representation = RepresentationRef.from_payload(
                "structural-vision.finite-projected-observation",
                "1",
                {
                    "source": request.data_ground.source.to_dict(),
                    "lens": document.lens_view.contract.to_dict(),
                    "projection": list(request.intention.projection),
                    "outputs": projected,
                },
            )
            if response.receipt.representation.digest != expected_representation.digest:
                return self._reject("representation identity mismatch")
            expected_output_digest = canonical_digest(
                "structural-vision.finite-observer-output.v1", payload
            )
            if response.output_digest != expected_output_digest:
                return self._reject("response output digest mismatch")
            if response.receipt.output_digest != expected_output_digest:
                return self._reject("receipt output digest mismatch")
            if not response.receipt.verify():
                return self._reject("receipt integrity mismatch")
            return True
        except (ContractError, FiniteGroundRefused, KeyError, TypeError, ValueError) as exc:
            return self._reject(f"verification raised {type(exc).__name__}: {exc}")

    def checkpoint(self) -> Mapping[str, Any]:
        return {
            "schema": "structural-vision.python-finite-observer-verifier-checkpoint.v1",
            "verifier_digest": self.spec.digest,
            "state": "stateless",
        }

    def validate_checkpoint(self, snapshot: Mapping[str, Any]) -> bool:
        return (
            set(snapshot) == {"schema", "verifier_digest", "state"}
            and snapshot.get("schema") == "structural-vision.python-finite-observer-verifier-checkpoint.v1"
            and snapshot.get("verifier_digest") == self.spec.digest
            and snapshot.get("state") == "stateless"
        )

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        if not self.validate_checkpoint(snapshot):
            raise RealizationError("Python finite observer verifier checkpoint identity mismatch")

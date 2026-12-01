from dataclasses import replace
import json

import pytest

from structural_vision import DataGround, FiniteGroundDocument, ResourceVector
from structural_vision.contracts import (
    ContractError,
    ObservationReceipt,
    RealizerSpec,
    canonical_digest,
)
from structural_vision.realization import (
    RealizationError,
    RealizationRequest,
    RealizationResponse,
    RealizerRegistry,
    RealizerSelectionError,
    RealizerVerificationError,
    PythonFiniteObserverRealizer,
)


def finite_bytes() -> bytes:
    payload = {
        "schema": "structural-vision.finite-transition-system.v1",
        "ground_id": "realizer-counter",
        "revision": "1",
        "states": ["s0", "s1", "t"],
        "actions": ["stay", "jump"],
        "transitions": {
            "s0": {"stay": "s0", "jump": "t"},
            "s1": {"stay": "s1", "jump": "t"},
            "t": {"stay": "t", "jump": "t"},
        },
        "observations": {
            "s0": {"parity": 0, "identity": "s0"},
            "s1": {"parity": 0, "identity": "s1"},
            "t": {"parity": 1, "identity": "t"},
        },
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def request_for(raw: bytes | None = None) -> RealizationRequest:
    source = DataGround.from_bytes(raw or finite_bytes(), source_id="realizer-fixture", revision="r1")
    document = FiniteGroundDocument.from_data_ground(source)
    seed = document.observe(("parity",))
    return RealizationRequest(
        operation=PythonFiniteObserverRealizer.OPERATION,
        data_ground=source,
        intention=seed.intention,
    )


def test_python_finite_realizer_executes_and_independently_replays():
    request = request_for()
    realizer = PythonFiniteObserverRealizer()
    registry = RealizerRegistry()
    registry.register(realizer)

    report = registry.realize(request)

    assert report.response.receipt.status.value == "exact"
    assert report.response.receipt.verify()
    assert report.response.receipt.realizer.digest == realizer.spec.digest
    assert report.response.receipt.intention.digest == request.intention.digest
    assert report.response.receipt.source.digest == request.data_ground.source.digest
    assert report.response.output_payload["state_count"] == 2
    assert report.selection.selected.spec.digest == realizer.spec.digest
    assert report.selection.feasible == report.selection.pareto_frontier
    assert report.response.measured_resources.within(request.intention.budget)
    assert report.verification_latency_ns >= 0


def test_realizer_registry_refuses_unsupported_operation():
    request = request_for()
    registry = RealizerRegistry()
    registry.register(PythonFiniteObserverRealizer())
    unsupported = replace(request, operation="model.forward.v1")
    with pytest.raises(RealizerSelectionError, match="supports"):
        registry.realize(unsupported)


def test_realizer_registry_enforces_estimated_budget_before_execution():
    request = request_for()
    tiny_budget = ResourceVector(
        compute_ops=1,
        memory_bytes=1_000_000,
        bytes_read=len(request.data_ground.data),
        verification_ops=1,
        latency_ns=10_000_000_000,
    )
    constrained = replace(
        request,
        intention=replace(request.intention, budget=tiny_budget),
    )
    registry = RealizerRegistry()
    registry.register(PythonFiniteObserverRealizer())
    with pytest.raises(RealizerSelectionError, match="budget"):
        registry.select(constrained)


class CostOnlyRealizer:
    def __init__(self, name: str, costs: ResourceVector) -> None:
        self._spec = RealizerSpec(name, "1", ("test.operation.v1",))
        self._costs = costs

    @property
    def spec(self) -> RealizerSpec:
        return self._spec

    def supports(self, request: RealizationRequest) -> bool:
        return True

    def estimate(self, request: RealizationRequest) -> ResourceVector:
        return self._costs

    def execute(self, request: RealizationRequest) -> RealizationResponse:
        raise AssertionError("selection test does not execute a backend")

    def verify(self, request: RealizationRequest, response: RealizationResponse) -> bool:
        return True

    def checkpoint(self):
        return {"realizer_digest": self.spec.digest, "state": "stateless"}

    def validate_checkpoint(self, snapshot):
        return snapshot == {"realizer_digest": self.spec.digest, "state": "stateless"}

    def restore(self, snapshot):
        if not self.validate_checkpoint(snapshot):
            raise ValueError("checkpoint identity mismatch")


def test_registry_preserves_pareto_options_and_uses_explicit_preference():
    request = replace(request_for(), operation="test.operation.v1")
    registry = RealizerRegistry()
    fast = CostOnlyRealizer(
        "fast-heavy",
        ResourceVector(latency_ns=1, compute_ops=100),
    )
    efficient = CostOnlyRealizer(
        "slow-light",
        ResourceVector(latency_ns=2, compute_ops=1),
    )
    dominated = CostOnlyRealizer(
        "dominated",
        ResourceVector(latency_ns=3, compute_ops=120),
    )
    for realizer in (fast, efficient, dominated):
        registry.register(realizer)

    by_latency = registry.select(request, preference=("latency_ns", "compute_ops"))
    by_compute = registry.select(request, preference=("compute_ops", "latency_ns"))
    assert {item.spec.realizer_id for item in by_latency.pareto_frontier} == {
        "fast-heavy", "slow-light"
    }
    assert by_latency.selected.spec.realizer_id == "fast-heavy"
    assert by_compute.selected.spec.realizer_id == "slow-light"


class WrongRequestDigestRealizer(PythonFiniteObserverRealizer):
    def execute(self, request: RealizationRequest) -> RealizationResponse:
        valid = super().execute(request)
        return replace(valid, request_digest="0" * 64)


def test_registry_rejects_a_backend_response_for_another_request():
    request = request_for()
    registry = RealizerRegistry()
    registry.register(WrongRequestDigestRealizer())
    with pytest.raises(RealizerVerificationError, match="request digest"):
        registry.realize(request)


class CorruptingPythonRealizer(PythonFiniteObserverRealizer):
    def execute(self, request: RealizationRequest) -> RealizationResponse:
        valid = super().execute(request)
        payload = {**valid.output_payload, "state_count": 99}
        output_digest = canonical_digest(valid.output_digest_domain, payload)
        receipt = replace(
            valid.receipt,
            output_digest=output_digest,
            receipt_digest="",
        )
        return replace(
            valid,
            output_payload=payload,
            output_digest=output_digest,
            receipt=receipt,
        )


def test_backend_replay_rejects_a_self_consistent_but_incorrect_output():
    request = request_for()
    registry = RealizerRegistry()
    registry.register(CorruptingPythonRealizer())
    with pytest.raises(RealizerVerificationError, match="rejected"):
        registry.realize(request)


def test_request_binds_source_and_intention_identity():
    request = request_for()
    changed_source = DataGround.from_bytes(
        request.data_ground.data + b" ",
        source_id=request.data_ground.source.source_id,
        revision=request.data_ground.source.revision,
    )
    with pytest.raises(ContractError, match="identities differ"):
        RealizationRequest(
            operation=request.operation,
            data_ground=changed_source,
            intention=request.intention,
        )
    assert request.digest != replace(request, operation="other.operation").digest


def test_realizer_registry_checkpoint_is_identity_bound_and_recoverable():
    registry = RealizerRegistry()
    realizer = PythonFiniteObserverRealizer()
    registry.register(realizer)
    checkpoint = registry.checkpoint()
    registry.restore(checkpoint)

    altered = {**checkpoint, "checkpoint_digest": "0" * 64}
    with pytest.raises(RealizationError, match="digest mismatch"):
        registry.restore(altered)


def test_registry_validates_all_backend_checkpoints_before_restoring_any():
    class CountingRealizer(CostOnlyRealizer):
        def __init__(self, name, costs, *, accept=True):
            super().__init__(name, costs)
            self.accept = accept
            self.restore_calls = 0

        def validate_checkpoint(self, snapshot):
            return self.accept and snapshot == {
                "realizer_digest": self.spec.digest,
                "state": "stateless",
            }

        def restore(self, snapshot):
            if not self.validate_checkpoint(snapshot):
                raise ValueError("checkpoint rejected")
            self.restore_calls += 1

        def checkpoint(self):
            return {
                "realizer_digest": self.spec.digest,
                "state": "stateless",
            }

    registry = RealizerRegistry()
    first = CountingRealizer("first", ResourceVector(), accept=True)
    second = CountingRealizer("second", ResourceVector(), accept=False)
    registry.register(first)
    registry.register(second)
    checkpoint = registry.checkpoint()
    with pytest.raises(RealizationError, match="rejected its checkpoint"):
        registry.restore(checkpoint)
    assert first.restore_calls == 0
    assert second.restore_calls == 0

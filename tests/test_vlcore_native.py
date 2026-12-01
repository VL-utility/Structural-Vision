"""Native conformance tests; VL_CORE_LIBRARY is supplied by the Rust CI job."""

import os
from pathlib import Path

import pytest

from structural_vision.contracts import ResourceVector
from structural_vision.contracts.canonical import thaw_json
from structural_vision.data_ground import DataGround
from structural_vision.realization import (
    RealizationError,
    RealizationRequest,
    RealizerRegistry,
    RealizerVerificationError,
)
from structural_vision.vlcore import (
    MAX_VERIFIER_CELL_STEPS,
    PythonRule90Verifier,
    Rule90Ground,
    Rule90GroundRefused,
    VLCoreNativeRule90Realizer,
    VLCoreUnavailable,
    make_rule90_request,
)


@pytest.fixture(scope="session")
def native_realizer():
    library_path = os.environ.get("VL_CORE_LIBRARY")
    if not library_path:
        pytest.skip("VL_CORE_LIBRARY is only set by the native conformance workflow")
    return VLCoreNativeRule90Realizer(Path(library_path))


def _stepwise(cells, steps):
    current = list(cells)
    for _ in range(steps):
        current = [
            current[(index - 1) % len(current)] ^ current[(index + 1) % len(current)]
            for index in range(len(current))
        ]
    return current


@pytest.mark.parametrize(
    ("cells", "steps"),
    [
        ([1], 0),
        ([1], 1),
        ([1, 0], 1),
        ([1, 0, 0, 0, 0], 1),
        ([0, 0, 1, 0, 0], 7),
        ([1, 0, 1, 1, 0, 0, 1, 0], 19),
        ([int((index * 17 + 3) % 11 < 5) for index in range(127)], 63),
        ([int((index * 29 + 7) % 17 < 8) for index in range(257)], 127),
    ],
)
def test_vl_core_native_rule90_matches_independent_stepwise_verifier(
    native_realizer, cells, steps
):
    request = make_rule90_request(cells, steps)
    verifier = PythonRule90Verifier(native_realizer)
    registry = RealizerRegistry()
    registry.register(native_realizer, verifier=verifier)

    report = registry.realize(request)

    assert report.response.verify()
    assert report.response.receipt.verify()
    assert report.response.receipt.status.value == "exact"
    assert thaw_json(report.response.output_payload)["cells"] == _stepwise(cells, steps)
    assert report.response.receipt.source.digest == request.data_ground.source.digest
    assert report.response.receipt.ground.digest == request.intention.ground.digest
    assert report.response.receipt.intention.digest == request.intention.digest
    assert report.response.receipt.realizer.digest == native_realizer.spec.digest
    assert report.verifier.realizer_digest == native_realizer.spec.digest
    assert report.verification_latency_ns >= 0
    assert report.response.measured_resources.bytes_read == len(request.data_ground.data)
    assert report.response.measured_resources.compute_ops == 0
    assert report.selection.selected.estimated_resources.compute_ops == (
        len(cells) * max(1, steps.bit_count())
    )
    assert report.response.receipt.metadata["estimated_compute_ops"] == (
        len(cells) * max(1, steps.bit_count())
    )


def test_native_rule90_registers_with_binary_identity_and_stateless_checkpoint(native_realizer):
    checkpoint = native_realizer.checkpoint()
    assert checkpoint["library_sha256"] == native_realizer.library_sha256
    assert checkpoint["realizer_digest"] == native_realizer.spec.digest
    assert native_realizer.validate_checkpoint(checkpoint)
    native_realizer.restore(checkpoint)

    verifier = PythonRule90Verifier(native_realizer)
    verifier_checkpoint = verifier.checkpoint()
    assert verifier.validate_checkpoint(verifier_checkpoint)
    verifier.restore(verifier_checkpoint)

    registry = RealizerRegistry()
    registry.register(native_realizer, verifier=verifier)
    registry_checkpoint = registry.checkpoint()
    registry.restore(registry_checkpoint)

    altered = {**checkpoint, "library_sha256": "0" * 64}
    assert not native_realizer.validate_checkpoint(altered)
    with pytest.raises(RealizationError, match="checkpoint identity mismatch"):
        native_realizer.restore(altered)


def test_native_rule90_preflight_refuses_a_changed_intention(native_realizer):
    request = make_rule90_request([1, 0, 1, 0, 1], 3)
    from dataclasses import replace

    invalid = replace(
        request,
        intention=replace(request.intention, task="different-task"),
    )
    assert not native_realizer.supports(invalid)
    assert not PythonRule90Verifier(native_realizer).supports(native_realizer.spec, invalid)


def test_independent_verifier_bounds_stepwise_work_before_execution(native_realizer):
    cells = [int(index % 2 == 0) for index in range(100)]
    steps = (MAX_VERIFIER_CELL_STEPS // len(cells)) + 1
    request = make_rule90_request(cells, steps)
    verifier = PythonRule90Verifier(native_realizer)

    assert native_realizer.supports(request)
    assert not verifier.supports(native_realizer.spec, request)

    registry = RealizerRegistry()
    registry.register(native_realizer, verifier=verifier)
    with pytest.raises(RealizerVerificationError, match="does not support this request/backend pair"):
        registry.realize(request)


def test_rule90_ground_rejects_boolean_cells_and_duplicate_json_keys():
    payload = (
        b'{"schema":"structural-vision.rule90-ground.v1",'
        b'"ground_id":"bad","revision":"1","cells":[true],"steps":1,'
        b'"boundary":"periodic-ring"}'
    )
    data = DataGround.from_bytes(payload, source_id="bad-bool", revision="1")
    with pytest.raises(Rule90GroundRefused, match="integer bits"):
        Rule90Ground.from_data_ground(data)

    duplicate = (
        b'{"schema":"structural-vision.rule90-ground.v1",'
        b'"ground_id":"first","ground_id":"second","revision":"1",'
        b'"cells":[1],"steps":1,"boundary":"periodic-ring"}'
    )
    data = DataGround.from_bytes(duplicate, source_id="bad-duplicate", revision="1")
    with pytest.raises(Rule90GroundRefused, match="duplicate JSON key"):
        Rule90Ground.from_data_ground(data)


def test_native_rule90_rejects_missing_or_non_library_paths(tmp_path):
    with pytest.raises(VLCoreUnavailable, match="does not exist"):
        VLCoreNativeRule90Realizer(tmp_path / "missing.so")

    not_a_library = tmp_path / "not-a-library.so"
    not_a_library.write_text("not an ELF shared object", encoding="utf-8")
    with pytest.raises(VLCoreUnavailable, match="missing the required"):
        VLCoreNativeRule90Realizer(not_a_library)


def test_estimated_resources_are_refused_before_native_kernel_invocation(
    native_realizer, monkeypatch
):
    budget = ResourceVector(
        latency_ns=30_000_000_000,
        compute_ops=0,
        memory_bytes=0,
        bytes_read=65_536,
        verification_ops=MAX_VERIFIER_CELL_STEPS,
    )
    request = make_rule90_request([1, 0, 0], 4, budget=budget)

    def forbidden_native_call(*args):
        pytest.fail("native kernel was called despite an infeasible resource estimate")

    monkeypatch.setattr(native_realizer, "_navigate", forbidden_native_call)
    with pytest.raises(RealizationError, match="resource estimate exceeds"):
        native_realizer.execute(request)

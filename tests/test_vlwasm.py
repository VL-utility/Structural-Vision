"""Optional Wasmtime conformance tests for the import-free vl-wasm Rule 90 kernel."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from structural_vision.contracts import ResourceVector
from structural_vision.contracts.canonical import thaw_json
from structural_vision.realization import RealizationError, RealizerRegistry
from structural_vision.vlcore import (
    MAX_VERIFIER_CELL_STEPS,
    PythonRule90Verifier,
    make_rule90_request,
)
from structural_vision.vlwasm import (
    VLWasmRule90Realizer,
    VLWasmUnavailable,
    WASM_RULE90_WORKING_BYTES,
)


@pytest.fixture(scope="session")
def wasm_realizer():
    wasm_path = os.environ.get("VL_CORE_WASM")
    if not wasm_path:
        pytest.skip("VL_CORE_WASM is only set by the WASM conformance workflow")
    return VLWasmRule90Realizer(Path(wasm_path))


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
def test_wasm_rule90_matches_independent_python_reference(
    wasm_realizer, cells, steps
):
    request = make_rule90_request(cells, steps)
    verifier = PythonRule90Verifier(wasm_realizer)
    registry = RealizerRegistry()
    registry.register(wasm_realizer, verifier=verifier)

    report = registry.realize(request)

    assert report.response.verify()
    assert report.response.receipt.verify()
    assert report.response.receipt.status.value == "exact"
    assert thaw_json(report.response.output_payload)["cells"] == _stepwise(cells, steps)
    assert report.response.receipt.source.digest == request.data_ground.source.digest
    assert report.response.receipt.ground.digest == request.intention.ground.digest
    assert report.response.receipt.intention.digest == request.intention.digest
    assert report.response.receipt.realizer.digest == wasm_realizer.spec.digest
    assert report.verifier.realizer_digest == wasm_realizer.spec.digest
    assert report.response.measured_resources.compute_ops == 0
    assert report.response.measured_resources.memory_bytes > 0
    assert report.response.measured_resources.memory_bytes == (
        report.response.receipt.metadata["wasm_linear_memory_bytes"]
    )
    assert report.response.receipt.metadata["wasm_import_count"] == 0
    assert report.response.receipt.metadata["fixed_rule90_scratch_bytes"] == (
        WASM_RULE90_WORKING_BYTES
    )


def test_wasm_rule90_binary_identity_checkpoint_and_registry_round_trip(wasm_realizer):
    assert len(wasm_realizer.wasm_sha256) == 64
    assert tuple(wasm_realizer._module.imports()) == ()

    realizer_checkpoint = wasm_realizer.checkpoint()
    assert realizer_checkpoint["wasm_sha256"] == wasm_realizer.wasm_sha256
    assert realizer_checkpoint["module_import_count"] == 0
    assert wasm_realizer.validate_checkpoint(realizer_checkpoint)
    wasm_realizer.restore(realizer_checkpoint)

    verifier = PythonRule90Verifier(wasm_realizer)
    verifier_checkpoint = verifier.checkpoint()
    assert verifier.validate_checkpoint(verifier_checkpoint)
    verifier.restore(verifier_checkpoint)

    registry = RealizerRegistry()
    registry.register(wasm_realizer, verifier=verifier)
    registry_checkpoint = registry.checkpoint()
    registry.restore(registry_checkpoint)

    altered = {**realizer_checkpoint, "wasm_sha256": "0" * 64}
    assert not wasm_realizer.validate_checkpoint(altered)
    with pytest.raises(RealizationError, match="checkpoint identity mismatch"):
        wasm_realizer.restore(altered)


def test_wasm_rule90_estimate_is_refused_before_mutating_scratch(wasm_realizer, monkeypatch):
    budget = ResourceVector(
        latency_ns=30_000_000_000,
        compute_ops=0,
        memory_bytes=0,
        bytes_read=65_536,
        verification_ops=MAX_VERIFIER_CELL_STEPS,
    )
    request = make_rule90_request([1, 0, 0], 4, budget=budget)

    def forbidden_wasm_call(*args):
        pytest.fail("WASM kernel called despite an infeasible resource estimate")

    monkeypatch.setattr(wasm_realizer, "_navigate", forbidden_wasm_call)
    with pytest.raises(RealizationError, match="resource estimate exceeds"):
        wasm_realizer.execute(request)


def test_wasm_realizer_serializes_shared_scratch_access(wasm_realizer):
    cases = [
        ([1, 0, 1, 0, 1], 5),
        ([0, 1, 1, 0, 0, 1], 11),
        ([1, 1, 0, 1, 0, 0, 1], 17),
        ([0, 0, 1, 1, 1, 0, 1, 0], 23),
    ]
    verifier = PythonRule90Verifier(wasm_realizer)
    registry = RealizerRegistry()
    registry.register(wasm_realizer, verifier=verifier)

    def run(item):
        cells, steps = item
        result = registry.realize(make_rule90_request(cells, steps))
        return thaw_json(result.response.output_payload)["cells"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(run, cases))

    assert actual == [_stepwise(cells, steps) for cells, steps in cases]


def test_wasm_realizer_refuses_missing_or_invalid_module_paths(tmp_path):
    with pytest.raises(VLWasmUnavailable, match="does not exist"):
        VLWasmRule90Realizer(tmp_path / "missing.wasm")

    invalid = tmp_path / "invalid.wasm"
    invalid.write_bytes(b"not a WebAssembly module")
    with pytest.raises(VLWasmUnavailable, match="invalid or missing"):
        VLWasmRule90Realizer(invalid)

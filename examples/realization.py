"""Select and independently verify a finite-observer realization."""

from __future__ import annotations

import json

from structural_vision import (
    DataGround,
    FiniteGroundDocument,
    PythonFiniteObserverRealizer,
    PythonFiniteObserverVerifier,
    RealizationRequest,
    RealizerRegistry,
)


def main() -> None:
    description = {
        "schema": "structural-vision.finite-transition-system.v1",
        "ground_id": "realization-demo",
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
    raw = json.dumps(description, separators=(",", ":")).encode("utf-8")
    data = DataGround.from_bytes(
        raw, source_id="example:realization", revision="snapshot-1"
    )
    document = FiniteGroundDocument.from_data_ground(data)
    intention = document.observe(("parity",)).intention

    request = RealizationRequest(
        operation=PythonFiniteObserverRealizer.OPERATION,
        data_ground=data,
        intention=intention,
    )
    registry = RealizerRegistry()
    realizer = PythonFiniteObserverRealizer()
    registry.register(realizer, verifier=PythonFiniteObserverVerifier(realizer))
    report = registry.realize(request)

    print("selected realizer:", report.selection.selected.spec.realizer_id)
    print("independent verifier:", report.verifier.verifier_id)
    print("Pareto candidates:", len(report.selection.pareto_frontier))
    print("quotient states:", report.response.output_payload["state_count"])
    print("receipt digest:", report.response.receipt.receipt_digest)
    print("verification latency ns:", report.verification_latency_ns)


if __name__ == "__main__":
    main()

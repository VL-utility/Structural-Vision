"""Persist a source Ground and observer receipt, then verify recovery."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from structural_vision import (
    DataGround,
    FiniteGroundDocument,
    PersistentStructuralMemory,
)


def main(root: Path) -> None:
    description = {
        "schema": "structural-vision.finite-transition-system.v1",
        "ground_id": "memory-demo-counter",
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
    source = DataGround.from_bytes(
        raw,
        source_id="memory-demo:finite-ground",
        revision="snapshot-1",
    )
    observer = FiniteGroundDocument.from_data_ground(source).observe(("parity",))

    memory = PersistentStructuralMemory(root)
    blob_ref = memory.store_blob(raw)
    memory.put(
        "sources/finite-ground",
        {
            "source_ref": source.source.to_dict(),
            "data_ground_digest": source.digest,
            "blob_ref": blob_ref.to_dict(),
        },
        expected_revision=0,
    )
    memory.put_ground_spec("grounds/main", observer.ground, expected_revision=0)
    memory.put_receipt("receipts/parity-observer", observer.receipt, expected_revision=0)
    checkpoint = memory.checkpoint()

    restored = PersistentStructuralMemory(root)
    recovered_ground = restored.get_ground_spec("grounds/main")
    recovered_receipt = restored.get_receipt("receipts/parity-observer")
    recovered_source = restored.get("sources/finite-ground")
    recovered_bytes = restored.load_blob(blob_ref)
    report = restored.verify()

    assert recovered_ground.digest == observer.ground.digest
    assert recovered_receipt["receipt_digest"] == observer.receipt.receipt_digest
    assert recovered_bytes == raw
    assert recovered_source["data_ground_digest"] == source.digest
    print({
        "quotient_states": observer.state_count,
        "checkpoint": str(checkpoint),
        "journal_events": report["journal_events"],
        "pages_verified": report["page_store"]["pages_verified"],
        "recovery": report["status"],
    })


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="structural-vision-memory-") as directory:
        main(Path(directory))

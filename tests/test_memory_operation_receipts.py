"""Measured, immutable operation receipts for Structural Memory."""

import pytest

from structural_vision.contracts import canonical_bytes
from structural_vision.memory import (
    MemoryConflict,
    MemoryIntegrityError,
    PersistentStructuralMemory,
)


def test_measured_blob_write_accounts_for_exact_page_file_bytes(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    payload = bytes(range(256)) * 20  # 5,120 bytes, requiring two CAS pages.

    with memory.measure("memory.store_blob") as measured:
        ref = memory.store_blob(payload)
        measured.record_result(ref)

    receipt = measured.receipt
    assert receipt is not None
    assert receipt.status == "success"
    assert receipt.verify()
    assert receipt.result_digest is not None
    assert receipt.io.page_write_ops == 2
    assert receipt.io.page_bytes_written == len(payload) + 2 * 4
    assert receipt.io.bytes_written == len(payload) + 2 * 4
    assert receipt.io.disk_write_ops == 2
    assert receipt.resources.bytes_read == 0
    assert receipt.resources.latency_ns > 0


def test_measured_memory_commit_accounts_for_object_journal_and_replay(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    value = {"schema": "fixture.v1", "states": ["a", "b", "c"]}

    with memory.measure("memory.put") as measured:
        revision = memory.put("grounds/finite", value, expected_revision=0)
        measured.record_result(revision)

    receipt = measured.receipt
    assert receipt is not None
    assert receipt.status == "success"
    assert receipt.verify()
    assert receipt.result_digest is not None

    assert receipt.io.object_write_ops == 1
    assert receipt.io.object_bytes_written == len(canonical_bytes(value))
    assert receipt.io.journal_write_ops == 1
    assert receipt.io.journal_bytes_written > 0
    assert receipt.io.journal_read_ops == 2

    assert receipt.recovery.restore_runs == 2
    assert receipt.recovery.journal_events_replayed == 1
    assert receipt.recovery.objects_verified == 1
    assert receipt.resources.bytes_read == receipt.io.bytes_read
    assert receipt.resources.recovery_ops == receipt.recovery.recovery_ops
    assert receipt.resources.verification_ops >= 1


def test_failed_measured_operation_retains_cost_receipt_and_propagates_error(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    memory.put("ground", {"revision": 1}, expected_revision=0)

    with pytest.raises(MemoryConflict):
        with memory.measure("memory.put.stale") as measured:
            memory.put("ground", {"revision": 2}, expected_revision=0)

    receipt = measured.receipt
    assert receipt is not None
    assert receipt.status == "failed"
    assert receipt.error_type == "MemoryConflict"
    assert receipt.receipt_digest
    assert receipt.verify()
    assert receipt.recovery.journal_events_replayed == 1
    assert receipt.recovery.objects_verified == 1
    assert receipt.io.journal_read_ops == 1
    assert receipt.result_digest is None


def test_operation_receipt_round_trips_through_structural_memory(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    with memory.measure("memory.checkpoint") as measured:
        checkpoint = memory.checkpoint()
        measured.record_result(checkpoint)

    receipt = measured.receipt
    assert receipt is not None
    assert receipt.io.checkpoint_write_ops == 1
    assert receipt.io.checkpoint_bytes_written > 0

    revision = memory.put_operation_receipt(
        "operation-receipts/checkpoint-1",
        receipt,
        expected_revision=0,
    )
    assert revision.revision == 1

    restored_memory = PersistentStructuralMemory(root)
    restored = restored_memory.get_operation_receipt(
        "operation-receipts/checkpoint-1"
    )
    assert restored == receipt
    assert restored.verify()
    assert restored.to_dict() == receipt.to_dict()


def test_operation_receipt_rejects_inconsistent_aggregated_costs(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    with memory.measure("memory.keys") as measured:
        result = memory.keys()
        measured.record_result(list(result))
    payload = measured.receipt.to_dict()
    payload["io"]["bytes_written"] += 1
    with pytest.raises(MemoryIntegrityError, match="totals do not match"):
        type(measured.receipt).from_dict(payload)


def test_measured_open_accounts_for_startup_replay_and_checkpoint_validation(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    memory.put("ground/main", {"value": 1}, expected_revision=0)
    memory.checkpoint()

    reopened, receipt = PersistentStructuralMemory.open_measured(root)
    assert receipt.operation == "memory.open"
    assert receipt.status == "success"
    assert receipt.verify()
    assert receipt.io.journal_read_ops == 1
    assert receipt.io.journal_bytes_read == memory.journal_path.stat().st_size
    assert receipt.io.object_read_ops == 1
    assert receipt.recovery.restore_runs == 1
    assert receipt.recovery.journal_events_replayed == 1
    assert receipt.recovery.objects_verified == 1
    assert receipt.recovery.checkpoint_verifications == 1
    assert receipt.resources.bytes_read == receipt.io.bytes_read
    assert receipt.resources.recovery_ops == receipt.recovery.recovery_ops
    assert reopened.get("ground/main") == {"value": 1}


def test_measured_binary_read_binds_content_digest_without_materializing_json(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    payload = bytes(range(256)) * 8
    blob = memory.store_blob(payload)

    with memory.measure("memory.load_blob") as measured:
        restored = memory.load_blob(blob)
        measured.record_result(restored)

    receipt = measured.receipt
    assert receipt is not None
    assert receipt.verify()
    assert receipt.result_digest is not None
    assert receipt.io.page_read_ops == 1
    assert receipt.io.page_bytes_read == len(payload) + 4



def test_failed_atomic_object_write_is_included_as_submitted_io(tmp_path, monkeypatch):
    import structural_vision.memory as memory_module

    memory = PersistentStructuralMemory(tmp_path / "memory")
    value = {"object": "orphaned"}
    digest = __import__("hashlib").sha256(canonical_bytes(value)).hexdigest()
    target = memory._object_path(digest)
    original_atomic_write = memory_module.atomic_write

    def replace_then_interrupt(path, data):
        original_atomic_write(path, data)
        if path == target:
            raise OSError("simulated post-replacement interruption")

    with pytest.raises(OSError, match="post-replacement"):
        with memory.measure("memory.put.interrupted") as measured:
            monkeypatch.setattr(memory_module, "atomic_write", replace_then_interrupt)
            try:
                memory.put("orphan", value, expected_revision=0)
            finally:
                monkeypatch.setattr(memory_module, "atomic_write", original_atomic_write)

    receipt = measured.receipt
    assert receipt is not None
    assert receipt.status == "failed"
    assert receipt.io.object_write_ops == 1
    assert receipt.io.object_bytes_written == len(canonical_bytes(value))
    assert receipt.io.journal_write_ops == 0
    assert PersistentStructuralMemory(tmp_path / "memory").keys() == ()

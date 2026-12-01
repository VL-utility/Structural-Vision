from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import pytest

from structural_vision.contracts import canonical_bytes
from structural_vision.memory import (
    MemoryConflict,
    MemoryIntegrityError,
    PersistentStructuralMemory,
)
from structural_vision.storage import (
    BlobRef,
    ContentAddressedPageStore,
    StorageError,
    StorageIntegrityError,
)


def test_blob_pages_round_trip_across_restart_and_support_ranges(tmp_path):
    raw = bytes((index * 37 + 11) & 0xFF for index in range(12_345))
    first = ContentAddressedPageStore(tmp_path / "pages")
    ref = first.put_blob(raw)

    assert ref.byte_length == len(raw)
    assert ref.content_digest == hashlib.sha256(raw).hexdigest()
    assert len(ref.page_digests) == 4
    assert BlobRef.from_dict(ref.to_dict()) == ref

    second = ContentAddressedPageStore(tmp_path / "pages")
    assert second.get_blob(ref) == raw
    assert second.read_range(ref, 4010, 300) == raw[4010:4310]
    assert second.read_range(ref, len(raw), 0) == b""
    with pytest.raises(StorageError, match="bounds"):
        second.read_range(ref, len(raw) + 1, 0)


def test_empty_blob_has_a_stable_manifest_and_no_pages(tmp_path):
    store = ContentAddressedPageStore(tmp_path / "pages")
    ref = store.put_blob(b"")
    assert ref.byte_length == 0
    assert ref.page_digests == ()
    assert store.get_blob(ref) == b""
    assert store.read_range(ref, 0, 0) == b""


def test_page_tampering_is_detected_on_read(tmp_path):
    store = ContentAddressedPageStore(tmp_path / "pages")
    ref = store.put_blob(b"page evidence")
    path = store._page_path(ref.page_digests[0])
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0x01
    path.write_bytes(raw)

    fresh = ContentAddressedPageStore(tmp_path / "pages")
    with pytest.raises(StorageIntegrityError, match="digest mismatch"):
        fresh.get_page(ref.page_digests[0])


def test_page_length_must_match_blob_manifest(tmp_path):
    store = ContentAddressedPageStore(tmp_path / "pages")
    ref = store.put_blob(b"x" * 5000)
    full_page_digest = store.put_page(b"y" * 4096)
    forged = BlobRef(
        content_digest=ref.content_digest,
        byte_length=5000,
        page_digests=(ref.page_digests[0], full_page_digest),
    )

    fresh = ContentAddressedPageStore(tmp_path / "pages")
    with pytest.raises(StorageIntegrityError, match="length differs"):
        fresh.get_blob(forged)


def test_memory_revisions_persist_with_parent_lineage_and_cas(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    first = memory.put(
        "ground/finite",
        {"revision": 1, "states": ["a", "b"]},
        expected_revision=0,
    )
    second = memory.put(
        "ground/finite",
        {"revision": 2, "states": ["a", "b", "c"]},
        expected_revision=1,
    )

    assert first.revision == 1
    assert second.revision == 2
    assert second.parent_digest == first.object_digest
    assert memory.get("ground/finite", revision=1)["revision"] == 1
    assert memory.get("ground/finite")["revision"] == 2
    with pytest.raises(MemoryConflict, match="stale"):
        memory.put("ground/finite", {"revision": 3}, expected_revision=1)

    restored = PersistentStructuralMemory(root)
    assert restored.history("ground/finite") == (first, second)
    assert restored.get("ground/finite")["revision"] == 2
    assert restored.keys() == ("ground/finite",)


def test_identical_latest_object_is_idempotent(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    first = memory.put("receipt/one", {"status": "exact"}, expected_revision=0)
    duplicate = memory.put("receipt/one", {"status": "exact"}, expected_revision=1)
    assert duplicate == first
    assert len(memory.history("receipt/one")) == 1


def test_checkpoint_restore_matches_uninterrupted_memory(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    memory.put("ground/a", {"value": 1}, expected_revision=0)
    memory.put("ground/b", {"value": 2}, expected_revision=0)
    memory.put("ground/a", {"value": 3}, expected_revision=1)
    checkpoint = memory.checkpoint()
    expected = {
        key: memory.get(key)
        for key in memory.keys()
    }

    restored = PersistentStructuralMemory(root)
    assert checkpoint.exists()
    assert {key: restored.get(key) for key in restored.keys()} == expected
    assert restored.verify()["status"] == "PASS"


def test_checkpoint_cannot_claim_a_state_outside_journal_history(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    memory.put("ground/a", {"value": 1}, expected_revision=0)
    memory.checkpoint()

    payload = json.loads(memory.checkpoint_path.read_text(encoding="utf-8"))
    payload["state"]["ground/a"]["revision"] = 9
    memory.checkpoint_path.write_bytes(
        __import__("structural_vision.contracts", fromlist=["canonical_bytes"]).canonical_bytes(payload) + b"\n"
    )
    with pytest.raises(MemoryIntegrityError, match="digest mismatch"):
        PersistentStructuralMemory(root)


def test_torn_final_journal_record_is_discarded_during_recovery(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    memory.put("stable", {"value": 1}, expected_revision=0)
    with memory.journal_path.open("ab") as handle:
        handle.write(b'{"schema":"structural-vision.memory-event.v1","sequence":2')
        handle.flush()

    recovered = PersistentStructuralMemory(root)
    assert recovered.get("stable") == {"value": 1}
    assert memory.journal_path.read_bytes().endswith(b"\n")
    recovered.put("after-recovery", {"value": 2}, expected_revision=0)
    final = PersistentStructuralMemory(root)
    assert final.get("after-recovery") == {"value": 2}
    assert final.verify()["journal_events"] == 2


def test_complete_journal_record_tampering_is_detected(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    memory.put("alpha", {"value": 1}, expected_revision=0)
    raw = memory.journal_path.read_bytes()
    assert b'"key":"alpha"' in raw
    memory.journal_path.write_bytes(raw.replace(b'"key":"alpha"', b'"key":"omega"'))
    with pytest.raises(MemoryIntegrityError, match="digest mismatch"):
        PersistentStructuralMemory(root)


def test_referenced_content_object_tampering_is_detected(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    revision = memory.put("ground/a", {"value": 1}, expected_revision=0)
    path = memory._object_path(revision.object_digest)
    path.write_bytes(b'{"value":2}')
    with pytest.raises(MemoryIntegrityError, match="digest mismatch"):
        PersistentStructuralMemory(root)


def test_memory_blob_api_uses_the_same_persistent_page_store(tmp_path):
    root = tmp_path / "memory"
    raw = bytes(range(256)) * 37
    memory = PersistentStructuralMemory(root)
    ref = memory.store_blob(raw)
    restored = PersistentStructuralMemory(root)
    assert restored.load_blob(ref) == raw
    assert restored.read_blob_range(ref, 50, 400) == raw[50:450]
    assert restored.verify()["page_store"]["status"] == "PASS"


def test_separate_memory_instances_serialize_compare_and_swap_writes(tmp_path):
    root = tmp_path / "memory"
    left = PersistentStructuralMemory(root)
    right = PersistentStructuralMemory(root)

    def write(instance, value):
        try:
            return instance.put("shared", {"value": value}, expected_revision=0)
        except MemoryConflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda item: write(*item), [(left, 1), (right, 2)]))

    assert sum(result is not None for result in results) == 1
    restored = PersistentStructuralMemory(root)
    assert len(restored.history("shared")) == 1
    assert restored.get("shared")["value"] in (1, 2)

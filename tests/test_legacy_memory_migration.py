"""Conformance tests for the predecessor VL store migration reader."""

import hashlib
import struct

import pytest

from structural_vision.contracts import canonical_bytes, canonical_digest
from structural_vision.legacy_migration import (
    LegacyMigrationError,
    migrate_vl_store_v1,
)
from structural_vision.memory import PersistentStructuralMemory
from structural_vision.storage import BlobRef

PAGE_SIZE = 4096


def _legacy_page_digest(payload: bytes) -> str:
    padded = payload + b"\x00" * (PAGE_SIZE - len(payload))
    return canonical_digest(
        "vl.m1-page.v1",
        {"len": len(payload), "raw_sha256": hashlib.sha256(padded).hexdigest()},
    )


def _write_legacy_page(root, payload: bytes) -> str:
    digest = _legacy_page_digest(payload)
    path = root / "pages" / digest[:2] / f"{digest}.vlpage"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<I", len(payload)) + payload)
    return digest


def _write_legacy_store(root, entries, *, with_pages=True):
    ledger = bytearray()
    raw_entries = []
    for record_id, spec, signature_key in entries:
        digest = canonical_digest(
            "vl.structural-memory.v1",
            {
                "law_family": "affine",
                "record_id": record_id,
                "spec": spec,
                "status": "certified_ground",
            },
        )
        core = {
            "digest": digest,
            "law_family": "affine",
            "record_id": record_id,
            "spec": spec,
            "status": "certified_ground",
        }
        core_bytes = canonical_bytes(core)
        page_digests = []
        if with_pages:
            for offset in range(0, len(core_bytes), PAGE_SIZE):
                page_digests.append(_write_legacy_page(root, core_bytes[offset:offset + PAGE_SIZE]))
        full = {
            **core,
            "page_digests": page_digests,
            "signature_key": signature_key,
        }
        ledger.extend(canonical_bytes(full) + b"\n")
        raw_entries.append((full, core_bytes))
    root.mkdir(parents=True, exist_ok=True)
    (root / "structural_memory.jsonl").write_bytes(bytes(ledger))
    return raw_entries


def test_migrate_vl_store_imports_records_and_readdresses_verified_m1_pages(tmp_path):
    source = tmp_path / "source"
    large_spec = {"parameters": {"seed": 7}, "description": "x" * 9000}
    expected = _write_legacy_store(
        source,
        [
            ("counter", {"parameters": {"seed": 1}}, "sig-1"),
            ("counter", large_spec, "sig-2"),
        ],
    )
    target = PersistentStructuralMemory(tmp_path / "target")

    report = migrate_vl_store_v1(source, target)

    assert report.record_count == 2
    assert report.unique_page_count >= 4
    assert report.page_payload_bytes > 0
    assert report.report_digest
    receipt = target.get(f"{report.migration_key}/receipt")
    assert receipt == report.to_dict()

    for line_number, (legacy, core_bytes) in enumerate(expected, start=1):
        imported = target.get(f"{report.migration_key}/records/{line_number:012d}")
        assert imported["legacy_record"] == legacy
        assert imported["epistemic_treatment"] == "archival_only_not_re_admitted"
        assert target.load_blob(BlobRef.from_dict(imported["legacy_core_blob"])) == core_bytes
        for mapping in imported["legacy_page_map"]:
            assert target.load_blob(BlobRef.from_dict(mapping["target_blob"]))

    # Identical source input is idempotent, including stable migration identity.
    repeated = migrate_vl_store_v1(source, target)
    assert repeated == report
    assert target.history(f"{report.migration_key}/receipt")[-1].revision == 1


def test_migration_preserves_each_ledger_line_when_record_id_is_reused(tmp_path):
    source = tmp_path / "source"
    entries = _write_legacy_store(
        source,
        [
            ("same-id", {"revision": 1}, "first-signature"),
            ("same-id", {"revision": 2}, "second-signature"),
        ],
    )
    target = PersistentStructuralMemory(tmp_path / "target")

    report = migrate_vl_store_v1(source, target)

    assert report.record_count == 2
    first = target.get(f"{report.migration_key}/records/000000000001")
    second = target.get(f"{report.migration_key}/records/000000000002")
    assert first["legacy_record"]["spec"] == entries[0][0]["spec"]
    assert second["legacy_record"]["spec"] == entries[1][0]["spec"]
    assert first["legacy_record"]["digest"] != second["legacy_record"]["digest"]


def test_migration_rejects_invalid_legacy_record_before_destination_mutation(tmp_path):
    source = tmp_path / "source"
    entries = _write_legacy_store(source, [("counter", {"seed": 1}, None)])
    ledger_path = source / "structural_memory.jsonl"
    record = entries[0][0] | {"status": "observed"}
    ledger_path.write_bytes(canonical_bytes(record) + b"\n")
    target = PersistentStructuralMemory(tmp_path / "target")

    with pytest.raises(LegacyMigrationError, match="not CERTIFIED_GROUND"):
        migrate_vl_store_v1(source, target)

    assert target.keys() == ()


def test_migration_rejects_corrupted_or_missing_legacy_page_before_destination_mutation(tmp_path):
    source = tmp_path / "source"
    _write_legacy_store(source, [("counter", {"seed": 1}, None)])
    page_path = next((source / "pages").glob("*/*.vlpage"))
    raw = bytearray(page_path.read_bytes())
    raw[-1] ^= 0x01
    page_path.write_bytes(raw)
    target = PersistentStructuralMemory(tmp_path / "target")

    with pytest.raises(LegacyMigrationError, match="digest mismatch"):
        migrate_vl_store_v1(source, target)

    assert target.keys() == ()
    assert target.pages.list_pages() == ()


def test_migration_rejects_torn_ledger_tail(tmp_path):
    source = tmp_path / "source"
    _write_legacy_store(source, [("counter", {"seed": 1}, None)])
    with (source / "structural_memory.jsonl").open("ab") as handle:
        handle.write(b'{"digest":"partial"')
    target = PersistentStructuralMemory(tmp_path / "target")

    with pytest.raises(LegacyMigrationError, match="incomplete final line"):
        migrate_vl_store_v1(source, target)

    assert target.keys() == ()


def test_migration_without_page_backing_preserves_ledger_records(tmp_path):
    source = tmp_path / "source"
    entries = _write_legacy_store(source, [("counter", {"seed": 1}, None)], with_pages=False)
    target = PersistentStructuralMemory(tmp_path / "target")

    report = migrate_vl_store_v1(source, target)

    assert report.record_count == 1
    assert report.unique_page_count == 0
    imported = target.get(f"{report.migration_key}/records/000000000001")
    assert imported["legacy_record"] == entries[0][0]
    assert imported["legacy_page_map"] == []


def test_migration_resumes_after_interrupted_immutable_record_publication(tmp_path, monkeypatch):
    source = tmp_path / "source"
    _write_legacy_store(
        source,
        [
            ("one", {"seed": 1}, None),
            ("two", {"seed": 2}, None),
        ],
        with_pages=False,
    )
    target = PersistentStructuralMemory(tmp_path / "target")
    original_put = target.put
    calls = 0

    def interrupt_after_first_record(key, value, *, expected_revision):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated migration interruption")
        return original_put(key, value, expected_revision=expected_revision)

    monkeypatch.setattr(target, "put", interrupt_after_first_record)
    with pytest.raises(OSError, match="migration interruption"):
        migrate_vl_store_v1(source, target)

    monkeypatch.setattr(target, "put", original_put)
    report = migrate_vl_store_v1(source, target)

    assert report.record_count == 2
    assert target.get(f"{report.migration_key}/records/000000000001")["legacy_record"]["record_id"] == "one"
    assert target.get(f"{report.migration_key}/records/000000000002")["legacy_record"]["record_id"] == "two"
    assert target.history(f"{report.migration_key}/records/000000000001")[-1].revision == 1
    assert target.history(f"{report.migration_key}/records/000000000002")[-1].revision == 1

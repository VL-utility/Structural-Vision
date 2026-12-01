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
        for mapping, source_digest in zip(
            imported["legacy_page_map"], legacy["page_digests"], strict=True
        ):
            assert mapping["source_digest"] == source_digest
            source_raw = (source / "pages" / source_digest[:2] / f"{source_digest}.vlpage").read_bytes()
            source_length = struct.unpack_from("<I", source_raw, 0)[0]
            source_payload = source_raw[4:4 + source_length]
            assert target.load_blob(BlobRef.from_dict(mapping["target_blob"])) == source_payload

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


def _mailcpu_event(sequence, kind, payload, previous_digest):
    import json

    canonical = json.dumps(
        {
            "kind": kind,
            "payload": payload,
            "previous_digest": previous_digest,
            "sequence": sequence,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(bytes.fromhex(previous_digest) + canonical).hexdigest()
    return {
        "sequence": sequence,
        "kind": kind,
        "payload": payload,
        "previous_digest": previous_digest,
        "digest": digest,
    }


def _write_mailcpu_checkpoint(path, *, include_page_backing=True):
    import json

    from structural_vision.legacy_migration import MAILCPU_CHECKPOINT_FORMAT

    proposal_id = hashlib.sha256(b"legacy proposal").hexdigest()
    spec_digest = hashlib.sha256(b"legacy spec").hexdigest()
    certificate_digest = hashlib.sha256(b"legacy certificate").hexdigest()
    memory_id = "legacy-counter"
    propose_payload = {
        "proposal_id": proposal_id,
        "memory_id": memory_id,
        "revision": 1,
        "spec_digest": spec_digest,
        "certificate_digest": certificate_digest,
    }
    admit_payload = {**propose_payload, "expected_revision": 0}
    journal = []
    previous = "0" * 64
    for sequence, kind, payload in (
        (1, "structural_memory.propose", propose_payload),
        (2, "structural_memory.admit", admit_payload),
    ):
        record = _mailcpu_event(sequence, kind, payload, previous)
        journal.append(record)
        previous = record["digest"]

    proposal = {
        "proposal_id": proposal_id,
        "spec": {
            "memory_id": memory_id,
            "revision": 1,
            "parent_digest": None,
        },
        "certificate": {},
        "witnesses": [],
    }
    registry = {
        "schema": "mailcpu.structural-memory-registry.v1",
        "proposals": [proposal],
        "admitted": [proposal_id],
        "active": {memory_id: proposal_id},
        "read_cache": [],
        "journal_anchor": {"sequence": len(journal), "digest": previous},
    }

    local_payload = b"legacy local copy-on-write page"
    local_digest = hashlib.sha256(local_payload).hexdigest()
    structural_page_digest = hashlib.sha256(b"symbolic page reference").hexdigest()
    page_backing = {
        "provider_type": "structural_memory_page_backing",
        "schema_version": 1,
        "pages": {
            structural_page_digest: {
                "memory_id": memory_id,
                "revision": 1,
                "context": {},
                "coordinate_start": 0,
                "size": 4096,
                "spec_digest": spec_digest,
                "certificate_digest": certificate_digest,
            }
        },
        "local_pages": {local_digest: local_payload.hex()},
    }
    vm = {
        "environment": {"kernel": {"journal": journal}},
    }
    if include_page_backing:
        vm["page_backing_state"] = page_backing
    state = {
        "vm": vm,
        "structural_memory": registry,
        "services": {},
        "hypervisor": {},
        "hypervisor_arbitration": {},
        "seed_admission": {},
    }
    canonical_state = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    document = {
        "format": MAILCPU_CHECKPOINT_FORMAT,
        "digest": hashlib.sha256(canonical_state).hexdigest(),
        "state": state,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "proposal_id": proposal_id,
        "local_digest": local_digest,
        "local_payload": local_payload,
        "structural_page_digest": structural_page_digest,
        "page_backing": page_backing,
        "journal_head": previous,
    }


def test_mailcpu_checkpoint_import_verifies_hash_chain_and_preserves_inert_page_descriptors(tmp_path):
    from structural_vision.legacy_migration import migrate_mailcpu_checkpoint_v1

    checkpoint = tmp_path / "legacy-checkpoint.json"
    source = _write_mailcpu_checkpoint(checkpoint)
    target = PersistentStructuralMemory(tmp_path / "target")

    report = migrate_mailcpu_checkpoint_v1(checkpoint, target)

    assert report.journal_event_count == 2
    assert report.proposal_count == 1
    assert report.admitted_count == 1
    assert report.page_reference_count == 1
    assert report.local_page_count == 1
    assert report.local_page_bytes == len(source["local_payload"])
    assert report.journal_head == source["journal_head"]

    archive = target.get(f"{report.migration_key}/checkpoint")
    assert archive["activation"] == "archival_only_host_policy_not_rebound"
    assert archive["structural_page_references"][source["structural_page_digest"]] == (
        source["page_backing"]["pages"][source["structural_page_digest"]]
    )
    local_mapping = archive["local_page_mappings"][0]
    assert local_mapping["source_digest"] == source["local_digest"]
    assert target.load_blob(BlobRef.from_dict(local_mapping["target_blob"])) == source["local_payload"]

    repeated = migrate_mailcpu_checkpoint_v1(checkpoint, target)
    assert repeated == report
    assert target.history(f"{report.migration_key}/checkpoint")[-1].revision == 1


def test_mailcpu_checkpoint_import_rejects_bad_outer_state_digest_before_writes(tmp_path):
    import json

    from structural_vision.legacy_migration import migrate_mailcpu_checkpoint_v1

    checkpoint = tmp_path / "legacy-checkpoint.json"
    _write_mailcpu_checkpoint(checkpoint)
    document = json.loads(checkpoint.read_text(encoding="utf-8"))
    document["state"]["services"]["tampered"] = True
    checkpoint.write_text(json.dumps(document), encoding="utf-8")
    target = PersistentStructuralMemory(tmp_path / "target")

    with pytest.raises(LegacyMigrationError, match="state digest mismatch"):
        migrate_mailcpu_checkpoint_v1(checkpoint, target)

    assert target.keys() == ()
    assert target.pages.list_pages() == ()


def test_mailcpu_checkpoint_import_rejects_journal_chain_tampering_before_writes(tmp_path):
    import json

    from structural_vision.legacy_migration import migrate_mailcpu_checkpoint_v1

    checkpoint = tmp_path / "legacy-checkpoint.json"
    _write_mailcpu_checkpoint(checkpoint)
    document = json.loads(checkpoint.read_text(encoding="utf-8"))
    document["state"]["vm"]["environment"]["kernel"]["journal"][0]["payload"]["memory_id"] = "forged"
    canonical_state = json.dumps(document["state"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    document["digest"] = hashlib.sha256(canonical_state).hexdigest()
    checkpoint.write_text(json.dumps(document), encoding="utf-8")
    target = PersistentStructuralMemory(tmp_path / "target")

    with pytest.raises(LegacyMigrationError, match="journal digest mismatch"):
        migrate_mailcpu_checkpoint_v1(checkpoint, target)

    assert target.keys() == ()


def test_mailcpu_checkpoint_import_rejects_local_page_hash_mismatch(tmp_path):
    import json

    from structural_vision.legacy_migration import migrate_mailcpu_checkpoint_v1

    checkpoint = tmp_path / "legacy-checkpoint.json"
    _write_mailcpu_checkpoint(checkpoint)
    document = json.loads(checkpoint.read_text(encoding="utf-8"))
    local_pages = document["state"]["vm"]["page_backing_state"]["local_pages"]
    digest = next(iter(local_pages))
    local_pages[digest] = b"tampered".hex()
    canonical_state = json.dumps(document["state"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    document["digest"] = hashlib.sha256(canonical_state).hexdigest()
    checkpoint.write_text(json.dumps(document), encoding="utf-8")
    target = PersistentStructuralMemory(tmp_path / "target")

    with pytest.raises(LegacyMigrationError, match="local page content digest mismatch"):
        migrate_mailcpu_checkpoint_v1(checkpoint, target)

    assert target.keys() == ()


def test_mailcpu_checkpoint_without_page_backing_is_archived(tmp_path):
    from structural_vision.legacy_migration import migrate_mailcpu_checkpoint_v1

    checkpoint = tmp_path / "legacy-checkpoint.json"
    _write_mailcpu_checkpoint(checkpoint, include_page_backing=False)
    target = PersistentStructuralMemory(tmp_path / "target")

    report = migrate_mailcpu_checkpoint_v1(checkpoint, target)

    archive = target.get(f"{report.migration_key}/checkpoint")
    assert archive["page_backing_snapshot"] is None
    assert archive["local_page_mappings"] == []
    assert report.page_reference_count == 0
    assert report.local_page_count == 0


def test_mailcpu_checkpoint_rejects_invalid_registry_journal_anchor(tmp_path):
    import json

    from structural_vision.legacy_migration import migrate_mailcpu_checkpoint_v1

    checkpoint = tmp_path / "legacy-checkpoint.json"
    _write_mailcpu_checkpoint(checkpoint)
    document = json.loads(checkpoint.read_text(encoding="utf-8"))
    document["state"]["structural_memory"]["journal_anchor"]["sequence"] = 1
    canonical_state = json.dumps(document["state"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    document["digest"] = hashlib.sha256(canonical_state).hexdigest()
    checkpoint.write_text(json.dumps(document), encoding="utf-8")
    target = PersistentStructuralMemory(tmp_path / "target")

    with pytest.raises(LegacyMigrationError, match="anchor sequence mismatch"):
        migrate_mailcpu_checkpoint_v1(checkpoint, target)

    assert target.keys() == ()



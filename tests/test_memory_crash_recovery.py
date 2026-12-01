"""Fault-injection tests for structural-memory persistence boundaries."""

import hashlib
import json
from pathlib import Path

import pytest

import structural_vision.memory as memory_module
import structural_vision.storage as storage_module
from structural_vision.contracts import canonical_bytes
from structural_vision.memory import PersistentStructuralMemory
from structural_vision.storage import ContentAddressedPageStore


def _interrupted_atomic_write(module, target: Path, *, after_replace: bool):
    """Raise immediately before or after the target's atomic replacement."""
    original = module.atomic_write

    def interrupted(path, data):
        if Path(path) == target:
            if after_replace:
                original(path, data)
            raise OSError("simulated interruption at atomic replacement")
        original(path, data)

    return interrupted


@pytest.mark.parametrize(
    "after_replace",
    [False, True],
    ids=["before-replace", "after-replace"],
)
def test_page_write_interruption_is_safe_to_retry(tmp_path, monkeypatch, after_replace):
    root = tmp_path / "pages"
    store = ContentAddressedPageStore(root)
    payload = b"page payload whose identity is fixed"
    digest = store._page_digest(payload)
    target = store._page_path(digest)

    with monkeypatch.context() as scoped:
        scoped.setattr(
            storage_module,
            "atomic_write",
            _interrupted_atomic_write(
                storage_module, target, after_replace=after_replace
            ),
        )
        with pytest.raises(OSError, match="simulated interruption"):
            store.put_page(payload)

    # Before replacement there is no page. After replacement the complete,
    # content-addressed page is already durable and independently verifiable.
    assert target.exists() is after_replace
    recovered = ContentAddressedPageStore(root)
    if after_replace:
        assert recovered.get_page(digest) == payload

    # Repeating the same content-addressed write is safe in either outcome.
    assert recovered.put_page(payload) == digest
    assert recovered.get_page(digest) == payload


@pytest.mark.parametrize(
    "after_replace",
    [False, True],
    ids=["before-replace", "after-replace"],
)
def test_object_write_interruption_never_publishes_an_unjournaled_revision(
    tmp_path, monkeypatch, after_replace
):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    key = "grounds/finite"
    value = {"schema": "fixture.ground.v1", "states": ["a", "b"]}
    digest = hashlib.sha256(canonical_bytes(value)).hexdigest()
    target = memory._object_path(digest)

    with monkeypatch.context() as scoped:
        scoped.setattr(
            memory_module,
            "atomic_write",
            _interrupted_atomic_write(
                memory_module, target, after_replace=after_replace
            ),
        )
        with pytest.raises(OSError, match="simulated interruption"):
            memory.put(key, value, expected_revision=0)

    assert target.exists() is after_replace
    assert memory.journal_path.read_bytes() == b""

    recovered = PersistentStructuralMemory(root)
    assert recovered.keys() == ()
    assert recovered.history(key) == ()

    # An object left behind after replacement is an unreachable CAS object,
    # not a committed revision. The same write can safely publish it later.
    revision = recovered.put(key, value, expected_revision=0)
    assert revision.revision == 1
    final = PersistentStructuralMemory(root)
    assert final.get(key) == value
    assert final.history(key) == (revision,)


def test_journal_fsync_failure_rolls_back_only_the_uncommitted_suffix(
    tmp_path, monkeypatch
):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    stable = memory.put("stable", {"value": 1}, expected_revision=0)
    durable_prefix = memory.journal_path.read_bytes()

    original_fsync = memory_module.os.fsync
    fsync_calls = 0

    def fail_journal_fsync(file_descriptor):
        nonlocal fsync_calls
        fsync_calls += 1
        # The object atomic write performs a file fsync and a directory fsync;
        # the third call is the journal record's durability boundary.
        if fsync_calls == 3:
            raise OSError("simulated journal fsync failure")
        return original_fsync(file_descriptor)

    with monkeypatch.context() as scoped:
        scoped.setattr(memory_module.os, "fsync", fail_journal_fsync)
        with pytest.raises(OSError, match="simulated journal fsync failure"):
            memory.put("uncommitted", {"value": 2}, expected_revision=0)

    # The append path must restore the exact previous journal prefix and sync
    # that rollback before returning the failed write to its caller.
    assert fsync_calls == 4
    assert memory.journal_path.read_bytes() == durable_prefix

    recovered = PersistentStructuralMemory(root)
    assert recovered.get("stable") == {"value": 1}
    assert recovered.history("stable") == (stable,)
    assert recovered.keys() == ("stable",)
    assert recovered.put(
        "uncommitted", {"value": 2}, expected_revision=0
    ).revision == 1


def test_durable_journal_commit_is_replayed_after_interrupted_publication(
    tmp_path, monkeypatch
):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    value = {"result": "committed"}
    original_restore = memory._restore_locked
    restore_calls = 0

    def interrupt_after_append():
        nonlocal restore_calls
        restore_calls += 1
        if restore_calls == 2:
            raise RuntimeError("simulated interruption after journal fsync")
        return original_restore()

    with monkeypatch.context() as scoped:
        scoped.setattr(memory, "_restore_locked", interrupt_after_append)
        with pytest.raises(RuntimeError, match="after journal fsync"):
            memory.put("receipts/committed", value, expected_revision=0)

    assert restore_calls == 2
    assert memory.journal_path.read_bytes().endswith(b"\n")

    # The caller did not receive a revision, but the complete journal record
    # crossed the fsync boundary. A fresh process must therefore recover it.
    recovered = PersistentStructuralMemory(root)
    history = recovered.history("receipts/committed")
    assert len(history) == 1
    assert history[0].revision == 1
    assert recovered.get("receipts/committed") == value
    assert recovered.verify()["status"] == "PASS"


@pytest.mark.parametrize(
    "after_replace",
    [False, True],
    ids=["before-replace", "after-replace"],
)
def test_checkpoint_replacement_interruption_recovers_from_valid_journal_prefix(
    tmp_path, monkeypatch, after_replace
):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    memory.put("first", {"value": 1}, expected_revision=0)
    memory.checkpoint()
    previous_checkpoint = memory.checkpoint_path.read_bytes()

    memory.put("second", {"value": 2}, expected_revision=0)
    with monkeypatch.context() as scoped:
        scoped.setattr(
            memory_module,
            "atomic_write",
            _interrupted_atomic_write(
                memory_module,
                memory.checkpoint_path,
                after_replace=after_replace,
            ),
        )
        with pytest.raises(OSError, match="simulated interruption"):
            memory.checkpoint()

    checkpoint_bytes = memory.checkpoint_path.read_bytes()
    if after_replace:
        assert checkpoint_bytes != previous_checkpoint
        assert json.loads(checkpoint_bytes)["sequence"] == 2
    else:
        assert checkpoint_bytes == previous_checkpoint
        assert json.loads(checkpoint_bytes)["sequence"] == 1

    # A pre-replacement failure leaves the earlier valid prefix checkpoint;
    # a post-replacement failure leaves the new complete checkpoint. In both
    # cases the journal remains authoritative and recovery is equivalent.
    recovered = PersistentStructuralMemory(root)
    assert recovered.get("first") == {"value": 1}
    assert recovered.get("second") == {"value": 2}
    assert recovered.verify()["status"] == "PASS"

"""Conformance tests for immutable, offline Hugging Face snapshot admission."""

import json

import pytest

from structural_vision import (
    HF_IMPORT_NAMESPACE,
    HuggingFaceSnapshotRefused,
    PersistentStructuralMemory,
    PinnedHuggingFaceSnapshotCapture,
    RepositoryFileCapture,
    SafetensorsShardCapture,
    get_pinned_huggingface_snapshot_receipt,
    import_pinned_huggingface_snapshot,
)


REVISION = "0123456789abcdef0123456789abcdef01234567"
MODEL_ID = "org/dense-fixture"


def _safetensors_shard(path, tensor_header, payload_bytes):
    raw = json.dumps(tensor_header, separators=(",", ":")).encode("utf-8")
    padded_length = ((len(raw) + 7) // 8) * 8
    prefix = (
        padded_length.to_bytes(8, "little")
        + raw
        + b" " * (padded_length - len(raw))
    )
    return SafetensorsShardCapture(
        file_path=path,
        file_size=len(prefix) + payload_bytes,
        header_prefix=prefix,
    )


def two_shard_capture(*, index_override=None, revision=REVISION):
    shard_a = _safetensors_shard(
        "model-00001-of-00002.safetensors",
        {
            "linear.weight": {
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [0, 16],
            }
        },
        16,
    )
    shard_b = _safetensors_shard(
        "model-00002-of-00002.safetensors",
        {
            "linear.bias": {
                "dtype": "F32",
                "shape": [2],
                "data_offsets": [0, 8],
            }
        },
        8,
    )
    config = {
        "model_type": "dense-fixture",
        "architectures": ["DenseFixtureForCausalLM"],
        "architecture_family": "dense",
        "hidden_size": 2,
        "num_hidden_layers": 1,
    }
    tokenizer = {
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {"hello": 0, "world": 1},
        },
    }
    tokenizer_config = {
        "model_max_length": 64,
        "bos_token": "<s>",
        "eos_token": "</s>",
    }
    index = index_override or {
        "metadata": {"total_size": 24},
        "weight_map": {
            "linear.weight": "model-00001-of-00002.safetensors",
            "linear.bias": "model-00002-of-00002.safetensors",
        },
    }
    return PinnedHuggingFaceSnapshotCapture(
        model_id=MODEL_ID,
        revision=revision,
        config_file=RepositoryFileCapture(
            "config.json",
            json.dumps(config, separators=(",", ":")).encode("utf-8"),
        ),
        shards=(shard_a, shard_b),
        tokenizer_files=(
            RepositoryFileCapture(
                "tokenizer.json",
                json.dumps(tokenizer, separators=(",", ":")).encode("utf-8"),
            ),
            RepositoryFileCapture(
                "tokenizer_config.json",
                json.dumps(tokenizer_config, separators=(",", ":")).encode("utf-8"),
            ),
        ),
        auxiliary_files=(
            RepositoryFileCapture(
                "generation_config.json",
                b'{"eos_token_id":1,"do_sample":false}',
            ),
        ),
        index_file=RepositoryFileCapture(
            "model.safetensors.index.json",
            json.dumps(index, separators=(",", ":")).encode("utf-8"),
        ),
    )


def test_import_pinned_two_shard_snapshot_persists_all_artifacts_and_model_ground(tmp_path):
    memory_root = tmp_path / "memory"
    memory = PersistentStructuralMemory(memory_root)
    capture = two_shard_capture()

    imported = import_pinned_huggingface_snapshot(capture, memory)

    assert imported.model_ground.model_id == MODEL_ID
    assert imported.model_ground.revision == REVISION
    assert imported.model_ground.architecture["model_type"] == "dense-fixture"
    assert imported.model_ground.architecture["architecture_family"] == "dense"
    assert {
        item.file_path for item in imported.model_ground.files
    } == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    assert {item.name for item in imported.model_ground.tensors} == {
        "linear.weight",
        "linear.bias",
    }

    receipt = imported.receipt
    assert receipt.verify()
    assert receipt.weight_map_count == 2
    assert receipt.index_total_size == 24
    assert receipt.tensor_payload_byte_length == 24
    assert receipt.repository_origin_authenticated if hasattr(receipt, "repository_origin_authenticated") else True
    assert len(receipt.artifact_refs) == 5
    assert len(receipt.shard_headers) == 2
    assert receipt.verify_artifacts(memory, imported.model_ground)

    roles = {item.role for item in receipt.artifact_refs}
    assert roles == {"config", "tokenizer", "auxiliary", "index"}
    assert all(
        item.source_ref.provenance["repository_origin_authenticated"] is False
        for item in receipt.artifact_refs
    )

    assert memory.get_model_ground(imported.model_ground_key) == imported.model_ground.to_dict()
    assert memory.history(imported.model_ground_key)[0].revision == 1
    assert memory.history(imported.receipt_key)[0].revision == 1


def test_snapshot_receipt_reconstructs_and_verifies_after_memory_restart(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    imported = import_pinned_huggingface_snapshot(two_shard_capture(), memory)

    reopened = PersistentStructuralMemory(root)
    restored_receipt = get_pinned_huggingface_snapshot_receipt(
        reopened,
        imported.receipt_key,
    )
    assert restored_receipt == imported.receipt
    assert restored_receipt.verify()
    assert restored_receipt.verify_artifacts(reopened, imported.model_ground)


def test_reimport_of_identical_pinned_snapshot_is_idempotent(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    capture = two_shard_capture()

    first = import_pinned_huggingface_snapshot(capture, memory)
    second = import_pinned_huggingface_snapshot(capture, memory)

    assert first.model_ground.digest == second.model_ground.digest
    assert first.receipt.digest == second.receipt.digest
    assert first.model_ground_key == second.model_ground_key
    assert first.receipt_key == second.receipt_key
    assert memory.history(first.model_ground_key)[0].revision == 1
    assert memory.history(first.receipt_key)[0].revision == 1


def test_single_shard_snapshot_without_index_is_admitted_with_unindexed_status(tmp_path):
    shard = _safetensors_shard(
        "model.safetensors",
        {
            "embedding.weight": {
                "dtype": "F16",
                "shape": [2, 2],
                "data_offsets": [0, 8],
            }
        },
        8,
    )
    capture = PinnedHuggingFaceSnapshotCapture(
        model_id=MODEL_ID,
        revision=REVISION,
        config_file=RepositoryFileCapture(
            "config.json",
            b'{"model_type":"embedding-fixture","architectures":["EmbeddingModel"]}',
        ),
        shards=(shard,),
    )
    memory = PersistentStructuralMemory(tmp_path / "memory")

    imported = import_pinned_huggingface_snapshot(capture, memory)

    assert imported.receipt.index_artifact_digest is None
    assert imported.receipt.weight_map_digest is None
    assert imported.receipt.weight_map_count == 0
    assert imported.receipt.index_total_size is None
    assert imported.receipt.verify_artifacts(memory, imported.model_ground)


def test_multi_shard_capture_requires_index_before_import():
    shard_a = _safetensors_shard("one.safetensors", {}, 0)
    shard_b = _safetensors_shard("two.safetensors", {}, 0)
    with pytest.raises(HuggingFaceSnapshotRefused, match="require a Safetensors index"):
        PinnedHuggingFaceSnapshotCapture(
            model_id=MODEL_ID,
            revision=REVISION,
            config_file=RepositoryFileCapture("config.json", b'{"model_type":"x"}'),
            shards=(shard_a, shard_b),
        )


def test_non_commit_revision_is_refused_even_when_model_id_is_valid():
    with pytest.raises(HuggingFaceSnapshotRefused, match="immutable, lowercase 40-character Git commit SHA"):
        two_shard_capture(revision="main")


@pytest.mark.parametrize(
    "bad_config",
    [
        b'{"model_type":"first","model_type":"second"}',
        b'{"architectures":"not-an-array","model_type":"dense"}',
        b'{"model_type":""}',
        b'{"model_type":"dense","architecture_family":17}',
        b'{"model_type":"dense","hidden_size":NaN}',
    ],
)
def test_invalid_or_ambiguous_config_json_is_refused_before_destination_writes(tmp_path, bad_config):
    original = two_shard_capture()
    capture = PinnedHuggingFaceSnapshotCapture(
        model_id=original.model_id,
        revision=original.revision,
        config_file=RepositoryFileCapture("config.json", bad_config),
        shards=original.shards,
        tokenizer_files=original.tokenizer_files,
        auxiliary_files=original.auxiliary_files,
        index_file=original.index_file,
    )
    memory = PersistentStructuralMemory(tmp_path / "memory")

    with pytest.raises(HuggingFaceSnapshotRefused):
        import_pinned_huggingface_snapshot(capture, memory)

    assert memory.keys() == ()
    assert memory.pages.list_pages() == ()


@pytest.mark.parametrize(
    "index",
    [
        {
            "metadata": {"total_size": 24},
            "weight_map": {"linear.weight": "model-00001-of-00002.safetensors"},
        },
        {
            "metadata": {"total_size": 24},
            "weight_map": {
                "linear.weight": "model-00001-of-00002.safetensors",
                "linear.bias": "model-00001-of-00002.safetensors",
            },
        },
        {
            "metadata": {"total_size": 25},
            "weight_map": {
                "linear.weight": "model-00001-of-00002.safetensors",
                "linear.bias": "model-00002-of-00002.safetensors",
            },
        },
    ],
)
def test_index_missing_tensor_wrong_shard_or_wrong_total_size_is_refused_before_write(tmp_path, index):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    with pytest.raises(HuggingFaceSnapshotRefused):
        import_pinned_huggingface_snapshot(
            two_shard_capture(index_override=index),
            memory,
        )
    assert memory.keys() == ()
    assert memory.pages.list_pages() == ()


def test_snapshot_index_rejects_duplicate_keys_and_path_traversal(tmp_path):
    original = two_shard_capture()
    duplicate_index = RepositoryFileCapture(
        "model.safetensors.index.json",
        (
            b'{"metadata":{"total_size":24},"weight_map":'
            b'{"linear.weight":"model-00001-of-00002.safetensors",'
            b'"linear.weight":"model-00002-of-00002.safetensors"}}'
        ),
    )
    memory = PersistentStructuralMemory(tmp_path / "duplicate-memory")
    capture = PinnedHuggingFaceSnapshotCapture(
        model_id=MODEL_ID,
        revision=REVISION,
        config_file=original.config_file,
        shards=original.shards,
        index_file=duplicate_index,
    )
    with pytest.raises(HuggingFaceSnapshotRefused, match="duplicate JSON key"):
        import_pinned_huggingface_snapshot(capture, memory)
    assert memory.pages.list_pages() == ()

    with pytest.raises(HuggingFaceSnapshotRefused, match="safe relative POSIX path"):
        RepositoryFileCapture("../outside.json", b"{}")


def test_snapshot_receipt_rejects_tampered_scope_markers_and_artifact_digest(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    imported = import_pinned_huggingface_snapshot(two_shard_capture(), memory)
    payload = imported.receipt.to_dict()
    payload["repository_origin_authenticated"] = True
    with pytest.raises(HuggingFaceSnapshotRefused):
        type(imported.receipt).from_dict(payload)

    payload = imported.receipt.to_dict()
    payload["artifact_digests"][0] = "0" * 64
    with pytest.raises(HuggingFaceSnapshotRefused):
        type(imported.receipt).from_dict(payload)


def test_wrong_index_path_suffix_is_refused():
    with pytest.raises(HuggingFaceSnapshotRefused, match="index path must end"):
        PinnedHuggingFaceSnapshotCapture(
            model_id=MODEL_ID,
            revision=REVISION,
            config_file=RepositoryFileCapture("config.json", b'{"model_type":"x"}'),
            shards=(
                _safetensors_shard(
                    "model.safetensors",
                    {"weight": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}},
                    1,
                ),
            ),
            index_file=RepositoryFileCapture("index.json", b'{}'),
        )

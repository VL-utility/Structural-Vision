"""Import a pinned synthetic Hugging Face snapshot into Structural Memory."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from structural_vision import (
    PersistentStructuralMemory,
    PinnedHuggingFaceSnapshotCapture,
    RepositoryFileCapture,
    SafetensorsShardCapture,
    get_pinned_huggingface_snapshot_receipt,
    import_pinned_huggingface_snapshot,
)


REVISION = "0123456789abcdef0123456789abcdef01234567"


def _shard(path: str, header: dict, payload_bytes: int) -> SafetensorsShardCapture:
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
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


def build_synthetic_snapshot() -> PinnedHuggingFaceSnapshotCapture:
    shard_a = _shard(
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
    shard_b = _shard(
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
    }
    tokenizer = {
        "version": "1.0",
        "model": {
            "type": "WordLevel",
            "vocab": {"hello": 0, "world": 1},
        },
    }
    index = {
        "metadata": {"total_size": 24},
        "weight_map": {
            "linear.weight": "model-00001-of-00002.safetensors",
            "linear.bias": "model-00002-of-00002.safetensors",
        },
    }
    return PinnedHuggingFaceSnapshotCapture(
        model_id="example/dense-fixture",
        revision=REVISION,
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
                b'{"model_max_length":64,"bos_token":"<s>","eos_token":"</s>"}',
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


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="structural-vision-hf-snapshot-") as directory:
        root = Path(directory) / "memory"
        memory = PersistentStructuralMemory(root)
        imported = import_pinned_huggingface_snapshot(
            build_synthetic_snapshot(),
            memory,
        )
        assert imported.receipt.verify_artifacts(memory, imported.model_ground)

        reopened = PersistentStructuralMemory(root)
        restored = get_pinned_huggingface_snapshot_receipt(
            reopened,
            imported.receipt_key,
        )
        assert restored == imported.receipt
        assert restored.verify_artifacts(reopened, imported.model_ground)

        print(json.dumps({
            "status": "PASS",
            "model_id": imported.model_ground.model_id,
            "revision": imported.model_ground.revision,
            "model_ground_digest": imported.model_ground.digest,
            "snapshot_digest": restored.snapshot_digest,
            "snapshot_receipt_digest": restored.digest,
            "tensor_names": sorted(item.name for item in imported.model_ground.tensors),
            "tensor_payload_byte_length": restored.tensor_payload_byte_length,
            "metadata_artifacts": [
                {"role": item.role, "path": item.file_path, "sha256": item.content_sha256}
                for item in restored.artifact_refs
            ],
            "shard_header_captures": [
                {"path": item.file_path, "header_sha256": item.header_prefix_sha256}
                for item in restored.shard_headers
            ],
            "repository_origin_authenticated": False,
            "restored_and_verified_after_restart": True,
        }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

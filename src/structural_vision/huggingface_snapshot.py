"""Offline, revision-pinned Hugging Face snapshot import for ModelGround v2.

This adapter consumes caller-supplied complete metadata files and bounded
Safetensors header captures. It validates the immutable revision syntax,
strict JSON, shard index, tensor-to-shard mappings, and ModelGround composition.
It does not fetch from Hugging Face or authenticate that supplied bytes came
from the claimed remote repository revision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import PurePosixPath
import re
from typing import Any

from .contracts import SourceRef, SourceScope, canonical_digest
from .contracts.canonical import thaw_json
from .memory import (
    MemoryConflict,
    MemoryIntegrityError,
    PersistentStructuralMemory,
)
from .model_ground import ModelGroundRefused, ModelGroundSpec, SafetensorsHeader
from .storage import BlobRef, StorageError


HF_SNAPSHOT_SCHEMA = "structural-vision.pinned-huggingface-snapshot.v1"
HF_SNAPSHOT_ARTIFACT_SCHEMA = "structural-vision.hf-snapshot-artifact-ref.v1"
HF_SNAPSHOT_SHARD_SCHEMA = "structural-vision.hf-snapshot-shard-header.v1"
HF_SNAPSHOT_RECEIPT_RECORD_SCHEMA = "structural-vision.memory-hf-snapshot-receipt.v1"
HF_SNAPSHOT_KEY_DOMAIN = "structural-vision.hf-snapshot-memory-key.v1"
HF_SNAPSHOT_ID_DOMAIN = "structural-vision.hf-snapshot-source-bundle.v1"
HF_INDEX_WEIGHT_MAP_DOMAIN = "structural-vision.hf-safetensors-weight-map.v1"
HF_CONFIG_ARCHITECTURE_SCHEMA = "structural-vision.hf-config-architecture.v1"
HF_IMPORT_NAMESPACE = "models/huggingface"

MAX_CONFIG_BYTES = 4 * 1024 * 1024
MAX_INDEX_BYTES = 64 * 1024 * 1024
MAX_TOKENIZER_FILE_BYTES = 512 * 1024 * 1024
MAX_AUXILIARY_FILE_BYTES = 128 * 1024 * 1024
MAX_TOTAL_METADATA_BYTES = 1024 * 1024 * 1024
MAX_TOTAL_HEADER_BYTES = 512 * 1024 * 1024
MAX_SHARDS = 2048
_COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_HEX = frozenset("0123456789abcdef")


class HuggingFaceSnapshotRefused(ValueError):
    """A supplied snapshot is unpinned, malformed, incomplete, or internally inconsistent."""


def _require_text(value: Any, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise HuggingFaceSnapshotRefused(f"{label} must be non-empty text")
    return value


def _require_digest(value: Any, label: str) -> str:
    if type(value) is not str or len(value) != 64 or any(
        character not in _HEX for character in value
    ):
        raise HuggingFaceSnapshotRefused(f"{label} must be a lowercase SHA-256 digest")
    return value


def _safe_repo_path(value: Any, label: str = "repository file path") -> str:
    path = _require_text(value, label)
    if (
        len(path) > 1024
        or "\\" in path
        or "\x00" in path
        or path.startswith("/")
        or path.startswith("./")
        or any(part in {"", ".", ".."} for part in path.split("/"))
    ):
        raise HuggingFaceSnapshotRefused(f"{label} is not a safe relative POSIX path")
    if str(PurePosixPath(path)) != path:
        raise HuggingFaceSnapshotRefused(f"{label} is not canonically normalized")
    return path


def _strict_json(raw: bytes, label: str) -> Any:
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise HuggingFaceSnapshotRefused(
                    f"duplicate JSON key {key!r} in {label}"
                )
            result[key] = value
        return result

    def reject_constant(token: str) -> Any:
        raise HuggingFaceSnapshotRefused(
            f"non-finite JSON constant {token!r} in {label}"
        )

    try:
        return json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=unique_pairs,
            parse_constant=reject_constant,
        )
    except HuggingFaceSnapshotRefused:
        raise
    except (UnicodeError, json.JSONDecodeError, RecursionError, ValueError, TypeError) as exc:
        raise HuggingFaceSnapshotRefused(f"{label} is not strict UTF-8 JSON") from exc


def _source_ref_from_dict(payload: Mapping[str, Any]) -> SourceRef:
    expected = {
        "schema", "source_id", "revision", "content_digest",
        "scope", "locator", "provenance",
    }
    if not isinstance(payload, Mapping) or set(payload) != expected:
        raise HuggingFaceSnapshotRefused("snapshot SourceRef fields are invalid")
    if payload["schema"] != SourceRef.SCHEMA:
        raise HuggingFaceSnapshotRefused("unsupported snapshot SourceRef schema")
    try:
        return SourceRef(
            source_id=payload["source_id"],
            revision=payload["revision"],
            content_digest=payload["content_digest"],
            scope=SourceScope(payload["scope"]),
            locator=payload["locator"],
            provenance=payload["provenance"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, HuggingFaceSnapshotRefused):
            raise
        raise HuggingFaceSnapshotRefused("snapshot SourceRef could not be reconstructed") from exc


@dataclass(frozen=True, slots=True)
class RepositoryFileCapture:
    """Complete caller-supplied bytes for one file at the pinned repository revision."""

    file_path: str
    data: bytes

    def __post_init__(self) -> None:
        _safe_repo_path(self.file_path)
        if type(self.data) is not bytes:
            raise HuggingFaceSnapshotRefused("repository file data must be immutable bytes")


@dataclass(frozen=True, slots=True)
class SafetensorsShardCapture:
    """A bounded complete Safetensors header plus the declared full file size."""

    file_path: str
    file_size: int
    header_prefix: bytes

    def __post_init__(self) -> None:
        path = _safe_repo_path(self.file_path, "Safetensors shard path")
        if not path.endswith(".safetensors"):
            raise HuggingFaceSnapshotRefused("weight shard path must end in .safetensors")
        if type(self.file_size) is not int or self.file_size < 8:
            raise HuggingFaceSnapshotRefused("Safetensors shard file_size must be at least 8 bytes")
        if type(self.header_prefix) is not bytes or len(self.header_prefix) < 8:
            raise HuggingFaceSnapshotRefused("Safetensors header_prefix must contain immutable bytes")
        if len(self.header_prefix) > 16 * 1024 * 1024 + 8:
            raise HuggingFaceSnapshotRefused("Safetensors header_prefix exceeds the 16 MiB header bound")
        if len(self.header_prefix) > self.file_size:
            raise HuggingFaceSnapshotRefused("Safetensors header prefix exceeds the declared file size")


@dataclass(frozen=True, slots=True)
class PinnedHuggingFaceSnapshotCapture:
    """A caller-supplied, immutable Hugging Face repository snapshot bundle."""

    model_id: str
    revision: str
    config_file: RepositoryFileCapture
    shards: tuple[SafetensorsShardCapture, ...]
    tokenizer_files: tuple[RepositoryFileCapture, ...] = ()
    auxiliary_files: tuple[RepositoryFileCapture, ...] = ()
    index_file: RepositoryFileCapture | None = None

    def __post_init__(self) -> None:
        _require_text(self.model_id, "model_id")
        if type(self.revision) is not str or not _COMMIT_SHA.fullmatch(self.revision):
            raise HuggingFaceSnapshotRefused(
                "revision must be an immutable, lowercase 40-character Git commit SHA; branch names and tags are refused"
            )
        if not isinstance(self.config_file, RepositoryFileCapture):
            raise HuggingFaceSnapshotRefused("config_file must be a RepositoryFileCapture")
        if self.config_file.file_path != "config.json":
            raise HuggingFaceSnapshotRefused("the model configuration file path must be exactly config.json")
        if len(self.config_file.data) > MAX_CONFIG_BYTES:
            raise HuggingFaceSnapshotRefused("config.json exceeds the 4 MiB import bound")

        if isinstance(self.shards, (str, bytes)) or not isinstance(self.shards, Sequence):
            raise HuggingFaceSnapshotRefused("shards must be a finite sequence")
        shards = tuple(self.shards)
        if not 1 <= len(shards) <= MAX_SHARDS:
            raise HuggingFaceSnapshotRefused(
                f"snapshot must contain 1..{MAX_SHARDS} Safetensors shards"
            )
        if any(not isinstance(item, SafetensorsShardCapture) for item in shards):
            raise HuggingFaceSnapshotRefused("shards must contain SafetensorsShardCapture objects")
        if len({item.file_path for item in shards}) != len(shards):
            raise HuggingFaceSnapshotRefused("Safetensors shard paths must be unique")
        if len(shards) > 1 and self.index_file is None:
            raise HuggingFaceSnapshotRefused(
                "multi-shard snapshots require a Safetensors index file"
            )
        if self.index_file is not None:
            if not isinstance(self.index_file, RepositoryFileCapture):
                raise HuggingFaceSnapshotRefused("index_file must be a RepositoryFileCapture")
            if not self.index_file.file_path.endswith(".safetensors.index.json"):
                raise HuggingFaceSnapshotRefused(
                    "Safetensors index path must end in .safetensors.index.json"
                )
            if len(self.index_file.data) > MAX_INDEX_BYTES:
                raise HuggingFaceSnapshotRefused("Safetensors index exceeds the 64 MiB import bound")

        if (
            isinstance(self.tokenizer_files, (str, bytes))
            or not isinstance(self.tokenizer_files, Sequence)
            or isinstance(self.auxiliary_files, (str, bytes))
            or not isinstance(self.auxiliary_files, Sequence)
        ):
            raise HuggingFaceSnapshotRefused("tokenizer_files and auxiliary_files must be finite sequences")
        tokenizers = tuple(self.tokenizer_files)
        auxiliaries = tuple(self.auxiliary_files)
        if any(not isinstance(item, RepositoryFileCapture) for item in (*tokenizers, *auxiliaries)):
            raise HuggingFaceSnapshotRefused("tokenizer and auxiliary files must be RepositoryFileCapture objects")
        if any(len(item.data) > MAX_TOKENIZER_FILE_BYTES for item in tokenizers):
            raise HuggingFaceSnapshotRefused("a tokenizer file exceeds the 512 MiB import bound")
        if any(len(item.data) > MAX_AUXILIARY_FILE_BYTES for item in auxiliaries):
            raise HuggingFaceSnapshotRefused("an auxiliary metadata file exceeds the 128 MiB import bound")

        all_paths = [
            self.config_file.file_path,
            *(item.file_path for item in tokenizers),
            *(item.file_path for item in auxiliaries),
            *(item.file_path for item in shards),
        ]
        if self.index_file is not None:
            all_paths.append(self.index_file.file_path)
        if len(all_paths) != len(set(all_paths)):
            raise HuggingFaceSnapshotRefused("snapshot repository file paths must be globally unique")
        total_metadata_bytes = (
            len(self.config_file.data)
            + sum(len(item.data) for item in tokenizers)
            + sum(len(item.data) for item in auxiliaries)
            + (0 if self.index_file is None else len(self.index_file.data))
        )
        total_header_bytes = sum(len(item.header_prefix) for item in shards)
        if total_metadata_bytes > MAX_TOTAL_METADATA_BYTES:
            raise HuggingFaceSnapshotRefused("complete snapshot metadata exceeds the 1 GiB import bound")
        if total_header_bytes > MAX_TOTAL_HEADER_BYTES:
            raise HuggingFaceSnapshotRefused("aggregate Safetensors header captures exceed the 512 MiB import bound")
        object.__setattr__(self, "shards", tuple(sorted(shards, key=lambda item: item.file_path)))
        object.__setattr__(self, "tokenizer_files", tuple(sorted(tokenizers, key=lambda item: item.file_path)))
        object.__setattr__(self, "auxiliary_files", tuple(sorted(auxiliaries, key=lambda item: item.file_path)))


@dataclass(frozen=True, slots=True)
class HuggingFaceSnapshotArtifactRef:
    """CAS-backed complete metadata file with a source-scoped full-byte identity."""

    model_id: str
    revision: str
    role: str
    file_path: str
    byte_length: int
    content_sha256: str
    source_ref: SourceRef
    blob_ref: BlobRef

    SCHEMA = HF_SNAPSHOT_ARTIFACT_SCHEMA

    def __post_init__(self) -> None:
        _require_text(self.model_id, "artifact model_id")
        if type(self.revision) is not str or not _COMMIT_SHA.fullmatch(self.revision):
            raise HuggingFaceSnapshotRefused("artifact revision must be a pinned Git commit SHA")
        if self.role not in {"config", "tokenizer", "auxiliary", "index"}:
            raise HuggingFaceSnapshotRefused("snapshot artifact role is invalid")
        _safe_repo_path(self.file_path)
        if type(self.byte_length) is not int or self.byte_length < 0:
            raise HuggingFaceSnapshotRefused("artifact byte_length must be non-negative")
        _require_digest(self.content_sha256, "artifact content_sha256")
        if not isinstance(self.source_ref, SourceRef):
            raise HuggingFaceSnapshotRefused("artifact source_ref must be a SourceRef")
        if not isinstance(self.blob_ref, BlobRef):
            raise HuggingFaceSnapshotRefused("artifact blob_ref must be a BlobRef")
        if (
            self.source_ref.source_id != f"{self.model_id}:{self.file_path}"
            or self.source_ref.revision != self.revision
            or self.source_ref.content_digest != self.content_sha256
            or self.source_ref.scope is not SourceScope.COMPLETE_INLINE_BYTES
        ):
            raise HuggingFaceSnapshotRefused("artifact SourceRef does not bind its complete supplied bytes")
        provenance = self.source_ref.provenance
        if (
            provenance.get("provider") != "huggingface-hub"
            or provenance.get("acquisition") != "caller-supplied-complete-file-capture"
            or provenance.get("repository_origin_authenticated") is not False
            or provenance.get("revision_claim") != self.revision
        ):
            raise HuggingFaceSnapshotRefused("artifact SourceRef provenance markers are invalid")
        locator = self.source_ref.locator
        if (
            locator.get("file_path") != self.file_path
            or locator.get("byte_start") != 0
            or locator.get("byte_end") != self.byte_length
            or locator.get("file_size") != self.byte_length
        ):
            raise HuggingFaceSnapshotRefused("artifact SourceRef locator differs from complete file coverage")
        if (
            self.blob_ref.content_digest != self.content_sha256
            or self.blob_ref.byte_length != self.byte_length
        ):
            raise HuggingFaceSnapshotRefused("artifact CAS BlobRef differs from its supplied file bytes")

    @classmethod
    def create(
        cls,
        *,
        model_id: str,
        revision: str,
        role: str,
        capture: RepositoryFileCapture,
        blob_ref: BlobRef,
    ) -> "HuggingFaceSnapshotArtifactRef":
        sha = hashlib.sha256(capture.data).hexdigest()
        source = SourceRef.from_bytes(
            capture.data,
            source_id=f"{model_id}:{capture.file_path}",
            revision=revision,
            scope=SourceScope.COMPLETE_INLINE_BYTES,
            locator={
                "file_path": capture.file_path,
                "file_size": len(capture.data),
                "byte_start": 0,
                "byte_end": len(capture.data),
            },
            provenance={
                "provider": "huggingface-hub",
                "acquisition": "caller-supplied-complete-file-capture",
                "repository_origin_authenticated": False,
                "revision_claim": revision,
            },
        )
        return cls(
            model_id=model_id,
            revision=revision,
            role=role,
            file_path=capture.file_path,
            byte_length=len(capture.data),
            content_sha256=sha,
            source_ref=source,
            blob_ref=blob_ref,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "model_id": self.model_id,
            "revision": self.revision,
            "role": self.role,
            "file_path": self.file_path,
            "byte_length": self.byte_length,
            "content_sha256": self.content_sha256,
            "source_ref": self.source_ref.to_dict(),
            "blob_ref": self.blob_ref.to_dict(),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HuggingFaceSnapshotArtifactRef":
        expected = {
            "schema", "model_id", "revision", "role", "file_path",
            "byte_length", "content_sha256", "source_ref", "blob_ref",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise HuggingFaceSnapshotRefused("snapshot artifact reference fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise HuggingFaceSnapshotRefused("unsupported snapshot artifact reference schema")
        try:
            ref = cls(
                model_id=payload["model_id"],
                revision=payload["revision"],
                role=payload["role"],
                file_path=payload["file_path"],
                byte_length=payload["byte_length"],
                content_sha256=payload["content_sha256"],
                source_ref=_source_ref_from_dict(payload["source_ref"]),
                blob_ref=BlobRef.from_dict(payload["blob_ref"]),
            )
        except (KeyError, TypeError, ValueError, StorageError) as exc:
            if isinstance(exc, HuggingFaceSnapshotRefused):
                raise
            raise HuggingFaceSnapshotRefused("snapshot artifact reference could not be reconstructed") from exc
        if ref.to_dict() != dict(payload):
            raise HuggingFaceSnapshotRefused("snapshot artifact reference is not canonically normalized")
        return ref


@dataclass(frozen=True, slots=True)
class HuggingFaceShardHeaderRef:
    """CAS-backed partial header capture and immutable Safetensors file identity."""

    model_id: str
    revision: str
    file_path: str
    file_size: int
    model_file_ref_digest: str
    header_digest: str
    header_source_ref_digest: str
    header_prefix_sha256: str
    header_prefix_length: int
    tensor_count: int
    header_blob_ref: BlobRef

    SCHEMA = HF_SNAPSHOT_SHARD_SCHEMA

    def __post_init__(self) -> None:
        _require_text(self.model_id, "shard model_id")
        if type(self.revision) is not str or not _COMMIT_SHA.fullmatch(self.revision):
            raise HuggingFaceSnapshotRefused("shard revision must be a pinned Git commit SHA")
        _safe_repo_path(self.file_path, "shard file_path")
        if not self.file_path.endswith(".safetensors"):
            raise HuggingFaceSnapshotRefused("shard file_path must end in .safetensors")
        if type(self.file_size) is not int or self.file_size < 8:
            raise HuggingFaceSnapshotRefused("shard file_size is invalid")
        for value, label in (
            (self.model_file_ref_digest, "model_file_ref_digest"),
            (self.header_digest, "header_digest"),
            (self.header_source_ref_digest, "header_source_ref_digest"),
            (self.header_prefix_sha256, "header_prefix_sha256"),
        ):
            _require_digest(value, label)
        if type(self.header_prefix_length) is not int or not 8 <= self.header_prefix_length <= 16 * 1024 * 1024 + 8:
            raise HuggingFaceSnapshotRefused("header_prefix_length is outside the bounded capture domain")
        if self.header_prefix_length > self.file_size:
            raise HuggingFaceSnapshotRefused("header prefix exceeds the declared shard size")
        if type(self.tensor_count) is not int or self.tensor_count < 0:
            raise HuggingFaceSnapshotRefused("tensor_count must be non-negative")
        if not isinstance(self.header_blob_ref, BlobRef):
            raise HuggingFaceSnapshotRefused("header_blob_ref must be a BlobRef")
        if self.header_blob_ref.byte_length != self.header_prefix_length or self.header_blob_ref.content_digest != self.header_prefix_sha256:
            raise HuggingFaceSnapshotRefused("header CAS reference differs from captured prefix")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "model_id": self.model_id,
            "revision": self.revision,
            "file_path": self.file_path,
            "file_size": self.file_size,
            "model_file_ref_digest": self.model_file_ref_digest,
            "header_digest": self.header_digest,
            "header_source_ref_digest": self.header_source_ref_digest,
            "header_prefix_sha256": self.header_prefix_sha256,
            "header_prefix_length": self.header_prefix_length,
            "tensor_count": self.tensor_count,
            "header_blob_ref": self.header_blob_ref.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HuggingFaceShardHeaderRef":
        expected = {
            "schema", "model_id", "revision", "file_path", "file_size",
            "model_file_ref_digest", "header_digest", "header_source_ref_digest",
            "header_prefix_sha256", "header_prefix_length", "tensor_count",
            "header_blob_ref",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise HuggingFaceSnapshotRefused("shard header reference fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise HuggingFaceSnapshotRefused("unsupported shard header reference schema")
        try:
            ref = cls(
                model_id=payload["model_id"],
                revision=payload["revision"],
                file_path=payload["file_path"],
                file_size=payload["file_size"],
                model_file_ref_digest=payload["model_file_ref_digest"],
                header_digest=payload["header_digest"],
                header_source_ref_digest=payload["header_source_ref_digest"],
                header_prefix_sha256=payload["header_prefix_sha256"],
                header_prefix_length=payload["header_prefix_length"],
                tensor_count=payload["tensor_count"],
                header_blob_ref=BlobRef.from_dict(payload["header_blob_ref"]),
            )
        except (KeyError, TypeError, ValueError, StorageError) as exc:
            if isinstance(exc, HuggingFaceSnapshotRefused):
                raise
            raise HuggingFaceSnapshotRefused("shard header reference could not be reconstructed") from exc
        if ref.to_dict() != dict(payload):
            raise HuggingFaceSnapshotRefused("shard header reference is not canonically normalized")
        return ref


@dataclass(frozen=True, slots=True)
class PinnedHuggingFaceSnapshotReceipt:
    """Immutable snapshot receipt for a pinned config/tokenizer/index/shard-header bundle."""

    model_id: str
    revision: str
    model_ground_digest: str
    tensor_directory_digest: str
    artifact_refs: tuple[HuggingFaceSnapshotArtifactRef, ...]
    shard_headers: tuple[HuggingFaceShardHeaderRef, ...]
    config_artifact_digest: str
    tokenizer_artifact_digests: tuple[str, ...]
    auxiliary_artifact_digests: tuple[str, ...]
    index_artifact_digest: str | None
    weight_map_digest: str | None
    weight_map_count: int
    index_total_size: int | None
    tensor_payload_byte_length: int
    snapshot_digest: str
    receipt_digest: str = ""

    SCHEMA = HF_SNAPSHOT_SCHEMA

    def __post_init__(self) -> None:
        _require_text(self.model_id, "receipt model_id")
        if type(self.revision) is not str or not _COMMIT_SHA.fullmatch(self.revision):
            raise HuggingFaceSnapshotRefused("receipt revision must be a pinned Git commit SHA")
        for value, label in (
            (self.model_ground_digest, "model_ground_digest"),
            (self.tensor_directory_digest, "tensor_directory_digest"),
            (self.config_artifact_digest, "config_artifact_digest"),
            (self.snapshot_digest, "snapshot_digest"),
        ):
            _require_digest(value, label)
        if (
            isinstance(self.artifact_refs, (str, bytes))
            or not isinstance(self.artifact_refs, Sequence)
            or isinstance(self.shard_headers, (str, bytes))
            or not isinstance(self.shard_headers, Sequence)
        ):
            raise HuggingFaceSnapshotRefused("receipt artifact and shard directories must be finite sequences")
        artifacts = tuple(self.artifact_refs)
        shards = tuple(self.shard_headers)
        if artifacts != tuple(sorted(artifacts, key=lambda item: (item.role, item.file_path))):
            raise HuggingFaceSnapshotRefused("snapshot artifacts are not in canonical role/path order")
        if shards != tuple(sorted(shards, key=lambda item: item.file_path)):
            raise HuggingFaceSnapshotRefused("snapshot shard headers are not in canonical path order")
        if not artifacts or any(not isinstance(item, HuggingFaceSnapshotArtifactRef) for item in artifacts):
            raise HuggingFaceSnapshotRefused("snapshot receipt requires complete metadata artifact references")
        if not shards or any(not isinstance(item, HuggingFaceShardHeaderRef) for item in shards):
            raise HuggingFaceSnapshotRefused("snapshot receipt requires Safetensors shard header references")
        if any(
            item.model_id != self.model_id or item.revision != self.revision
            for item in (*artifacts, *shards)
        ):
            raise HuggingFaceSnapshotRefused("snapshot receipt files do not match its pinned model identity")
        paths = [item.file_path for item in artifacts] + [item.file_path for item in shards]
        if len(paths) != len(set(paths)):
            raise HuggingFaceSnapshotRefused("snapshot receipt contains duplicate repository paths")
        config_items = [item for item in artifacts if item.role == "config"]
        if (
            len(config_items) != 1
            or config_items[0].file_path != "config.json"
            or config_items[0].digest != self.config_artifact_digest
        ):
            raise HuggingFaceSnapshotRefused("snapshot receipt must bind exactly one config.json artifact")
        tokenizer = tuple(item.digest for item in artifacts if item.role == "tokenizer")
        auxiliary = tuple(item.digest for item in artifacts if item.role == "auxiliary")
        index_items = [item for item in artifacts if item.role == "index"]
        expected_index = index_items[0].digest if len(index_items) == 1 else None
        if len(index_items) > 1 or tokenizer != tuple(self.tokenizer_artifact_digests) or auxiliary != tuple(self.auxiliary_artifact_digests):
            raise HuggingFaceSnapshotRefused("snapshot receipt artifact role directories are inconsistent")
        if expected_index != self.index_artifact_digest:
            raise HuggingFaceSnapshotRefused("snapshot receipt index artifact reference is inconsistent")
        if type(self.weight_map_count) is not int or self.weight_map_count < 0:
            raise HuggingFaceSnapshotRefused("weight_map_count must be non-negative")
        if self.index_artifact_digest is None:
            if self.weight_map_digest is not None or self.weight_map_count != 0 or self.index_total_size is not None:
                raise HuggingFaceSnapshotRefused("snapshot without an index cannot carry index-derived fields")
        else:
            _require_digest(self.weight_map_digest, "weight_map_digest")
            if self.weight_map_count < 1:
                raise HuggingFaceSnapshotRefused("indexed snapshot requires at least one weight-map entry")
        if self.index_total_size is not None and (
            type(self.index_total_size) is not int or self.index_total_size < 0
        ):
            raise HuggingFaceSnapshotRefused("index_total_size must be a non-negative integer or None")
        if type(self.tensor_payload_byte_length) is not int or self.tensor_payload_byte_length < 0:
            raise HuggingFaceSnapshotRefused("tensor_payload_byte_length must be non-negative")
        computed_snapshot = canonical_digest(HF_SNAPSHOT_ID_DOMAIN, self.snapshot_identity_payload())
        if computed_snapshot != self.snapshot_digest:
            raise HuggingFaceSnapshotRefused("Hugging Face snapshot identity digest mismatch")
        object.__setattr__(self, "artifact_refs", artifacts)
        object.__setattr__(self, "shard_headers", shards)
        object.__setattr__(self, "tokenizer_artifact_digests", tuple(self.tokenizer_artifact_digests))
        object.__setattr__(self, "auxiliary_artifact_digests", tuple(self.auxiliary_artifact_digests))
        expected_receipt = canonical_digest(self.SCHEMA, self.payload_dict())
        if self.receipt_digest:
            _require_digest(self.receipt_digest, "receipt_digest")
            if self.receipt_digest != expected_receipt:
                raise HuggingFaceSnapshotRefused("Hugging Face snapshot receipt digest mismatch")
        else:
            object.__setattr__(self, "receipt_digest", expected_receipt)

    def snapshot_identity_payload(self) -> dict[str, Any]:
        return {
            "schema": HF_SNAPSHOT_ID_DOMAIN,
            "model_id": self.model_id,
            "revision": self.revision,
            "model_ground_digest": self.model_ground_digest,
            "tensor_directory_digest": self.tensor_directory_digest,
            "artifact_digests": [item.digest for item in self.artifact_refs],
            "shard_headers": [item.to_dict() for item in self.shard_headers],
            "config_artifact_digest": self.config_artifact_digest,
            "tokenizer_artifact_digests": list(self.tokenizer_artifact_digests),
            "auxiliary_artifact_digests": list(self.auxiliary_artifact_digests),
            "index_artifact_digest": self.index_artifact_digest,
            "weight_map_digest": self.weight_map_digest,
            "weight_map_count": self.weight_map_count,
            "index_total_size": self.index_total_size,
            "tensor_payload_byte_length": self.tensor_payload_byte_length,
            "repository_origin_authenticated": False,
        }

    def payload_dict(self) -> dict[str, Any]:
        return {
            **self.snapshot_identity_payload(),
            "schema": self.SCHEMA,
            "artifact_refs": [item.to_dict() for item in self.artifact_refs],
            "snapshot_digest": self.snapshot_digest,
            "complete_metadata_files": True,
            "shard_headers_are_partial_captures": True,
            "repository_origin_authenticated": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload_dict(), "receipt_digest": self.receipt_digest}

    @property
    def digest(self) -> str:
        return self.receipt_digest

    def verify(self) -> bool:
        return (
            self.snapshot_digest == canonical_digest(HF_SNAPSHOT_ID_DOMAIN, self.snapshot_identity_payload())
            and self.receipt_digest == canonical_digest(self.SCHEMA, self.payload_dict())
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PinnedHuggingFaceSnapshotReceipt":
        expected = {
            "schema", "model_id", "revision", "model_ground_digest",
            "tensor_directory_digest", "artifact_digests", "shard_headers",
            "config_artifact_digest", "tokenizer_artifact_digests",
            "auxiliary_artifact_digests", "index_artifact_digest",
            "weight_map_digest", "weight_map_count", "index_total_size",
            "tensor_payload_byte_length", "repository_origin_authenticated",
            "artifact_refs", "snapshot_digest", "complete_metadata_files",
            "shard_headers_are_partial_captures", "receipt_digest",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise HuggingFaceSnapshotRefused("Hugging Face snapshot receipt fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise HuggingFaceSnapshotRefused("unsupported Hugging Face snapshot receipt schema")
        if (
            payload["complete_metadata_files"] is not True
            or payload["shard_headers_are_partial_captures"] is not True
            or payload["repository_origin_authenticated"] is not False
        ):
            raise HuggingFaceSnapshotRefused("snapshot receipt evidence-scope markers are invalid")
        try:
            receipt = cls(
                model_id=payload["model_id"],
                revision=payload["revision"],
                model_ground_digest=payload["model_ground_digest"],
                tensor_directory_digest=payload["tensor_directory_digest"],
                artifact_refs=tuple(
                    HuggingFaceSnapshotArtifactRef.from_dict(item)
                    for item in payload["artifact_refs"]
                ),
                shard_headers=tuple(
                    HuggingFaceShardHeaderRef.from_dict(item)
                    for item in payload["shard_headers"]
                ),
                config_artifact_digest=payload["config_artifact_digest"],
                tokenizer_artifact_digests=tuple(payload["tokenizer_artifact_digests"]),
                auxiliary_artifact_digests=tuple(payload["auxiliary_artifact_digests"]),
                index_artifact_digest=payload["index_artifact_digest"],
                weight_map_digest=payload["weight_map_digest"],
                weight_map_count=payload["weight_map_count"],
                index_total_size=payload["index_total_size"],
                tensor_payload_byte_length=payload["tensor_payload_byte_length"],
                snapshot_digest=payload["snapshot_digest"],
                receipt_digest=payload["receipt_digest"],
            )
        except (KeyError, TypeError, ValueError, StorageError) as exc:
            if isinstance(exc, HuggingFaceSnapshotRefused):
                raise
            raise HuggingFaceSnapshotRefused("Hugging Face snapshot receipt could not be reconstructed") from exc
        if receipt.to_dict() != dict(payload):
            raise HuggingFaceSnapshotRefused("Hugging Face snapshot receipt is not canonically normalized")
        return receipt

    def verify_artifacts(
        self,
        memory: PersistentStructuralMemory,
        model_ground: ModelGroundSpec,
    ) -> bool:
        """Verify restored CAS artifacts and reconstruct the ModelGround from stored shard headers."""
        try:
            if (
                not isinstance(memory, PersistentStructuralMemory)
                or not isinstance(model_ground, ModelGroundSpec)
                or model_ground.digest != self.model_ground_digest
                or model_ground.model_id != self.model_id
                or model_ground.revision != self.revision
            ):
                return False
            artifact_bytes: dict[str, bytes] = {}
            for artifact in self.artifact_refs:
                data = memory.load_blob(artifact.blob_ref)
                actual_digest = hashlib.sha256(data).hexdigest()
                if (
                    len(data) != artifact.byte_length
                    or actual_digest != artifact.content_sha256
                    or artifact.source_ref.content_digest != actual_digest
                ):
                    return False
                artifact_bytes[artifact.file_path] = data

            config_artifacts = [item for item in self.artifact_refs if item.role == "config"]
            if len(config_artifacts) != 1:
                return False
            config_artifact = config_artifacts[0]
            config = _parse_config(artifact_bytes[config_artifact.file_path])
            tokenizer_artifacts = [item for item in self.artifact_refs if item.role == "tokenizer"]
            auxiliary_artifacts = [item for item in self.artifact_refs if item.role == "auxiliary"]
            index_artifacts = [item for item in self.artifact_refs if item.role == "index"]
            if len(index_artifacts) > 1:
                return False
            expected_architecture: dict[str, Any] = {
                "schema": HF_CONFIG_ARCHITECTURE_SCHEMA,
                "model_type": config["model_type"],
                "architectures": config.get("architectures", []),
                "config": config,
                "config_source_ref": config_artifact.source_ref.to_dict(),
                "tokenizer_source_refs": [
                    item.source_ref.to_dict() for item in tokenizer_artifacts
                ],
                "auxiliary_source_refs": [
                    item.source_ref.to_dict() for item in auxiliary_artifacts
                ],
                "index_source_ref": (
                    None if not index_artifacts
                    else index_artifacts[0].source_ref.to_dict()
                ),
                "weight_map_digest": self.weight_map_digest,
                "weight_map_count": self.weight_map_count,
                "repository_origin_authenticated": False,
            }
            if "architecture_family" in config:
                expected_architecture["architecture_family"] = config["architecture_family"]
            if thaw_json(model_ground.architecture) != expected_architecture:
                return False

            parsed_headers: list[SafetensorsHeader] = []
            for shard in self.shard_headers:
                prefix = memory.load_blob(shard.header_blob_ref)
                if hashlib.sha256(prefix).hexdigest() != shard.header_prefix_sha256:
                    return False
                header = SafetensorsHeader.from_prefix(
                    prefix,
                    model_id=self.model_id,
                    revision=self.revision,
                    file_path=shard.file_path,
                    file_size=shard.file_size,
                )
                if (
                    header.model_file.digest != shard.model_file_ref_digest
                    or header.header_digest != shard.header_digest
                    or header.model_file.header_source.digest != shard.header_source_ref_digest
                    or len(header.tensors) != shard.tensor_count
                ):
                    return False
                parsed_headers.append(header)

            actual_tensor_bytes = sum(
                descriptor.byte_length
                for header in parsed_headers
                for descriptor in header.tensors.values()
            )
            if actual_tensor_bytes != self.tensor_payload_byte_length:
                return False
            reconstructed = ModelGroundSpec.from_headers(
                model_id=self.model_id,
                revision=self.revision,
                architecture=expected_architecture,
                headers=tuple(parsed_headers),
            )
            if reconstructed.digest != model_ground.digest:
                return False

            if index_artifacts:
                index_bytes = artifact_bytes[index_artifacts[0].file_path]
                index = _parse_index(index_bytes)
                weight_map = index["weight_map"]
                if (
                    canonical_digest(HF_INDEX_WEIGHT_MAP_DOMAIN, weight_map) != self.weight_map_digest
                    or len(weight_map) != self.weight_map_count
                    or _weight_map_from_headers(parsed_headers) != weight_map
                ):
                    return False
                total_size = index.get("metadata", {}).get("total_size")
                if total_size != self.index_total_size:
                    return False
                if total_size is not None and total_size != actual_tensor_bytes:
                    return False
            elif len(parsed_headers) > 1 or self.index_artifact_digest is not None:
                return False
            return self.verify()
        except (HuggingFaceSnapshotRefused, ModelGroundRefused, StorageError, KeyError, TypeError, ValueError):
            return False


@dataclass(frozen=True, slots=True)
class PinnedHuggingFaceSnapshotImport:
    """Imported ModelGround, immutable snapshot receipt, and durable memory keys."""

    model_ground: ModelGroundSpec
    receipt: PinnedHuggingFaceSnapshotReceipt
    model_ground_key: str
    receipt_key: str
    model_ground_revision: int
    receipt_revision: int


def _parse_config(raw: bytes) -> dict[str, Any]:
    if type(raw) is not bytes or not raw or len(raw) > MAX_CONFIG_BYTES:
        raise HuggingFaceSnapshotRefused("config.json is empty or exceeds the 4 MiB bound")
    config = _strict_json(raw, "config.json")
    if not isinstance(config, dict):
        raise HuggingFaceSnapshotRefused("config.json root must be an object")
    model_type = config.get("model_type")
    if type(model_type) is not str or not model_type.strip():
        raise HuggingFaceSnapshotRefused("config.json must contain a non-empty model_type")
    architectures = config.get("architectures")
    if architectures is not None and (
        not isinstance(architectures, list)
        or any(type(item) is not str or not item.strip() for item in architectures)
    ):
        raise HuggingFaceSnapshotRefused("config.json architectures must be a string array or absent")
    family_claim = config.get("architecture_family")
    if family_claim is not None and not (
        (type(family_claim) is str and family_claim.strip())
        or (
            isinstance(family_claim, list)
            and bool(family_claim)
            and all(type(item) is str and item.strip() for item in family_claim)
        )
    ):
        raise HuggingFaceSnapshotRefused("config.json architecture_family must be text or a non-empty text array")
    return config


def _parse_index(raw: bytes) -> dict[str, Any]:
    if type(raw) is not bytes or not raw or len(raw) > MAX_INDEX_BYTES:
        raise HuggingFaceSnapshotRefused("Safetensors index is empty or exceeds the 64 MiB bound")
    index = _strict_json(raw, "Safetensors index")
    if not isinstance(index, dict) or set(index) - {"metadata", "weight_map"} or "weight_map" not in index:
        raise HuggingFaceSnapshotRefused("Safetensors index must contain only metadata and weight_map")
    weight_map = index["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise HuggingFaceSnapshotRefused("Safetensors index weight_map must be a non-empty object")
    for name, path in weight_map.items():
        _require_text(name, "weight_map tensor name")
        _safe_repo_path(path, "weight_map shard path")
        if not path.endswith(".safetensors"):
            raise HuggingFaceSnapshotRefused("weight_map values must name .safetensors shards")
    metadata = index.get("metadata", {})
    if metadata is not None and not isinstance(metadata, dict):
        raise HuggingFaceSnapshotRefused("Safetensors index metadata must be an object")
    if metadata is None:
        metadata = {}
    total_size = metadata.get("total_size")
    if total_size is not None and (type(total_size) is not int or total_size < 0):
        raise HuggingFaceSnapshotRefused("Safetensors index metadata.total_size must be non-negative")
    normalized = dict(index)
    normalized["metadata"] = metadata
    return normalized


def _weight_map_from_headers(headers: Sequence[SafetensorsHeader]) -> dict[str, str]:
    weight_map: dict[str, str] = {}
    for header in headers:
        for tensor_name in header.tensors:
            if tensor_name in weight_map:
                raise HuggingFaceSnapshotRefused(
                    f"tensor name {tensor_name!r} appears in multiple Safetensors shards"
                )
            weight_map[tensor_name] = header.model_file.file_path
    return dict(sorted(weight_map.items()))


def _validate_namespace(namespace: str) -> str:
    if (
        type(namespace) is not str
        or not namespace.strip()
        or namespace != namespace.strip("/")
        or "\x00" in namespace
        or any(part in {"", ".", ".."} for part in namespace.split("/"))
    ):
        raise HuggingFaceSnapshotRefused("namespace must be a safe non-empty memory-key prefix")
    return namespace


def _publish_immutable(
    memory: PersistentStructuralMemory,
    key: str,
    value: dict[str, Any],
) -> int:
    try:
        revision = memory.put(key, value, expected_revision=0)
        return revision.revision
    except MemoryConflict:
        existing = memory.get(key)
        if existing != value:
            raise MemoryIntegrityError(
                f"conflicting immutable snapshot record already exists at {key!r}"
            )
        history = memory.history(key)
        if not history:
            raise MemoryIntegrityError("snapshot record exists without a revision history")
        return history[0].revision


def import_pinned_huggingface_snapshot(
    capture: PinnedHuggingFaceSnapshotCapture,
    memory: PersistentStructuralMemory,
    *,
    namespace: str = HF_IMPORT_NAMESPACE,
) -> PinnedHuggingFaceSnapshotImport:
    """Validate and persist a commit-pinned Hugging Face config/tokenizer/index/shard-header bundle.

    All config/index/shard consistency checks run before the first destination
    write. Complete metadata bytes and bounded Safetensors header prefixes are
    then stored as immutable CAS blobs. If interrupted during publication,
    rerunning the identical snapshot is idempotent; conflicting bytes at the
    same model revision are refused.

    This function does not download files or authenticate that the supplied
    bytes originated from the claimed remote repository commit.
    """
    if not isinstance(capture, PinnedHuggingFaceSnapshotCapture):
        raise TypeError("capture must be a PinnedHuggingFaceSnapshotCapture")
    if not isinstance(memory, PersistentStructuralMemory):
        raise TypeError("memory must be a PersistentStructuralMemory")
    namespace = _validate_namespace(namespace)
    config = _parse_config(capture.config_file.data)
    headers = tuple(
        SafetensorsHeader.from_prefix(
            shard.header_prefix,
            model_id=capture.model_id,
            revision=capture.revision,
            file_path=shard.file_path,
            file_size=shard.file_size,
        )
        for shard in capture.shards
    )
    if len({item.model_file.file_path for item in headers}) != len(headers):
        raise HuggingFaceSnapshotRefused("Safetensors header captures must have unique file paths")
    tensor_payload_byte_length = sum(
        descriptor.byte_length
        for header in headers
        for descriptor in header.tensors.values()
    )
    weight_map_digest: str | None = None
    weight_map_count = 0
    index_total_size: int | None = None
    parsed_index: dict[str, Any] | None = None
    if capture.index_file is not None:
        parsed_index = _parse_index(capture.index_file.data)
        index_weight_map = parsed_index["weight_map"]
        actual_weight_map = _weight_map_from_headers(headers)
        if index_weight_map != actual_weight_map:
            missing = sorted(set(actual_weight_map) - set(index_weight_map))
            extra = sorted(set(index_weight_map) - set(actual_weight_map))
            wrong_shard = sorted(
                name for name in set(index_weight_map) & set(actual_weight_map)
                if index_weight_map[name] != actual_weight_map[name]
            )
            raise HuggingFaceSnapshotRefused(
                f"Safetensors index differs from shard headers; missing={missing[:8]}, "
                f"extra={extra[:8]}, wrong_shard={wrong_shard[:8]}"
            )
        referenced_shards = set(index_weight_map.values())
        shard_paths = {item.model_file.file_path for item in headers}
        if referenced_shards != shard_paths:
            raise HuggingFaceSnapshotRefused("index weight_map does not reference the exact captured shard set")
        weight_map_digest = canonical_digest(HF_INDEX_WEIGHT_MAP_DOMAIN, index_weight_map)
        weight_map_count = len(index_weight_map)
        index_total_size = parsed_index["metadata"].get("total_size")
        if index_total_size is not None and index_total_size != tensor_payload_byte_length:
            raise HuggingFaceSnapshotRefused(
                "index metadata.total_size differs from the sum of parsed tensor byte ranges"
            )

    captures: list[tuple[str, RepositoryFileCapture]] = [
        ("config", capture.config_file),
        *(("tokenizer", item) for item in capture.tokenizer_files),
        *(("auxiliary", item) for item in capture.auxiliary_files),
    ]
    if capture.index_file is not None:
        captures.append(("index", capture.index_file))

    # Parse every JSON metadata artifact before mutating the destination. The
    # configuration and index have stronger schemas above; additional/tokenizer
    # JSON files are retained losslessly after duplicate-key/constant checks.
    for role, file_capture in captures:
        if file_capture.file_path.endswith(".json"):
            if role == "config":
                continue
            if role == "index":
                continue
            _strict_json(file_capture.data, file_capture.file_path)

    metadata_sources: dict[str, SourceRef] = {}
    for _role, file_capture in captures:
        metadata_sources[file_capture.file_path] = SourceRef.from_bytes(
            file_capture.data,
            source_id=f"{capture.model_id}:{file_capture.file_path}",
            revision=capture.revision,
            scope=SourceScope.COMPLETE_INLINE_BYTES,
            locator={
                "file_path": file_capture.file_path,
                "file_size": len(file_capture.data),
                "byte_start": 0,
                "byte_end": len(file_capture.data),
            },
            provenance={
                "provider": "huggingface-hub",
                "acquisition": "caller-supplied-complete-file-capture",
                "repository_origin_authenticated": False,
                "revision_claim": capture.revision,
            },
        )

    architecture: dict[str, Any] = {
        "schema": HF_CONFIG_ARCHITECTURE_SCHEMA,
        "model_type": config["model_type"],
        "architectures": config.get("architectures", []),
        "config": config,
        "config_source_ref": metadata_sources[capture.config_file.file_path].to_dict(),
        "tokenizer_source_refs": [
            metadata_sources[item.file_path].to_dict()
            for item in capture.tokenizer_files
        ],
        "auxiliary_source_refs": [
            metadata_sources[item.file_path].to_dict()
            for item in capture.auxiliary_files
        ],
        "index_source_ref": (
            None
            if capture.index_file is None
            else metadata_sources[capture.index_file.file_path].to_dict()
        ),
        "weight_map_digest": weight_map_digest,
        "weight_map_count": weight_map_count,
        "repository_origin_authenticated": False,
    }
    if "architecture_family" in config:
        architecture["architecture_family"] = config["architecture_family"]

    model_ground = ModelGroundSpec.from_headers(
        model_id=capture.model_id,
        revision=capture.revision,
        architecture=architecture,
        headers=headers,
    )

    artifact_refs: list[HuggingFaceSnapshotArtifactRef] = []
    for role, file_capture in captures:
        blob_ref = memory.store_blob(file_capture.data)
        artifact_refs.append(HuggingFaceSnapshotArtifactRef.create(
            model_id=capture.model_id,
            revision=capture.revision,
            role=role,
            capture=file_capture,
            blob_ref=blob_ref,
        ))
    artifact_refs.sort(key=lambda item: (item.role, item.file_path))

    shard_refs: list[HuggingFaceShardHeaderRef] = []
    header_by_path = {header.model_file.file_path: header for header in headers}
    for shard_capture in capture.shards:
        header = header_by_path[shard_capture.file_path]
        header_blob_ref = memory.store_blob(shard_capture.header_prefix)
        shard_refs.append(HuggingFaceShardHeaderRef(
            model_id=capture.model_id,
            revision=capture.revision,
            file_path=shard_capture.file_path,
            file_size=shard_capture.file_size,
            model_file_ref_digest=header.model_file.digest,
            header_digest=header.header_digest,
            header_source_ref_digest=header.model_file.header_source.digest,
            header_prefix_sha256=hashlib.sha256(shard_capture.header_prefix).hexdigest(),
            header_prefix_length=len(shard_capture.header_prefix),
            tensor_count=len(header.tensors),
            header_blob_ref=header_blob_ref,
        ))
    shard_refs.sort(key=lambda item: item.file_path)

    config_ref = next(item for item in artifact_refs if item.role == "config")
    tokenizer_digests = tuple(
        item.digest for item in artifact_refs if item.role == "tokenizer"
    )
    auxiliary_digests = tuple(
        item.digest for item in artifact_refs if item.role == "auxiliary"
    )
    index_refs = [item for item in artifact_refs if item.role == "index"]
    index_ref = index_refs[0].digest if index_refs else None

    identity_payload = {
        "model_id": capture.model_id,
        "revision": capture.revision,
        "model_ground_digest": model_ground.digest,
        "tensor_directory_digest": model_ground.tensor_directory_digest,
        "artifact_digests": [item.digest for item in artifact_refs],
        "shard_headers": [item.to_dict() for item in shard_refs],
        "config_artifact_digest": config_ref.digest,
        "tokenizer_artifact_digests": list(tokenizer_digests),
        "auxiliary_artifact_digests": list(auxiliary_digests),
        "index_artifact_digest": index_ref,
        "weight_map_digest": weight_map_digest,
        "weight_map_count": weight_map_count,
        "index_total_size": index_total_size,
        "tensor_payload_byte_length": tensor_payload_byte_length,
    }
    snapshot_digest = canonical_digest(
        HF_SNAPSHOT_ID_DOMAIN,
        {
            "schema": HF_SNAPSHOT_ID_DOMAIN,
            **identity_payload,
            "repository_origin_authenticated": False,
        },
    )
    receipt = PinnedHuggingFaceSnapshotReceipt(
        model_id=capture.model_id,
        revision=capture.revision,
        model_ground_digest=model_ground.digest,
        tensor_directory_digest=model_ground.tensor_directory_digest,
        artifact_refs=tuple(artifact_refs),
        shard_headers=tuple(shard_refs),
        config_artifact_digest=config_ref.digest,
        tokenizer_artifact_digests=tokenizer_digests,
        auxiliary_artifact_digests=auxiliary_digests,
        index_artifact_digest=index_ref,
        weight_map_digest=weight_map_digest,
        weight_map_count=weight_map_count,
        index_total_size=index_total_size,
        tensor_payload_byte_length=tensor_payload_byte_length,
        snapshot_digest=snapshot_digest,
    )

    snapshot_key_digest = canonical_digest(
        HF_SNAPSHOT_KEY_DOMAIN,
        {"model_id": capture.model_id, "revision": capture.revision},
    )
    root_key = f"{namespace}/{snapshot_key_digest}"
    model_ground_key = f"{root_key}/model-ground"
    receipt_key = f"{root_key}/snapshot-receipt"

    try:
        model_ground_revision = memory.put_model_ground(
            model_ground_key,
            model_ground,
            expected_revision=0,
        ).revision
    except MemoryConflict:
        if memory.get_model_ground(model_ground_key) != model_ground.to_dict():
            raise MemoryIntegrityError("existing pinned model revision conflicts with imported ModelGround")
        model_ground_revision = memory.history(model_ground_key)[0].revision

    receipt_value = {
        "schema": HF_SNAPSHOT_RECEIPT_RECORD_SCHEMA,
        "receipt": receipt.to_dict(),
        "receipt_digest": receipt.digest,
    }
    receipt_revision = _publish_immutable(memory, receipt_key, receipt_value)

    return PinnedHuggingFaceSnapshotImport(
        model_ground=model_ground,
        receipt=receipt,
        model_ground_key=model_ground_key,
        receipt_key=receipt_key,
        model_ground_revision=model_ground_revision,
        receipt_revision=receipt_revision,
    )


def get_pinned_huggingface_snapshot_receipt(
    memory: PersistentStructuralMemory,
    key: str,
    *,
    revision: int | None = None,
) -> PinnedHuggingFaceSnapshotReceipt:
    """Load a typed snapshot receipt from Structural Memory and validate its canonical identity."""
    if not isinstance(memory, PersistentStructuralMemory):
        raise TypeError("memory must be a PersistentStructuralMemory")
    value = memory.get(key, revision=revision)
    if (
        not isinstance(value, dict)
        or value.get("schema") != HF_SNAPSHOT_RECEIPT_RECORD_SCHEMA
    ):
        raise MemoryIntegrityError("memory object is not a Hugging Face snapshot receipt")
    payload = value.get("receipt")
    if not isinstance(payload, dict):
        raise MemoryIntegrityError("Hugging Face snapshot receipt payload is malformed")
    try:
        receipt = PinnedHuggingFaceSnapshotReceipt.from_dict(payload)
    except (HuggingFaceSnapshotRefused, TypeError, ValueError) as exc:
        raise MemoryIntegrityError("persisted Hugging Face snapshot receipt failed validation") from exc
    if value.get("receipt_digest") != receipt.digest or not receipt.verify():
        raise MemoryIntegrityError("persisted Hugging Face snapshot receipt digest mismatch")
    return receipt

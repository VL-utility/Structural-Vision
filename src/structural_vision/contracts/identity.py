"""Source and representation identities with explicit observation scope."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import hashlib
from typing import Any, Mapping

from .canonical import (
    ContractError,
    canonical_digest,
    freeze_mapping,
    require_digest,
    require_text,
    thaw_json,
)


class SourceScope(StrEnum):
    COMPLETE_INLINE_BYTES = "complete-inline-bytes"
    COMPLETE_OBJECT = "complete-object"
    VERIFIED_RANGE = "verified-range"
    OBSERVED_RANGE = "observed-range"
    PARTIAL_CAPTURE = "partial-capture"
    SYNTHETIC_FIXTURE = "synthetic-fixture"


@dataclass(frozen=True, slots=True)
class SourceRef:
    """Immutable identity for the exact source material and coverage observed."""

    source_id: str
    revision: str
    content_digest: str
    scope: SourceScope
    locator: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    SCHEMA = "structural-vision.source-ref.v1"

    def __post_init__(self) -> None:
        require_text(self.source_id, "source_id")
        require_text(self.revision, "revision")
        require_digest(self.content_digest, "content_digest")
        if not isinstance(self.scope, SourceScope):
            try:
                object.__setattr__(self, "scope", SourceScope(self.scope))
            except (TypeError, ValueError) as exc:
                raise ContractError("scope is not a recognized SourceScope") from exc
        locator = freeze_mapping(self.locator, "locator")
        provenance = freeze_mapping(self.provenance, "provenance")
        object.__setattr__(self, "locator", locator)
        object.__setattr__(self, "provenance", provenance)
        start = locator.get("byte_start")
        end = locator.get("byte_end")
        if start is not None and (type(start) is not int or start < 0):
            raise ContractError("locator.byte_start must be a non-negative integer")
        if end is not None and (type(end) is not int or end < 0):
            raise ContractError("locator.byte_end must be a non-negative integer")
        if start is not None and end is not None and end < start:
            raise ContractError("locator.byte_end must be greater than or equal to byte_start")
        if self.scope in {SourceScope.VERIFIED_RANGE, SourceScope.OBSERVED_RANGE} and (
            start is None or end is None
        ):
            raise ContractError("verified-range and observed-range sources require byte_start and byte_end")

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        source_id: str,
        revision: str,
        scope: SourceScope = SourceScope.COMPLETE_INLINE_BYTES,
        locator: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> "SourceRef":
        if type(data) is not bytes:
            raise ContractError("source data must be immutable bytes")
        digest = hashlib.sha256(data).hexdigest()
        return cls(source_id, revision, digest, scope, locator or {}, provenance or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "source_id": self.source_id,
            "revision": self.revision,
            "content_digest": self.content_digest,
            "scope": self.scope.value,
            "locator": thaw_json(self.locator),
            "provenance": thaw_json(self.provenance),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())


@dataclass(frozen=True, slots=True)
class RepresentationRef:
    """Identity for one schema-versioned interpretation of source evidence."""

    representation_id: str
    revision: str
    content_digest: str

    SCHEMA = "structural-vision.representation-ref.v1"

    def __post_init__(self) -> None:
        require_text(self.representation_id, "representation_id")
        require_text(self.revision, "revision")
        require_digest(self.content_digest, "content_digest")

    @classmethod
    def from_payload(
        cls, representation_id: str, revision: str, payload: Any
    ) -> "RepresentationRef":
        return cls(
            representation_id=representation_id,
            revision=revision,
            content_digest=canonical_digest(
                f"{cls.SCHEMA}:{representation_id}:{revision}", payload
            ),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "schema": self.SCHEMA,
            "representation_id": self.representation_id,
            "revision": self.revision,
            "content_digest": self.content_digest,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())


@dataclass(frozen=True, slots=True)
class GroundRef:
    """Content identity for a specific immutable Ground revision."""

    ground_id: str
    revision: str
    spec_digest: str

    SCHEMA = "structural-vision.ground-ref.v1"

    def __post_init__(self) -> None:
        require_text(self.ground_id, "ground_id")
        require_text(self.revision, "revision")
        require_digest(self.spec_digest, "spec_digest")

    def to_dict(self) -> dict[str, str]:
        return {
            "schema": self.SCHEMA,
            "ground_id": self.ground_id,
            "revision": self.revision,
            "spec_digest": self.spec_digest,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

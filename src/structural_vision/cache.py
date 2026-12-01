"""Observer-relative cache admission for pure deterministic Structural Vision work."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .contracts import (
    EpistemicStatus,
    GroundRef,
    ObserverIntention,
    ObservationReceipt,
    RealizerSpec,
    RepresentationRef,
    SourceRef,
    canonical_digest,
)
from .memory import (
    MemoryAdmissionError,
    MemoryConflict,
    MemoryIntegrityError,
    MemoryRevision,
    PersistentStructuralMemory,
)
from .storage import require_digest

CACHE_ENTRY_SCHEMA = "structural-vision.deterministic-cache-entry.v1"


@dataclass(frozen=True, slots=True)
class CacheIdentity:
    """Content identity for a result under one source, Ground, intention, and realizer."""

    source_digest: str
    ground_digest: str
    intention_digest: str
    realizer_digest: str
    operation_digest: str
    representation_digest: str
    evidence_scope: str

    SCHEMA = "structural-vision.cache-identity.v1"

    def __post_init__(self) -> None:
        for name in (
            "source_digest",
            "ground_digest",
            "intention_digest",
            "realizer_digest",
            "operation_digest",
            "representation_digest",
        ):
            require_digest(getattr(self, name), name)
        if type(self.evidence_scope) is not str or not self.evidence_scope.strip():
            raise MemoryAdmissionError("evidence_scope must be a non-empty string")

    @classmethod
    def from_receipt(
        cls,
        receipt: ObservationReceipt,
        *,
        operation_contract: Mapping[str, Any],
        pure: bool,
        deterministic: bool,
    ) -> "CacheIdentity":
        if pure is not True or deterministic is not True:
            raise MemoryAdmissionError("cache admission requires a pure deterministic operation")
        if not isinstance(receipt, ObservationReceipt) or not receipt.verify():
            raise MemoryAdmissionError("cache admission requires a valid ObservationReceipt")
        if receipt.status not in (EpistemicStatus.EXACT, EpistemicStatus.BOUNDED):
            raise MemoryAdmissionError("cache admission requires exact or bounded evidence")
        if not isinstance(operation_contract, Mapping):
            raise MemoryAdmissionError("operation_contract must be a mapping")
        return cls(
            source_digest=receipt.source.digest,
            ground_digest=receipt.ground.digest,
            intention_digest=receipt.intention.digest,
            realizer_digest=receipt.realizer.digest,
            representation_digest=receipt.representation.digest,
            operation_digest=canonical_digest(
                "structural-vision.cache-operation.v1", operation_contract
            ),
            evidence_scope=receipt.evidence_scope,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "schema": self.SCHEMA,
            "source_digest": self.source_digest,
            "ground_digest": self.ground_digest,
            "intention_digest": self.intention_digest,
            "realizer_digest": self.realizer_digest,
            "representation_digest": self.representation_digest,
            "operation_digest": self.operation_digest,
            "evidence_scope": self.evidence_scope,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

    @property
    def memory_key(self) -> str:
        return f"cache/{self.digest}"


def admit_cached_receipt(
    memory: PersistentStructuralMemory,
    receipt: ObservationReceipt,
    *,
    operation_contract: Mapping[str, Any],
    pure: bool,
    deterministic: bool,
) -> tuple[CacheIdentity, MemoryRevision]:
    """Persist a receipt under an identity derived from the full operation contract."""
    if not isinstance(memory, PersistentStructuralMemory):
        raise MemoryAdmissionError("cache admission requires PersistentStructuralMemory")
    identity = CacheIdentity.from_receipt(
        receipt,
        operation_contract=operation_contract,
        pure=pure,
        deterministic=deterministic,
    )
    value = {
        "schema": CACHE_ENTRY_SCHEMA,
        "identity": identity.to_dict(),
        "receipt": receipt.to_dict(),
    }

    try:
        revision = memory.put(identity.memory_key, value, expected_revision=0)
        return identity, revision
    except MemoryConflict:
        existing = memory.get(identity.memory_key)
        if existing != value:
            raise MemoryIntegrityError("one deterministic cache identity produced conflicting receipts")
        history = memory.history(identity.memory_key)
        return identity, history[-1]


def get_cached_receipt(
    memory: PersistentStructuralMemory,
    identity: CacheIdentity,
) -> dict[str, Any] | None:
    """Load and re-check a receipt stored under an exact observer-relative cache identity."""
    if not isinstance(memory, PersistentStructuralMemory) or not isinstance(identity, CacheIdentity):
        raise MemoryAdmissionError("cache lookup requires memory and CacheIdentity objects")
    try:
        value = memory.get(identity.memory_key)
    except KeyError:
        return None
    if not isinstance(value, dict) or value.get("schema") != CACHE_ENTRY_SCHEMA:
        raise MemoryIntegrityError("cached entry schema is invalid")
    if value.get("identity") != identity.to_dict():
        raise MemoryIntegrityError("cached entry identity differs from the requested identity")
    receipt = value.get("receipt")
    if not isinstance(receipt, dict):
        raise MemoryIntegrityError("cached receipt payload is malformed")
    receipt_digest = receipt.get("receipt_digest")
    body = {key: item for key, item in receipt.items() if key != "receipt_digest"}
    if receipt_digest != canonical_digest(ObservationReceipt.SCHEMA, body):
        raise MemoryIntegrityError("cached receipt digest mismatch")
    source = receipt.get("source")
    ground = receipt.get("ground")
    intention = receipt.get("intention")
    realizer = receipt.get("realizer")
    if not all(isinstance(item, dict) for item in (source, ground, intention, realizer)):
        raise MemoryIntegrityError("cached receipt is missing contract identities")
    representation = receipt.get("representation")
    if not isinstance(representation, dict):
        raise MemoryIntegrityError("cached receipt is missing representation identity")
    actual = {
        "source_digest": canonical_digest(SourceRef.SCHEMA, source),
        "ground_digest": canonical_digest(GroundRef.SCHEMA, ground),
        "intention_digest": canonical_digest(ObserverIntention.SCHEMA, intention),
        "realizer_digest": canonical_digest(RealizerSpec.SCHEMA, realizer),
        "representation_digest": canonical_digest(RepresentationRef.SCHEMA, representation),
    }
    for name, digest in actual.items():
        if digest != getattr(identity, name):
            raise MemoryIntegrityError(f"cached receipt {name} differs from its cache identity")
    if receipt.get("evidence_scope") != identity.evidence_scope:
        raise MemoryIntegrityError("cached receipt evidence scope differs from its cache identity")
    if receipt.get("status") not in (EpistemicStatus.EXACT.value, EpistemicStatus.BOUNDED.value):
        raise MemoryIntegrityError("cached receipt status is outside the cache admission policy")
    return receipt


__all__ = [
    "CACHE_ENTRY_SCHEMA",
    "CacheIdentity",
    "admit_cached_receipt",
    "get_cached_receipt",
]

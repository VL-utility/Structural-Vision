"""Realizer identity and immutable evidence-bearing observation receipts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .canonical import (
    ContractError,
    canonical_digest,
    freeze_mapping,
    require_digest,
    require_text,
    thaw_json,
)
from .ground import ResourceVector
from .identity import GroundRef, RepresentationRef, SourceRef
from .observer import EpistemicStatus, ObserverIntention


@dataclass(frozen=True, slots=True)
class RealizerSpec:
    """Identity and declared contract surface of an execution realizer."""

    realizer_id: str
    revision: str
    capabilities: tuple[str, ...]
    numerical_semantics: str = "exact"
    evidence_tier: str = "local"

    SCHEMA = "structural-vision.realizer-spec.v1"

    def __post_init__(self) -> None:
        require_text(self.realizer_id, "realizer_id")
        require_text(self.revision, "revision")
        require_text(self.numerical_semantics, "numerical_semantics")
        require_text(self.evidence_tier, "evidence_tier")
        if isinstance(self.capabilities, (str, bytes)):
            raise ContractError("capabilities must be a sequence of labels")
        capabilities = tuple(self.capabilities)
        if any(type(item) is not str or not item.strip() for item in capabilities):
            raise ContractError("capabilities must contain non-empty strings")
        if len(capabilities) != len(set(capabilities)):
            raise ContractError("capabilities entries must be unique")
        object.__setattr__(self, "capabilities", capabilities)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "realizer_id": self.realizer_id,
            "revision": self.revision,
            "capabilities": list(self.capabilities),
            "numerical_semantics": self.numerical_semantics,
            "evidence_tier": self.evidence_tier,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())


@dataclass(frozen=True, slots=True)
class ObservationReceipt:
    """Digest-bound record of a result and the exact contracts used to produce it."""

    source: SourceRef
    representation: RepresentationRef
    ground: GroundRef
    intention: ObserverIntention
    realizer: RealizerSpec
    status: EpistemicStatus
    output_digest: str
    evidence_scope: str
    witnesses: tuple[str, ...] = ()
    resources: ResourceVector = field(default_factory=ResourceVector)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    receipt_digest: str = ""

    SCHEMA = "structural-vision.observation-receipt.v1"

    def __post_init__(self) -> None:
        for value, name, expected in (
            (self.source, "source", SourceRef),
            (self.representation, "representation", RepresentationRef),
            (self.ground, "ground", GroundRef),
            (self.intention, "intention", ObserverIntention),
            (self.realizer, "realizer", RealizerSpec),
            (self.resources, "resources", ResourceVector),
        ):
            if not isinstance(value, expected):
                raise ContractError(f"{name} must be a {expected.__name__}")
        if not isinstance(self.status, EpistemicStatus):
            try:
                object.__setattr__(self, "status", EpistemicStatus(self.status))
            except (TypeError, ValueError) as exc:
                raise ContractError("status is not a recognized EpistemicStatus") from exc
        require_digest(self.output_digest, "output_digest")
        require_text(self.evidence_scope, "evidence_scope")
        witnesses = tuple(self.witnesses)
        for witness in witnesses:
            require_digest(witness, "witness digest")
        if len(witnesses) != len(set(witnesses)):
            raise ContractError("witness digests must be unique")
        object.__setattr__(self, "witnesses", witnesses)
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata, "metadata"))
        if self.source.digest != self.intention.subject.digest:
            raise ContractError("receipt source and intention subject identities differ")
        if self.ground.digest != self.intention.ground.digest:
            raise ContractError("receipt Ground and intention Ground identities differ")
        computed = canonical_digest(self.SCHEMA, self.payload_dict())
        if self.receipt_digest:
            require_digest(self.receipt_digest, "receipt_digest")
            if self.receipt_digest != computed:
                raise ContractError("receipt_digest does not match receipt content")
        else:
            object.__setattr__(self, "receipt_digest", computed)

    def payload_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "source": self.source.to_dict(),
            "representation": self.representation.to_dict(),
            "ground": self.ground.to_dict(),
            "intention": self.intention.to_dict(),
            "realizer": self.realizer.to_dict(),
            "status": self.status.value,
            "output_digest": self.output_digest,
            "evidence_scope": self.evidence_scope,
            "witnesses": list(self.witnesses),
            "resources": self.resources.to_dict(),
            "metadata": thaw_json(self.metadata),
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.payload_dict(), "receipt_digest": self.receipt_digest}

    def verify(self) -> bool:
        """Recompute the receipt identity from its immutable content."""
        return self.receipt_digest == canonical_digest(self.SCHEMA, self.payload_dict())

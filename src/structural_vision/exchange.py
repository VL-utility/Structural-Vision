"""Portable, content-addressed exchange of independent structural contributions.

The exchange layer preserves disagreements rather than reducing them to a
majority vote. Peer identifiers are self-asserted labels: SHA-256 digests
provide content integrity, not authentication or authorship proof.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from typing import Any

from .contracts import (
    ContractError,
    EpistemicStatus,
    GroundRef,
    ObservationReceipt,
    ObserverIntention,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    SourceRef,
    SourceScope,
    canonical_bytes,
    canonical_digest,
)
from .contracts.canonical import freeze_mapping, require_digest, require_text, thaw_json

PEER_IDENTITY_SCHEMA = "structural-vision.peer-identity.v1"
CONTRIBUTION_SCHEMA = "structural-vision.structural-contribution.v1"
SHARED_STATE_SCHEMA = "structural-vision.shared-structural-state.v1"
COMPARISON_SCHEMA = "structural-vision.contribution-comparison.v1"
MAX_CONTRIBUTION_BYTES = 1 * 1024 * 1024
MAX_STATE_BYTES = 8 * 1024 * 1024
MAX_STATE_CONTRIBUTIONS = 4096
MAX_JSON_DEPTH = 64


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{name} must be an object")
    return value



def _array(value: Any, name: str) -> tuple[Any, ...]:
    if not isinstance(value, list):
        raise ContractError(f"{name} must be an array")
    return tuple(value)


def _schema(value: Mapping[str, Any], expected: str, name: str) -> None:
    if value.get("schema") != expected:
        raise ContractError(f"{name} schema must be {expected!r}")


def _keys(
    value: Mapping[str, Any],
    required: set[str],
    optional: set[str] | None = None,
    name: str = "object",
) -> None:
    allowed = required | (optional or set())
    missing = required - set(value)
    extra = set(value) - allowed
    if missing:
        raise ContractError(f"{name} is missing fields: {', '.join(sorted(missing))}")
    if extra:
        raise ContractError(f"{name} has unknown fields: {', '.join(sorted(extra))}")



def _check_json_depth(value: Any) -> None:
    """Reject deeply nested untrusted documents without recursive traversal."""
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if depth > MAX_JSON_DEPTH:
            raise ContractError(f"shared-state JSON exceeds maximum depth {MAX_JSON_DEPTH}")
        if isinstance(item, Mapping):
            pending.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend((child, depth + 1) for child in item)


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ContractError(f"non-finite JSON number {value!r} is not admitted")


@dataclass(frozen=True, slots=True)
class PeerIdentity:
    """Stable peer label and implementation identity; not a credential."""

    peer_id: str
    implementation: str
    revision: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    SCHEMA = PEER_IDENTITY_SCHEMA

    def __post_init__(self) -> None:
        require_text(self.peer_id, "peer_id")
        require_text(self.implementation, "implementation")
        require_text(self.revision, "revision")
        for value, name in (
            (self.peer_id, "peer_id"),
            (self.implementation, "implementation"),
            (self.revision, "revision"),
        ):
            if any(ord(character) < 32 for character in value):
                raise ContractError(f"{name} must not contain control characters")
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata, "peer metadata"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "peer_id": self.peer_id,
            "implementation": self.implementation,
            "revision": self.revision,
            "metadata": thaw_json(self.metadata),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "PeerIdentity":
        value = _mapping(document, "peer identity")
        _schema(value, cls.SCHEMA, "peer identity")
        _keys(
            value,
            {"schema", "peer_id", "implementation", "revision", "metadata"},
            name="peer identity",
        )
        return cls(
            peer_id=value["peer_id"],
            implementation=value["implementation"],
            revision=value["revision"],
            metadata=value.get("metadata", {}),
        )


def _source_from_dict(document: Mapping[str, Any]) -> SourceRef:
    value = _mapping(document, "source reference")
    _schema(value, SourceRef.SCHEMA, "source reference")
    _keys(
        value,
        {
            "schema", "source_id", "revision", "content_digest",
            "scope", "locator", "provenance",
        },
        name="source reference",
    )
    return SourceRef(
        source_id=value["source_id"],
        revision=value["revision"],
        content_digest=value["content_digest"],
        scope=SourceScope(value["scope"]),
        locator=value.get("locator", {}),
        provenance=value.get("provenance", {}),
    )


def _representation_from_dict(document: Mapping[str, Any]) -> RepresentationRef:
    value = _mapping(document, "representation reference")
    _schema(value, RepresentationRef.SCHEMA, "representation reference")
    _keys(
        value,
        {"schema", "representation_id", "revision", "content_digest"},
        name="representation reference",
    )
    return RepresentationRef(
        representation_id=value["representation_id"],
        revision=value["revision"],
        content_digest=value["content_digest"],
    )


def _ground_from_dict(document: Mapping[str, Any]) -> GroundRef:
    value = _mapping(document, "Ground reference")
    _schema(value, GroundRef.SCHEMA, "Ground reference")
    _keys(value, {"schema", "ground_id", "revision", "spec_digest"}, name="Ground reference")
    return GroundRef(
        ground_id=value["ground_id"],
        revision=value["revision"],
        spec_digest=value["spec_digest"],
    )


def _resource_from_dict(document: Mapping[str, Any]) -> ResourceVector:
    value = _mapping(document, "resource vector")
    allowed = set(ResourceVector.__dataclass_fields__)
    _keys(value, allowed, name="resource vector")
    return ResourceVector(**dict(value))


def _intention_from_dict(document: Mapping[str, Any]) -> ObserverIntention:
    value = _mapping(document, "observer intention")
    _schema(value, ObserverIntention.SCHEMA, "observer intention")
    _keys(
        value,
        {
            "schema", "ground", "subject", "task", "observation",
            "coordinate_domain", "projection", "action_alphabet", "horizon",
            "budget", "authority_requirements",
        },
        name="observer intention",
    )
    return ObserverIntention(
        ground=_ground_from_dict(value["ground"]),
        subject=_source_from_dict(value["subject"]),
        task=value["task"],
        observation=value["observation"],
        coordinate_domain=value["coordinate_domain"],
        projection=_array(value["projection"], "projection"),
        action_alphabet=_array(value["action_alphabet"], "action_alphabet"),
        horizon=value["horizon"],
        budget=_resource_from_dict(value["budget"]),
        authority_requirements=_array(value["authority_requirements"], "authority_requirements"),
    )


def _realizer_from_dict(document: Mapping[str, Any]) -> RealizerSpec:
    value = _mapping(document, "realizer specification")
    _schema(value, RealizerSpec.SCHEMA, "realizer specification")
    _keys(
        value,
        {"schema", "realizer_id", "revision", "capabilities", "numerical_semantics", "evidence_tier"},
        name="realizer specification",
    )
    return RealizerSpec(
        realizer_id=value["realizer_id"],
        revision=value["revision"],
        capabilities=_array(value["capabilities"], "capabilities"),
        numerical_semantics=value["numerical_semantics"],
        evidence_tier=value["evidence_tier"],
    )


def _receipt_from_dict(document: Mapping[str, Any]) -> ObservationReceipt:
    value = _mapping(document, "observation receipt")
    _schema(value, ObservationReceipt.SCHEMA, "observation receipt")
    _keys(
        value,
        {
            "schema", "source", "representation", "ground", "intention",
            "realizer", "status", "output_digest", "evidence_scope",
            "witnesses", "resources", "metadata", "receipt_digest",
        },
        name="observation receipt",
    )
    return ObservationReceipt(
        source=_source_from_dict(value["source"]),
        representation=_representation_from_dict(value["representation"]),
        ground=_ground_from_dict(value["ground"]),
        intention=_intention_from_dict(value["intention"]),
        realizer=_realizer_from_dict(value["realizer"]),
        status=EpistemicStatus(value["status"]),
        output_digest=value["output_digest"],
        evidence_scope=value["evidence_scope"],
        witnesses=_array(value["witnesses"], "witnesses"),
        resources=_resource_from_dict(value["resources"]),
        metadata=value["metadata"],
        receipt_digest=value["receipt_digest"],
    )


@dataclass(frozen=True, slots=True)
class StructuralContribution:
    """One peer's immutable, receipt-bound contribution to a shared subject."""

    peer: PeerIdentity
    receipt: ObservationReceipt
    payload_schema: str
    payload: Mapping[str, Any]
    parents: tuple[str, ...] = ()
    contribution_digest: str = ""

    SCHEMA = CONTRIBUTION_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.peer, PeerIdentity):
            raise ContractError("peer must be a PeerIdentity")
        if not isinstance(self.receipt, ObservationReceipt):
            raise ContractError("receipt must be an ObservationReceipt")
        if not self.receipt.verify():
            raise ContractError("contribution receipt failed integrity verification")
        require_text(self.payload_schema, "payload_schema")
        frozen_payload = freeze_mapping(self.payload, "contribution payload")
        object.__setattr__(self, "payload", frozen_payload)

        parents = tuple(self.parents)
        for digest in parents:
            require_digest(digest, "parent contribution digest")
        if len(parents) != len(set(parents)):
            raise ContractError("parent contribution digests must be unique")
        object.__setattr__(self, "parents", parents)

        payload_bytes = canonical_bytes(thaw_json(frozen_payload))
        if len(payload_bytes) > MAX_CONTRIBUTION_BYTES:
            raise ContractError(
                f"contribution payload exceeds {MAX_CONTRIBUTION_BYTES} bytes"
            )
        if self.receipt.output_digest != self.payload_digest:
            raise ContractError(
                "receipt output_digest must bind the canonical contribution payload"
            )

        computed = canonical_digest(self.SCHEMA, self.payload_dict())
        if self.contribution_digest:
            require_digest(self.contribution_digest, "contribution_digest")
            if self.contribution_digest != computed:
                raise ContractError("contribution_digest does not match contribution content")
        else:
            object.__setattr__(self, "contribution_digest", computed)

        if self.contribution_digest in parents:
            raise ContractError("a contribution cannot name itself as a parent")

    @property
    def payload_digest_domain(self) -> str:
        return f"structural-vision.exchange-payload:{self.payload_schema}"

    @property
    def payload_digest(self) -> str:
        return canonical_digest(self.payload_digest_domain, thaw_json(self.payload))

    @property
    def subject(self) -> SourceRef:
        return self.receipt.source

    @property
    def subject_digest(self) -> str:
        return self.receipt.source.digest

    @property
    def comparison_key(self) -> tuple[str, str, str, str, str]:
        """Identity of the task and output schema in which peers may be compared."""
        return (
            self.receipt.ground.digest,
            self.receipt.intention.digest,
            self.receipt.representation.representation_id,
            self.receipt.representation.revision,
            self.payload_schema,
        )

    def payload_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "peer": self.peer.to_dict(),
            "receipt": self.receipt.to_dict(),
            "payload_schema": self.payload_schema,
            "payload": thaw_json(self.payload),
            "parents": list(self.parents),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.payload_dict(),
            "contribution_digest": self.contribution_digest,
        }

    def verify(self) -> bool:
        return (
            self.receipt.verify()
            and self.receipt.output_digest == self.payload_digest
            and self.contribution_digest
            == canonical_digest(self.SCHEMA, self.payload_dict())
        )

    @classmethod
    def create(
        cls,
        *,
        peer: PeerIdentity,
        source: SourceRef,
        representation: RepresentationRef,
        ground: GroundRef,
        intention: ObserverIntention,
        realizer: RealizerSpec,
        status: EpistemicStatus,
        evidence_scope: str,
        payload_schema: str,
        payload: Mapping[str, Any],
        witnesses: tuple[str, ...] = (),
        resources: ResourceVector | None = None,
        metadata: Mapping[str, Any] | None = None,
        parents: tuple[str, ...] = (),
    ) -> "StructuralContribution":
        """Create a contribution and its ordinary integrity-bound receipt.

        This factory creates a receipt; it does not certify the peer's claim.
        The supplied status and evidence_scope must accurately describe how
        the peer obtained its result.
        """
        payload_domain = f"structural-vision.exchange-payload:{payload_schema}"
        output_digest = canonical_digest(payload_domain, payload)
        receipt = ObservationReceipt(
            source=source,
            representation=representation,
            ground=ground,
            intention=intention,
            realizer=realizer,
            status=status,
            output_digest=output_digest,
            evidence_scope=evidence_scope,
            witnesses=witnesses,
            resources=resources or ResourceVector(),
            metadata=metadata or {},
        )
        return cls(
            peer=peer,
            receipt=receipt,
            payload_schema=payload_schema,
            payload=payload,
            parents=parents,
        )

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "StructuralContribution":
        value = _mapping(document, "structural contribution")
        _schema(value, cls.SCHEMA, "structural contribution")
        _keys(
            value,
            {
                "schema", "peer", "receipt", "payload_schema",
                "payload", "parents", "contribution_digest",
            },
            name="structural contribution",
        )
        return cls(
            peer=PeerIdentity.from_dict(value["peer"]),
            receipt=_receipt_from_dict(value["receipt"]),
            payload_schema=value["payload_schema"],
            payload=value["payload"],
            parents=_array(value["parents"], "parents"),
            contribution_digest=value["contribution_digest"],
        )


@dataclass(frozen=True, slots=True)
class ContributionComparison:
    """A task-scoped comparison; disagreement is preserved, never voted away."""

    ground_digest: str
    intention_digest: str
    representation_id: str
    representation_revision: str
    payload_schema: str
    relation: str
    contribution_digests: tuple[str, ...]
    peer_ids: tuple[str, ...]
    representation_digests: tuple[str, ...]
    realizer_digests: tuple[str, ...]
    output_digests: tuple[str, ...]
    epistemic_statuses: tuple[str, ...]

    SCHEMA = COMPARISON_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "ground_digest": self.ground_digest,
            "intention_digest": self.intention_digest,
            "representation_id": self.representation_id,
            "representation_revision": self.representation_revision,
            "payload_schema": self.payload_schema,
            "relation": self.relation,
            "contribution_digests": list(self.contribution_digests),
            "peer_ids": list(self.peer_ids),
            "representation_digests": list(self.representation_digests),
            "realizer_digests": list(self.realizer_digests),
            "output_digests": list(self.output_digests),
            "epistemic_statuses": list(self.epistemic_statuses),
        }


@dataclass(frozen=True, slots=True)
class SharedStructuralState:
    """Immutable union of peer contributions for exactly one SourceRef."""

    subject: SourceRef
    contributions: tuple[StructuralContribution, ...] = ()
    state_digest: str = ""

    SCHEMA = SHARED_STATE_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.subject, SourceRef):
            raise ContractError("shared-state subject must be a SourceRef")
        supplied = tuple(self.contributions)
        if len(supplied) > MAX_STATE_CONTRIBUTIONS:
            raise ContractError(
                f"shared state exceeds {MAX_STATE_CONTRIBUTIONS} contributions"
            )

        unique: dict[str, StructuralContribution] = {}
        for contribution in supplied:
            if not isinstance(contribution, StructuralContribution):
                raise ContractError("shared-state entries must be StructuralContribution values")
            if not contribution.verify():
                raise ContractError("shared state contains an invalid contribution")
            if contribution.subject_digest != self.subject.digest:
                raise ContractError("all contributions must refer to the exact shared SourceRef")
            existing = unique.get(contribution.contribution_digest)
            if existing is not None and existing.to_dict() != contribution.to_dict():
                raise ContractError("contribution digest collision with differing content")
            unique[contribution.contribution_digest] = contribution

        ordered = tuple(unique[key] for key in sorted(unique))
        object.__setattr__(self, "contributions", ordered)

        state_payload = {
            "schema": self.SCHEMA,
            "subject": self.subject.to_dict(),
            "contributions": [item.to_dict() for item in ordered],
        }
        computed = canonical_digest(self.SCHEMA, state_payload)
        complete_document = {**state_payload, "state_digest": computed}
        if len(canonical_bytes(complete_document)) > MAX_STATE_BYTES:
            raise ContractError(f"shared state exceeds {MAX_STATE_BYTES} bytes")
        if self.state_digest:
            require_digest(self.state_digest, "state_digest")
            if self.state_digest != computed:
                raise ContractError("state_digest does not match shared-state content")
        else:
            object.__setattr__(self, "state_digest", computed)

    @classmethod
    def empty(cls, subject: SourceRef) -> "SharedStructuralState":
        return cls(subject=subject)

    def add(self, contribution: StructuralContribution) -> "SharedStructuralState":
        """Return a new state; the existing snapshot is never mutated."""
        return SharedStructuralState(
            subject=self.subject,
            contributions=(*self.contributions, contribution),
        )

    def merge(self, other: "SharedStructuralState") -> "SharedStructuralState":
        """Deterministic, idempotent union of two states for the same subject."""
        if not isinstance(other, SharedStructuralState):
            raise ContractError("other must be a SharedStructuralState")
        if self.subject.digest != other.subject.digest:
            raise ContractError("cannot merge shared states for different SourceRefs")
        return SharedStructuralState(
            subject=self.subject,
            contributions=(*self.contributions, *other.contributions),
        )

    @property
    def comparisons(self) -> tuple[ContributionComparison, ...]:
        groups: dict[tuple[str, str, str, str, str], list[StructuralContribution]] = defaultdict(list)
        for contribution in self.contributions:
            groups[contribution.comparison_key].append(contribution)

        results: list[ContributionComparison] = []
        for key, group in sorted(groups.items()):
            output_digests = tuple(sorted({item.receipt.output_digest for item in group}))
            peer_ids = tuple(sorted({item.peer.peer_id for item in group}))
            if len(group) == 1:
                relation = "single"
            elif len(output_digests) > 1:
                relation = "divergence"
            elif len(peer_ids) == 1:
                relation = "repeat"
            else:
                relation = "agreement"
            results.append(
                ContributionComparison(
                    ground_digest=key[0],
                    intention_digest=key[1],
                    representation_id=key[2],
                    representation_revision=key[3],
                    payload_schema=key[4],
                    relation=relation,
                    contribution_digests=tuple(
                        sorted(item.contribution_digest for item in group)
                    ),
                    peer_ids=peer_ids,
                    representation_digests=tuple(sorted({
                        item.receipt.representation.digest for item in group
                    })),
                    realizer_digests=tuple(sorted({
                        item.receipt.realizer.digest for item in group
                    })),
                    output_digests=output_digests,
                    epistemic_statuses=tuple(
                        sorted({item.receipt.status.value for item in group})
                    ),
                )
            )
        return tuple(results)

    @property
    def unresolved_parents(self) -> tuple[str, ...]:
        known = {item.contribution_digest for item in self.contributions}
        referenced = {
            parent
            for item in self.contributions
            for parent in item.parents
        }
        return tuple(sorted(referenced - known))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "subject": self.subject.to_dict(),
            "contributions": [item.to_dict() for item in self.contributions],
            "state_digest": self.state_digest,
        }

    def to_json(self) -> str:
        encoded = canonical_bytes(self.to_dict())
        if len(encoded) > MAX_STATE_BYTES:
            raise ContractError(f"shared state exceeds {MAX_STATE_BYTES} bytes")
        return encoded.decode("utf-8")

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "SharedStructuralState":
        value = _mapping(document, "shared structural state")
        _check_json_depth(value)
        _schema(value, cls.SCHEMA, "shared structural state")
        _keys(
            value,
            {"schema", "subject", "contributions", "state_digest"},
            name="shared structural state",
        )
        contributions = value["contributions"]
        if not isinstance(contributions, list):
            raise ContractError("shared-state contributions must be an array")
        if len(contributions) > MAX_STATE_CONTRIBUTIONS:
            raise ContractError(
                f"shared state exceeds {MAX_STATE_CONTRIBUTIONS} contributions"
            )
        return cls(
            subject=_source_from_dict(value["subject"]),
            contributions=tuple(
                StructuralContribution.from_dict(item) for item in contributions
            ),
            state_digest=value["state_digest"],
        )

    @classmethod
    def from_json(cls, document: str | bytes) -> "SharedStructuralState":
        if isinstance(document, str):
            try:
                raw = document.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise ContractError("shared-state document is not valid UTF-8") from exc
        elif isinstance(document, bytes):
            raw = document
        else:
            raise ContractError("shared-state document must be str or bytes")
        if len(raw) > MAX_STATE_BYTES:
            raise ContractError(f"shared state exceeds {MAX_STATE_BYTES} bytes")
        try:
            value = json.loads(
                raw.decode("utf-8", errors="strict"),
                object_pairs_hook=_no_duplicate_pairs,
                parse_constant=_reject_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ContractError("shared-state document is not valid bounded UTF-8 JSON") from exc
        return cls.from_dict(value)

    def persist(self, memory: Any, key: str, *, expected_revision: int) -> Any:
        """Persist this immutable snapshot through an explicitly supplied memory authority.

        Structural Vision does not select a storage location or grant authority.
        The caller supplies the memory instance, key, and compare-and-swap head.
        """
        require_text(key, "memory key")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ContractError("expected_revision must be a non-negative integer")
        put = getattr(memory, "put", None)
        if not callable(put):
            raise ContractError("memory authority must provide put(key, value, expected_revision=...)")
        return put(key, self.to_dict(), expected_revision=expected_revision)

    @classmethod
    def restore(cls, memory: Any, key: str, *, revision: int | None = None) -> "SharedStructuralState":
        """Restore a snapshot from an explicitly selected memory authority."""
        require_text(key, "memory key")
        get = getattr(memory, "get", None)
        if not callable(get):
            raise ContractError("memory authority must provide get(key, revision=...)")
        document = get(key, revision=revision)
        return cls.from_dict(document)

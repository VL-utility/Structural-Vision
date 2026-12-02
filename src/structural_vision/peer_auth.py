"""Optional Ed25519 authentication for portable Structural Vision contributions.

A signature proves control of a key that the verifier has independently pinned.
It does not prove that the submitted observation is correct, that its key is
authorized for every task, or that the peer executed a claimed realizer.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .contracts import ContractError, canonical_bytes, canonical_digest
from .contracts.canonical import require_text
from .exchange import MAX_STATE_BYTES, StructuralContribution

PEER_TRUST_ANCHOR_SCHEMA = "structural-vision.peer-trust-anchor.v1"
SIGNED_CONTRIBUTION_SCHEMA = "structural-vision.signed-contribution.v1"
SIGNATURE_DOMAIN = "structural-vision.signed-contribution.signature.v1"
SIGNATURE_SCHEME = "Ed25519"
MAX_TRUST_ANCHOR_BYTES = 4096
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX128 = re.compile(r"^[0-9a-f]{128}$")


def _require_crypto() -> tuple[Any, Any, Any, Any]:
    """Load the optional, maintained Ed25519 implementation only on demand."""
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
    except ImportError as exc:
        raise RuntimeError(
            'Ed25519 support is optional. Install it with: '
            'python -m pip install "structural-vision[security]"'
        ) from exc
    return Ed25519PrivateKey, Ed25519PublicKey, serialization, InvalidSignature


def _check_depth(value: Any, *, maximum: int = 64) -> None:
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if depth > maximum:
            raise ContractError(f"authentication JSON exceeds maximum depth {maximum}")
        if isinstance(item, Mapping):
            pending.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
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


def _parse_object(document: str | bytes, *, maximum_bytes: int, name: str) -> dict[str, Any]:
    if isinstance(document, str):
        try:
            raw = document.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ContractError(f"{name} is not valid UTF-8") from exc
    elif isinstance(document, bytes):
        raw = document
    else:
        raise ContractError(f"{name} must be str or bytes")
    if len(raw) > maximum_bytes:
        raise ContractError(f"{name} exceeds {maximum_bytes} bytes")
    try:
        value = json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_no_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except ContractError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ContractError(f"{name} is not valid bounded UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise ContractError(f"{name} must be a JSON object")
    _check_depth(value)
    return value


def _validate_public_key(value: Any) -> str:
    if type(value) is not str or _HEX64.fullmatch(value) is None:
        raise ContractError("public_key_hex must be 32-byte lowercase hexadecimal")
    return value


def _validate_signature(value: Any) -> str:
    if type(value) is not str or _HEX128.fullmatch(value) is None:
        raise ContractError("signature_hex must be 64-byte lowercase hexadecimal")
    return value


def _signature_message(signing_digest: str) -> bytes:
    # Sign a small canonical record, not a second copy of the potentially
    # large contribution. The digest already commits to its typed contents.
    return canonical_bytes(
        {
            "domain": SIGNATURE_DOMAIN,
            "signing_digest": signing_digest,
        }
    )


@dataclass(frozen=True, slots=True)
class PeerTrustAnchor:
    """Verifier-owned public-key pin; never inferred from a signed envelope."""

    peer_id: str
    public_key_hex: str
    key_generation: int = 1

    SCHEMA = PEER_TRUST_ANCHOR_SCHEMA

    def __post_init__(self) -> None:
        require_text(self.peer_id, "peer_id")
        _validate_public_key(self.public_key_hex)
        if type(self.key_generation) is not int or self.key_generation < 1:
            raise ContractError("key_generation must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "peer_id": self.peer_id,
            "public_key_hex": self.public_key_hex,
            "key_generation": self.key_generation,
        }

    def to_json(self) -> str:
        return canonical_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "PeerTrustAnchor":
        if not isinstance(document, Mapping):
            raise ContractError("peer trust anchor must be an object")
        expected = {"schema", "peer_id", "public_key_hex", "key_generation"}
        if set(document) != expected:
            raise ContractError("peer trust anchor has missing or unexpected fields")
        if document["schema"] != cls.SCHEMA:
            raise ContractError(f"peer trust anchor schema must be {cls.SCHEMA!r}")
        return cls(
            peer_id=document["peer_id"],
            public_key_hex=document["public_key_hex"],
            key_generation=document["key_generation"],
        )

    @classmethod
    def from_json(cls, document: str | bytes) -> "PeerTrustAnchor":
        value = _parse_object(
            document,
            maximum_bytes=MAX_TRUST_ANCHOR_BYTES,
            name="peer trust anchor",
        )
        return cls.from_dict(value)


@dataclass(frozen=True, slots=True)
class SignedContribution:
    """A contribution plus an Ed25519 signature from its claimed peer key."""

    contribution: StructuralContribution
    peer_id: str
    key_generation: int
    public_key_hex: str
    signature_hex: str
    signing_digest: str = ""

    SCHEMA = SIGNED_CONTRIBUTION_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.contribution, StructuralContribution):
            raise ContractError("contribution must be a StructuralContribution")
        if not self.contribution.verify():
            raise ContractError("signed contribution contains an invalid contribution")
        require_text(self.peer_id, "peer_id")
        if self.peer_id != self.contribution.peer.peer_id:
            raise ContractError("signer peer_id must match the contribution peer identity")
        if type(self.key_generation) is not int or self.key_generation < 1:
            raise ContractError("key_generation must be a positive integer")
        _validate_public_key(self.public_key_hex)
        _validate_signature(self.signature_hex)
        from .contracts.canonical import require_digest

        expected = canonical_digest(self.SCHEMA, self.signing_payload())
        if self.signing_digest:
            require_digest(self.signing_digest, "signing_digest")
            if self.signing_digest != expected:
                raise ContractError("signing_digest does not match signed contribution content")
        else:
            object.__setattr__(self, "signing_digest", expected)

    def signing_payload(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "peer_id": self.peer_id,
            "key_generation": self.key_generation,
            "public_key_hex": self.public_key_hex,
            "contribution_digest": self.contribution.contribution_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "peer_id": self.peer_id,
            "key_generation": self.key_generation,
            "public_key_hex": self.public_key_hex,
            "signature_scheme": SIGNATURE_SCHEME,
            "signing_digest": self.signing_digest,
            "signature_hex": self.signature_hex,
            "contribution": self.contribution.to_dict(),
        }

    def to_json(self) -> str:
        encoded = canonical_bytes(self.to_dict())
        if len(encoded) > MAX_STATE_BYTES:
            raise ContractError(f"signed contribution exceeds {MAX_STATE_BYTES} bytes")
        return encoded.decode("utf-8")

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "SignedContribution":
        if not isinstance(document, Mapping):
            raise ContractError("signed contribution must be an object")
        expected = {
            "schema",
            "peer_id",
            "key_generation",
            "public_key_hex",
            "signature_scheme",
            "signing_digest",
            "signature_hex",
            "contribution",
        }
        if set(document) != expected:
            raise ContractError("signed contribution has missing or unexpected fields")
        if document["schema"] != cls.SCHEMA:
            raise ContractError(f"signed contribution schema must be {cls.SCHEMA!r}")
        if document["signature_scheme"] != SIGNATURE_SCHEME:
            raise ContractError(f"signature_scheme must be {SIGNATURE_SCHEME!r}")
        return cls(
            contribution=StructuralContribution.from_dict(document["contribution"]),
            peer_id=document["peer_id"],
            key_generation=document["key_generation"],
            public_key_hex=document["public_key_hex"],
            signature_hex=document["signature_hex"],
            signing_digest=document["signing_digest"],
        )

    @classmethod
    def from_json(cls, document: str | bytes) -> "SignedContribution":
        value = _parse_object(
            document,
            maximum_bytes=MAX_STATE_BYTES,
            name="signed contribution",
        )
        return cls.from_dict(value)

    def verify(self, trust_anchor: PeerTrustAnchor) -> bool:
        """Verify against an independently supplied peer/key/generation pin."""
        if not isinstance(trust_anchor, PeerTrustAnchor):
            raise ContractError("trust_anchor must be a PeerTrustAnchor")
        if (
            trust_anchor.peer_id != self.peer_id
            or trust_anchor.public_key_hex != self.public_key_hex
            or trust_anchor.key_generation != self.key_generation
        ):
            return False
        if not self.contribution.verify():
            return False
        expected_digest = canonical_digest(self.SCHEMA, self.signing_payload())
        if expected_digest != self.signing_digest:
            return False
        _, Ed25519PublicKey, _, InvalidSignature = _require_crypto()
        try:
            public_key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(self.public_key_hex))
            public_key.verify(bytes.fromhex(self.signature_hex), _signature_message(self.signing_digest))
            return True
        except (InvalidSignature, ValueError):
            return False

    def admit(self, trust_anchor: PeerTrustAnchor) -> StructuralContribution:
        """Return the contribution only after its external trust anchor verifies."""
        if not self.verify(trust_anchor):
            raise ContractError("signed contribution failed pinned peer authentication")
        return self.contribution


class PeerSigningKey:
    """In-memory Ed25519 signer; private-key persistence remains caller-owned.

    The raw 32-byte seed can be imported from The Virtual Layer's RFC 8032
    identity implementation. This object deliberately provides no implicit
    filesystem key store or automatic trust-anchor distribution.
    """

    __slots__ = ("_private_key",)

    def __init__(self, private_key: Any) -> None:
        PrivateKey, _, _, _ = _require_crypto()
        if not isinstance(private_key, PrivateKey):
            raise TypeError("private_key must be an Ed25519PrivateKey")
        self._private_key = private_key

    @classmethod
    def generate(cls) -> "PeerSigningKey":
        PrivateKey, _, _, _ = _require_crypto()
        return cls(PrivateKey.generate())

    @classmethod
    def from_seed(cls, seed: bytes) -> "PeerSigningKey":
        PrivateKey, _, _, _ = _require_crypto()
        if type(seed) is not bytes or len(seed) != 32:
            raise ContractError("Ed25519 seed must be exactly 32 bytes")
        return cls(PrivateKey.from_private_bytes(seed))

    @property
    def public_key_hex(self) -> str:
        _, _, serialization, _ = _require_crypto()
        public_key = self._private_key.public_key()
        raw = public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return raw.hex()

    def sign_message(self, message: bytes) -> str:
        """Sign exact bytes with this Ed25519 identity for domain-separated protocols."""
        if type(message) is not bytes:
            raise ContractError("Ed25519 signing message must be bytes")
        return self._private_key.sign(message).hex()

    def _sign_message(self, message: bytes) -> str:
        # Kept as a compatibility alias for the original contribution profile.
        return self.sign_message(message)

    def sign_sequenced(
        self,
        contribution: StructuralContribution,
        *,
        sequence: int,
        key_generation: int = 1,
        nonce: str | None = None,
    ) -> Any:
        """Create a replay-resistant sequenced envelope for PeerTrustStore admission."""
        from .peer_trust import SequencedSignedContribution

        return SequencedSignedContribution.create(
            contribution,
            signer=self,
            sequence=sequence,
            key_generation=key_generation,
            nonce=nonce,
        )

    def sign(
        self,
        contribution: StructuralContribution,
        *,
        key_generation: int = 1,
    ) -> SignedContribution:
        """Sign one immutable contribution without changing its exchange digest."""
        if not isinstance(contribution, StructuralContribution) or not contribution.verify():
            raise ContractError("contribution must be a valid StructuralContribution")
        if type(key_generation) is not int or key_generation < 1:
            raise ContractError("key_generation must be a positive integer")
        body = {
            "schema": SIGNED_CONTRIBUTION_SCHEMA,
            "peer_id": contribution.peer.peer_id,
            "key_generation": key_generation,
            "public_key_hex": self.public_key_hex,
            "contribution_digest": contribution.contribution_digest,
        }
        signing_digest = canonical_digest(SIGNED_CONTRIBUTION_SCHEMA, body)
        signature_hex = self._sign_message(_signature_message(signing_digest))
        return SignedContribution(
            contribution=contribution,
            peer_id=contribution.peer.peer_id,
            key_generation=key_generation,
            public_key_hex=self.public_key_hex,
            signature_hex=signature_hex,
            signing_digest=signing_digest,
        )


__all__ = [
    "MAX_TRUST_ANCHOR_BYTES",
    "PEER_TRUST_ANCHOR_SCHEMA",
    "SIGNATURE_DOMAIN",
    "SIGNATURE_SCHEME",
    "SIGNED_CONTRIBUTION_SCHEMA",
    "PeerSigningKey",
    "PeerTrustAnchor",
    "SignedContribution",
]

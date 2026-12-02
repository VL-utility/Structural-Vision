"""Authority-signed peer trust, dual-key rotation, revocation, and replay admission.

Trust decisions are separate from contribution integrity and observation truth.
A signed registry establishes current peer policy; a dual-signed transition
preserves key continuity; PersistentStructuralMemory serializes monotonic
sequence admission through its append-only journal and compare-and-swap head.

This is a local trust authority, not distributed consensus. Whole-database
rollback of the supplied memory backend still requires an external anchor.
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .contracts import ContractError, canonical_bytes, canonical_digest
from .contracts.canonical import require_digest, require_text
from .exchange import MAX_STATE_BYTES, StructuralContribution
from .memory import MemoryConflict, PersistentStructuralMemory
from .peer_auth import PeerSigningKey, PeerTrustAnchor, _require_crypto

PEER_KEY_TRANSITION_SCHEMA = "structural-vision.peer-key-transition.v1"
PEER_TRUST_REGISTRY_SCHEMA = "structural-vision.peer-trust-registry.v1"
PEER_TRUST_STORE_STATE_SCHEMA = "structural-vision.peer-trust-store-state.v1"
SEQUENCED_SIGNED_CONTRIBUTION_SCHEMA = "structural-vision.sequenced-signed-contribution.v1"
PEER_TRUST_REGISTRY_SIGNATURE_DOMAIN = "structural-vision.peer-trust-registry.signature.v1"
PEER_TRANSITION_OLD_KEY_DOMAIN = "structural-vision.peer-key-transition.old-key.signature.v1"
PEER_TRANSITION_NEW_KEY_DOMAIN = "structural-vision.peer-key-transition.new-key.signature.v1"
SEQUENCED_CONTRIBUTION_SIGNATURE_DOMAIN = "structural-vision.sequenced-contribution.signature.v1"
PEER_ADMISSION_RECEIPT_SCHEMA = "structural-vision.peer-admission-receipt.v1"
SIGNATURE_SCHEME = "Ed25519"

MAX_REGISTRY_BYTES = 4 * 1024 * 1024
MAX_REGISTRY_PEERS = 4096
MAX_TRANSITION_CHAIN = 64
MAX_REGISTRY_CLOCK_SKEW_MS = 300_000
DEFAULT_REGISTRY_LIFETIME_MS = 86_400_000
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX128 = re.compile(r"^[0-9a-f]{128}$")
_SCOPE_RE = re.compile(r"^[a-z][a-z0-9]*(?:[._:-][a-z0-9]+)*$")
_PEER_FIELDS = {
    "peer_id",
    "generation",
    "genesis_public_key_hex",
    "public_key_hex",
    "grants",
    "status",
    "revoked_at_epoch_ms",
    "last_sequence",
    "sequence_floor",
    "transition_chain",
}
_TRANSITION_FIELDS = {
    "schema",
    "peer_id",
    "from_generation",
    "to_generation",
    "previous_public_key_hex",
    "next_public_key_hex",
    "last_sequence_old_key",
    "new_sequence_floor",
    "previous_transition_digest",
    "issued_at_epoch_ms",
    "transition_digest",
    "previous_key_signature_hex",
    "next_key_signature_hex",
    "signature_scheme",
}
_REGISTRY_FIELDS = {
    "schema",
    "registry_id",
    "version",
    "previous_registry_digest",
    "authority_id",
    "authority_public_key_hex",
    "issued_at_epoch_ms",
    "expires_at_epoch_ms",
    "peers",
    "registry_digest",
    "signature_hex",
    "signature_scheme",
}
_STORE_FIELDS = {"schema", "registry", "sequence_high_water", "latest_admissions"}
_SEQUENCED_FIELDS = {
    "schema",
    "peer_id",
    "key_generation",
    "sequence",
    "nonce",
    "public_key_hex",
    "contribution_digest",
    "signature_scheme",
    "signing_digest",
    "signature_hex",
    "contribution",
}


class PeerTrustError(ContractError):
    """A peer registry, key transition, or admission invariant was violated."""


class PeerTrustConflict(PeerTrustError):
    """A concurrent trust-store write changed the admission head; retry from fresh state."""


def _exact(value: Any, fields: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise PeerTrustError(f"{name} has missing or unexpected fields")
    return value


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise PeerTrustError(f"{name} must be an integer >= {minimum}")
    return value


def _digest(value: Any, name: str, *, nullable: bool = False) -> str | None:
    if nullable and value is None:
        return None
    try:
        return require_digest(value, name)
    except ContractError as exc:
        raise PeerTrustError(str(exc)) from exc


def _public_key(value: Any, name: str = "public_key_hex") -> str:
    if type(value) is not str or _HEX64.fullmatch(value) is None:
        raise PeerTrustError(f"{name} must be 32-byte lowercase hexadecimal")
    return value


def _signature(value: Any, name: str = "signature_hex") -> str:
    if type(value) is not str or _HEX128.fullmatch(value) is None:
        raise PeerTrustError(f"{name} must be 64-byte lowercase hexadecimal")
    return value


def _text(value: Any, name: str) -> str:
    try:
        return require_text(value, name)
    except ContractError as exc:
        raise PeerTrustError(str(exc)) from exc


def _grants(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise PeerTrustError("peer grants must be an array")
    result: list[str] = []
    for grant in value:
        item = _text(grant, "peer grant")
        if len(item) > 128 or _SCOPE_RE.fullmatch(item) is None:
            raise PeerTrustError(f"peer grant {item!r} is not a valid bounded scope")
        result.append(item)
    if result != sorted(set(result)):
        raise PeerTrustError("peer grants must be sorted and unique")
    return result


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PeerTrustError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise PeerTrustError(f"non-finite JSON number {value!r} is not admitted")


def _parse_object(document: str | bytes, *, maximum_bytes: int, name: str) -> dict[str, Any]:
    if isinstance(document, str):
        try:
            raw = document.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise PeerTrustError(f"{name} is not valid UTF-8") from exc
    elif isinstance(document, bytes):
        raw = document
    else:
        raise PeerTrustError(f"{name} must be str or bytes")
    if len(raw) > maximum_bytes:
        raise PeerTrustError(f"{name} exceeds {maximum_bytes} bytes")
    try:
        value = json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_no_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except PeerTrustError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise PeerTrustError(f"{name} is not valid bounded UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise PeerTrustError(f"{name} must be a JSON object")
    pending = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if depth > 64:
            raise PeerTrustError(f"{name} exceeds maximum JSON nesting depth 64")
        if isinstance(item, Mapping):
            pending.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            pending.extend((child, depth + 1) for child in item)
    return value


def _message(domain: str, digest: str) -> bytes:
    return canonical_bytes({"domain": domain, "digest": digest})


def _verify_ed25519(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
    _, PublicKey, _, InvalidSignature = _require_crypto()
    try:
        key = PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
        key.verify(bytes.fromhex(signature_hex), message)
        return True
    except (InvalidSignature, ValueError):
        return False


def build_signed_peer_key_transition(
    *,
    peer_id: str,
    from_generation: int,
    previous_public_key_hex: str,
    next_public_key_hex: str,
    previous_keypair: PeerSigningKey,
    next_keypair: PeerSigningKey,
    last_sequence_old_key: int,
    previous_transition_digest: str | None = None,
    issued_at_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Build a dual-signed transition with explicit sequence continuity."""
    peer = _text(peer_id, "peer_id")
    generation = _integer(from_generation, "from_generation", minimum=1)
    old_key = _public_key(previous_public_key_hex, "previous_public_key_hex")
    new_key = _public_key(next_public_key_hex, "next_public_key_hex")
    last_sequence = _integer(last_sequence_old_key, "last_sequence_old_key")
    predecessor = _digest(previous_transition_digest, "previous_transition_digest", nullable=True)
    issued = int(time.time() * 1000) if issued_at_epoch_ms is None else _integer(
        issued_at_epoch_ms, "issued_at_epoch_ms", minimum=1
    )
    if not isinstance(previous_keypair, PeerSigningKey) or previous_keypair.public_key_hex != old_key:
        raise PeerTrustError("retiring signer does not match previous_public_key_hex")
    if not isinstance(next_keypair, PeerSigningKey) or next_keypair.public_key_hex != new_key:
        raise PeerTrustError("replacement signer does not match next_public_key_hex")
    if old_key == new_key:
        raise PeerTrustError("a key transition must replace the public key")
    body = {
        "schema": PEER_KEY_TRANSITION_SCHEMA,
        "peer_id": peer,
        "from_generation": generation,
        "to_generation": generation + 1,
        "previous_public_key_hex": old_key,
        "next_public_key_hex": new_key,
        "last_sequence_old_key": last_sequence,
        "new_sequence_floor": last_sequence + 1,
        "previous_transition_digest": predecessor,
        "issued_at_epoch_ms": issued,
    }
    transition_digest = canonical_digest(PEER_KEY_TRANSITION_SCHEMA, body)
    return {
        **body,
        "transition_digest": transition_digest,
        "previous_key_signature_hex": previous_keypair.sign_message(
            _message(PEER_TRANSITION_OLD_KEY_DOMAIN, transition_digest)
        ),
        "next_key_signature_hex": next_keypair.sign_message(
            _message(PEER_TRANSITION_NEW_KEY_DOMAIN, transition_digest)
        ),
        "signature_scheme": SIGNATURE_SCHEME,
    }


def verify_peer_key_transition(
    transition: Mapping[str, Any],
    *,
    expected_peer_id: str,
    expected_generation: int,
    expected_public_key_hex: str,
    expected_previous_transition_digest: str | None,
    minimum_last_sequence: int = 0,
) -> dict[str, Any]:
    """Verify old-key authorization, new-key possession, and predecessor continuity."""
    item = _exact(transition, _TRANSITION_FIELDS, "peer key transition")
    if item["schema"] != PEER_KEY_TRANSITION_SCHEMA or item["signature_scheme"] != SIGNATURE_SCHEME:
        raise PeerTrustError("unsupported peer key transition schema or signature scheme")
    peer = _text(item["peer_id"], "transition.peer_id")
    generation = _integer(item["from_generation"], "transition.from_generation", minimum=1)
    next_generation = _integer(item["to_generation"], "transition.to_generation", minimum=2)
    if peer != _text(expected_peer_id, "expected_peer_id") or generation != _integer(
        expected_generation, "expected_generation", minimum=1
    ) or next_generation != generation + 1:
        raise PeerTrustError("peer key transition identity or generation is discontinuous")
    old_key = _public_key(item["previous_public_key_hex"], "transition.previous_public_key_hex")
    new_key = _public_key(item["next_public_key_hex"], "transition.next_public_key_hex")
    predecessor = _digest(item["previous_transition_digest"], "transition.previous_transition_digest", nullable=True)
    expected_predecessor = _digest(
        expected_previous_transition_digest, "expected_previous_transition_digest", nullable=True
    )
    last_sequence = _integer(item["last_sequence_old_key"], "transition.last_sequence_old_key")
    floor = _integer(item["new_sequence_floor"], "transition.new_sequence_floor", minimum=1)
    issued = _integer(item["issued_at_epoch_ms"], "transition.issued_at_epoch_ms", minimum=1)
    if old_key != _public_key(expected_public_key_hex, "expected_public_key_hex"):
        raise PeerTrustError("transition does not start at the currently trusted peer key")
    if predecessor != expected_predecessor:
        raise PeerTrustError("peer key transition predecessor digest does not match")
    if last_sequence < _integer(minimum_last_sequence, "minimum_last_sequence"):
        raise PeerTrustError("peer key transition would roll back the known signing sequence")
    if floor != last_sequence + 1 or new_key == old_key:
        raise PeerTrustError("peer key transition sequence floor or replacement key is invalid")
    _signature(item["previous_key_signature_hex"], "previous_key_signature_hex")
    _signature(item["next_key_signature_hex"], "next_key_signature_hex")
    body = {
        key: value
        for key, value in item.items()
        if key not in {
            "transition_digest",
            "previous_key_signature_hex",
            "next_key_signature_hex",
            "signature_scheme",
        }
    }
    actual_digest = canonical_digest(PEER_KEY_TRANSITION_SCHEMA, body)
    if item["transition_digest"] != actual_digest:
        raise PeerTrustError("peer key transition digest mismatch")
    if not _verify_ed25519(
        old_key,
        _message(PEER_TRANSITION_OLD_KEY_DOMAIN, actual_digest),
        item["previous_key_signature_hex"],
    ):
        raise PeerTrustError("retiring peer key did not authorize the transition")
    if not _verify_ed25519(
        new_key,
        _message(PEER_TRANSITION_NEW_KEY_DOMAIN, actual_digest),
        item["next_key_signature_hex"],
    ):
        raise PeerTrustError("replacement peer key did not prove possession")
    return {
        "peer_id": peer,
        "generation": next_generation,
        "public_key_hex": new_key,
        "last_sequence": last_sequence,
        "sequence_floor": floor,
        "transition_digest": actual_digest,
        "issued_at_epoch_ms": issued,
    }


def build_peer_trust_record(
    *,
    peer_id: str,
    public_key_hex: str,
    grants: Sequence[str],
    generation: int = 1,
    genesis_public_key_hex: str | None = None,
    transition_chain: Sequence[Mapping[str, Any]] = (),
    last_sequence: int = 0,
    status: str = "active",
    revoked_at_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Build one normalized peer record; the complete transition chain is retained."""
    current_key = _public_key(public_key_hex)
    genesis_key = current_key if genesis_public_key_hex is None else _public_key(
        genesis_public_key_hex, "genesis_public_key_hex"
    )
    record = {
        "peer_id": _text(peer_id, "peer_id"),
        "generation": _integer(generation, "generation", minimum=1),
        "genesis_public_key_hex": genesis_key,
        "public_key_hex": current_key,
        "grants": _grants(list(grants)),
        "status": status,
        "revoked_at_epoch_ms": revoked_at_epoch_ms,
        "last_sequence": _integer(last_sequence, "last_sequence"),
        "sequence_floor": (
            _integer(transition_chain[-1].get("new_sequence_floor"), "new_sequence_floor", minimum=1)
            if transition_chain
            else 1
        ),
        "transition_chain": [dict(item) for item in transition_chain],
    }
    return _verify_peer_trust_record(record)


def _verify_peer_trust_record(peer_record: Mapping[str, Any]) -> dict[str, Any]:
    p = _exact(peer_record, _PEER_FIELDS, "trust registry peer")
    peer_id = _text(p["peer_id"], "peer.peer_id")
    generation = _integer(p["generation"], "peer.generation", minimum=1)
    genesis_key = _public_key(p["genesis_public_key_hex"], "peer.genesis_public_key_hex")
    current_key = _public_key(p["public_key_hex"], "peer.public_key_hex")
    grants = _grants(p["grants"])
    status = p["status"]
    if status not in ("active", "revoked"):
        raise PeerTrustError("peer status must be active or revoked")
    revoked_at = p["revoked_at_epoch_ms"]
    if status == "active" and revoked_at is not None:
        raise PeerTrustError("active peer cannot carry a revocation timestamp")
    if status == "revoked":
        _integer(revoked_at, "peer.revoked_at_epoch_ms", minimum=1)
    last_sequence = _integer(p["last_sequence"], "peer.last_sequence")
    sequence_floor = _integer(p["sequence_floor"], "peer.sequence_floor", minimum=1)
    chain = p["transition_chain"]
    if not isinstance(chain, list) or len(chain) != generation - 1 or len(chain) > MAX_TRANSITION_CHAIN:
        raise PeerTrustError("peer transition chain length does not match its generation or exceeds the limit")

    state_key = genesis_key
    state_generation = 1
    predecessor: str | None = None
    sequence_high_water = 0
    last_transition_issued = 0
    for transition in chain:
        verified = verify_peer_key_transition(
            transition,
            expected_peer_id=peer_id,
            expected_generation=state_generation,
            expected_public_key_hex=state_key,
            expected_previous_transition_digest=predecessor,
            minimum_last_sequence=sequence_high_water,
        )
        if verified["issued_at_epoch_ms"] <= last_transition_issued:
            raise PeerTrustError("peer key transition issue times must increase")
        last_transition_issued = verified["issued_at_epoch_ms"]
        state_key = verified["public_key_hex"]
        state_generation = verified["generation"]
        predecessor = verified["transition_digest"]
        sequence_high_water = verified["last_sequence"]

    expected_floor = 1 if not chain else int(chain[-1]["new_sequence_floor"])
    if (
        state_generation != generation
        or state_key != current_key
        or sequence_floor != expected_floor
        or last_sequence < sequence_high_water
    ):
        raise PeerTrustError("peer registry state does not equal its signed key-transition chain")
    return dict(p)


def build_signed_peer_trust_registry(
    *,
    registry_id: str,
    version: int,
    previous_registry_digest: str | None,
    authority_id: str,
    authority_keypair: PeerSigningKey,
    peers: Sequence[Mapping[str, Any]],
    issued_at_epoch_ms: int | None = None,
    expires_at_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Build an authority-signed, canonically ordered trust-registry snapshot."""
    registry_version = _integer(version, "version", minimum=1)
    predecessor = _digest(previous_registry_digest, "previous_registry_digest", nullable=True)
    if (registry_version == 1) != (predecessor is None):
        raise PeerTrustError("registry version 1 must have no predecessor; later versions must")
    if not isinstance(authority_keypair, PeerSigningKey):
        raise PeerTrustError("authority_keypair must be a PeerSigningKey")
    issued = int(time.time() * 1000) if issued_at_epoch_ms is None else _integer(
        issued_at_epoch_ms, "issued_at_epoch_ms", minimum=1
    )
    expires = issued + DEFAULT_REGISTRY_LIFETIME_MS if expires_at_epoch_ms is None else _integer(
        expires_at_epoch_ms, "expires_at_epoch_ms", minimum=1
    )
    if expires <= issued:
        raise PeerTrustError("trust registry expiry must follow its issue time")
    normalized = [_verify_peer_trust_record(peer) for peer in peers]
    for peer in normalized:
        if peer["status"] == "revoked" and peer["revoked_at_epoch_ms"] > issued:
            raise PeerTrustError("peer revocation timestamp cannot follow the registry issue time")
    normalized.sort(key=lambda item: item["peer_id"])
    peer_ids = [item["peer_id"] for item in normalized]
    if len(normalized) > MAX_REGISTRY_PEERS or len(peer_ids) != len(set(peer_ids)):
        raise PeerTrustError("trust registry contains too many or duplicate peer IDs")
    body = {
        "schema": PEER_TRUST_REGISTRY_SCHEMA,
        "registry_id": _text(registry_id, "registry_id"),
        "version": registry_version,
        "previous_registry_digest": predecessor,
        "authority_id": _text(authority_id, "authority_id"),
        "authority_public_key_hex": authority_keypair.public_key_hex,
        "issued_at_epoch_ms": issued,
        "expires_at_epoch_ms": expires,
        "peers": normalized,
    }
    registry_digest = canonical_digest(PEER_TRUST_REGISTRY_SCHEMA, body)
    return {
        **body,
        "registry_digest": registry_digest,
        "signature_hex": authority_keypair.sign_message(
            _message(PEER_TRUST_REGISTRY_SIGNATURE_DOMAIN, registry_digest)
        ),
        "signature_scheme": SIGNATURE_SCHEME,
    }


def verify_signed_peer_trust_registry(
    registry: Mapping[str, Any] | str | bytes,
    *,
    trusted_authority_id: str,
    trusted_authority_public_key_hex: str,
    expected_registry_id: str | None = None,
    now_epoch_ms: int | None = None,
    max_clock_skew_ms: int | None = MAX_REGISTRY_CLOCK_SKEW_MS,
    enforce_expiry: bool = True,
) -> dict[str, Any]:
    """Verify registry authority, expiry, canonical digest, and all embedded rotations."""
    if isinstance(registry, (str, bytes)):
        r = _parse_object(registry, maximum_bytes=MAX_REGISTRY_BYTES, name="peer trust registry")
    else:
        r = _exact(registry, _REGISTRY_FIELDS, "peer trust registry")
        if len(canonical_bytes(dict(r))) > MAX_REGISTRY_BYTES:
            raise PeerTrustError(f"peer trust registry exceeds {MAX_REGISTRY_BYTES} bytes")
    _exact(r, _REGISTRY_FIELDS, "peer trust registry")
    if r["schema"] != PEER_TRUST_REGISTRY_SCHEMA or r["signature_scheme"] != SIGNATURE_SCHEME:
        raise PeerTrustError("unsupported peer trust registry schema or signature scheme")
    registry_id = _text(r["registry_id"], "registry.registry_id")
    version = _integer(r["version"], "registry.version", minimum=1)
    predecessor = _digest(r["previous_registry_digest"], "registry.previous_registry_digest", nullable=True)
    if (version == 1) != (predecessor is None):
        raise PeerTrustError("trust registry predecessor does not match its version")
    if expected_registry_id is not None and registry_id != _text(expected_registry_id, "expected_registry_id"):
        raise PeerTrustError("trust registry ID differs from the configured registry")
    authority_id = _text(r["authority_id"], "registry.authority_id")
    authority_key = _public_key(r["authority_public_key_hex"], "registry.authority_public_key_hex")
    if authority_id != _text(trusted_authority_id, "trusted_authority_id"):
        raise PeerTrustError("trust registry authority ID is not externally trusted")
    if authority_key != _public_key(trusted_authority_public_key_hex, "trusted_authority_public_key_hex"):
        raise PeerTrustError("trust registry authority key is not externally trusted")
    issued = _integer(r["issued_at_epoch_ms"], "registry.issued_at_epoch_ms", minimum=1)
    expires = _integer(r["expires_at_epoch_ms"], "registry.expires_at_epoch_ms", minimum=1)
    if expires <= issued:
        raise PeerTrustError("trust registry validity interval is empty")
    current = int(time.time() * 1000) if now_epoch_ms is None else _integer(
        now_epoch_ms, "now_epoch_ms", minimum=1
    )
    if enforce_expiry and current > expires:
        raise PeerTrustError("trust registry has expired")
    if max_clock_skew_ms is not None and current + _integer(
        max_clock_skew_ms, "max_clock_skew_ms"
    ) < issued:
        raise PeerTrustError("trust registry issue time is too far in the future")
    peers = r["peers"]
    if not isinstance(peers, list) or len(peers) > MAX_REGISTRY_PEERS:
        raise PeerTrustError("trust registry peers must be a bounded array")
    normalized = [_verify_peer_trust_record(peer) for peer in peers]
    peer_ids = [item["peer_id"] for item in normalized]
    if peer_ids != sorted(set(peer_ids)):
        raise PeerTrustError("trust registry peers must be sorted and unique")
    body = {
        key: value
        for key, value in r.items()
        if key not in {"registry_digest", "signature_hex", "signature_scheme"}
    }
    actual_digest = canonical_digest(PEER_TRUST_REGISTRY_SCHEMA, body)
    if r["registry_digest"] != actual_digest:
        raise PeerTrustError("trust registry digest mismatch")
    signature = _signature(r["signature_hex"], "registry.signature_hex")
    if not _verify_ed25519(
        authority_key,
        _message(PEER_TRUST_REGISTRY_SIGNATURE_DOMAIN, actual_digest),
        signature,
    ):
        raise PeerTrustError("trust registry authority signature is invalid")
    return dict(r)


def _peer_state_continues(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    minimum_last_sequence: int,
) -> None:
    old = _verify_peer_trust_record(previous)
    new = _verify_peer_trust_record(current)
    if old["peer_id"] != new["peer_id"]:
        raise PeerTrustError("peer identity changed between registry versions")
    if old["genesis_public_key_hex"] != new["genesis_public_key_hex"]:
        raise PeerTrustError("peer genesis trust anchor cannot be rewritten")
    old_chain = old["transition_chain"]
    new_chain = new["transition_chain"]
    if new_chain[: len(old_chain)] != old_chain:
        raise PeerTrustError("peer key-transition history cannot be rewritten or truncated")
    required_high_water = max(
        old["last_sequence"],
        _integer(minimum_last_sequence, "minimum_last_sequence"),
    )
    if old["status"] == "revoked":
        if new["status"] != "revoked":
            raise PeerTrustError("a revoked peer identity cannot be reactivated")
        if new["last_sequence"] < required_high_water:
            raise PeerTrustError("revoked peer sequence high-water cannot move backward")
        immutable_fields = (
            "generation",
            "genesis_public_key_hex",
            "public_key_hex",
            "grants",
            "sequence_floor",
            "revoked_at_epoch_ms",
            "transition_chain",
        )
        if any(old[name] != new[name] for name in immutable_fields):
            raise PeerTrustError("revoked peer identity is immutable")
        return
    if new["last_sequence"] < required_high_water:
        raise PeerTrustError("peer sequence high-water cannot move backward in a registry or below locally admitted state")
    if new["status"] == "revoked":
        if (
            old["generation"] != new["generation"]
            or old["public_key_hex"] != new["public_key_hex"]
            or old_chain != new_chain
        ):
            raise PeerTrustError("revoke the current peer identity before rotating it")
        return
    if len(new_chain) == len(old_chain):
        if (
            old["generation"] != new["generation"]
            or old["public_key_hex"] != new["public_key_hex"]
            or old["sequence_floor"] != new["sequence_floor"]
        ):
            raise PeerTrustError("peer key changed without an appended dual-signed transition")
        return
    if len(new_chain) <= len(old_chain):
        raise PeerTrustError("peer key-transition chain did not advance")
    state = {
        "peer_id": old["peer_id"],
        "generation": old["generation"],
        "public_key_hex": old["public_key_hex"],
        "transition_digest": None if not old_chain else old_chain[-1]["transition_digest"],
        "last_sequence": max(old["last_sequence"], minimum_last_sequence),
    }
    for transition in new_chain[len(old_chain) :]:
        verified = verify_peer_key_transition(
            transition,
            expected_peer_id=state["peer_id"],
            expected_generation=state["generation"],
            expected_public_key_hex=state["public_key_hex"],
            expected_previous_transition_digest=state["transition_digest"],
            minimum_last_sequence=state["last_sequence"],
        )
        state.update(
            {
                "generation": verified["generation"],
                "public_key_hex": verified["public_key_hex"],
                "transition_digest": verified["transition_digest"],
                "last_sequence": verified["last_sequence"],
            }
        )
    if (
        state["generation"] != new["generation"]
        or state["public_key_hex"] != new["public_key_hex"]
        or new["sequence_floor"] != new_chain[-1]["new_sequence_floor"]
        or new["last_sequence"] < state["last_sequence"]
    ):
        raise PeerTrustError("registry peer state does not follow the appended key transitions")


def _store_state(state: Mapping[str, Any]) -> dict[str, Any]:
    value = _exact(state, _STORE_FIELDS, "peer trust store state")
    if value["schema"] != PEER_TRUST_STORE_STATE_SCHEMA:
        raise PeerTrustError("peer trust store state schema is invalid")
    if not isinstance(value["registry"], Mapping):
        raise PeerTrustError("peer trust store registry snapshot is malformed")
    if not isinstance(value["sequence_high_water"], Mapping):
        raise PeerTrustError("peer sequence high-water map is malformed")
    if not isinstance(value["latest_admissions"], Mapping):
        raise PeerTrustError("peer latest-admissions map is malformed")
    return dict(value)


@dataclass(frozen=True, slots=True)
class SequencedSignedContribution:
    """A contribution signed by a peer key and bound to one monotonic sequence."""

    contribution: StructuralContribution
    peer_id: str
    key_generation: int
    sequence: int
    nonce: str
    public_key_hex: str
    signature_hex: str
    signing_digest: str = ""

    SCHEMA = SEQUENCED_SIGNED_CONTRIBUTION_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.contribution, StructuralContribution) or not self.contribution.verify():
            raise PeerTrustError("sequenced envelope must contain a valid StructuralContribution")
        peer_id = _text(self.peer_id, "peer_id")
        if peer_id != self.contribution.peer.peer_id:
            raise PeerTrustError("sequenced signer peer_id must match the contribution peer identity")
        _integer(self.key_generation, "key_generation", minimum=1)
        _integer(self.sequence, "sequence", minimum=1)
        if type(self.nonce) is not str or _HEX64.fullmatch(self.nonce) is None:
            raise PeerTrustError("nonce must be 32-byte lowercase hexadecimal")
        _public_key(self.public_key_hex)
        _signature(self.signature_hex)
        expected = canonical_digest(self.SCHEMA, self.signing_payload())
        if self.signing_digest:
            _digest(self.signing_digest, "signing_digest")
            if self.signing_digest != expected:
                raise PeerTrustError("sequenced signing digest does not match its content")
        else:
            object.__setattr__(self, "signing_digest", expected)

    def signing_payload(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "peer_id": self.peer_id,
            "key_generation": self.key_generation,
            "sequence": self.sequence,
            "nonce": self.nonce,
            "public_key_hex": self.public_key_hex,
            "contribution_digest": self.contribution.contribution_digest,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.signing_payload(),
            "signature_scheme": SIGNATURE_SCHEME,
            "signing_digest": self.signing_digest,
            "signature_hex": self.signature_hex,
            "contribution": self.contribution.to_dict(),
        }

    def to_json(self) -> str:
        encoded = canonical_bytes(self.to_dict())
        if len(encoded) > MAX_STATE_BYTES:
            raise PeerTrustError(f"sequenced signed contribution exceeds {MAX_STATE_BYTES} bytes")
        return encoded.decode("utf-8")

    @classmethod
    def create(
        cls,
        contribution: StructuralContribution,
        *,
        signer: PeerSigningKey,
        sequence: int,
        key_generation: int = 1,
        nonce: str | None = None,
    ) -> "SequencedSignedContribution":
        if not isinstance(signer, PeerSigningKey):
            raise PeerTrustError("signer must be a PeerSigningKey")
        if not isinstance(contribution, StructuralContribution) or not contribution.verify():
            raise PeerTrustError("contribution must be a valid StructuralContribution")
        _integer(sequence, "sequence", minimum=1)
        _integer(key_generation, "key_generation", minimum=1)
        generated_nonce = os.urandom(32).hex() if nonce is None else nonce
        body = {
            "schema": cls.SCHEMA,
            "peer_id": contribution.peer.peer_id,
            "key_generation": key_generation,
            "sequence": sequence,
            "nonce": generated_nonce,
            "public_key_hex": signer.public_key_hex,
            "contribution_digest": contribution.contribution_digest,
        }
        signing_digest = canonical_digest(cls.SCHEMA, body)
        signature = signer.sign_message(_message(SEQUENCED_CONTRIBUTION_SIGNATURE_DOMAIN, signing_digest))
        return cls(
            contribution=contribution,
            peer_id=contribution.peer.peer_id,
            key_generation=key_generation,
            sequence=sequence,
            nonce=generated_nonce,
            public_key_hex=signer.public_key_hex,
            signature_hex=signature,
            signing_digest=signing_digest,
        )

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "SequencedSignedContribution":
        value = _exact(document, _SEQUENCED_FIELDS, "sequenced signed contribution")
        if value["schema"] != cls.SCHEMA or value["signature_scheme"] != SIGNATURE_SCHEME:
            raise PeerTrustError("unsupported sequenced signed contribution schema or signature scheme")
        return cls(
            contribution=StructuralContribution.from_dict(value["contribution"]),
            peer_id=value["peer_id"],
            key_generation=value["key_generation"],
            sequence=value["sequence"],
            nonce=value["nonce"],
            public_key_hex=value["public_key_hex"],
            signature_hex=value["signature_hex"],
            signing_digest=value["signing_digest"],
        )

    @classmethod
    def from_json(cls, document: str | bytes) -> "SequencedSignedContribution":
        value = _parse_object(document, maximum_bytes=MAX_STATE_BYTES, name="sequenced signed contribution")
        return cls.from_dict(value)

    def verify(self, anchor: PeerTrustAnchor) -> bool:
        if not isinstance(anchor, PeerTrustAnchor):
            raise PeerTrustError("anchor must be a PeerTrustAnchor")
        if (
            anchor.peer_id != self.peer_id
            or anchor.public_key_hex != self.public_key_hex
            or anchor.key_generation != self.key_generation
        ):
            return False
        if self.signing_digest != canonical_digest(self.SCHEMA, self.signing_payload()):
            return False
        return _verify_ed25519(
            self.public_key_hex,
            _message(SEQUENCED_CONTRIBUTION_SIGNATURE_DOMAIN, self.signing_digest),
            self.signature_hex,
        )


@dataclass(frozen=True, slots=True)
class PeerAdmissionReceipt:
    peer_id: str
    key_generation: int
    sequence: int
    contribution_digest: str
    registry_digest: str
    memory_revision: int
    admission_digest: str

    SCHEMA = PEER_ADMISSION_RECEIPT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "peer_id": self.peer_id,
            "key_generation": self.key_generation,
            "sequence": self.sequence,
            "contribution_digest": self.contribution_digest,
            "registry_digest": self.registry_digest,
            "memory_revision": self.memory_revision,
            "admission_digest": self.admission_digest,
        }


@dataclass(frozen=True, slots=True)
class PeerAdmission:
    contribution: StructuralContribution
    receipt: PeerAdmissionReceipt


class PeerTrustStore:
    """Registry and monotonic sequence admission over caller-owned persistent memory.

    All installs and sequence admissions use one memory key and compare-and-swap.
    This makes a registry transition or sequence high-water update an atomic
    journal revision. The memory journal detects malformed, stale and forked
    revisions; restoring an entire older memory root still needs an external
    rollback anchor or quorum and is not claimed to be prevented here.
    """

    def __init__(
        self,
        memory: PersistentStructuralMemory,
        key: str,
        *,
        trusted_authority_id: str,
        trusted_authority_public_key_hex: str,
    ) -> None:
        if not isinstance(memory, PersistentStructuralMemory):
            raise PeerTrustError("memory must be a PersistentStructuralMemory authority")
        self.memory = memory
        self.key = _text(key, "memory key")
        if "\x00" in self.key:
            raise PeerTrustError("memory key must not contain NUL")
        self.trusted_authority_id = _text(trusted_authority_id, "trusted_authority_id")
        self.trusted_authority_public_key_hex = _public_key(
            trusted_authority_public_key_hex, "trusted_authority_public_key_hex"
        )

    def _load(self, *, enforce_expiry: bool = True, now_epoch_ms: int | None = None) -> tuple[dict[str, Any] | None, int]:
        history = self.memory.history(self.key)
        if not history:
            return None, 0
        state = _store_state(self.memory.get(self.key))
        registry = verify_signed_peer_trust_registry(
            state["registry"],
            trusted_authority_id=self.trusted_authority_id,
            trusted_authority_public_key_hex=self.trusted_authority_public_key_hex,
            enforce_expiry=enforce_expiry,
            now_epoch_ms=now_epoch_ms,
        )
        peer_ids = {peer["peer_id"] for peer in registry["peers"]}
        high_water = state["sequence_high_water"]
        admissions = state["latest_admissions"]
        if set(high_water) != peer_ids or not set(admissions).issubset(peer_ids):
            raise PeerTrustError("persisted peer sequence state does not match the registry membership")
        for peer_id, value in high_water.items():
            sequence = _integer(value, f"sequence_high_water[{peer_id!r}]")
            record = next(peer for peer in registry["peers"] if peer["peer_id"] == peer_id)
            if sequence < record["last_sequence"]:
                raise PeerTrustError("persisted sequence high-water is behind the signed registry")
        for peer_id, admission in admissions.items():
            entry = _exact(admission, {"sequence", "contribution_digest", "admission_digest"}, "latest admission")
            admitted_sequence = _integer(entry["sequence"], "latest admission sequence", minimum=1)
            _digest(entry["contribution_digest"], "latest admission contribution_digest")
            _digest(entry["admission_digest"], "latest admission admission_digest")
            if admitted_sequence > high_water[peer_id]:
                raise PeerTrustError("latest admission record exceeds peer sequence high-water")
        return state, history[-1].revision

    def install_registry(
        self,
        registry: Mapping[str, Any] | str | bytes,
        *,
        now_epoch_ms: int | None = None,
    ) -> dict[str, Any]:
        """Install exactly the next signed registry version using a memory CAS."""
        candidate = verify_signed_peer_trust_registry(
            registry,
            trusted_authority_id=self.trusted_authority_id,
            trusted_authority_public_key_hex=self.trusted_authority_public_key_hex,
            now_epoch_ms=now_epoch_ms,
        )
        previous_state, revision = self._load(enforce_expiry=False, now_epoch_ms=now_epoch_ms)
        incoming_peers = {peer["peer_id"]: peer for peer in candidate["peers"]}
        if previous_state is None:
            if candidate["version"] != 1 or candidate["previous_registry_digest"] is not None:
                raise PeerTrustError("first installed trust registry must be version 1")
            if any(peer["status"] != "active" for peer in candidate["peers"]):
                raise PeerTrustError("initial trust registry peers must all be active")
            high_water = {peer["peer_id"]: peer["last_sequence"] for peer in candidate["peers"]}
            admissions: dict[str, Any] = {}
        else:
            previous = verify_signed_peer_trust_registry(
                previous_state["registry"],
                trusted_authority_id=self.trusted_authority_id,
                trusted_authority_public_key_hex=self.trusted_authority_public_key_hex,
                enforce_expiry=False,
                now_epoch_ms=now_epoch_ms,
            )
            if candidate["registry_id"] != previous["registry_id"]:
                raise PeerTrustError("trust registry ID cannot change within an installed lineage")
            if candidate["version"] != previous["version"] + 1:
                raise PeerTrustError("trust registry version is stale, skipped, or forked")
            if candidate["previous_registry_digest"] != previous["registry_digest"]:
                raise PeerTrustError("trust registry predecessor is stale or forked")
            if (
                candidate["authority_id"] != previous["authority_id"]
                or candidate["authority_public_key_hex"] != previous["authority_public_key_hex"]
            ):
                raise PeerTrustError("registry authority cannot rotate inside the same registry lineage")
            if candidate["issued_at_epoch_ms"] <= previous["issued_at_epoch_ms"]:
                raise PeerTrustError("trust registry issue time must increase")
            old_peers = {peer["peer_id"]: peer for peer in previous["peers"]}
            for peer_id, old_peer in old_peers.items():
                new_peer = incoming_peers.get(peer_id)
                if new_peer is None:
                    raise PeerTrustError("a peer must be explicitly revoked, not removed")
                known_sequence = max(
                    previous_state["sequence_high_water"].get(peer_id, 0),
                    old_peer["last_sequence"],
                )
                _peer_state_continues(old_peer, new_peer, minimum_last_sequence=known_sequence)
                if (
                    old_peer["status"] == "active"
                    and new_peer["status"] == "revoked"
                    and new_peer["revoked_at_epoch_ms"] < previous["issued_at_epoch_ms"]
                ):
                    raise PeerTrustError("peer revocation predates the preceding registry version")
            for peer_id, new_peer in incoming_peers.items():
                if peer_id not in old_peers and (
                    new_peer["generation"] != 1
                    or new_peer["transition_chain"]
                    or new_peer["status"] != "active"
                    or new_peer["last_sequence"] != 0
                ):
                    raise PeerTrustError("new peers must begin at active generation 1 and sequence 0")
            high_water = dict(previous_state["sequence_high_water"])
            for peer_id, new_peer in incoming_peers.items():
                old_peer = old_peers.get(peer_id)
                observed = new_peer["last_sequence"]
                if old_peer is not None and len(new_peer["transition_chain"]) > len(old_peer["transition_chain"]):
                    observed = max(
                        observed,
                        new_peer["transition_chain"][-1]["last_sequence_old_key"],
                    )
                high_water[peer_id] = max(high_water.get(peer_id, 0), observed)
            admissions = copy.deepcopy(previous_state["latest_admissions"])
        next_state = {
            "schema": PEER_TRUST_STORE_STATE_SCHEMA,
            "registry": candidate,
            "sequence_high_water": high_water,
            "latest_admissions": admissions,
        }
        try:
            self.memory.put(self.key, next_state, expected_revision=revision)
        except MemoryConflict as exc:
            raise PeerTrustConflict("trust store changed during registry installation; reload and retry") from exc
        return candidate

    def current_registry(self, *, now_epoch_ms: int | None = None) -> dict[str, Any]:
        state, _ = self._load(enforce_expiry=True, now_epoch_ms=now_epoch_ms)
        if state is None:
            raise PeerTrustError("no peer trust registry is installed")
        return dict(state["registry"])

    def sequence_high_water(self, peer_id: str, *, now_epoch_ms: int | None = None) -> int:
        state, _ = self._load(enforce_expiry=True, now_epoch_ms=now_epoch_ms)
        if state is None:
            raise PeerTrustError("no peer trust registry is installed")
        _text(peer_id, "peer_id")
        if peer_id not in state["sequence_high_water"]:
            raise PeerTrustError("peer is not present in the active registry")
        return state["sequence_high_water"][peer_id]

    def peer_record(self, peer_id: str, *, now_epoch_ms: int | None = None) -> dict[str, Any]:
        registry = self.current_registry(now_epoch_ms=now_epoch_ms)
        _text(peer_id, "peer_id")
        for peer in registry["peers"]:
            if peer["peer_id"] == peer_id:
                return dict(peer)
        raise PeerTrustError("peer is not present in the active registry")

    def admit_signed_contribution(
        self,
        signed: SequencedSignedContribution | str | bytes,
        *,
        now_epoch_ms: int | None = None,
    ) -> PeerAdmission:
        """Authenticate, authorize, sequence-check, then atomically commit admission."""
        envelope = (
            signed
            if isinstance(signed, SequencedSignedContribution)
            else SequencedSignedContribution.from_json(signed)
        )
        # Enforce the wire-size bound regardless of whether the caller supplied
        # JSON bytes or an already-parsed in-process value.
        envelope.to_json()
        state, revision = self._load(enforce_expiry=True, now_epoch_ms=now_epoch_ms)
        if state is None:
            raise PeerTrustError("no peer trust registry is installed")
        registry = state["registry"]
        peer = next((item for item in registry["peers"] if item["peer_id"] == envelope.peer_id), None)
        if peer is None:
            raise PeerTrustError("submission peer is unknown to the installed trust registry")
        if peer["status"] != "active":
            raise PeerTrustError("submission peer identity is revoked")
        if "structural.contribution.submit" not in peer["grants"]:
            raise PeerTrustError("submission peer lacks structural.contribution.submit authority")
        anchor = PeerTrustAnchor(
            peer_id=peer["peer_id"],
            public_key_hex=peer["public_key_hex"],
            key_generation=peer["generation"],
        )
        if not envelope.verify(anchor):
            raise PeerTrustError("sequenced contribution signature does not match the active peer key")
        floor = peer["sequence_floor"]
        high_water = state["sequence_high_water"][peer["peer_id"]]
        if envelope.sequence < floor:
            raise PeerTrustError("submission sequence is below the active key's sequence floor")
        if envelope.sequence <= high_water:
            raise PeerTrustError("submission sequence is stale or replayed")
        contribution_digest = envelope.contribution.contribution_digest
        admission_body = {
            "schema": PEER_ADMISSION_RECEIPT_SCHEMA,
            "peer_id": peer["peer_id"],
            "key_generation": envelope.key_generation,
            "sequence": envelope.sequence,
            "contribution_digest": contribution_digest,
            "registry_digest": registry["registry_digest"],
            "previous_sequence_high_water": high_water,
        }
        admission_digest = canonical_digest(PEER_ADMISSION_RECEIPT_SCHEMA, admission_body)
        high_water_map = dict(state["sequence_high_water"])
        high_water_map[peer["peer_id"]] = envelope.sequence
        latest_admissions = copy.deepcopy(state["latest_admissions"])
        latest_admissions[peer["peer_id"]] = {
            "sequence": envelope.sequence,
            "contribution_digest": contribution_digest,
            "admission_digest": admission_digest,
        }
        next_state = {
            **state,
            "sequence_high_water": high_water_map,
            "latest_admissions": latest_admissions,
        }
        try:
            revision_record = self.memory.put(self.key, next_state, expected_revision=revision)
        except MemoryConflict as exc:
            raise PeerTrustConflict("concurrent peer admission changed the sequence head; reload and retry") from exc
        receipt = PeerAdmissionReceipt(
            peer_id=peer["peer_id"],
            key_generation=envelope.key_generation,
            sequence=envelope.sequence,
            contribution_digest=contribution_digest,
            registry_digest=registry["registry_digest"],
            memory_revision=revision_record.revision,
            admission_digest=admission_digest,
        )
        return PeerAdmission(contribution=envelope.contribution, receipt=receipt)


def inspect_peer_registry(
    registry_json: str | bytes,
    *,
    trusted_authority_id: str,
    trusted_authority_public_key_hex: str,
    now_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Stateless MCP preflight: verify registry signature and return the peer projection."""
    registry = verify_signed_peer_trust_registry(
        registry_json,
        trusted_authority_id=trusted_authority_id,
        trusted_authority_public_key_hex=trusted_authority_public_key_hex,
        now_epoch_ms=now_epoch_ms,
    )
    return {
        "schema": "structural-vision.peer-registry-inspection.v1",
        "verified": True,
        "registry_id": registry["registry_id"],
        "version": registry["version"],
        "registry_digest": registry["registry_digest"],
        "expires_at_epoch_ms": registry["expires_at_epoch_ms"],
        "peers": [
            {
                "peer_id": peer["peer_id"],
                "generation": peer["generation"],
                "public_key_hex": peer["public_key_hex"],
                "status": peer["status"],
                "grants": list(peer["grants"]),
                "sequence_floor": peer["sequence_floor"],
                "last_sequence_in_registry": peer["last_sequence"],
            }
            for peer in registry["peers"]
        ],
        "trust_boundary": (
            "This stateless check verifies an authority-signed registry against an external root. "
            "It does not install the registry or maintain a replay ledger."
        ),
    }


def check_sequenced_contribution(
    signed_contribution_json: str,
    registry_json: str,
    *,
    trusted_authority_id: str,
    trusted_authority_public_key_hex: str,
    now_epoch_ms: int | None = None,
) -> dict[str, Any]:
    """Stateless MCP preflight; persistent anti-replay admission remains a store operation."""
    envelope = SequencedSignedContribution.from_json(signed_contribution_json)
    registry = verify_signed_peer_trust_registry(
        registry_json,
        trusted_authority_id=trusted_authority_id,
        trusted_authority_public_key_hex=trusted_authority_public_key_hex,
        now_epoch_ms=now_epoch_ms,
    )
    peer = next((item for item in registry["peers"] if item["peer_id"] == envelope.peer_id), None)
    if peer is None or peer["status"] != "active":
        raise PeerTrustError("sequenced contribution peer is unknown or revoked")
    if "structural.contribution.submit" not in peer["grants"]:
        raise PeerTrustError("sequenced contribution peer lacks submit authority")
    anchor = PeerTrustAnchor(peer["peer_id"], peer["public_key_hex"], peer["generation"])
    if not envelope.verify(anchor):
        raise PeerTrustError("sequenced contribution signature does not match the registry key")
    if envelope.sequence < peer["sequence_floor"]:
        raise PeerTrustError("sequenced contribution is below the active key sequence floor")
    if envelope.sequence <= peer["last_sequence"]:
        raise PeerTrustError("sequenced contribution is stale relative to the signed registry high-water")
    return {
        "schema": "structural-vision.sequenced-contribution-preflight.v1",
        "signature_valid": True,
        "registry_policy_authorized": True,
        "peer_id": peer["peer_id"],
        "key_generation": envelope.key_generation,
        "sequence": envelope.sequence,
        "sequence_floor": peer["sequence_floor"],
        "registry_sequence_high_water": peer["last_sequence"],
        "live_sequence_high_water_checked": False,
        "contribution_digest": envelope.contribution.contribution_digest,
        "persistent_replay_admission": "not_performed",
        "admitted": False,
        "trust_boundary": (
            "The signature and signed registry policy were checked. Only PeerTrustStore, "
            "backed by PersistentStructuralMemory, can atomically consume the sequence and admit it. "
            "This stateless preflight does not inspect the current persisted sequence high-water."
        ),
    }


__all__ = [
    "DEFAULT_REGISTRY_LIFETIME_MS",
    "MAX_REGISTRY_BYTES",
    "MAX_REGISTRY_PEERS",
    "PEER_ADMISSION_RECEIPT_SCHEMA",
    "PEER_KEY_TRANSITION_SCHEMA",
    "PEER_TRUST_REGISTRY_SCHEMA",
    "PEER_TRUST_STORE_STATE_SCHEMA",
    "SEQUENCED_SIGNED_CONTRIBUTION_SCHEMA",
    "PeerAdmission",
    "PeerAdmissionReceipt",
    "PeerTrustConflict",
    "PeerTrustError",
    "PeerTrustStore",
    "SequencedSignedContribution",
    "build_peer_trust_record",
    "build_signed_peer_key_transition",
    "build_signed_peer_trust_registry",
    "check_sequenced_contribution",
    "inspect_peer_registry",
    "verify_peer_key_transition",
    "verify_signed_peer_trust_registry",
]

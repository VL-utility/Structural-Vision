"""Canonical, immutable JSON values for versioned Structural Vision contracts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any


class ContractError(ValueError):
    """A contract payload is malformed or outside its declared schema."""


def _freeze_json(value: Any, path: str = "$") -> Any:
    """Validate a JSON value and recursively freeze its mappings and sequences."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ContractError(f"{path} must contain finite numbers")
        return value
    if isinstance(value, Mapping):
        items: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str or not key:
                raise ContractError(f"{path} mapping keys must be non-empty strings")
            items[key] = _freeze_json(item, f"{path}.{key}")
        return MappingProxyType(dict(sorted(items.items())))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, f"{path}[{index}]") for index, item in enumerate(value))
    raise ContractError(f"{path} contains unsupported value type {type(value).__name__}")


def thaw_json(value: Any) -> Any:
    """Return a detached JSON-compatible value from an immutable contract value."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value


def canonical_bytes(value: Any) -> bytes:
    """Serialize JSON values with sorted keys, compact separators, and UTF-8."""
    frozen = _freeze_json(value)
    return json.dumps(
        thaw_json(frozen),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_digest(domain: str, value: Any) -> str:
    """Compute a domain-separated SHA-256 digest of a canonical JSON value."""
    if type(domain) is not str or not domain.strip():
        raise ContractError("digest domain must be a non-empty string")
    return hashlib.sha256(domain.encode("utf-8") + b"\x00" + canonical_bytes(value)).hexdigest()


def require_text(value: str, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ContractError(f"{name} must be a non-empty string")
    return value


def require_digest(value: str, name: str = "digest") -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{name} must be a lowercase SHA-256 hexadecimal digest")
    return value


def freeze_mapping(value: Mapping[str, Any] | None, name: str) -> Mapping[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ContractError(f"{name} must be a mapping")
    frozen = _freeze_json(value, name)
    assert isinstance(frozen, Mapping)
    return frozen

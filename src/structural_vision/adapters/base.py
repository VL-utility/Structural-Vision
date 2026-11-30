"""Shared adapter helpers."""

from __future__ import annotations

import hashlib

from ..models import Provenance


def source_fingerprint(source: str, payload: bytes) -> str:
    digest = hashlib.sha256()
    digest.update(source.encode("utf-8", errors="replace"))
    digest.update(b"\0")
    digest.update(payload)
    return digest.hexdigest()[:24]


def provenance(
    source: str,
    locator: str | None = None,
    byte_start: int | None = None,
    byte_end: int | None = None,
) -> Provenance:
    return Provenance(
        source=source,
        locator=locator,
        byte_start=byte_start,
        byte_end=byte_end,
    )


def decode_text(payload: bytes) -> str:
    """Decode text predictably; adapters may later add declared-charset handling."""
    return payload.decode("utf-8-sig", errors="replace")

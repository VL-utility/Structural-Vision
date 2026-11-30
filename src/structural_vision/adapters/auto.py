"""Explicit and best-effort input format selection."""

from __future__ import annotations

import json
from pathlib import Path

from ..models import Observation
from .base import decode_text
from .bytes import BytesAdapter
from .html import HTMLAdapter
from .image import ImageAdapter
from .json_data import JSONAdapter
from .table import TableAdapter
from .text import TextAdapter


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"}


def observe_payload(
    payload: bytes,
    source: str = "memory",
    modality: str = "auto",
) -> Observation:
    """Observe bytes using an explicit adapter or conservative format detection.

    Adapter selection operates on caller-supplied bytes, a modality hint, and source metadata.
    """
    selected = modality.lower()
    suffix = Path(source).suffix.lower()

    if selected == "auto":
        if suffix in _IMAGE_SUFFIXES or payload.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF8")):
            selected = "image"
        elif suffix in {".csv", ".tsv"}:
            selected = "table"
        elif suffix == ".json":
            selected = "json"
        elif suffix in {".html", ".htm", ".xhtml"}:
            selected = "html"
        elif suffix in {".txt", ".md", ".rst", ".log"}:
            selected = "text"
        elif payload.startswith(b"%PDF-"):
            selected = "bytes"
        else:
            decoded = decode_text(payload)
            stripped = decoded.lstrip()
            if stripped.startswith(("<!doctype html", "<html", "<head", "<body")):
                selected = "html"
            elif stripped.startswith(("{", "[")):
                try:
                    json.loads(decoded)
                    selected = "json"
                except json.JSONDecodeError:
                    selected = "text" if _looks_textual(payload) else "bytes"
            else:
                selected = "text" if _looks_textual(payload) else "bytes"

    if selected == "bytes":
        return BytesAdapter().observe(payload, source=source)
    if selected == "text":
        return TextAdapter().observe(decode_text(payload), source=source)
    if selected == "html":
        return HTMLAdapter().observe(payload, source=source)
    if selected == "table":
        return TableAdapter().observe(decode_text(payload), source=source)
    if selected == "json":
        return JSONAdapter().observe(decode_text(payload), source=source)
    if selected == "image":
        return ImageAdapter().observe(payload, source=source)
    raise ValueError(
        f"unsupported modality {modality!r}; choose auto, bytes, text, html, table, json, or image"
    )


def _looks_textual(payload: bytes) -> bool:
    if not payload:
        return True
    sample = payload[:8192]
    printable = sum(
        byte in (9, 10, 13) or 32 <= byte <= 126 or byte >= 128
        for byte in sample
    )
    return printable / len(sample) >= 0.88

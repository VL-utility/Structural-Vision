"""Finite byte Grounds and declared structural lenses.

The data domain is the finite product (Z/256Z)^n. A lens introduces a
schema-specific interpretation while retaining the exact source identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import ipaddress
import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Sequence

from .contracts import (
    ContractError,
    LensSpec,
    RepresentationRef,
    SourceRef,
    SourceScope,
    canonical_digest,
)
from .models import Observation
from .adapters.bytes import BytesAdapter

MAX_WINDOW = 65_536
MAX_JSON_DEPTH = 32
MAX_INTEGER_DIGITS = 4_096
SUPPORTED_LENSES = (
    "opaque",
    "uint-be",
    "uint-le",
    "utf8",
    "json",
    "ipv4-datagram",
)


class DataGroundRefused(ValueError):
    """A byte window or requested lens is outside its declared domain."""


def _freeze_value(value: Any, depth: int = 0) -> Any:
    if depth > MAX_JSON_DEPTH + 2:
        raise DataGroundRefused("interpreted value exceeds structural depth budget")
    if value is None or type(value) in (str, bool, int, Fraction):
        return value
    if type(value) is float:
        raise DataGroundRefused("binary floating-point values are not admitted")
    if isinstance(value, Mapping):
        return MappingProxyType({
            key: _freeze_value(item, depth + 1)
            for key, item in sorted(value.items())
        })
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item, depth + 1) for item in value)
    raise DataGroundRefused(f"unsupported interpreted value type {type(value).__name__}")


def _value_json(value: Any) -> Any:
    if isinstance(value, Fraction):
        return {
            "type": "rational",
            "numerator": str(value.numerator),
            "denominator": str(value.denominator),
        }
    if isinstance(value, Mapping):
        return {key: _value_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_value_json(item) for item in value]
    return value


def _q_tree(value: Any, depth: int = 0) -> Any:
    if depth > MAX_JSON_DEPTH:
        raise DataGroundRefused(f"JSON nesting depth exceeds {MAX_JSON_DEPTH}")
    if value is None or type(value) is bool:
        return {"type": "literal", "value": value}
    if isinstance(value, Fraction):
        return {
            "type": "rational",
            "numerator": str(value.numerator),
            "denominator": str(value.denominator),
        }
    if type(value) is str:
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise DataGroundRefused("JSON string contains an unpaired surrogate") from exc
        return {"type": "string", "value": value}
    if type(value) is list or isinstance(value, tuple):
        return {"type": "sequence", "items": [_q_tree(item, depth + 1) for item in value]}
    if isinstance(value, Mapping):
        entries = []
        for key in sorted(value):
            try:
                key.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise DataGroundRefused("JSON key contains an unpaired surrogate") from exc
            entries.append([key, _q_tree(value[key], depth + 1)])
        return {"type": "map", "entries": entries}
    raise DataGroundRefused(f"unsupported JSON value type {type(value).__name__}")


def _parse_json(raw: bytes) -> tuple[Any, dict[str, Any]]:
    if not raw:
        raise DataGroundRefused("empty byte window is not valid JSON")
    if raw.startswith(b"\xef\xbb\xbf"):
        raise DataGroundRefused("UTF-8 BOM is not admitted by the JSON lens")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise DataGroundRefused("JSON lens requires valid UTF-8") from exc

    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise DataGroundRefused(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def parse_integer(token: str) -> Fraction:
        if len(token.lstrip("-")) > MAX_INTEGER_DIGITS:
            raise DataGroundRefused("JSON integer exceeds digit budget")
        return Fraction(int(token, 10), 1)

    def parse_decimal(token: str) -> Fraction:
        try:
            decimal = Decimal(token)
        except InvalidOperation as exc:
            raise DataGroundRefused("invalid JSON decimal") from exc
        if not decimal.is_finite():
            raise DataGroundRefused("non-finite JSON number is not admitted")
        if len(token) > MAX_INTEGER_DIGITS:
            raise DataGroundRefused("JSON decimal exceeds digit budget")
        if abs(decimal.as_tuple().exponent) > 1_024:
            raise DataGroundRefused("JSON decimal exponent exceeds rational expansion budget")
        return Fraction(decimal)

    def reject_constant(token: str) -> Any:
        raise DataGroundRefused(f"non-finite JSON constant {token!r} is not admitted")

    try:
        value = json.loads(
            text,
            object_pairs_hook=unique_pairs,
            parse_int=parse_integer,
            parse_float=parse_decimal,
            parse_constant=reject_constant,
        )
    except DataGroundRefused:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError, TypeError) as exc:
        raise DataGroundRefused("malformed JSON") from exc

    summary = _q_tree(value)
    return _freeze_value(value), summary


def _ones_complement_checksum16(header: bytes) -> int:
    if len(header) % 2:
        header += b"\x00"
    total = 0
    for offset in range(0, len(header), 2):
        total += int.from_bytes(header[offset:offset + 2], "big")
        total = (total & 0xFFFF) + (total >> 16)
    total = (total & 0xFFFF) + (total >> 16)
    return total & 0xFFFF


def build_ipv4_datagram(
    payload: bytes,
    *,
    source: str = "127.0.0.1",
    destination: str = "127.0.0.1",
    protocol: int = 17,
    ttl: int = 64,
    identification: int = 0x1234,
) -> bytes:
    """Construct a minimal IPv4 datagram for tests and fixtures."""
    if type(payload) is not bytes:
        raise DataGroundRefused("IPv4 payload must be immutable bytes")
    source_bytes = ipaddress.IPv4Address(source).packed
    destination_bytes = ipaddress.IPv4Address(destination).packed
    total_length = 20 + len(payload)
    if total_length > 65_535:
        raise DataGroundRefused("IPv4 datagram exceeds protocol length")
    for value, name in ((protocol, "protocol"), (ttl, "ttl"), (identification, "identification")):
        maximum = 0xFFFF if name == "identification" else 0xFF
        if type(value) is not int or not 0 <= value <= maximum:
            raise DataGroundRefused(f"IPv4 {name} is outside its encoded range")
    header = (
        b"\x45\x00"
        + total_length.to_bytes(2, "big")
        + identification.to_bytes(2, "big")
        + b"\x40\x00"
        + bytes((ttl, protocol, 0, 0))
        + source_bytes
        + destination_bytes
    )
    checksum = (~_ones_complement_checksum16(header)) & 0xFFFF
    header = header[:10] + checksum.to_bytes(2, "big") + header[12:]
    return header + payload


def _interpret_ipv4(raw: bytes) -> tuple[dict[str, Any], dict[str, Any]]:
    if len(raw) < 20:
        raise DataGroundRefused("IPv4 datagram requires at least 20 bytes")
    version = raw[0] >> 4
    header_length = (raw[0] & 0x0F) * 4
    if version != 4 or header_length < 20 or header_length > len(raw):
        raise DataGroundRefused("IPv4 version or header length is invalid")
    total_length = int.from_bytes(raw[2:4], "big")
    if total_length != len(raw):
        raise DataGroundRefused("IPv4 total length differs from observed window length")
    if _ones_complement_checksum16(raw[:header_length]) != 0xFFFF:
        raise DataGroundRefused("IPv4 header checksum is invalid")
    source = str(ipaddress.IPv4Address(raw[12:16]))
    destination = str(ipaddress.IPv4Address(raw[16:20]))
    value = {
        "version": version,
        "header_bytes": header_length,
        "total_bytes": total_length,
        "source": source,
        "destination": destination,
        "ttl": raw[8],
        "protocol": raw[9],
        "identification": int.from_bytes(raw[4:6], "big"),
        "fragment_word": int.from_bytes(raw[6:8], "big"),
        "options_hex": raw[20:header_length].hex(),
        "payload_length": total_length - header_length,
        "payload_sha256": hashlib.sha256(raw[header_length:]).hexdigest(),
    }
    return value, {**value, "header_sha256": hashlib.sha256(raw[:header_length]).hexdigest()}


@dataclass(frozen=True, slots=True)
class DataLens:
    """A bounded selection and interpretation over a DataGround byte window."""

    kind: str
    offset: int = 0
    length: int | None = None

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind not in SUPPORTED_LENSES:
            raise DataGroundRefused(f"unsupported lens {self.kind!r}")
        if type(self.offset) is not int or self.offset < 0:
            raise DataGroundRefused("lens offset must be a non-negative integer")
        if self.length is not None and (type(self.length) is not int or self.length < 0):
            raise DataGroundRefused("lens length must be a non-negative integer or None")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "offset": self.offset, "length": self.length}


@dataclass(frozen=True, slots=True)
class LensView:
    """One interpretation result tied to source and lens identities."""

    lens: DataLens
    source: SourceRef
    representation: RepresentationRef
    contract: LensSpec
    value: Any
    summary: Mapping[str, Any]
    invertible: bool
    roundtrip_verified: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _freeze_value(self.value))
        object.__setattr__(self, "summary", _freeze_value(self.summary))

    @property
    def digest(self) -> str:
        return canonical_digest(
            "structural-vision.lens-view.v1",
            {
                "source": self.source.to_dict(),
                "lens": self.lens.to_dict(),
                "representation": self.representation.to_dict(),
                "summary": _value_json(self.summary),
                "invertible": self.invertible,
                "roundtrip_verified": self.roundtrip_verified,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lens": self.lens.to_dict(),
            "source": self.source.to_dict(),
            "representation": self.representation.to_dict(),
            "contract": self.contract.to_dict(),
            "value": _value_json(self.value),
            "summary": _value_json(self.summary),
            "invertible": self.invertible,
            "roundtrip_verified": self.roundtrip_verified,
            "digest": self.digest,
        }


@dataclass(frozen=True, slots=True)
class DataGroundEnvelope:
    """All declared valid views of one observed byte window."""

    source: SourceRef
    byte_length: int
    candidate_views: Mapping[str, LensView]
    interpretation_selected: str | None
    envelope_digest: str

    SCHEMA = "structural-vision.data-ground-envelope.v1"

    def __post_init__(self) -> None:
        if not isinstance(self.source, SourceRef):
            raise DataGroundRefused("DataGroundEnvelope requires a SourceRef")
        if type(self.byte_length) is not int or self.byte_length < 0 or self.byte_length > MAX_WINDOW:
            raise DataGroundRefused("envelope byte_length is outside the finite window")
        views = dict(self.candidate_views)
        if any(name != view.lens.kind for name, view in views.items()):
            raise DataGroundRefused("candidate view keys must match their lens kind")
        if any(view.source.digest != self.source.digest for view in views.values()):
            raise DataGroundRefused("candidate views must share the envelope source identity")
        if self.interpretation_selected is not None and self.interpretation_selected not in views:
            raise DataGroundRefused("selected interpretation must be a candidate view")
        frozen_views = MappingProxyType(dict(sorted(views.items())))
        object.__setattr__(self, "candidate_views", frozen_views)
        expected = canonical_digest(
            self.SCHEMA,
            {
                "source": self.source.to_dict(),
                "byte_length": self.byte_length,
                "candidate_views": {name: view.digest for name, view in frozen_views.items()},
                "interpretation_selected": self.interpretation_selected,
            },
        )
        if self.envelope_digest != expected:
            raise DataGroundRefused("envelope_digest does not match its candidate views")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "source": self.source.to_dict(),
            "byte_length": self.byte_length,
            "candidate_views": {
                name: view.to_dict() for name, view in self.candidate_views.items()
            },
            "interpretation_selected": self.interpretation_selected,
            "envelope_digest": self.envelope_digest,
        }


@dataclass(frozen=True, slots=True)
class DataGround:
    """An immutable finite byte window with exact source identity."""

    data: bytes = field(repr=False)
    source: SourceRef

    SCHEMA = "structural-vision.data-ground.v1"

    def __post_init__(self) -> None:
        if type(self.data) is not bytes:
            raise DataGroundRefused("DataGround requires immutable bytes")
        if len(self.data) > MAX_WINDOW:
            raise DataGroundRefused(f"byte window exceeds {MAX_WINDOW} bytes")
        if not isinstance(self.source, SourceRef):
            raise DataGroundRefused("DataGround requires a SourceRef")
        observed_digest = hashlib.sha256(self.data).hexdigest()
        if observed_digest != self.source.content_digest:
            raise DataGroundRefused("SourceRef digest does not identify the supplied byte window")
        if self.source.scope in {SourceScope.VERIFIED_RANGE, SourceScope.OBSERVED_RANGE}:
            start = self.source.locator.get("byte_start")
            end = self.source.locator.get("byte_end")
            if end - start != len(self.data):
                raise DataGroundRefused("range locator length differs from the observed byte window")

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        source_id: str = "inline",
        revision: str = "1",
        scope: SourceScope = SourceScope.COMPLETE_INLINE_BYTES,
        locator: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> "DataGround":
        if type(data) is not bytes:
            raise DataGroundRefused("DataGround requires immutable bytes")
        source = SourceRef.from_bytes(
            data, source_id=source_id, revision=revision, scope=scope,
            locator=locator, provenance=provenance,
        )
        return cls(data, source)

    @property
    def digest(self) -> str:
        return canonical_digest(
            self.SCHEMA,
            {
                "source": self.source.to_dict(),
                "byte_length": len(self.data),
                "byte_digest": hashlib.sha256(self.data).hexdigest(),
            },
        )

    def to_observation(self, *, window_size: int = 512) -> Observation:
        """Create the existing Structural Vision byte observation with source binding."""
        if type(window_size) is not int or not 1 <= window_size <= MAX_WINDOW:
            raise DataGroundRefused(f"window_size must be between 1 and {MAX_WINDOW}")
        base = BytesAdapter(window_size=window_size, max_bytes=MAX_WINDOW).observe(
            self.data, source=self.source.source_id
        )
        metadata = dict(base.metadata)
        metadata.update({
            "source_ref": self.source.to_dict(),
            "source_ref_digest": self.source.digest,
            "data_ground_digest": self.digest,
            "source_scope": self.source.scope.value,
        })
        return Observation(
            source_id=self.source.digest,
            modality=base.modality,
            units=base.units,
            relationships=base.relationships,
            metadata=metadata,
        )

    def interpret(self, lens: DataLens) -> LensView:
        if not isinstance(lens, DataLens):
            raise DataGroundRefused("interpret requires a typed DataLens")
        if lens.offset > len(self.data):
            raise DataGroundRefused("lens offset exceeds observed byte window")
        end = len(self.data) if lens.length is None else lens.offset + lens.length
        if end > len(self.data):
            raise DataGroundRefused("lens range exceeds observed byte window")
        selected = self.data[lens.offset:end]
        invertible = True
        roundtrip = True

        if lens.kind == "opaque":
            value: Any = tuple(selected)
            summary = {"domain": "(Z/256Z)^n", "length": len(selected)}
        elif lens.kind in ("uint-be", "uint-le"):
            if not 1 <= len(selected) <= 16:
                raise DataGroundRefused(f"{lens.kind} requires 1..16 bytes")
            order = "big" if lens.kind == "uint-be" else "little"
            value = int.from_bytes(selected, order, signed=False)
            if value.to_bytes(len(selected), order, signed=False) != selected:
                raise DataGroundRefused("integer lens round-trip check failed")
            summary = {"domain": "Z", "value": str(value), "byte_width": len(selected), "endian": order}
        elif lens.kind == "utf8":
            try:
                value = selected.decode("utf-8", errors="strict")
                reconstructed = value.encode("utf-8", errors="strict")
            except UnicodeError as exc:
                raise DataGroundRefused("UTF-8 lens requires valid Unicode scalar encoding") from exc
            if reconstructed != selected:
                raise DataGroundRefused("UTF-8 lens round-trip check failed")
            summary = {"domain": "unicode-sequence", "text": value, "codepoints": len(value)}
        elif lens.kind == "json":
            value, summary = _parse_json(selected)
            invertible = False
            roundtrip = False
        elif lens.kind == "ipv4-datagram":
            value, summary = _interpret_ipv4(selected)
            invertible = False
            roundtrip = False
        else:
            raise DataGroundRefused(f"unsupported lens {lens.kind!r}")

        lens_spec = LensSpec(
            lens_id=f"data-ground:{lens.kind}",
            revision="1",
            source_schema="structural-vision.raw-bytes.v1",
            target_schema=f"structural-vision.view.{lens.kind}.v1",
            mapping={"kind": lens.kind, "offset": lens.offset, "length": lens.length},
            observation_contract={
                "equivalence": "exact-bytes" if roundtrip else "typed-observation",
                "invertible": invertible,
            },
            context={"source_ref_digest": self.source.digest},
            invertibility="exact" if invertible else "observational",
            evidence={"range_sha256": hashlib.sha256(selected).hexdigest(), "range_length": len(selected)},
        )
        representation = RepresentationRef.from_payload(
            f"data-ground:{lens.kind}", "1",
            {"source": self.source.to_dict(), "lens": lens.to_dict(), "summary": _value_json(summary)},
        )
        return LensView(
            lens=lens,
            source=self.source,
            representation=representation,
            contract=lens_spec,
            value=value,
            summary=summary,
            invertible=invertible,
            roundtrip_verified=roundtrip,
        )

    def candidate_views(self, lenses: Sequence[str] = SUPPORTED_LENSES) -> DataGroundEnvelope:
        if isinstance(lenses, (str, bytes)):
            raise DataGroundRefused("lenses must be a sequence of lens names")
        selected_lenses = tuple(lenses)
        if len(selected_lenses) != len(set(selected_lenses)):
            raise DataGroundRefused("candidate lens names must be unique")
        if any(type(name) is not str or name not in SUPPORTED_LENSES for name in selected_lenses):
            raise DataGroundRefused("candidate lens list contains an unsupported lens")
        views: dict[str, LensView] = {}
        for name in selected_lenses:
            try:
                view = self.interpret(DataLens(name))
            except (DataGroundRefused, ContractError):
                continue
            views[name] = view
        digest = canonical_digest(
            DataGroundEnvelope.SCHEMA,
            {
                "source": self.source.to_dict(),
                "byte_length": len(self.data),
                "candidate_views": {name: view.digest for name, view in sorted(views.items())},
                "interpretation_selected": None,
            },
        )
        return DataGroundEnvelope(
            source=self.source,
            byte_length=len(self.data),
            candidate_views=views,
            interpretation_selected=None,
            envelope_digest=digest,
        )

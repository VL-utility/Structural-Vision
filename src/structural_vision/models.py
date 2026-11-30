"""Shared, modality-neutral observation contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping


def _numeric_mapping(name: str, values: Mapping[str, float]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{name} keys must be non-empty strings")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{key!r}] must be finite")
        result[key] = number
    return result


@dataclass(frozen=True, slots=True)
class Provenance:
    """Trace from an observation unit back to its source."""

    source: str
    locator: str | None = None
    byte_start: int | None = None
    byte_end: int | None = None

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("provenance source must be non-empty")
        if self.byte_start is not None and self.byte_start < 0:
            raise ValueError("byte_start must be non-negative")
        if self.byte_end is not None and self.byte_end < 0:
            raise ValueError("byte_end must be non-negative")
        if (
            self.byte_start is not None
            and self.byte_end is not None
            and self.byte_end < self.byte_start
        ):
            raise ValueError("byte_end must be greater than or equal to byte_start")


@dataclass(frozen=True, slots=True)
class ObservationUnit:
    """An individually inspectable region or structural element."""

    id: str
    modality: str
    kind: str
    features: Mapping[str, float]
    position: Mapping[str, float] = field(default_factory=dict)
    provenance: Provenance = field(default_factory=lambda: Provenance("unknown"))
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("observation unit id must be non-empty")
        if not self.modality:
            raise ValueError("observation unit modality must be non-empty")
        if not self.kind:
            raise ValueError("observation unit kind must be non-empty")
        object.__setattr__(self, "features", _numeric_mapping("features", self.features))
        object.__setattr__(self, "position", _numeric_mapping("position", self.position))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class Relationship:
    """A directed, typed relationship between two observation units."""

    source_id: str
    target_id: str
    kind: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.source_id or not self.target_id:
            raise ValueError("relationship endpoints must be non-empty")
        if not self.kind:
            raise ValueError("relationship kind must be non-empty")
        if not math.isfinite(float(self.weight)) or self.weight <= 0:
            raise ValueError("relationship weight must be finite and positive")
        object.__setattr__(self, "weight", float(self.weight))


@dataclass(frozen=True, slots=True)
class Observation:
    """A source-level collection of units and explicit relationships."""

    source_id: str
    modality: str
    units: tuple[ObservationUnit, ...]
    relationships: tuple[Relationship, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_id:
            raise ValueError("source_id must be non-empty")
        if not self.modality:
            raise ValueError("observation modality must be non-empty")
        units = tuple(self.units)
        relationships = tuple(self.relationships)
        ids = [unit.id for unit in units]
        if len(ids) != len(set(ids)):
            raise ValueError("observation unit ids must be unique")
        known = set(ids)
        for relation in relationships:
            if relation.source_id not in known or relation.target_id not in known:
                raise ValueError(
                    "relationship endpoints must refer to units in this observation"
                )
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "relationships", relationships)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def unit_index(self) -> dict[str, ObservationUnit]:
        """Return a fresh id-to-unit index."""
        return {unit.id: unit for unit in self.units}

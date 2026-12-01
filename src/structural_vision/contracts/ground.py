"""Versioned computational Grounds, interpretation lenses, and resource costs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .canonical import (
    ContractError,
    canonical_digest,
    freeze_mapping,
    require_text,
    thaw_json,
)
from .identity import GroundRef


@dataclass(frozen=True, slots=True)
class ResourceVector:
    """Non-negative integer accounting across independent resource dimensions."""

    latency_ns: int = 0
    compute_ops: int = 0
    memory_bytes: int = 0
    bytes_read: int = 0
    communication_bytes: int = 0
    verification_ops: int = 0
    recovery_ops: int = 0

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ContractError(f"{name} must be a non-negative integer")

    def to_dict(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @property
    def digest(self) -> str:
        return canonical_digest("structural-vision.resource-vector.v1", self.to_dict())

    def within(self, ceiling: "ResourceVector") -> bool:
        """Return whether every measured dimension is within its corresponding ceiling."""
        if not isinstance(ceiling, ResourceVector):
            raise TypeError("ceiling must be a ResourceVector")
        return all(
            getattr(self, name) <= getattr(ceiling, name)
            for name in self.__dataclass_fields__
        )


@dataclass(frozen=True, slots=True)
class GroundSpec:
    """Versioned generative description of a state space and its observer contracts."""

    ground_id: str
    revision: str
    language: str
    state_space: Mapping[str, Any]
    transitions: tuple[str, ...]
    invariants: tuple[str, ...]
    observers: tuple[str, ...]
    cost_model: Mapping[str, Any] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)

    SCHEMA = "structural-vision.ground-spec.v1"

    def __post_init__(self) -> None:
        for value, name in (
            (self.ground_id, "ground_id"),
            (self.revision, "revision"),
            (self.language, "language"),
        ):
            require_text(value, name)
        for name in ("transitions", "invariants", "observers"):
            supplied = getattr(self, name)
            if isinstance(supplied, (str, bytes)):
                raise ContractError(f"{name} must be a sequence of labels")
            raw = tuple(supplied)
            if any(type(item) is not str or not item.strip() for item in raw):
                raise ContractError(f"{name} must contain non-empty strings")
            if len(raw) != len(set(raw)):
                raise ContractError(f"{name} entries must be unique")
            object.__setattr__(self, name, raw)
        if not self.observers:
            raise ContractError("a Ground must declare at least one observer")
        object.__setattr__(self, "state_space", freeze_mapping(self.state_space, "state_space"))
        object.__setattr__(self, "cost_model", freeze_mapping(self.cost_model, "cost_model"))
        object.__setattr__(self, "evidence", freeze_mapping(self.evidence, "evidence"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "ground_id": self.ground_id,
            "revision": self.revision,
            "language": self.language,
            "state_space": thaw_json(self.state_space),
            "transitions": list(self.transitions),
            "invariants": list(self.invariants),
            "observers": list(self.observers),
            "cost_model": thaw_json(self.cost_model),
            "evidence": thaw_json(self.evidence),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

    @property
    def ref(self) -> GroundRef:
        return GroundRef(self.ground_id, self.revision, self.digest)


@dataclass(frozen=True, slots=True)
class LensSpec:
    """Declared mapping between representation schemas and a comparison contract."""

    lens_id: str
    revision: str
    source_schema: str
    target_schema: str
    mapping: Mapping[str, Any]
    observation_contract: Mapping[str, Any]
    context: Mapping[str, Any] = field(default_factory=dict)
    invertibility: str = "observational"
    evidence: Mapping[str, Any] = field(default_factory=dict)

    SCHEMA = "structural-vision.lens-spec.v1"
    INVERTIBILITY = frozenset({"exact", "partial", "observational"})

    def __post_init__(self) -> None:
        for value, name in (
            (self.lens_id, "lens_id"),
            (self.revision, "revision"),
            (self.source_schema, "source_schema"),
            (self.target_schema, "target_schema"),
        ):
            require_text(value, name)
        if self.invertibility not in self.INVERTIBILITY:
            raise ContractError("invertibility must be exact, partial, or observational")
        for name in ("mapping", "observation_contract", "context", "evidence"):
            object.__setattr__(
                self, name, freeze_mapping(getattr(self, name), name)
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "lens_id": self.lens_id,
            "revision": self.revision,
            "source_schema": self.source_schema,
            "target_schema": self.target_schema,
            "mapping": thaw_json(self.mapping),
            "observation_contract": thaw_json(self.observation_contract),
            "context": thaw_json(self.context),
            "invertibility": self.invertibility,
            "evidence": thaw_json(self.evidence),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

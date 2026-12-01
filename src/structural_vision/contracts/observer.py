"""Observer intention and epistemic status contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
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
from .identity import GroundRef, SourceRef


class EpistemicStatus(StrEnum):
    EXACT = "exact"
    BOUNDED = "bounded"
    HEURISTIC = "heuristic"
    INDETERMINATE = "indeterminate"
    UNKNOWN = "unknown"
    REFUSED = "refused"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ObserverIntention:
    """A task-specific request for information from a versioned Ground."""

    ground: GroundRef
    subject: SourceRef
    task: str
    observation: Mapping[str, Any]
    coordinate_domain: str
    projection: tuple[str, ...] = ()
    action_alphabet: tuple[str, ...] = ()
    horizon: int | None = None
    budget: ResourceVector = field(default_factory=ResourceVector)
    authority_requirements: tuple[str, ...] = ()

    SCHEMA = "structural-vision.observer-intention.v1"

    def __post_init__(self) -> None:
        if not isinstance(self.ground, GroundRef):
            raise ContractError("ground must be a GroundRef")
        if not isinstance(self.subject, SourceRef):
            raise ContractError("subject must be a SourceRef")
        require_text(self.task, "task")
        require_text(self.coordinate_domain, "coordinate_domain")
        object.__setattr__(self, "observation", freeze_mapping(self.observation, "observation"))
        for name in ("projection", "action_alphabet", "authority_requirements"):
            supplied = getattr(self, name)
            if isinstance(supplied, (str, bytes)):
                raise ContractError(f"{name} must be a sequence of labels")
            values = tuple(supplied)
            if any(type(value) is not str or not value.strip() for value in values):
                raise ContractError(f"{name} must contain non-empty strings")
            if len(values) != len(set(values)):
                raise ContractError(f"{name} entries must be unique")
            object.__setattr__(self, name, values)
        if self.horizon is not None and (type(self.horizon) is not int or self.horizon < 0):
            raise ContractError("horizon must be a non-negative integer or None")
        if not isinstance(self.budget, ResourceVector):
            raise ContractError("budget must be a ResourceVector")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "ground": self.ground.to_dict(),
            "subject": self.subject.to_dict(),
            "task": self.task,
            "observation": thaw_json(self.observation),
            "coordinate_domain": self.coordinate_domain,
            "projection": list(self.projection),
            "action_alphabet": list(self.action_alphabet),
            "horizon": self.horizon,
            "budget": self.budget.to_dict(),
            "authority_requirements": list(self.authority_requirements),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

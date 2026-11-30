"""Structural Vision: inspect data as structure, not merely as rendered media."""

from .adapters import (
    BytesAdapter,
    HTMLAdapter,
    ImageAdapter,
    JSONAdapter,
    TableAdapter,
    TextAdapter,
    observe_payload,
)
from .engine import InspectionResult, StructuralVision
from .models import Observation, ObservationUnit, Provenance, Relationship
from .quotient import (
    FiniteObservationSystem,
    FutureObservationQuotient,
    minimize_future_observer,
)
from .streaming import LatencyBreakdown, OnlineObserver, StreamRoute, StreamStep

__all__ = [
    "BytesAdapter",
    "HTMLAdapter",
    "ImageAdapter",
    "FiniteObservationSystem",
    "FutureObservationQuotient",
    "LatencyBreakdown",
    "OnlineObserver",
    "InspectionResult",
    "JSONAdapter",
    "Observation",
    "ObservationUnit",
    "Provenance",
    "Relationship",
    "StructuralVision",
    "StreamRoute",
    "StreamStep",
    "TableAdapter",
    "TextAdapter",
    "observe_payload",
    "minimize_future_observer",
]

__version__ = "0.0.2"

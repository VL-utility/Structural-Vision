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
from .models import Observation, ObservationUnit, Provenance, Relationship\nfrom .quotient import (FiniteObservationSystem, FutureObservationQuotient, minimize_future_observer)\nfrom .streaming import LatencyBreakdown, OnlineObserver, StreamRoute, StreamStep

__all__ = [
    "BytesAdapter",
    "HTMLAdapter",
    "ImageAdapter",\n    "FiniteObservationSystem",\n    "FutureObservationQuotient",\n    "LatencyBreakdown",\n    "OnlineObserver",
    "InspectionResult",
    "JSONAdapter",
    "Observation",
    "ObservationUnit",
    "Provenance",
    "Relationship",
    "StructuralVision",\n    "StreamRoute",\n    "StreamStep",
    "TableAdapter",
    "TextAdapter",
    "observe_payload",\n    "minimize_future_observer",
]

__version__ = "0.0.2"

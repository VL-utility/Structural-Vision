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

__all__ = [
    "BytesAdapter",
    "HTMLAdapter",
    "ImageAdapter",
    "InspectionResult",
    "JSONAdapter",
    "Observation",
    "ObservationUnit",
    "Provenance",
    "Relationship",
    "StructuralVision",
    "TableAdapter",
    "TextAdapter",
    "observe_payload",
]

__version__ = "0.0.1"

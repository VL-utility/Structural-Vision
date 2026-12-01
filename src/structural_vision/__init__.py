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
from .contracts import (
    ContractError,
    EpistemicStatus,
    GroundRef,
    GroundSpec,
    LensSpec,
    ObservationReceipt,
    ObserverIntention,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    SourceRef,
    SourceScope,
)
from .data_ground import (
    DataGround,
    DataGroundEnvelope,
    DataGroundRefused,
    DataLens,
    LensView,
    build_ipv4_datagram,
)
from .finite_observer import (
    FINITE_GROUND_SCHEMA,
    FiniteGroundDocument,
    FiniteGroundRefused,
    FiniteObserverResult,
)
from .data_ground import (
    DataGround,
    DataGroundEnvelope,
    DataGroundRefused,
    DataLens,
    LensView,
    build_ipv4_datagram,
)
from .finite_observer import (
    FINITE_GROUND_SCHEMA,
    FiniteGroundDocument,
    FiniteGroundRefused,
    FiniteObserverResult,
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
    "ContractError",
    "DataGround",
    "DataGroundEnvelope",
    "DataGroundRefused",
    "DataLens",
    "FINITE_GROUND_SCHEMA",
    "FiniteGroundDocument",
    "FiniteGroundRefused",
    "FiniteObserverResult",
    "LensView",
    "build_ipv4_datagram",
    "DataGround",
    "DataGroundEnvelope",
    "DataGroundRefused",
    "DataLens",
    "FINITE_GROUND_SCHEMA",
    "FiniteGroundDocument",
    "FiniteGroundRefused",
    "FiniteObserverResult",
    "LensView",
    "build_ipv4_datagram",
    "EpistemicStatus",
    "GroundRef",
    "GroundSpec",
    "LensSpec",
    "ObservationReceipt",
    "ObserverIntention",
    "RealizerSpec",
    "RepresentationRef",
    "ResourceVector",
    "SourceRef",
    "SourceScope",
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

__version__ = "0.0.3"

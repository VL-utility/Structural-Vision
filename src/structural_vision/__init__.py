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
from .cache import (
    CacheIdentity,
    admit_cached_receipt,
    get_cached_receipt,
)
from .memory import (
    MemoryAdmissionError,
    MemoryConflict,
    MemoryErrorBase,
    MemoryIntegrityError,
    MemoryRevision,
    PersistentStructuralMemory,
)
from .storage import (
    BlobRef,
    ContentAddressedPageStore,
    StorageError,
    StorageIntegrityError,
)
from .engine import InspectionResult, StructuralVision
from .finite_observer import (
    FINITE_GROUND_SCHEMA,
    FiniteGroundDocument,
    FiniteGroundRefused,
    FiniteObserverResult,
)
from .models import Observation, ObservationUnit, Provenance, Relationship
from .quotient import (
    FiniteObservationSystem,
    FutureObservationQuotient,
    minimize_future_observer,
)
from .streaming import LatencyBreakdown, OnlineObserver, StreamRoute, StreamStep

__all__ = [
    "BytesAdapter",
    "BlobRef",
    "CacheIdentity",
    "ContentAddressedPageStore",
    "MemoryAdmissionError",
    "MemoryConflict",
    "MemoryErrorBase",
    "MemoryIntegrityError",
    "MemoryRevision",
    "PersistentStructuralMemory",
    "StorageError",
    "StorageIntegrityError",
    "admit_cached_receipt",
    "get_cached_receipt",
    "ContractError",
    "DataGround",
    "DataGroundEnvelope",
    "DataGroundRefused",
    "DataLens",
    "EpistemicStatus",
    "FINITE_GROUND_SCHEMA",
    "FiniteGroundDocument",
    "FiniteGroundRefused",
    "FiniteObservationSystem",
    "FiniteObserverResult",
    "FutureObservationQuotient",
    "GroundRef",
    "GroundSpec",
    "HTMLAdapter",
    "ImageAdapter",
    "InspectionResult",
    "JSONAdapter",
    "LatencyBreakdown",
    "LensSpec",
    "LensView",
    "Observation",
    "ObservationReceipt",
    "ObservationUnit",
    "ObserverIntention",
    "OnlineObserver",
    "Provenance",
    "RealizerSpec",
    "Relationship",
    "RepresentationRef",
    "ResourceVector",
    "SourceRef",
    "SourceScope",
    "StreamRoute",
    "StreamStep",
    "StructuralVision",
    "TableAdapter",
    "TextAdapter",
    "build_ipv4_datagram",
    "minimize_future_observer",
    "observe_payload",
]

__version__ = "0.0.4"

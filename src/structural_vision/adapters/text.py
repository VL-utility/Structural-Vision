"""Line-oriented text observation."""

from __future__ import annotations

from ..features import text_features
from ..models import Observation, ObservationUnit, Relationship
from .base import provenance, source_fingerprint


class TextAdapter:
    def __init__(self, max_chars: int = 2_000_000, max_lines: int = 20_000) -> None:
        if max_chars < 1 or max_lines < 1:
            raise ValueError("text limits must be positive")
        self.max_chars = max_chars
        self.max_lines = max_lines

    def observe(self, text: str, source: str = "memory") -> Observation:
        encoded = text.encode("utf-8", errors="replace")
        observed = text[: self.max_chars]
        lines = observed.splitlines()[: self.max_lines]
        if not lines and observed == "":
            lines = [""]
        source_id = source_fingerprint(source, encoded[: self.max_chars * 4])

        root_id = "document:root"
        units = [
            ObservationUnit(
                id=root_id,
                modality="text",
                kind="text_document",
                features={
                    **text_features(observed),
                    "document.line_count": float(len(lines)),
                    "document.truncated": float(len(text) > len(observed)),
                },
                position={"order": 0.0},
                provenance=provenance(source, "document"),
                metadata={"source": source},
            )
        ]
        relationships: list[Relationship] = []
        previous_id: str | None = None
        for index, line in enumerate(lines):
            unit_id = f"line:{index}"
            units.append(
                ObservationUnit(
                    id=unit_id,
                    modality="text",
                    kind="text_line",
                    features=text_features(line),
                    position={
                        "line": float(index),
                        "normalized_line": index / max(len(lines) - 1, 1),
                        "order": float(index + 1),
                    },
                    provenance=provenance(source, f"line:{index + 1}"),
                    metadata={"line_number": index + 1},
                )
            )
            relationships.append(Relationship(root_id, unit_id, "contains"))
            if previous_id is not None:
                relationships.append(Relationship(previous_id, unit_id, "follows"))
            previous_id = unit_id

        return Observation(
            source_id=source_id,
            modality="text",
            units=tuple(units),
            relationships=tuple(relationships),
            metadata={
                "source": source,
                "character_count": len(observed),
                "line_count": len(lines),
                "truncated": len(text) > len(observed) or len(observed.splitlines()) > self.max_lines,
            },
        )

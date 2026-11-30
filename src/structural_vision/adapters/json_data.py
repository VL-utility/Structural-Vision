"""Recursive JSON structure observer."""

from __future__ import annotations

import json
from typing import Any

from ..features import numeric_features
from ..models import Observation, ObservationUnit, Relationship
from .base import provenance, source_fingerprint


class JSONAdapter:
    def __init__(self, max_depth: int = 32, max_nodes: int = 20_000) -> None:
        if max_depth < 1 or max_nodes < 1:
            raise ValueError("JSON limits must be positive")
        self.max_depth = max_depth
        self.max_nodes = max_nodes

    def observe(self, text: str, source: str = "memory") -> Observation:
        value = json.loads(text)
        source_id = source_fingerprint(source, text.encode("utf-8", errors="replace"))
        units: list[ObservationUnit] = []
        relationships: list[Relationship] = []
        truncated = False

        def visit(item: Any, path: str, depth: int, parent_id: str | None) -> None:
            nonlocal truncated
            if len(units) >= self.max_nodes:
                truncated = True
                return
            unit_id = f"json:{len(units)}"
            if isinstance(item, dict):
                kind = "json_object"
                features = {
                    "json.type_object": 1.0,
                    "json.field_count": float(len(item)),
                    "json.depth": float(depth),
                }
                metadata = {"path": path, "field_names": [str(key) for key in list(item)[:100]]}
            elif isinstance(item, list):
                kind = "json_array"
                features = {
                    "json.type_array": 1.0,
                    "json.item_count": float(len(item)),
                    "json.depth": float(depth),
                }
                metadata = {"path": path}
            else:
                kind = "json_scalar"
                if item is None:
                    scalar = "null"
                    type_key = "json.type_null"
                elif isinstance(item, bool):
                    scalar = "true" if item else "false"
                    type_key = "json.type_boolean"
                elif isinstance(item, (int, float)):
                    scalar = str(item)
                    type_key = "json.type_number"
                else:
                    scalar = str(item)
                    type_key = "json.type_string"
                features = numeric_features(scalar)
                features.update({"json.depth": float(depth), type_key: 1.0})
                metadata = {"path": path, "scalar_type": type_key.removeprefix("json.type_")}

            units.append(
                ObservationUnit(
                    id=unit_id,
                    modality="json",
                    kind=kind,
                    features=features,
                    position={"depth": float(depth), "order": float(len(units))},
                    provenance=provenance(source, path),
                    metadata=metadata,
                )
            )
            if parent_id is not None:
                relationships.append(Relationship(parent_id, unit_id, "contains"))
            if depth >= self.max_depth:
                if isinstance(item, (dict, list)) and item:
                    truncated = True
                return
            if isinstance(item, dict):
                for key, child in item.items():
                    if len(units) >= self.max_nodes:
                        truncated = True
                        break
                    visit(child, f"{path}.{key}", depth + 1, unit_id)
            elif isinstance(item, list):
                for index, child in enumerate(item):
                    if len(units) >= self.max_nodes:
                        truncated = True
                        break
                    visit(child, f"{path}[{index}]", depth + 1, unit_id)

        visit(value, "$", 0, None)
        return Observation(
            source_id=source_id,
            modality="json",
            units=tuple(units),
            relationships=tuple(relationships),
            metadata={
                "source": source,
                "unit_count": len(units),
                "truncated": truncated,
            },
        )

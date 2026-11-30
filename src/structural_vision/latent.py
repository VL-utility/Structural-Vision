"""Deterministic latent-field baseline.

This module is deliberately not a learned encoder. It provides a reproducible
control against which future learned representations can be evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Iterable

from .models import Observation


@dataclass(frozen=True, slots=True)
class LatentNode:
    unit_id: str
    vector: tuple[float, ...]
    neighbor_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LatentField:
    source_id: str
    dimension: int
    nodes: tuple[LatentNode, ...]
    relationships: tuple[tuple[str, str, str, float], ...]
    global_vector: tuple[float, ...]
    encoder_id: str = "deterministic-feature-hash-v1"

    @property
    def node_index(self) -> dict[str, LatentNode]:
        return {node.unit_id: node for node in self.nodes}


class FeatureHasher:
    """Stable signed feature hashing into a fixed-dimensional vector."""

    encoder_id = "deterministic-feature-hash-v1"

    def project(self, features: dict[str, float], dimension: int) -> tuple[float, ...]:
        if dimension < 1:
            raise ValueError("latent dimension must be at least 1")
        vector = [0.0] * dimension
        for name, value in sorted(features.items()):
            digest = hashlib.blake2b(
                name.encode("utf-8"), digest_size=8, person=b"sv-hash-v1"
            ).digest()
            integer = int.from_bytes(digest, "big")
            slot = integer % dimension
            sign = -1.0 if (integer >> 8) & 1 else 1.0
            vector[slot] += float(value) * sign
        return _normalize(vector)


class LatentFieldBuilder:
    def __init__(self, dimension: int = 64, neighbor_weight: float = 0.25) -> None:
        if dimension < 1:
            raise ValueError("dimension must be at least 1")
        if not 0.0 <= neighbor_weight <= 1.0:
            raise ValueError("neighbor_weight must be between 0 and 1")
        self.dimension = dimension
        self.neighbor_weight = neighbor_weight
        self.hasher = FeatureHasher()

    def build(self, observation: Observation) -> LatentField:
        units = observation.units
        adjacency: dict[str, set[str]] = {unit.id: set() for unit in units}
        for relation in observation.relationships:
            adjacency[relation.source_id].add(relation.target_id)
            adjacency[relation.target_id].add(relation.source_id)

        base_vectors: dict[str, tuple[float, ...]] = {}
        for unit in units:
            features = dict(unit.features)
            features[f"modality:{unit.modality}"] = 1.0
            features[f"kind:{unit.kind}"] = 1.0
            for name, value in unit.position.items():
                features[f"position:{name}"] = value
            base_vectors[unit.id] = self.hasher.project(features, self.dimension)

        nodes: list[LatentNode] = []
        for unit in units:
            neighbors = tuple(sorted(adjacency[unit.id]))
            own = base_vectors[unit.id]
            if neighbors and self.neighbor_weight:
                context = _mean_vectors([base_vectors[neighbor] for neighbor in neighbors])
                vector = tuple(
                    (1.0 - self.neighbor_weight) * own[index]
                    + self.neighbor_weight * context[index]
                    for index in range(self.dimension)
                )
                vector = _normalize(vector)
            else:
                vector = own
            nodes.append(LatentNode(unit.id, vector, neighbors))

        global_vector = _mean_vectors([node.vector for node in nodes])
        relations = tuple(
            (edge.source_id, edge.target_id, edge.kind, edge.weight)
            for edge in observation.relationships
        )
        return LatentField(
            source_id=observation.source_id,
            dimension=self.dimension,
            nodes=tuple(nodes),
            relationships=relations,
            global_vector=global_vector,
            encoder_id=self.hasher.encoder_id,
        )


def cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    a = tuple(left)
    b = tuple(right)
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    denominator = math.sqrt(sum(value * value for value in a)) * math.sqrt(
        sum(value * value for value in b)
    )
    if denominator == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / denominator


def _normalize(values: Iterable[float]) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return tuple(0.0 for _ in vector)
    return tuple(value / norm for value in vector)


def _mean_vectors(vectors: list[tuple[float, ...]]) -> tuple[float, ...]:
    if not vectors:
        return ()
    dimension = len(vectors[0])
    return tuple(
        sum(vector[index] for vector in vectors) / len(vectors)
        for index in range(dimension)
    )

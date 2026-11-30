"""Contextual latent prediction and residual calculation."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .latent import LatentField


@dataclass(frozen=True, slots=True)
class StructuralPrediction:
    target_id: str
    vector: tuple[float, ...] | None
    context_ids: tuple[str, ...]
    confidence: float
    uncertainty: float
    residual: float | None


class PredictiveObserver:
    """Predict a unit from its neighbors, falling back to other units in the source."""

    def predict(self, field: LatentField) -> tuple[StructuralPrediction, ...]:
        vectors = {node.unit_id: node.vector for node in field.nodes}
        predictions: list[StructuralPrediction] = []
        for node in field.nodes:
            context_ids = node.neighbor_ids or tuple(
                candidate.unit_id
                for candidate in field.nodes
                if candidate.unit_id != node.unit_id
            )
            if not context_ids:
                predictions.append(
                    StructuralPrediction(
                        target_id=node.unit_id,
                        vector=None,
                        context_ids=(),
                        confidence=0.0,
                        uncertainty=1.0,
                        residual=None,
                    )
                )
                continue

            predicted = tuple(
                sum(vectors[item][index] for item in context_ids) / len(context_ids)
                for index in range(field.dimension)
            )
            residual = math.sqrt(
                sum(
                    (node.vector[index] - predicted[index]) ** 2
                    for index in range(field.dimension)
                )
                / field.dimension
            )
            confidence = len(context_ids) / (len(context_ids) + 2.0)
            predictions.append(
                StructuralPrediction(
                    target_id=node.unit_id,
                    vector=predicted,
                    context_ids=tuple(context_ids),
                    confidence=confidence,
                    uncertainty=1.0 - confidence,
                    residual=residual,
                )
            )
        return tuple(predictions)

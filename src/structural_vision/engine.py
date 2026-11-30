"""End-to-end Structural Vision observer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .attention import AttentionPlan, AttentionPolicy
from .latent import LatentField, LatentFieldBuilder
from .models import Observation
from .prediction import PredictiveObserver, StructuralPrediction


@dataclass(frozen=True, slots=True)
class InspectionResult:
    observation: Observation
    latent_field: LatentField
    predictions: tuple[StructuralPrediction, ...]
    attention: AttentionPlan
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "0.0.2",
            "source_id": self.observation.source_id,
            "modality": self.observation.modality,
            "summary": dict(self.summary),
            "latent_field": {
                "dimension": self.latent_field.dimension,
                "encoder_id": self.latent_field.encoder_id,
                "node_count": len(self.latent_field.nodes),
                "relationship_count": len(self.latent_field.relationships),
            },
            "predictions": [
                {
                    "target_id": item.target_id,
                    "confidence": item.confidence,
                    "uncertainty": item.uncertainty,
                    "residual": item.residual,
                    "context_ids": list(item.context_ids),
                }
                for item in self.predictions
            ],
            "attention": {
                "budget": self.attention.budget,
                "candidate_count": self.attention.candidate_count,
                "targets": [
                    {
                        "unit_id": item.unit_id,
                        "rank": item.rank,
                        "priority": item.priority,
                        "uncertainty": item.uncertainty,
                        "anomaly_score": item.anomaly_score,
                        "reason": item.reason,
                    }
                    for item in self.attention.targets
                ],
            },
            "observation_units": [
                {
                    "id": unit.id,
                    "kind": unit.kind,
                    "modality": unit.modality,
                    "position": dict(unit.position),
                    "provenance": {
                        "source": unit.provenance.source,
                        "locator": unit.provenance.locator,
                        "byte_start": unit.provenance.byte_start,
                        "byte_end": unit.provenance.byte_end,
                    },
                }
                for unit in self.observation.units
            ],
            "source_metadata": dict(self.observation.metadata),
        }


class StructuralVision:
    """Compose observation, latent-field construction, prediction, and attention."""

    def __init__(
        self,
        latent_dim: int = 64,
        neighbor_weight: float = 0.25,
    ) -> None:
        self.field_builder = LatentFieldBuilder(
            dimension=latent_dim,
            neighbor_weight=neighbor_weight,
        )
        self.predictor = PredictiveObserver()
        self.attention_policy = AttentionPolicy()

    def inspect(self, observation: Observation, top_k: int = 5) -> InspectionResult:
        field = self.field_builder.build(observation)
        predictions = self.predictor.predict(field)
        attention = self.attention_policy.select(predictions, top_k=top_k)
        residuals = [
            item.residual for item in predictions if item.residual is not None
        ]
        summary = {
            "unit_count": len(observation.units),
            "relationship_count": len(observation.relationships),
            "scored_unit_count": len(residuals),
            "unscored_unit_count": len(predictions) - len(residuals),
            "mean_residual": sum(residuals) / len(residuals) if residuals else None,
            "max_residual": max(residuals) if residuals else None,
        }
        return InspectionResult(
            observation=observation,
            latent_field=field,
            predictions=predictions,
            attention=attention,
            summary=summary,
        )

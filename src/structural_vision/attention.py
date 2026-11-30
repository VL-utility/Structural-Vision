"""Simple active-inspection ranking based on residual and context uncertainty."""

from __future__ import annotations

from dataclasses import dataclass

from .prediction import StructuralPrediction


@dataclass(frozen=True, slots=True)
class AttentionTarget:
    unit_id: str
    rank: int
    priority: float
    uncertainty: float
    anomaly_score: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class AttentionPlan:
    targets: tuple[AttentionTarget, ...]
    budget: int
    candidate_count: int


class AttentionPolicy:
    """Rank units for follow-up; this policy is a heuristic, not learned attention."""

    def select(
        self,
        predictions: tuple[StructuralPrediction, ...],
        top_k: int = 5,
    ) -> AttentionPlan:
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        residuals = [item.residual for item in predictions if item.residual is not None]
        maximum = max(residuals, default=0.0)
        scored: list[tuple[float, StructuralPrediction, float]] = []
        for prediction in predictions:
            normalized_error = (
                prediction.residual / maximum
                if prediction.residual is not None and maximum > 0
                else 0.0
            )
            priority = (
                0.75 * normalized_error + 0.25 * prediction.uncertainty
                if prediction.residual is not None
                else prediction.uncertainty
            )
            scored.append((priority, prediction, normalized_error))

        scored.sort(
            key=lambda item: (item[0], item[1].residual or -1.0, item[1].target_id),
            reverse=True,
        )
        targets: list[AttentionTarget] = []
        for index, (priority, prediction, normalized_error) in enumerate(scored[:top_k], start=1):
            if prediction.residual is None:
                reason = "insufficient_context"
            elif normalized_error >= 0.8:
                reason = "high_structural_residual"
            elif prediction.uncertainty >= 0.5:
                reason = "limited_context"
            else:
                reason = "relative_structural_deviation"
            targets.append(
                AttentionTarget(
                    unit_id=prediction.target_id,
                    rank=index,
                    priority=priority,
                    uncertainty=prediction.uncertainty,
                    anomaly_score=prediction.residual,
                    reason=reason,
                )
            )
        return AttentionPlan(
            targets=tuple(targets),
            budget=top_k,
            candidate_count=len(predictions),
        )

"""Incremental predict-before-update observer for low-latency streams."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from time import perf_counter_ns
from typing import Any, Mapping

from .latent import FeatureHasher
from .models import ObservationUnit


class StreamRoute(str, Enum):
    WARMUP = "WARMUP"
    ROUTINE = "ROUTINE"
    INSPECT = "INSPECT"
    NOVEL = "NOVEL"


@dataclass(frozen=True, slots=True)
class LatencyBreakdown:
    """Measured CPU time; excludes acquisition and upstream decoding."""
    encode_ns: int
    predict_ns: int
    adapt_ns: int
    total_ns: int

    @property
    def accounted_ns(self) -> int:
        return self.encode_ns + self.predict_ns + self.adapt_ns


@dataclass(frozen=True, slots=True)
class StreamStep:
    """Prediction and correction receipt for one new observation unit."""
    stream_id: str
    sequence: int
    unit_id: str
    latent: tuple[float, ...]
    prediction: tuple[float, ...] | None
    residual: float | None
    residual_scale_before: float
    surprise_ratio: float | None
    route: StreamRoute
    settled: bool
    fast_alpha: float | None
    slow_alpha: float | None
    latency: LatencyBreakdown

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["route"] = self.route.value
        result["latent"] = list(self.latent)
        result["prediction"] = None if self.prediction is None else list(self.prediction)
        return result


class OnlineObserver:
    """O(d) incremental predictor with bounded state and adaptive update rates.

    Every unit is predicted against prior state before it updates the fast and
    slow traces. Residual ratios are heuristic routing signals, not probabilities.
    """

    STATE_VERSION = 1

    def __init__(
        self,
        dimension: int = 64,
        *,
        stream_id: str = "default",
        fast_weight: float = 0.8,
        fast_alpha: float = 0.35,
        slow_alpha: float = 0.02,
        adaptation_gain: float = 0.60,
        max_fast_alpha: float = 0.95,
        max_slow_alpha: float = 0.20,
        error_alpha: float = 0.05,
        min_error_scale: float = 1e-3,
        inspect_ratio: float = 2.0,
        novelty_ratio: float = 4.0,
        settle_ratio: float = 1.25,
        settle_after: int = 4,
        min_observations: int = 5,
    ) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
            raise ValueError("dimension must be a positive integer")
        if not isinstance(stream_id, str) or not stream_id.strip():
            raise ValueError("stream_id must be a non-empty string")
        for name, value in {
            "fast_weight": fast_weight,
            "fast_alpha": fast_alpha,
            "slow_alpha": slow_alpha,
            "adaptation_gain": adaptation_gain,
            "max_fast_alpha": max_fast_alpha,
            "max_slow_alpha": max_slow_alpha,
            "error_alpha": error_alpha,
        }.items():
            if not math.isfinite(float(value)) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and between 0 and 1")
        if fast_alpha > max_fast_alpha or slow_alpha > max_slow_alpha:
            raise ValueError("base update rates cannot exceed their configured maxima")
        if not math.isfinite(min_error_scale) or min_error_scale <= 0:
            raise ValueError("min_error_scale must be finite and positive")
        if not (
            math.isfinite(inspect_ratio)
            and math.isfinite(novelty_ratio)
            and math.isfinite(settle_ratio)
            and 0 < settle_ratio < inspect_ratio < novelty_ratio
        ):
            raise ValueError("ratios must satisfy 0 < settle < inspect < novelty")
        for name, value in (("settle_after", settle_after), ("min_observations", min_observations)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        self.dimension = dimension
        self.stream_id = stream_id
        self.fast_weight = float(fast_weight)
        self.fast_alpha = float(fast_alpha)
        self.slow_alpha = float(slow_alpha)
        self.adaptation_gain = float(adaptation_gain)
        self.max_fast_alpha = float(max_fast_alpha)
        self.max_slow_alpha = float(max_slow_alpha)
        self.error_alpha = float(error_alpha)
        self.min_error_scale = float(min_error_scale)
        self.inspect_ratio = float(inspect_ratio)
        self.novelty_ratio = float(novelty_ratio)
        self.settle_ratio = float(settle_ratio)
        self.settle_after = settle_after
        self.min_observations = min_observations

        self._hasher = FeatureHasher()
        self._fast_state: tuple[float, ...] | None = None
        self._slow_state: tuple[float, ...] | None = None
        self._residual_scale = self.min_error_scale
        self._sequence = 0
        self._stable_steps = 0

    @property
    def observations_seen(self) -> int:
        return self._sequence

    @property
    def settled(self) -> bool:
        return (
            self._sequence >= self.min_observations
            and self._stable_steps >= self.settle_after
        )

    def _encode(self, unit: ObservationUnit) -> tuple[float, ...]:
        features = dict(unit.features)
        features[f"modality:{unit.modality}"] = 1.0
        features[f"kind:{unit.kind}"] = 1.0
        for name, value in unit.position.items():
            features[f"position:{name}"] = value
        return self._hasher.project(features, self.dimension)

    def observe(self, unit: ObservationUnit) -> StreamStep:
        """Predict from prior state, measure surprise, then correct the state."""
        total_start = perf_counter_ns()

        encode_start = perf_counter_ns()
        latent = self._encode(unit)
        encode_ns = perf_counter_ns() - encode_start

        predict_start = perf_counter_ns()
        if self._fast_state is None or self._slow_state is None:
            prediction = None
            residual = None
            ratio = None
            scale_before = self._residual_scale
            route = StreamRoute.WARMUP
            novelty = 0.0
        else:
            prediction = tuple(
                self.fast_weight * fast + (1.0 - self.fast_weight) * slow
                for fast, slow in zip(self._fast_state, self._slow_state)
            )
            residual = math.sqrt(
                math.fsum((actual - expected) ** 2 for actual, expected in zip(latent, prediction))
                / self.dimension
            )
            scale_before = max(self._residual_scale, self.min_error_scale)
            ratio = residual / scale_before
            if ratio >= self.novelty_ratio:
                route = StreamRoute.NOVEL
            elif ratio >= self.inspect_ratio:
                route = StreamRoute.INSPECT
            else:
                route = StreamRoute.ROUTINE
            novelty = min(1.0, max(0.0, (ratio - 1.0) / (self.novelty_ratio - 1.0)))
        predict_ns = perf_counter_ns() - predict_start

        adapt_start = perf_counter_ns()
        if self._fast_state is None or self._slow_state is None:
            self._fast_state = latent
            self._slow_state = latent
            fast_alpha_used = None
            slow_alpha_used = None
        else:
            fast_alpha_used = min(
                self.max_fast_alpha,
                self.fast_alpha + self.adaptation_gain * novelty,
            )
            slow_alpha_used = min(
                self.max_slow_alpha,
                self.slow_alpha * (1.0 + 4.0 * novelty),
            )
            self._fast_state = tuple(
                current + fast_alpha_used * (observed - current)
                for current, observed in zip(self._fast_state, latent)
            )
            self._slow_state = tuple(
                current + slow_alpha_used * (observed - current)
                for current, observed in zip(self._slow_state, latent)
            )

        if residual is not None:
            variance = (
                (1.0 - self.error_alpha) * self._residual_scale**2
                + self.error_alpha * residual**2
            )
            self._residual_scale = max(self.min_error_scale, math.sqrt(variance))
            self._stable_steps = (
                self._stable_steps + 1
                if ratio is not None and ratio <= self.settle_ratio
                else 0
            )
        else:
            self._stable_steps = 0

        self._sequence += 1
        adapt_ns = perf_counter_ns() - adapt_start
        latency = LatencyBreakdown(
            encode_ns=encode_ns,
            predict_ns=predict_ns,
            adapt_ns=adapt_ns,
            total_ns=perf_counter_ns() - total_start,
        )
        return StreamStep(
            stream_id=self.stream_id,
            sequence=self._sequence,
            unit_id=unit.id,
            latent=latent,
            prediction=prediction,
            residual=residual,
            residual_scale_before=scale_before,
            surprise_ratio=ratio,
            route=route,
            settled=self.settled,
            fast_alpha=fast_alpha_used,
            slow_alpha=slow_alpha_used,
            latency=latency,
        )

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot for explicit persistence."""
        return {
            "version": self.STATE_VERSION,
            "encoder_id": self._hasher.encoder_id,
            "stream_id": self.stream_id,
            "dimension": self.dimension,
            "configuration": {
                "fast_weight": self.fast_weight,
                "fast_alpha": self.fast_alpha,
                "slow_alpha": self.slow_alpha,
                "adaptation_gain": self.adaptation_gain,
                "max_fast_alpha": self.max_fast_alpha,
                "max_slow_alpha": self.max_slow_alpha,
                "error_alpha": self.error_alpha,
                "min_error_scale": self.min_error_scale,
                "inspect_ratio": self.inspect_ratio,
                "novelty_ratio": self.novelty_ratio,
                "settle_ratio": self.settle_ratio,
                "settle_after": self.settle_after,
                "min_observations": self.min_observations,
            },
            "sequence": self._sequence,
            "stable_steps": self._stable_steps,
            "residual_scale": self._residual_scale,
            "fast_state": None if self._fast_state is None else list(self._fast_state),
            "slow_state": None if self._slow_state is None else list(self._slow_state),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore only when encoder identity and observer configuration match."""
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        if state.get("version") != self.STATE_VERSION:
            raise ValueError("unsupported online observer state version")
        if state.get("encoder_id") != self._hasher.encoder_id:
            raise ValueError("state encoder does not match this observer")
        if state.get("stream_id") != self.stream_id:
            raise ValueError("state stream_id does not match this observer")
        if state.get("dimension") != self.dimension:
            raise ValueError("state dimension does not match this observer")
        if state.get("configuration") != self.state_dict()["configuration"]:
            raise ValueError("state configuration does not match this observer")

        sequence = state.get("sequence")
        stable_steps = state.get("stable_steps")
        if (
            isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0
            or isinstance(stable_steps, bool) or not isinstance(stable_steps, int)
            or stable_steps < 0 or stable_steps > sequence
        ):
            raise ValueError("state counters are invalid")

        def parse_vector(name: str) -> tuple[float, ...] | None:
            raw = state.get(name)
            if raw is None:
                return None
            if not isinstance(raw, (tuple, list)) or len(raw) != self.dimension:
                raise ValueError(f"{name} must contain exactly dimension values")
            vector = tuple(float(value) for value in raw)
            if not all(math.isfinite(value) for value in vector):
                raise ValueError(f"{name} values must be finite")
            return vector

        fast_state = parse_vector("fast_state")
        slow_state = parse_vector("slow_state")
        residual_scale = float(state.get("residual_scale"))
        if not math.isfinite(residual_scale) or residual_scale < self.min_error_scale:
            raise ValueError("residual_scale is invalid")
        if sequence == 0:
            if fast_state is not None or slow_state is not None:
                raise ValueError("empty state cannot contain latent traces")
        elif fast_state is None or slow_state is None:
            raise ValueError("non-empty state must contain both latent traces")

        self._sequence = sequence
        self._stable_steps = stable_steps
        self._residual_scale = residual_scale
        self._fast_state = fast_state
        self._slow_state = slow_state

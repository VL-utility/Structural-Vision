"""Windowed raw-byte observation."""

from __future__ import annotations

import math

from ..models import Observation, ObservationUnit, Relationship
from .base import provenance, source_fingerprint


class BytesAdapter:
    """Describe raw bytes through fixed-size windows."""

    def __init__(self, window_size: int = 512, max_bytes: int = 16 * 1024 * 1024) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        if max_bytes < 1:
            raise ValueError("max_bytes must be at least 1")
        self.window_size = window_size
        self.max_bytes = max_bytes

    def observe(self, payload: bytes, source: str = "memory") -> Observation:
        original_size = len(payload)
        data = payload[: self.max_bytes]
        source_id = source_fingerprint(source, data)
        chunks = [
            data[start : start + self.window_size]
            for start in range(0, len(data), self.window_size)
        ]
        if not chunks:
            chunks = [b""]

        units: list[ObservationUnit] = []
        relationships: list[Relationship] = []
        for index, chunk in enumerate(chunks):
            start = index * self.window_size
            counts = [0] * 256
            for value in chunk:
                counts[value] += 1
            size = len(chunk)
            entropy = -sum(
                (count / size) * math.log2(count / size)
                for count in counts
                if count and size
            )
            mean = sum(chunk) / size if size else 0.0
            variance = sum((value - mean) ** 2 for value in chunk) / size if size else 0.0
            features = {
                "byte.count": float(size),
                "byte.entropy": entropy,
                "byte.unique_ratio": sum(count > 0 for count in counts) / 256.0,
                "byte.printable_ratio": sum(32 <= value <= 126 or value in (9, 10, 13) for value in chunk) / size if size else 0.0,
                "byte.zero_ratio": counts[0] / size if size else 0.0,
                "byte.mean": mean / 255.0,
                "byte.std": math.sqrt(variance) / 255.0,
                "byte.adjacent_delta": sum(abs(b - a) for a, b in zip(chunk, chunk[1:])) / (255.0 * (size - 1)) if size > 1 else 0.0,
            }
            for bucket in range(16):
                features[f"byte.histogram.{bucket:02d}"] = sum(
                    counts[bucket * 16 : (bucket + 1) * 16]
                ) / size if size else 0.0

            unit_id = f"window:{index}"
            units.append(
                ObservationUnit(
                    id=unit_id,
                    modality="bytes",
                    kind="byte_window",
                    features=features,
                    position={
                        "offset": float(start),
                        "normalized_offset": start / max(original_size, 1),
                        "order": float(index),
                    },
                    provenance=provenance(source, f"bytes[{start}:{start + size}]", start, start + size),
                    metadata={"byte_count": size},
                )
            )
            if index:
                relationships.append(Relationship(f"window:{index - 1}", unit_id, "follows"))

        return Observation(
            source_id=source_id,
            modality="bytes",
            units=tuple(units),
            relationships=tuple(relationships),
            metadata={
                "source": source,
                "original_byte_count": original_size,
                "observed_byte_count": len(data),
                "truncated": original_size > len(data),
                "window_size": self.window_size,
            },
        )

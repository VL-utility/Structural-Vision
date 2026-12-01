"""Optional multi-scale grayscale image observer (requires Pillow)."""

from __future__ import annotations

import io
import math
from pathlib import Path

from ..models import Observation, ObservationUnit, Relationship
from .base import provenance, source_fingerprint


class ImageAdapter:
    def __init__(self, grids: tuple[int, ...] = (1, 2, 4), max_side: int = 768) -> None:
        if not grids or any(grid < 1 for grid in grids):
            raise ValueError("grids must contain positive integers")
        if max_side < 8:
            raise ValueError("max_side must be at least 8")
        self.grids = tuple(sorted(set(grids)))
        self.max_side = max_side

    def observe(self, payload: bytes | Path, source: str = "memory") -> Observation:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError(
                "Image observation requires Pillow. Install with: pip install 'structural-vision[image]'"
            ) from exc

        data = payload.read_bytes() if isinstance(payload, Path) else bytes(payload)
        source_id = source_fingerprint(source, data)
        try:
            with Image.open(io.BytesIO(data)) as opened:
                width, height = opened.size
                if width * height > 50_000_000:
                    raise ValueError("image exceeds the 50-megapixel safety limit")
                image = opened.convert("L")
                image.thumbnail((self.max_side, self.max_side), Image.Resampling.LANCZOS)
        except Image.DecompressionBombError as exc:
            raise ValueError("image rejected by Pillow decompression-bomb protection") from exc

        image_width, image_height = image.size
        units: list[ObservationUnit] = []
        relationships: list[Relationship] = []
        previous_level: dict[tuple[int, int], str] = {}

        for level, grid in enumerate(self.grids):
            current_level: dict[tuple[int, int], str] = {}
            for gy in range(grid):
                for gx in range(grid):
                    left = round(gx * image_width / grid)
                    right = round((gx + 1) * image_width / grid)
                    top = round(gy * image_height / grid)
                    bottom = round((gy + 1) * image_height / grid)
                    patch = image.crop((left, top, max(left + 1, right), max(top + 1, bottom)))
                    # Pillow 12.1 deprecated getdata(); retain compatibility with
                    # older Pillow versions while using the replacement when present.
                    get_flattened_data = getattr(patch, "get_flattened_data", None)
                    values = list(
                        get_flattened_data() if get_flattened_data is not None else patch.getdata()
                    )
                    count = len(values)
                    mean = sum(values) / max(count, 1)
                    variance = sum((value - mean) ** 2 for value in values) / max(count, 1)
                    row_width, row_height = patch.size
                    horizontal = []
                    vertical = []
                    for y in range(row_height):
                        for x in range(row_width):
                            current = patch.getpixel((x, y))
                            if x:
                                horizontal.append(abs(current - patch.getpixel((x - 1, y))))
                            if y:
                                vertical.append(abs(current - patch.getpixel((x, y - 1))))
                    edge_values = horizontal + vertical
                    edge_mean = sum(edge_values) / max(len(edge_values), 1)
                    unit_id = f"image:g{grid}:x{gx}:y{gy}"
                    current_level[(gx, gy)] = unit_id
                    units.append(
                        ObservationUnit(
                            id=unit_id,
                            modality="image",
                            kind="image_patch",
                            features={
                                "image.intensity_mean": mean / 255.0,
                                "image.intensity_std": math.sqrt(variance) / 255.0,
                                "image.intensity_min": min(values, default=0) / 255.0,
                                "image.intensity_max": max(values, default=0) / 255.0,
                                "image.edge_mean": edge_mean / 255.0,
                                "image.pixel_count_log": math.log1p(count),
                                "image.scale_level": float(level),
                            },
                            position={
                                "x": gx / grid,
                                "y": gy / grid,
                                "width": 1.0 / grid,
                                "height": 1.0 / grid,
                                "scale": 1.0 / grid,
                            },
                            provenance=provenance(source, unit_id),
                            metadata={
                                "grid": grid,
                                "grid_x": gx,
                                "grid_y": gy,
                                "original_width": width,
                                "original_height": height,
                            },
                        )
                    )
                    if level == 0:
                        continue
                    parent_grid = self.grids[level - 1]
                    parent_key = (gx * parent_grid // grid, gy * parent_grid // grid)
                    parent_id = previous_level.get(parent_key)
                    if parent_id is not None:
                        relationships.append(Relationship(parent_id, unit_id, "refines"))
            previous_level = current_level

        return Observation(
            source_id=source_id,
            modality="image",
            units=tuple(units),
            relationships=tuple(relationships),
            metadata={
                "source": source,
                "original_width": width,
                "original_height": height,
                "observed_width": image_width,
                "observed_height": image_height,
                "grids": list(self.grids),
            },
        )

"""Delimited-table observer with table, row, column, and cell structure."""

from __future__ import annotations

import csv
import io
import math

from ..features import numeric_features, mean_or_zero, std_or_zero
from ..models import Observation, ObservationUnit, Relationship
from .base import provenance, source_fingerprint


class TableAdapter:
    def __init__(
        self,
        delimiter: str | None = None,
        has_header: bool = True,
        max_rows: int = 5_000,
        max_columns: int = 100,
        max_cells: int = 50_000,
    ) -> None:
        if max_rows < 1 or max_columns < 1 or max_cells < 1:
            raise ValueError("table limits must be positive")
        self.delimiter = delimiter
        self.has_header = has_header
        self.max_rows = max_rows
        self.max_columns = max_columns
        self.max_cells = max_cells

    def observe(self, text: str, source: str = "memory") -> Observation:
        delimiter = self.delimiter
        if delimiter is None:
            try:
                delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = "\t" if source.lower().endswith(".tsv") else ","
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        rows: list[list[str]] = []
        for row in reader:
            if len(rows) >= self.max_rows:
                break
            rows.append(row[: self.max_columns])
        column_count = min(max((len(row) for row in rows), default=0), self.max_columns)
        normalized_rows = [row + [""] * (column_count - len(row)) for row in rows]
        truncated = len(rows) >= self.max_rows
        headers = normalized_rows[0] if self.has_header and normalized_rows else []
        source_id = source_fingerprint(source, text.encode("utf-8", errors="replace"))

        root_id = "table:root"
        units: list[ObservationUnit] = [
            ObservationUnit(
                id=root_id,
                modality="table",
                kind="table",
                features={
                    "table.row_count": float(len(normalized_rows)),
                    "table.column_count": float(column_count),
                    "table.cell_count": float(len(normalized_rows) * column_count),
                    "table.has_header": float(self.has_header and bool(normalized_rows)),
                    "table.truncated": float(truncated),
                },
                position={"order": 0.0},
                provenance=provenance(source, "table"),
                metadata={"delimiter": delimiter},
            )
        ]
        relationships: list[Relationship] = []
        row_ids: list[str] = []
        for row_index, row in enumerate(normalized_rows):
            row_id = f"row:{row_index}"
            row_ids.append(row_id)
            nonempty = [value for value in row if value.strip()]
            numbers: list[float] = []
            for value in nonempty:
                try:
                    number = float(value.strip())
                    if math.isfinite(number):
                        numbers.append(number)
                except ValueError:
                    pass
            units.append(
                ObservationUnit(
                    id=row_id,
                    modality="table",
                    kind="table_header" if self.has_header and row_index == 0 else "table_row",
                    features={
                        "row.index": float(row_index),
                        "row.cell_count": float(len(row)),
                        "row.nonempty_ratio": len(nonempty) / max(len(row), 1),
                        "row.numeric_ratio": len(numbers) / max(len(nonempty), 1),
                        "row.numeric_mean_log_abs": mean_or_zero([
                            math.copysign(math.log1p(abs(value)), value) for value in numbers
                        ]),
                        "row.numeric_std": std_or_zero(numbers),
                        "row.mean_text_length": mean_or_zero([float(len(value)) for value in nonempty]),
                    },
                    position={"row": float(row_index), "normalized_row": row_index / max(len(normalized_rows) - 1, 1)},
                    provenance=provenance(source, f"row:{row_index + 1}"),
                    metadata={"row_number": row_index + 1},
                )
            )
            relationships.append(Relationship(root_id, row_id, "contains_row"))
            if row_index:
                relationships.append(Relationship(row_ids[row_index - 1], row_id, "follows"))

        column_ids: list[str] = []
        for column_index in range(column_count):
            column_id = f"column:{column_index}"
            column_ids.append(column_id)
            values = [row[column_index] for row in normalized_rows]
            present = [value for value in values if value.strip()]
            numbers = []
            for value in present:
                try:
                    number = float(value.strip())
                    if math.isfinite(number):
                        numbers.append(number)
                except ValueError:
                    pass
            units.append(
                ObservationUnit(
                    id=column_id,
                    modality="table",
                    kind="table_column",
                    features={
                        "column.index": float(column_index),
                        "column.nonempty_ratio": len(present) / max(len(values), 1),
                        "column.numeric_ratio": len(numbers) / max(len(present), 1),
                        "column.unique_ratio": len(set(present)) / max(len(present), 1),
                        "column.numeric_mean_log_abs": mean_or_zero([
                            math.copysign(math.log1p(abs(value)), value) for value in numbers
                        ]),
                        "column.numeric_std": std_or_zero(numbers),
                    },
                    position={"column": float(column_index), "normalized_column": column_index / max(column_count - 1, 1)},
                    provenance=provenance(source, f"column:{column_index + 1}"),
                    metadata={
                        "column_number": column_index + 1,
                        "header": headers[column_index] if headers else None,
                    },
                )
            )
            relationships.append(Relationship(root_id, column_id, "contains_column"))

        cell_count = 0
        for row_index, row in enumerate(normalized_rows):
            for column_index, value in enumerate(row):
                if cell_count >= self.max_cells:
                    truncated = True
                    break
                cell_id = f"cell:{row_index}:{column_index}"
                features = numeric_features(value)
                features.update({
                    "cell.is_empty": float(not value.strip()),
                    "cell.is_header": float(self.has_header and row_index == 0),
                    "cell.row_fraction": row_index / max(len(normalized_rows) - 1, 1),
                    "cell.column_fraction": column_index / max(column_count - 1, 1),
                })
                units.append(
                    ObservationUnit(
                        id=cell_id,
                        modality="table",
                        kind="table_cell",
                        features=features,
                        position={
                            "row": float(row_index),
                            "column": float(column_index),
                            "normalized_row": row_index / max(len(normalized_rows) - 1, 1),
                            "normalized_column": column_index / max(column_count - 1, 1),
                        },
                        provenance=provenance(source, f"R{row_index + 1}C{column_index + 1}"),
                        metadata={"empty": not value.strip()},
                    )
                )
                relationships.append(Relationship(row_ids[row_index], cell_id, "contains_cell"))
                relationships.append(Relationship(column_ids[column_index], cell_id, "contains_cell"))
                cell_count += 1
            if cell_count >= self.max_cells:
                break

        return Observation(
            source_id=source_id,
            modality="table",
            units=tuple(units),
            relationships=tuple(relationships),
            metadata={
                "source": source,
                "delimiter": delimiter,
                "row_count": len(normalized_rows),
                "column_count": column_count,
                "observed_cell_count": cell_count,
                "truncated": truncated,
                "has_header": self.has_header,
            },
        )

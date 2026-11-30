import json

from structural_vision.adapters import (
    BytesAdapter,
    HTMLAdapter,
    JSONAdapter,
    TableAdapter,
    TextAdapter,
    observe_payload,
)


def test_bytes_adapter_windows_and_provenance() -> None:
    observation = BytesAdapter(window_size=4).observe(b"abcdefgh", "sample.bin")
    assert observation.modality == "bytes"
    assert len(observation.units) == 2
    assert observation.units[1].provenance.byte_start == 4
    assert observation.relationships[0].kind == "follows"


def test_bytes_adapter_handles_empty_input() -> None:
    observation = BytesAdapter().observe(b"")
    assert len(observation.units) == 1
    assert observation.units[0].features["byte.count"] == 0


def test_text_adapter_builds_line_structure() -> None:
    observation = TextAdapter().observe("alpha\nbeta\ngamma")
    assert observation.modality == "text"
    assert len(observation.units) == 4
    assert sum(edge.kind == "follows" for edge in observation.relationships) == 2


def test_html_adapter_builds_hierarchy_without_execution() -> None:
    html = '<html><body><main><a href="https://example.test">hello</a></main></body></html>'
    observation = HTMLAdapter().observe(html)
    assert observation.modality == "html"
    assert observation.metadata["scripts_executed"] is False
    assert any(unit.metadata.get("tag") == "a" for unit in observation.units)
    assert any(edge.kind == "contains" for edge in observation.relationships)


def test_table_adapter_builds_cells_rows_and_columns() -> None:
    observation = TableAdapter().observe("name,score\nAda,10\nLin,12")
    kinds = [unit.kind for unit in observation.units]
    assert "table" in kinds
    assert "table_header" in kinds
    assert "table_column" in kinds
    assert kinds.count("table_cell") == 6
    assert observation.metadata["row_count"] == 3


def test_json_adapter_recurses_and_preserves_paths() -> None:
    observation = JSONAdapter().observe(json.dumps({"items": [1, {"ok": True}]}))
    assert observation.modality == "json"
    assert any(unit.metadata.get("path") == "$.items[1].ok" for unit in observation.units)
    assert len(observation.relationships) == len(observation.units) - 1


def test_auto_adapter_selects_table_json_html_and_bytes() -> None:
    assert observe_payload(b"a,b\n1,2", "x.csv").modality == "table"
    assert observe_payload(b'{"ok": true}', "x.json").modality == "json"
    assert observe_payload(b"<html><body>x</body></html>", "x.html").modality == "html"
    assert observe_payload(b"\x00\x01\xff", "x.bin").modality == "bytes"

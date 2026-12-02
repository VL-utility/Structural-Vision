import json
from pathlib import Path


def test_shared_state_json_schema_is_machine_readable_and_versioned() -> None:
    schema_path = Path(__file__).parents[1] / "docs" / "shared-structural-state.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["properties"]["schema"]["const"] == (
        "structural-vision.shared-structural-state.v1"
    )
    assert set(schema["required"]) == {
        "schema", "subject", "contributions", "state_digest"
    }
    assert schema["$defs"]["contribution"]["additionalProperties"] is False

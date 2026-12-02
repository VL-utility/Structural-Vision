import json
from pathlib import Path


def test_signed_contribution_schema_is_machine_readable_and_reuses_exchange_contract() -> None:
    root = Path(__file__).parents[1] / "docs"
    schema = json.loads(
        (root / "signed-contribution.schema.json").read_text(encoding="utf-8")
    )
    shared = json.loads(
        (root / "shared-structural-state.schema.json").read_text(encoding="utf-8")
    )

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["properties"]["schema"]["const"] == (
        "structural-vision.signed-contribution.v1"
    )
    assert schema["properties"]["contribution"]["$ref"].endswith(
        "#/$defs/contribution"
    )
    assert schema["properties"]["contribution"]["$ref"].split("#", 1)[1] == (
        "/$defs/contribution"
    )
    assert schema["properties"]["contribution"]["$ref"].startswith(
        "https://raw.githubusercontent.com/"
    )
    assert shared["$defs"]["contribution"]["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])

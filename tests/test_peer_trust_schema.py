import json
from pathlib import Path


def test_peer_trust_schemas_are_versioned_and_closed() -> None:
    docs = Path(__file__).parents[1] / "docs"
    registry = json.loads(
        (docs / "peer-trust-registry.schema.json").read_text(encoding="utf-8")
    )
    sequenced = json.loads(
        (docs / "sequenced-signed-contribution.schema.json").read_text(encoding="utf-8")
    )
    shared = json.loads(
        (docs / "shared-structural-state.schema.json").read_text(encoding="utf-8")
    )

    assert registry["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert registry["properties"]["schema"]["const"] == (
        "structural-vision.peer-trust-registry.v1"
    )
    assert registry["$defs"]["peer"]["additionalProperties"] is False
    assert registry["$defs"]["transition"]["additionalProperties"] is False
    assert sequenced["properties"]["schema"]["const"] == (
        "structural-vision.sequenced-signed-contribution.v1"
    )
    assert sequenced["properties"]["contribution"]["$ref"].split("#", 1)[1] == (
        "/$defs/contribution"
    )
    assert shared["$defs"]["contribution"]["additionalProperties"] is False

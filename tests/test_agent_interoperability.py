import base64

import pytest

from structural_vision.mcp_server import (
    MAX_INPUT_BYTES,
    MAX_OUTPUT_UNITS,
    PROTOCOL_CONTRACT,
    capabilities,
    inspect_content,
)


def test_capabilities_are_versioned_and_read_only() -> None:
    manifest = capabilities()

    assert manifest["contract"] == PROTOCOL_CONTRACT
    assert manifest["interface"] == "read-only"
    assert manifest["safety"]["reads_host_filesystem"] is False
    assert manifest["safety"]["persists_observations"] is False
    assert manifest["safety"]["shared_state_merge_is_stateless"] is True
    assert manifest["safety"]["shared_state_merge_persists"] is False
    assert manifest["limits"]["shared_state_document_bytes"] > 0
    assert "sv_inspect_content" in {tool["name"] for tool in manifest["tools"]}


def test_inspection_exposes_features_topology_and_latent_projection() -> None:
    report = inspect_content(
        "alpha\nbeta\ngamma",
        modality="text",
        source="fixture:notes",
        top_k=2,
        latent_dim=24,
    )

    graph = report["structural_graph"]
    assert graph["schema"] == "structural-vision.observation-graph.v1"
    assert graph["unit_count"] == 4
    assert graph["relationship_count"] >= 3
    assert all(len(unit["latent_vector"]) == 24 for unit in graph["units"])
    assert all("features" in unit and "provenance" in unit for unit in graph["units"])
    assert graph["relationships"]
    assert report["attention"]["targets"]
    assert report["peer_contract"]["source_content_included"] is False
    assert "alpha\nbeta\ngamma" not in str(report)


def test_base64_json_inspection_preserves_json_structure() -> None:
    source = b'{"project":"structural","items":[1,2,3]}'
    report = inspect_content(
        base64.b64encode(source).decode("ascii"),
        encoding="base64",
        modality="json",
    )

    assert report["modality"] == "json"
    assert any(unit["kind"] == "json_object" for unit in report["structural_graph"]["units"])
    assert any(edge["kind"] == "contains" for edge in report["structural_graph"]["relationships"])


def test_invalid_base64_is_rejected() -> None:
    with pytest.raises(ValueError, match="strict, valid base64"):
        inspect_content("not valid base64!", encoding="base64", modality="bytes")


def test_input_size_is_bounded() -> None:
    with pytest.raises(ValueError, match="input limit"):
        inspect_content("x" * (MAX_INPUT_BYTES + 1), modality="text")


def test_output_unit_count_is_bounded() -> None:
    content = "line\n" * MAX_OUTPUT_UNITS
    with pytest.raises(ValueError, match="peer interface limit"):
        inspect_content(content, modality="text")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"top_k": -1}, "top_k"),
        ({"top_k": 65}, "top_k"),
        ({"latent_dim": 0}, "latent_dim"),
        ({"latent_dim": 257}, "latent_dim"),
        ({"source": ""}, "source"),
        ({"source": "bad\nlabel"}, "control characters"),
        ({"modality": "unknown"}, "unsupported modality"),
    ],
)
def test_request_parameters_are_validated(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        inspect_content("hello", **kwargs)


def test_mcp_server_can_be_constructed_with_the_optional_sdk() -> None:
    pytest.importorskip("mcp")
    from structural_vision.mcp_server import create_mcp_server

    server = create_mcp_server()
    assert server is not None


def test_http_transport_rejects_non_loopback_before_server_creation() -> None:
    from structural_vision.mcp_server import run_mcp_server

    with pytest.raises(ValueError, match="restricted to loopback"):
        run_mcp_server(transport="streamable-http", host="0.0.0.0")


def test_mcp_peer_can_discover_and_call_inspection_tool() -> None:
    import asyncio

    mcp = pytest.importorskip("mcp")
    from mcp import Client
    from structural_vision.mcp_server import create_mcp_server

    server = create_mcp_server()

    async def exercise_peer() -> tuple[list[str], object]:
        async with Client(server, raise_exceptions=True) as client:
            tool_result = await client.list_tools()
            names = [tool.name for tool in tool_result.tools]
            result = await client.call_tool(
                "sv_inspect_content",
                {"content": "alpha\nbeta", "modality": "text"},
            )
            return names, result

    names, result = asyncio.run(exercise_peer())
    assert "sv_capabilities" in names
    assert "sv_inspect_content" in names
    assert "sv_compare_structural_state" in names
    assert "sv_merge_structural_state" in names
    assert result.is_error is False
    assert result.structured_content["peer_contract"]["schema"] == PROTOCOL_CONTRACT
    assert result.structured_content["structural_graph"]["unit_count"] == 3

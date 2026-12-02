import asyncio
import json

import pytest

from structural_vision.contracts import (
    EpistemicStatus,
    GroundRef,
    ObserverIntention,
    RealizerSpec,
    RepresentationRef,
    SourceRef,
    SourceScope,
)
from structural_vision.exchange import PeerIdentity, SharedStructuralState, StructuralContribution
from structural_vision.mcp_server import compare_structural_state, merge_structural_states


def make_state(peer_id: str, result: str) -> SharedStructuralState:
    source = SourceRef.from_bytes(
        b"peer-shared-source",
        source_id="fixture:peer-shared-source",
        revision="1",
        scope=SourceScope.COMPLETE_INLINE_BYTES,
    )
    ground = GroundRef("fixture-ground", "1", "a" * 64)
    representation = RepresentationRef.from_payload(
        "fixture-representation", "1", {"schema": "graph.v1"}
    )
    intention = ObserverIntention(
        ground=ground,
        subject=source,
        task="compare",
        observation={"field": "graph"},
        coordinate_domain="graph.v1",
    )
    contribution = StructuralContribution.create(
        peer=PeerIdentity(peer_id, "test-agent", "1"),
        source=source,
        representation=representation,
        ground=ground,
        intention=intention,
        realizer=RealizerSpec("test-realizer", "1", ("graph.v1",)),
        status=EpistemicStatus.HEURISTIC,
        evidence_scope="fixture",
        payload_schema="graph.v1",
        payload={"interpretation": result},
    )
    return SharedStructuralState.empty(source).add(contribution)


def test_mcp_stateless_tools_compare_and_merge_peer_states() -> None:
    left = make_state("peer-a", "structure-a")
    right = make_state("peer-b", "structure-b")

    merged = merge_structural_states(left.to_json(), right.to_json())
    merged_json = json.dumps(merged["state"], sort_keys=True, separators=(",", ":"))
    comparison = compare_structural_state(merged_json)
    restored = SharedStructuralState.from_json(merged_json)

    assert restored.state_digest == merged["state"]["state_digest"]
    assert merged["comparisons"][0]["relation"] == "divergence"
    assert comparison["comparisons"][0]["relation"] == "divergence"
    assert comparison["contribution_count"] == 2


def test_mcp_client_discovers_shared_state_tools() -> None:
    pytest.importorskip("mcp")
    from mcp import Client
    from structural_vision.mcp_server import create_mcp_server

    server = create_mcp_server()

    async def discover_and_call() -> tuple[list[str], object, object]:
        async with Client(server, raise_exceptions=True) as client:
            listed = await client.list_tools()
            names = [tool.name for tool in listed.tools]
            left = make_state("peer-a", "structure-a")
            right = make_state("peer-b", "structure-b")
            merged = await client.call_tool(
                "sv_merge_structural_state",
                {
                    "left_state_json": left.to_json(),
                    "right_state_json": right.to_json(),
                },
            )
            state_json = json.dumps(
                merged.structured_content["state"],
                sort_keys=True,
                separators=(",", ":"),
            )
            comparison = await client.call_tool(
                "sv_compare_structural_state",
                {"state_json": state_json},
            )
            return names, merged, comparison

    names, merged, comparison = asyncio.run(discover_and_call())
    assert "sv_compare_structural_state" in names
    assert "sv_merge_structural_state" in names
    assert merged.is_error is False
    assert comparison.is_error is False
    assert merged.structured_content["comparisons"][0]["relation"] == "divergence"
    assert comparison.structured_content["comparisons"][0]["relation"] == "divergence"

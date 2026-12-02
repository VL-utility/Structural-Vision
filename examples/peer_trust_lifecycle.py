"""Exercise Structural Vision as a small multi-agent peer federation.

Install and run:
    python -m pip install -e ".[agents,security]"
    python examples/peer_trust_lifecycle.py

The script uses two independently keyed peers, a signed trust authority,
PersistentStructuralMemory-backed admission, key rotation, revocation, the
structural observer, and the live in-process MCP server. No network service
or hidden trust configuration is created.
"""
from __future__ import annotations

import asyncio
import json
import tempfile
import time
from pathlib import Path

from mcp import Client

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
from structural_vision.memory import PersistentStructuralMemory
from structural_vision.mcp_server import create_mcp_server, inspect_content
from structural_vision.peer_auth import PeerSigningKey
from structural_vision.peer_trust import (
    PeerTrustError,
    PeerTrustStore,
    build_peer_trust_record,
    build_signed_peer_key_transition,
    build_signed_peer_trust_registry,
)


GRANTS = ["structural.contribution.submit", "structural.state.exchange"]


def make_contribution(peer_id: str, interpretation: str) -> StructuralContribution:
    source = SourceRef.from_bytes(
        b"shared source: two peers observe the same structural subject",
        source_id="demo:shared-structural-subject",
        revision="1",
        scope=SourceScope.COMPLETE_INLINE_BYTES,
    )
    ground = GroundRef("demo-ground", "1", "a" * 64)
    representation = RepresentationRef.from_payload(
        "demo-graph", "1", {"schema": "demo.graph.v1"}
    )
    intention = ObserverIntention(
        ground=ground,
        subject=source,
        task="independently describe source structure",
        observation={"view": "nodes-and-edges"},
        coordinate_domain="demo.graph.v1",
    )
    return StructuralContribution.create(
        peer=PeerIdentity(peer_id, "structural-vision-peer", "0.1"),
        source=source,
        representation=representation,
        ground=ground,
        intention=intention,
        realizer=RealizerSpec("demo-graph-realizer", "1", ("demo.graph.v1",)),
        status=EpistemicStatus.HEURISTIC,
        evidence_scope="complete-inline-demo-source",
        payload_schema="demo.graph.v1",
        payload={
            "interpretation": interpretation,
            "nodes": ["source", "middle", "target"],
        },
    )


def make_registry(authority, peers, *, version, previous, issued):
    return build_signed_peer_trust_registry(
        registry_id="structural-vision-demo",
        version=version,
        previous_registry_digest=previous,
        authority_id="demo-operations-root",
        authority_keypair=authority,
        peers=peers,
        issued_at_epoch_ms=issued,
        expires_at_epoch_ms=issued + 86_400_000,
    )


async def exercise_mcp(registry: dict, authority: PeerSigningKey, signed, state_json: str) -> None:
    server = create_mcp_server()
    async with Client(server, raise_exceptions=True) as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}
        required = {
            "sv_capabilities",
            "sv_inspect_content",
            "sv_inspect_peer_registry",
            "sv_check_sequenced_contribution",
            "sv_merge_structural_state",
            "sv_compare_structural_state",
        }
        assert required.issubset(tools)

        observed = await client.call_tool(
            "sv_inspect_content",
            {
                "content": "source -> middle\nmiddle -> target",
                "encoding": "utf-8",
                "modality": "text",
                "source": "demo:live-mcp-inspection",
                "top_k": 4,
                "latent_dim": 16,
            },
        )
        assert observed.is_error is False
        print("MCP structural units:", observed.structured_content["structural_graph"]["unit_count"])

        registry_report = await client.call_tool(
            "sv_inspect_peer_registry",
            {
                "registry_json": json.dumps(registry, sort_keys=True, separators=(",", ":")),
                "trusted_authority_id": "demo-operations-root",
                "trusted_authority_public_key_hex": authority.public_key_hex,
            },
        )
        assert registry_report.structured_content["verified"] is True
        print(
            "MCP registry:",
            registry_report.structured_content["registry_id"],
            "version",
            registry_report.structured_content["version"],
        )

        preflight = await client.call_tool(
            "sv_check_sequenced_contribution",
            {
                "signed_contribution_json": signed.to_json(),
                "registry_json": json.dumps(registry, sort_keys=True, separators=(",", ":")),
                "trusted_authority_id": "demo-operations-root",
                "trusted_authority_public_key_hex": authority.public_key_hex,
            },
        )
        assert preflight.structured_content["signature_valid"] is True
        assert preflight.structured_content["admitted"] is False
        print("MCP sequenced preflight:", preflight.structured_content["persistent_replay_admission"])

        comparison = await client.call_tool(
            "sv_compare_structural_state",
            {"state_json": state_json},
        )
        assert comparison.structured_content["comparisons"][0]["relation"] == "divergence"
        print("MCP shared-state comparison:", comparison.structured_content["comparisons"][0]["relation"])


def main() -> None:
    now = int(time.time() * 1000)
    authority = PeerSigningKey.generate()
    peer_a_key = PeerSigningKey.generate()
    peer_b_key = PeerSigningKey.generate()
    with tempfile.TemporaryDirectory(prefix="sv-peer-trust-") as temp:
        memory_root = Path(temp) / "memory"
        memory = PersistentStructuralMemory(memory_root)
        trust = PeerTrustStore(
            memory,
            "trust:structural-vision-demo",
            trusted_authority_id="demo-operations-root",
            trusted_authority_public_key_hex=authority.public_key_hex,
        )

        peer_a = build_peer_trust_record(
            peer_id="demo-peer-a",
            public_key_hex=peer_a_key.public_key_hex,
            grants=GRANTS,
        )
        peer_b = build_peer_trust_record(
            peer_id="demo-peer-b",
            public_key_hex=peer_b_key.public_key_hex,
            grants=GRANTS,
        )
        registry_v1 = make_registry(
            authority, [peer_a, peer_b], version=1, previous=None, issued=now - 1
        )
        trust.install_registry(registry_v1, now_epoch_ms=now)

        # Use the observer first: the peers receive a bounded structural report,
        # then contribute independent, source-linked interpretations.
        observer_report = inspect_content(
            "source -> middle\nmiddle -> target",
            modality="text",
            source="demo:observer-input",
            top_k=4,
            latent_dim=16,
        )
        print("Direct observer units:", observer_report["structural_graph"]["unit_count"])

        contribution_a = make_contribution("demo-peer-a", "hierarchy-first")
        contribution_b = make_contribution("demo-peer-b", "sequence-first")
        signed_a1 = peer_a_key.sign_sequenced(contribution_a, sequence=1)
        signed_b1 = peer_b_key.sign_sequenced(contribution_b, sequence=1)
        admitted_a = trust.admit_signed_contribution(signed_a1, now_epoch_ms=now)
        admitted_b = trust.admit_signed_contribution(signed_b1, now_epoch_ms=now)

        state = SharedStructuralState.empty(contribution_a.subject)
        state = state.add(admitted_a.contribution).add(admitted_b.contribution)
        assert state.comparisons[0].relation == "divergence"
        print("Independent peer contributions:", len(state.contributions))
        print("Comparison relation:", state.comparisons[0].relation)

        try:
            trust.admit_signed_contribution(signed_a1, now_epoch_ms=now)
        except PeerTrustError as exc:
            print("Replay correctly refused:", exc)

        # Rotate peer A; the old and replacement keys must both sign the transition.
        peer_a_next_key = PeerSigningKey.generate()
        transition = build_signed_peer_key_transition(
            peer_id=peer_a["peer_id"],
            from_generation=1,
            previous_public_key_hex=peer_a_key.public_key_hex,
            next_public_key_hex=peer_a_next_key.public_key_hex,
            previous_keypair=peer_a_key,
            next_keypair=peer_a_next_key,
            last_sequence_old_key=trust.sequence_high_water("demo-peer-a", now_epoch_ms=now),
            issued_at_epoch_ms=now + 100,
        )
        peer_a_v2 = build_peer_trust_record(
            peer_id="demo-peer-a",
            generation=2,
            genesis_public_key_hex=peer_a_key.public_key_hex,
            public_key_hex=peer_a_next_key.public_key_hex,
            grants=GRANTS,
            transition_chain=[transition],
            last_sequence=1,
        )
        peer_b_current = build_peer_trust_record(
            peer_id="demo-peer-b",
            generation=peer_b["generation"],
            genesis_public_key_hex=peer_b["genesis_public_key_hex"],
            public_key_hex=peer_b["public_key_hex"],
            grants=peer_b["grants"],
            transition_chain=peer_b["transition_chain"],
            last_sequence=trust.sequence_high_water("demo-peer-b", now_epoch_ms=now),
        )
        registry_v2 = make_registry(
            authority,
            [peer_a_v2, peer_b_current],
            version=2,
            previous=registry_v1["registry_digest"],
            issued=now + 200,
        )
        trust.install_registry(registry_v2, now_epoch_ms=now + 201)
        contribution_a2 = make_contribution("demo-peer-a", "hierarchy-first-after-rotation")
        signed_a2 = peer_a_next_key.sign_sequenced(
            contribution_a2,
            sequence=2,
            key_generation=2,
        )
        admitted_a2 = trust.admit_signed_contribution(signed_a2, now_epoch_ms=now + 202)
        print("Key rotation admitted generation:", admitted_a2.receipt.key_generation)
        peer_a_v2_current = build_peer_trust_record(
            peer_id="demo-peer-a",
            generation=peer_a_v2["generation"],
            genesis_public_key_hex=peer_a_v2["genesis_public_key_hex"],
            public_key_hex=peer_a_v2["public_key_hex"],
            grants=peer_a_v2["grants"],
            transition_chain=peer_a_v2["transition_chain"],
            last_sequence=2,
        )

        # Revocation is explicit and terminal for the peer ID.
        peer_b_revoked = build_peer_trust_record(
            peer_id="demo-peer-b",
            generation=1,
            genesis_public_key_hex=peer_b_key.public_key_hex,
            public_key_hex=peer_b_key.public_key_hex,
            grants=GRANTS,
            last_sequence=1,
            status="revoked",
            revoked_at_epoch_ms=now + 300,
        )
        registry_v3 = make_registry(
            authority,
            [peer_a_v2_current, peer_b_revoked],
            version=3,
            previous=registry_v2["registry_digest"],
            issued=now + 400,
        )
        trust.install_registry(registry_v3, now_epoch_ms=now + 401)
        try:
            trust.admit_signed_contribution(
                peer_b_key.sign_sequenced(
                    make_contribution("demo-peer-b", "revoked submission"),
                    sequence=2,
                ),
                now_epoch_ms=now + 402,
            )
        except PeerTrustError as exc:
            print("Revoked peer correctly refused:", exc)

        memory.checkpoint()
        reopened_memory = PersistentStructuralMemory(memory_root)
        reopened = PeerTrustStore(
            reopened_memory,
            "trust:structural-vision-demo",
            trusted_authority_id="demo-operations-root",
            trusted_authority_public_key_hex=authority.public_key_hex,
        )
        assert reopened.current_registry(now_epoch_ms=now + 500)["version"] == 3
        assert reopened.sequence_high_water("demo-peer-a", now_epoch_ms=now + 500) == 2
        print("Crash/restart restored registry version 3 and peer-a sequence 2.")

        # Finally, use the actual in-process MCP server to inspect structure,
        # verify the signed registry, preflight a new signed result, and compare
        # the same portable shared state.
        next_contribution = make_contribution("demo-peer-a", "another structural view")
        next_signed = peer_a_next_key.sign_sequenced(
            next_contribution,
            sequence=3,
            key_generation=2,
        )
        asyncio.run(
            exercise_mcp(
                registry_v3,
                authority,
                next_signed,
                state.to_json(),
            )
        )


if __name__ == "__main__":
    main()

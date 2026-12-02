from __future__ import annotations

import asyncio
import json
import time
from copy import deepcopy

import pytest

from structural_vision import (
    EpistemicStatus,
    GroundRef,
    ObserverIntention,
    PeerIdentity,
    PeerSigningKey,
    PersistentStructuralMemory,
    RealizerSpec,
    RepresentationRef,
    SharedStructuralState,
    SourceRef,
    SourceScope,
    StructuralContribution,
)
from structural_vision.contracts import ContractError
from structural_vision.peer_trust import (
    PeerTrustError,
    PeerTrustStore,
    SequencedSignedContribution,
    build_peer_trust_record,
    build_signed_peer_key_transition,
    build_signed_peer_trust_registry,
    verify_peer_key_transition,
    verify_signed_peer_trust_registry,
)


GRANTS = ["structural.contribution.submit", "structural.state.exchange"]


def _now() -> int:
    return int(time.time() * 1000)


def _key(seed: int) -> PeerSigningKey:
    return PeerSigningKey.from_seed(bytes([seed]) * 32)


def _pin(peer_id: str, key: PeerSigningKey, *, grants: list[str] | None = None) -> dict:
    return build_peer_trust_record(
        peer_id=peer_id,
        public_key_hex=key.public_key_hex,
        grants=GRANTS if grants is None else grants,
    )


def _registry(
    authority: PeerSigningKey,
    peers: list[dict],
    *,
    version: int,
    previous: str | None,
    issued: int,
) -> dict:
    return build_signed_peer_trust_registry(
        registry_id="structural-vision-test-peers",
        version=version,
        previous_registry_digest=previous,
        authority_id="test-operations-root",
        authority_keypair=authority,
        peers=peers,
        issued_at_epoch_ms=issued,
        expires_at_epoch_ms=issued + 86_400_000,
    )


def _rotate(
    old_record: dict,
    old_key: PeerSigningKey,
    new_key: PeerSigningKey,
    *,
    last_sequence: int,
    issued: int,
) -> tuple[dict, dict]:
    previous = old_record["transition_chain"][-1]["transition_digest"] if old_record["transition_chain"] else None
    transition = build_signed_peer_key_transition(
        peer_id=old_record["peer_id"],
        from_generation=old_record["generation"],
        previous_public_key_hex=old_record["public_key_hex"],
        next_public_key_hex=new_key.public_key_hex,
        previous_keypair=old_key,
        next_keypair=new_key,
        last_sequence_old_key=last_sequence,
        previous_transition_digest=previous,
        issued_at_epoch_ms=issued,
    )
    record = build_peer_trust_record(
        peer_id=old_record["peer_id"],
        generation=old_record["generation"] + 1,
        genesis_public_key_hex=old_record["genesis_public_key_hex"],
        public_key_hex=new_key.public_key_hex,
        grants=old_record["grants"],
        transition_chain=[*old_record["transition_chain"], transition],
        last_sequence=last_sequence,
    )
    return record, transition


def _contribution(peer_id: str, interpretation: str) -> StructuralContribution:
    source = SourceRef.from_bytes(
        b"same structural subject for independent peers",
        source_id="fixture:multi-peer-source",
        revision="1",
        scope=SourceScope.COMPLETE_INLINE_BYTES,
    )
    ground = GroundRef("multi-peer-ground", "1", "a" * 64)
    representation = RepresentationRef.from_payload(
        "common-structural-graph", "1", {"schema": "fixture.graph.v1"}
    )
    intention = ObserverIntention(
        ground=ground,
        subject=source,
        task="independently interpret the source structure",
        observation={"view": "nodes-and-edges"},
        coordinate_domain="fixture.graph.v1",
    )
    return StructuralContribution.create(
        peer=PeerIdentity(peer_id, "structural-vision-test-peer", "1"),
        source=source,
        representation=representation,
        ground=ground,
        intention=intention,
        realizer=RealizerSpec("fixture-graph-realizer", "1", ("fixture.graph.v1",)),
        status=EpistemicStatus.HEURISTIC,
        evidence_scope="complete-inline-test-fixture",
        payload_schema="fixture.graph.v1",
        payload={"interpretation": interpretation, "nodes": ["a", "b"]},
    )


def _store(tmp_path, authority: PeerSigningKey, registry: dict, now: int) -> PeerTrustStore:
    memory = PersistentStructuralMemory(tmp_path / "peer-trust-memory")
    trust = PeerTrustStore(
        memory,
        "trust:structural-vision-test-peers",
        trusted_authority_id="test-operations-root",
        trusted_authority_public_key_hex=authority.public_key_hex,
    )
    trust.install_registry(registry, now_epoch_ms=now)
    return trust


def test_dual_signed_transition_requires_both_keys_and_preserves_sequence_floor() -> None:
    old_key, new_key = _key(1), _key(2)
    old = _pin("peer-rotation", old_key)
    transition = build_signed_peer_key_transition(
        peer_id=old["peer_id"],
        from_generation=1,
        previous_public_key_hex=old_key.public_key_hex,
        next_public_key_hex=new_key.public_key_hex,
        previous_keypair=old_key,
        next_keypair=new_key,
        last_sequence_old_key=12,
        issued_at_epoch_ms=_now(),
    )

    verified = verify_peer_key_transition(
        transition,
        expected_peer_id="peer-rotation",
        expected_generation=1,
        expected_public_key_hex=old_key.public_key_hex,
        expected_previous_transition_digest=None,
        minimum_last_sequence=12,
    )
    assert verified["generation"] == 2
    assert verified["sequence_floor"] == 13

    with pytest.raises(PeerTrustError, match="sequence"):
        verify_peer_key_transition(
            transition,
            expected_peer_id="peer-rotation",
            expected_generation=1,
            expected_public_key_hex=old_key.public_key_hex,
            expected_previous_transition_digest=None,
            minimum_last_sequence=13,
        )

    forged_old_key = _key(3)
    with pytest.raises(PeerTrustError, match="retiring signer"):
        build_signed_peer_key_transition(
            peer_id=old["peer_id"],
            from_generation=1,
            previous_public_key_hex=old_key.public_key_hex,
            next_public_key_hex=new_key.public_key_hex,
            previous_keypair=forged_old_key,
            next_keypair=new_key,
            last_sequence_old_key=12,
            issued_at_epoch_ms=_now(),
        )

    tampered = deepcopy(transition)
    tampered["next_key_signature_hex"] = "0" * 128
    with pytest.raises(PeerTrustError, match="replacement peer key"):
        verify_peer_key_transition(
            tampered,
            expected_peer_id="peer-rotation",
            expected_generation=1,
            expected_public_key_hex=old_key.public_key_hex,
            expected_previous_transition_digest=None,
        )


def test_registry_verification_rejects_wrong_root_tampering_and_expiry() -> None:
    now = _now()
    authority, peer_key = _key(10), _key(11)
    record = _pin("peer-registry", peer_key)
    registry = _registry(authority, [record], version=1, previous=None, issued=now - 10)

    verified = verify_signed_peer_trust_registry(
        registry,
        trusted_authority_id="test-operations-root",
        trusted_authority_public_key_hex=authority.public_key_hex,
        now_epoch_ms=now,
    )
    assert verified["registry_digest"] == registry["registry_digest"]

    with pytest.raises(PeerTrustError, match="authority key"):
        verify_signed_peer_trust_registry(
            registry,
            trusted_authority_id="test-operations-root",
            trusted_authority_public_key_hex=_key(12).public_key_hex,
            now_epoch_ms=now,
        )

    tampered = deepcopy(registry)
    tampered["peers"][0]["grants"] = ["structural.state.exchange"]
    with pytest.raises(PeerTrustError, match="digest"):
        verify_signed_peer_trust_registry(
            tampered,
            trusted_authority_id="test-operations-root",
            trusted_authority_public_key_hex=authority.public_key_hex,
            now_epoch_ms=now,
        )

    with pytest.raises(PeerTrustError, match="expired"):
        verify_signed_peer_trust_registry(
            registry,
            trusted_authority_id="test-operations-root",
            trusted_authority_public_key_hex=authority.public_key_hex,
            now_epoch_ms=registry["expires_at_epoch_ms"] + 1,
        )


def test_two_peers_diverge_then_rotate_revoke_and_survive_memory_restart(tmp_path) -> None:
    now = _now()
    authority = _key(20)
    peer_a_key, peer_b_key, peer_a_next_key = _key(21), _key(22), _key(23)
    peer_a = _pin("peer-a", peer_a_key)
    peer_b = _pin("peer-b", peer_b_key)
    registry_v1 = _registry(authority, [peer_b, peer_a], version=1, previous=None, issued=now - 10)

    memory_root = tmp_path / "peer-trust-memory"
    memory = PersistentStructuralMemory(memory_root)
    store = PeerTrustStore(
        memory,
        "trust:multi-agent-demo",
        trusted_authority_id="test-operations-root",
        trusted_authority_public_key_hex=authority.public_key_hex,
    )
    store.install_registry(registry_v1, now_epoch_ms=now)

    contribution_a = _contribution("peer-a", "hierarchy-first")
    contribution_b = _contribution("peer-b", "sequence-first")
    signed_a1 = peer_a_key.sign_sequenced(contribution_a, sequence=1)
    signed_b1 = peer_b_key.sign_sequenced(contribution_b, sequence=1)

    admitted_a = store.admit_signed_contribution(signed_a1, now_epoch_ms=now)
    admitted_b = store.admit_signed_contribution(signed_b1, now_epoch_ms=now)
    assert admitted_a.receipt.sequence == 1
    assert admitted_b.receipt.sequence == 1

    state = SharedStructuralState.empty(contribution_a.subject)
    state = state.add(admitted_a.contribution).add(admitted_b.contribution)
    assert len(state.contributions) == 2
    assert state.comparisons[0].relation == "divergence"
    assert len(state.comparisons[0].output_digests) == 2

    with pytest.raises(PeerTrustError, match="replayed"):
        store.admit_signed_contribution(signed_a1, now_epoch_ms=now)

    # Rotate peer-a with old-key authorization and new-key proof of possession.
    peer_a_v2, transition = _rotate(
        peer_a,
        peer_a_key,
        peer_a_next_key,
        last_sequence=store.sequence_high_water("peer-a", now_epoch_ms=now),
        issued=now + 100,
    )
    peer_b_current = build_peer_trust_record(
        peer_id="peer-b",
        generation=peer_b["generation"],
        genesis_public_key_hex=peer_b["genesis_public_key_hex"],
        public_key_hex=peer_b["public_key_hex"],
        grants=peer_b["grants"],
        transition_chain=peer_b["transition_chain"],
        last_sequence=store.sequence_high_water("peer-b", now_epoch_ms=now),
    )
    registry_v2 = _registry(
        authority,
        [peer_a_v2, peer_b_current],
        version=2,
        previous=registry_v1["registry_digest"],
        issued=now + 200,
    )
    store.install_registry(registry_v2, now_epoch_ms=now + 201)
    assert store.peer_record("peer-a", now_epoch_ms=now + 202)["generation"] == 2
    assert transition["new_sequence_floor"] == 2
    assert store.sequence_high_water("peer-a", now_epoch_ms=now + 202) == 1

    contribution_a2 = _contribution("peer-a", "hierarchy-first-with-new-key")
    signed_a2 = peer_a_next_key.sign_sequenced(
        contribution_a2,
        sequence=2,
        key_generation=2,
    )
    admitted_a2 = store.admit_signed_contribution(signed_a2, now_epoch_ms=now + 202)
    assert admitted_a2.receipt.key_generation == 2
    assert store.sequence_high_water("peer-a", now_epoch_ms=now + 203) == 2
    peer_a_v2_current = build_peer_trust_record(
        peer_id="peer-a",
        generation=peer_a_v2["generation"],
        genesis_public_key_hex=peer_a_v2["genesis_public_key_hex"],
        public_key_hex=peer_a_v2["public_key_hex"],
        grants=peer_a_v2["grants"],
        transition_chain=peer_a_v2["transition_chain"],
        last_sequence=2,
    )

    # The retiring key cannot submit after the registry has advanced.
    stale_key_submission = peer_a_key.sign_sequenced(
        _contribution("peer-a", "old-key-after-rotation"),
        sequence=2,
        key_generation=1,
    )
    with pytest.raises(PeerTrustError, match="active peer key"):
        store.admit_signed_contribution(stale_key_submission, now_epoch_ms=now + 204)

    # Revoke peer-b explicitly; registry membership is retained and reactivation is terminally refused.
    peer_b_revoked = build_peer_trust_record(
        peer_id="peer-b",
        generation=peer_b["generation"],
        genesis_public_key_hex=peer_b["genesis_public_key_hex"],
        public_key_hex=peer_b["public_key_hex"],
        grants=peer_b["grants"],
        last_sequence=1,
        status="revoked",
        revoked_at_epoch_ms=now + 300,
    )
    registry_v3 = _registry(
        authority,
        [peer_a_v2_current, peer_b_revoked],
        version=3,
        previous=registry_v2["registry_digest"],
        issued=now + 400,
    )
    store.install_registry(registry_v3, now_epoch_ms=now + 401)
    with pytest.raises(PeerTrustError, match="revoked"):
        store.admit_signed_contribution(
            peer_b_key.sign_sequenced(_contribution("peer-b", "revoked-peer"), sequence=2),
            now_epoch_ms=now + 402,
        )

    reactivated_peer_b = _pin("peer-b", peer_b_key)
    registry_v4 = _registry(
        authority,
        [peer_a_v2_current, reactivated_peer_b],
        version=4,
        previous=registry_v3["registry_digest"],
        issued=now + 500,
    )
    with pytest.raises(PeerTrustError, match="reactivated"):
        store.install_registry(registry_v4, now_epoch_ms=now + 501)

    memory.checkpoint()
    reopened_memory = PersistentStructuralMemory(memory_root)
    reopened = PeerTrustStore(
        reopened_memory,
        "trust:multi-agent-demo",
        trusted_authority_id="test-operations-root",
        trusted_authority_public_key_hex=authority.public_key_hex,
    )
    latest = reopened.current_registry(now_epoch_ms=now + 600)
    assert latest["version"] == 3
    assert reopened.sequence_high_water("peer-a", now_epoch_ms=now + 600) == 2
    assert reopened.sequence_high_water("peer-b", now_epoch_ms=now + 600) == 1
    assert reopened.peer_record("peer-b", now_epoch_ms=now + 600)["status"] == "revoked"


def test_registry_install_rejects_forks_peer_removal_and_unlinked_rotation(tmp_path) -> None:
    now = _now()
    authority = _key(30)
    peer_key, other_key = _key(31), _key(32)
    peer = _pin("peer-stable", peer_key)
    registry_v1 = _registry(authority, [peer], version=1, previous=None, issued=now - 10)
    memory = PersistentStructuralMemory(tmp_path / "registry")
    store = PeerTrustStore(
        memory,
        "trust:registry",
        trusted_authority_id="test-operations-root",
        trusted_authority_public_key_hex=authority.public_key_hex,
    )
    store.install_registry(registry_v1, now_epoch_ms=now)

    removed = _registry(
        authority,
        [],
        version=2,
        previous=registry_v1["registry_digest"],
        issued=now + 10,
    )
    with pytest.raises(PeerTrustError, match="revoked, not removed"):
        store.install_registry(removed, now_epoch_ms=now + 11)

    unlinked_record = _pin("peer-stable", other_key)
    unlinked = _registry(
        authority,
        [unlinked_record],
        version=2,
        previous=registry_v1["registry_digest"],
        issued=now + 20,
    )
    with pytest.raises(PeerTrustError, match="genesis|transition"):
        store.install_registry(unlinked, now_epoch_ms=now + 21)

    fork = _registry(
        authority,
        [peer],
        version=2,
        previous="f" * 64,
        issued=now + 30,
    )
    with pytest.raises(PeerTrustError, match="predecessor"):
        store.install_registry(fork, now_epoch_ms=now + 31)


def test_registry_can_advance_sequence_high_water_without_erasing_local_admission_history(tmp_path) -> None:
    now = _now()
    authority, peer_key = _key(44), _key(45)
    peer_v1 = _pin("peer-watermark", peer_key)
    registry_v1 = _registry(authority, [peer_v1], version=1, previous=None, issued=now - 10)
    store = _store(tmp_path, authority, registry_v1, now)

    first = peer_key.sign_sequenced(_contribution("peer-watermark", "first"), sequence=1)
    store.admit_signed_contribution(first, now_epoch_ms=now)
    assert store.sequence_high_water("peer-watermark", now_epoch_ms=now) == 1

    # An authority-signed snapshot may advance the sequence floor/high-water
    # after an external audit or recovery. The prior local admission record
    # remains a valid historical fact, although it is no longer the high-water.
    peer_v2 = build_peer_trust_record(
        peer_id="peer-watermark",
        generation=1,
        genesis_public_key_hex=peer_key.public_key_hex,
        public_key_hex=peer_key.public_key_hex,
        grants=GRANTS,
        last_sequence=2,
    )
    registry_v2 = _registry(
        authority,
        [peer_v2],
        version=2,
        previous=registry_v1["registry_digest"],
        issued=now + 100,
    )
    store.install_registry(registry_v2, now_epoch_ms=now + 101)
    assert store.sequence_high_water("peer-watermark", now_epoch_ms=now + 102) == 2

    rolled_back_peer = build_peer_trust_record(
        peer_id="peer-watermark",
        generation=1,
        genesis_public_key_hex=peer_key.public_key_hex,
        public_key_hex=peer_key.public_key_hex,
        grants=GRANTS,
        last_sequence=1,
    )
    registry_v3_rollback = _registry(
        authority,
        [rolled_back_peer],
        version=3,
        previous=registry_v2["registry_digest"],
        issued=now + 200,
    )
    with pytest.raises(PeerTrustError, match="below locally admitted state"):
        store.install_registry(registry_v3_rollback, now_epoch_ms=now + 201)
    assert store.current_registry(now_epoch_ms=now + 202)["version"] == 2

    with pytest.raises(PeerTrustError, match="replayed"):
        store.admit_signed_contribution(
            peer_key.sign_sequenced(_contribution("peer-watermark", "below-watermark"), sequence=2),
            now_epoch_ms=now + 102,
        )


def test_scope_denial_and_sequence_floor_are_enforced(tmp_path) -> None:
    now = _now()
    authority, limited_key = _key(40), _key(41)
    limited = _pin("peer-limited", limited_key, grants=["structural.state.exchange"])
    registry = _registry(authority, [limited], version=1, previous=None, issued=now - 10)
    store = _store(tmp_path, authority, registry, now)

    with pytest.raises(PeerTrustError, match="lacks structural.contribution.submit"):
        store.admit_signed_contribution(
            limited_key.sign_sequenced(_contribution("peer-limited", "not-authorized"), sequence=1),
            now_epoch_ms=now,
        )


def test_registry_and_sequenced_envelope_are_strict_json() -> None:
    with pytest.raises(PeerTrustError, match="duplicate"):
        verify_signed_peer_trust_registry(
            '{"schema":"a","schema":"b"}',
            trusted_authority_id="root",
            trusted_authority_public_key_hex="a" * 64,
        )
    with pytest.raises(PeerTrustError, match="duplicate"):
        SequencedSignedContribution.from_json('{"schema":"a","schema":"b"}')


def test_mcp_peers_use_the_live_observer_exchange_registry_and_preflight_tools(tmp_path) -> None:
    pytest.importorskip("mcp")
    from mcp import Client

    from structural_vision.mcp_server import create_mcp_server

    now = _now()
    authority = _key(50)
    peer_a_key, peer_b_key = _key(51), _key(52)
    record_a, record_b = _pin("mcp-peer-a", peer_a_key), _pin("mcp-peer-b", peer_b_key)
    registry = _registry(authority, [record_a, record_b], version=1, previous=None, issued=now - 10)
    store = _store(tmp_path, authority, registry, now)

    contribution_a = _contribution("mcp-peer-a", "mcp-interpretation-a")
    contribution_b = _contribution("mcp-peer-b", "mcp-interpretation-b")
    admitted_a = store.admit_signed_contribution(
        peer_a_key.sign_sequenced(contribution_a, sequence=1),
        now_epoch_ms=now,
    )
    admitted_b = store.admit_signed_contribution(
        peer_b_key.sign_sequenced(contribution_b, sequence=1),
        now_epoch_ms=now,
    )
    left = SharedStructuralState.empty(contribution_a.subject).add(admitted_a.contribution)
    right = SharedStructuralState.empty(contribution_b.subject).add(admitted_b.contribution)
    server = create_mcp_server()

    async def use_mcp():
        async with Client(server, raise_exceptions=True) as client:
            manifest = await client.call_tool("sv_capabilities", {})
            names = {tool.name for tool in (await client.list_tools()).tools}
            inspect = await client.call_tool(
                "sv_inspect_content",
                {
                    "content": "alpha -> beta\nbeta -> gamma",
                    "encoding": "utf-8",
                    "modality": "text",
                    "source": "mcp-live-use",
                    "top_k": 4,
                    "latent_dim": 16,
                },
            )
            registry_result = await client.call_tool(
                "sv_inspect_peer_registry",
                {
                    "registry_json": json.dumps(registry, sort_keys=True, separators=(",", ":")),
                    "trusted_authority_id": "test-operations-root",
                    "trusted_authority_public_key_hex": authority.public_key_hex,
                },
            )
            preflight = await client.call_tool(
                "sv_check_sequenced_contribution",
                {
                    "signed_contribution_json": peer_a_key.sign_sequenced(
                        _contribution("mcp-peer-a", "mcp-interpretation-a"),
                        sequence=1,
                    ).to_json(),
                    "registry_json": json.dumps(registry, sort_keys=True, separators=(",", ":")),
                    "trusted_authority_id": "test-operations-root",
                    "trusted_authority_public_key_hex": authority.public_key_hex,
                },
            )
            merged = await client.call_tool(
                "sv_merge_structural_state",
                {
                    "left_state_json": left.to_json(),
                    "right_state_json": right.to_json(),
                },
            )
            merged_json = json.dumps(
                merged.structured_content["state"],
                sort_keys=True,
                separators=(",", ":"),
            )
            comparison = await client.call_tool(
                "sv_compare_structural_state",
                {"state_json": merged_json},
            )
            return names, manifest, inspect, registry_result, preflight, merged, comparison

    names, manifest, inspect, registry_result, preflight, merged, comparison = asyncio.run(use_mcp())
    assert {
        "sv_inspect_peer_registry",
        "sv_check_sequenced_contribution",
        "sv_inspect_content",
        "sv_merge_structural_state",
        "sv_compare_structural_state",
    }.issubset(names)
    assert inspect.is_error is False
    assert inspect.structured_content["structural_graph"]["unit_count"] >= 1
    assert registry_result.structured_content["verified"] is True
    assert preflight.structured_content["signature_valid"] is True
    assert preflight.structured_content["admitted"] is False
    assert preflight.structured_content["persistent_replay_admission"] == "not_performed"
    # Stateless preflight cannot know sequence 1 was already consumed. The
    # durable trust store rejects it even though the MCP preflight can verify
    # its signature and registry policy.
    replay = peer_a_key.sign_sequenced(
        _contribution("mcp-peer-a", "mcp-interpretation-a"),
        sequence=1,
    )
    with pytest.raises(PeerTrustError, match="replayed"):
        store.admit_signed_contribution(replay, now_epoch_ms=now)
    assert merged.is_error is False
    assert comparison.structured_content["comparisons"][0]["relation"] == "divergence"
    assert manifest.is_error is False


def test_published_peer_trust_lifecycle_example_executes_end_to_end(capsys) -> None:
    pytest.importorskip("mcp")
    import runpy
    from pathlib import Path

    example = Path(__file__).parents[1] / "examples" / "peer_trust_lifecycle.py"
    runpy.run_path(str(example), run_name="__main__")
    output = capsys.readouterr().out

    assert "Comparison relation: divergence" in output
    assert "Replay correctly refused:" in output
    assert "Key rotation admitted generation: 2" in output
    assert "Revoked peer correctly refused:" in output
    assert "Crash/restart restored registry version 3" in output
    assert "MCP registry: structural-vision-demo version 3" in output
    assert "MCP shared-state comparison: divergence" in output

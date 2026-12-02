from copy import deepcopy
import asyncio

import pytest

from structural_vision.contracts import (
    ContractError,
    EpistemicStatus,
    GroundRef,
    ObserverIntention,
    RealizerSpec,
    RepresentationRef,
    SourceRef,
    SourceScope,
)
from structural_vision.exchange import PeerIdentity, StructuralContribution
from structural_vision.peer_auth import (
    PeerSigningKey,
    PeerTrustAnchor,
    SignedContribution,
)


def make_contribution() -> StructuralContribution:
    source = SourceRef.from_bytes(
        b"authenticated structural input",
        source_id="fixture:authenticated-input",
        revision="1",
        scope=SourceScope.COMPLETE_INLINE_BYTES,
    )
    ground = GroundRef("fixture-ground", "1", "a" * 64)
    representation = RepresentationRef.from_payload(
        "fixture-representation", "1", {"schema": "fixture.graph.v1"}
    )
    intention = ObserverIntention(
        ground=ground,
        subject=source,
        task="authenticate a structural contribution",
        observation={"view": "graph"},
        coordinate_domain="fixture.graph.v1",
    )
    return StructuralContribution.create(
        peer=PeerIdentity("peer-alpha", "fixture-agent", "1"),
        source=source,
        representation=representation,
        ground=ground,
        intention=intention,
        realizer=RealizerSpec("fixture-realizer", "1", ("fixture.graph.v1",)),
        status=EpistemicStatus.HEURISTIC,
        evidence_scope="complete-inline-fixture",
        payload_schema="fixture.graph.v1",
        payload={"nodes": ["a", "b"], "edges": [["a", "b"]]},
    )


def test_rfc8032_ed25519_vector_matches_virtual_layer_compatible_signature_profile() -> None:
    # RFC 8032, Test 1. The Virtual Layer's stdlib Ed25519 implementation and
    # cryptography's Ed25519 implementation share this wire-level vector.
    seed = bytes.fromhex(
        "9d61b19deffd5a60ba844af492ec2cc4"
        "4449c5697b326919703bac031cae7f60"
    )
    expected_public = (
        "d75a980182b10ab7d54bfed3c964073a"
        "0ee172f3daa62325af021a68f707511a"
    )
    expected_signature = (
        "e5564300c360ac729086e2cc806e828a"
        "84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46b"
        "d25bf5f0595bbe24655141438e7a100b"
    )
    signer = PeerSigningKey.from_seed(seed)
    assert signer.public_key_hex == expected_public
    assert signer._sign_message(b"") == expected_signature


def test_signed_contribution_roundtrips_and_requires_pinned_anchor() -> None:
    contribution = make_contribution()
    signer = PeerSigningKey.from_seed(bytes(range(32)))
    signed = signer.sign(contribution, key_generation=4)
    anchor = PeerTrustAnchor(
        peer_id="peer-alpha",
        public_key_hex=signer.public_key_hex,
        key_generation=4,
    )

    restored = SignedContribution.from_json(signed.to_json())

    assert restored == signed
    assert restored.verify(anchor)
    assert restored.admit(anchor) == contribution
    assert PeerTrustAnchor.from_json(anchor.to_json()) == anchor

    wrong_key = PeerTrustAnchor("peer-alpha", "b" * 64, 4)
    wrong_peer = PeerTrustAnchor("peer-beta", signer.public_key_hex, 4)
    wrong_generation = PeerTrustAnchor("peer-alpha", signer.public_key_hex, 5)
    assert not restored.verify(wrong_key)
    assert not restored.verify(wrong_peer)
    assert not restored.verify(wrong_generation)
    with pytest.raises(ContractError, match="authentication"):
        restored.admit(wrong_key)


def test_signature_tampering_and_identity_substitution_are_rejected() -> None:
    signer = PeerSigningKey.from_seed(bytes(reversed(range(32))))
    signed = signer.sign(make_contribution())
    anchor = PeerTrustAnchor("peer-alpha", signer.public_key_hex)

    altered_signature = deepcopy(signed.to_dict())
    altered_signature["signature_hex"] = "0" * 128
    parsed = SignedContribution.from_dict(altered_signature)
    assert not parsed.verify(anchor)

    altered_peer = deepcopy(signed.to_dict())
    altered_peer["peer_id"] = "peer-substitute"
    with pytest.raises(ContractError, match="peer_id"):
        SignedContribution.from_dict(altered_peer)

    altered_contribution = deepcopy(signed.to_dict())
    # Alter peer metadata rather than the payload: the receipt still binds the
    # same payload, so the failure reaches the outer contribution digest.
    altered_contribution["contribution"]["peer"]["implementation"] = "tampered-agent"
    with pytest.raises(ContractError, match="contribution_digest"):
        SignedContribution.from_dict(altered_contribution)


def test_signed_contribution_json_rejects_duplicate_keys_and_oversized_input() -> None:
    with pytest.raises(ContractError, match="duplicate"):
        SignedContribution.from_json('{"schema":"x","schema":"y"}')
    with pytest.raises(ContractError, match="exceeds"):
        SignedContribution.from_json(" " * (8 * 1024 * 1024 + 1))


def test_mcp_verifier_checks_external_anchor_without_persisting_or_authorizing() -> None:
    from structural_vision.mcp_server import verify_signed_contribution

    signer = PeerSigningKey.from_seed(bytes(range(32)))
    signed = signer.sign(make_contribution())
    anchor = PeerTrustAnchor("peer-alpha", signer.public_key_hex)

    report = verify_signed_contribution(signed.to_json(), anchor.to_json())

    assert report["verified"] is True
    assert report["peer_id"] == "peer-alpha"
    assert report["contribution_digest"] == signed.contribution.contribution_digest
    assert report["persistence_performed"] is False
    assert report["correctness_certified"] is False
    assert "contribution" in report

    wrong_anchor = PeerTrustAnchor("peer-alpha", "c" * 64)
    with pytest.raises(ValueError, match="pinned peer authentication"):
        verify_signed_contribution(signed.to_json(), wrong_anchor.to_json())


def test_mcp_client_discovers_and_invokes_signed_contribution_verifier() -> None:
    pytest.importorskip("mcp")
    from mcp import Client

    from structural_vision.mcp_server import create_mcp_server

    signer = PeerSigningKey.from_seed(bytes(range(32)))
    signed = signer.sign(make_contribution())
    anchor = PeerTrustAnchor("peer-alpha", signer.public_key_hex)
    server = create_mcp_server()

    async def discover_and_verify():
        async with Client(server, raise_exceptions=True) as client:
            listed = await client.list_tools()
            names = {tool.name for tool in listed.tools}
            result = await client.call_tool(
                "sv_verify_signed_contribution",
                {
                    "signed_contribution_json": signed.to_json(),
                    "trust_anchor_json": anchor.to_json(),
                },
            )
            return names, result

    names, result = asyncio.run(discover_and_verify())
    assert "sv_verify_signed_contribution" in names
    assert result.is_error is False
    assert result.structured_content["verified"] is True


def test_mcp_capability_manifest_keeps_global_trust_unconfigured() -> None:
    from structural_vision.mcp_server import capabilities

    manifest = capabilities()
    names = {item["name"] for item in manifest["tools"]}
    assert "sv_verify_signed_contribution" in names
    assert manifest["safety"]["signed_contribution_verification"]
    assert manifest["safety"]["trust_registry_installed"] is False
    assert manifest["safety"]["peer_identity_authenticated"] is False
    assert manifest["safety"]["shared_state_merge_checks_signatures"] is False

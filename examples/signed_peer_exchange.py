"""Sign and verify one Structural Vision contribution with an external key pin.

Install the optional signer dependency with:
    python -m pip install -e ".[security]"

The example keeps key material in memory. Production deployments must store
private seeds in an appropriate secret manager and distribute public trust
anchors through an independent, authenticated channel.
"""
from structural_vision.contracts import (
    EpistemicStatus,
    GroundRef,
    ObserverIntention,
    RealizerSpec,
    RepresentationRef,
    SourceRef,
    SourceScope,
)
from structural_vision.exchange import PeerIdentity, StructuralContribution
from structural_vision.peer_auth import PeerSigningKey, PeerTrustAnchor, SignedContribution


source = SourceRef.from_bytes(
    b"shared structural source",
    source_id="example:shared-source",
    revision="1",
    scope=SourceScope.COMPLETE_INLINE_BYTES,
)
ground = GroundRef("example-ground", "1", "a" * 64)
representation = RepresentationRef.from_payload(
    "example-graph", "1", {"schema": "example.graph.v1"}
)
intention = ObserverIntention(
    ground=ground,
    subject=source,
    task="describe graph structure",
    observation={"view": "nodes-and-edges"},
    coordinate_domain="example.graph.v1",
)
contribution = StructuralContribution.create(
    peer=PeerIdentity("example-peer", "structural-vision", "0.0.16"),
    source=source,
    representation=representation,
    ground=ground,
    intention=intention,
    realizer=RealizerSpec("python-observer", "1", ("example.graph.v1",)),
    status=EpistemicStatus.HEURISTIC,
    evidence_scope="complete-inline-example",
    payload_schema="example.graph.v1",
    payload={"nodes": ["source", "target"], "edges": [["source", "target"]]},
)

signer = PeerSigningKey.generate()
signed = signer.sign(contribution, key_generation=1)
wire_document = signed.to_json()

# The receiver loads this anchor from its own pinned configuration, not from
# the signed envelope. This in-memory construction is only for the example.
receiver_anchor = PeerTrustAnchor(
    peer_id="example-peer",
    public_key_hex=signer.public_key_hex,
    key_generation=1,
)
received = SignedContribution.from_json(wire_document)
verified_contribution = received.admit(receiver_anchor)

print("verified contribution:", verified_contribution.contribution_digest)
print("signer public key:", receiver_anchor.public_key_hex)
print("signed envelope bytes:", len(wire_document.encode("utf-8")))

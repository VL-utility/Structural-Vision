"""Create and merge structural contributions from two independent peers."""

from structural_vision import (
    EpistemicStatus,
    GroundSpec,
    ObserverIntention,
    PeerIdentity,
    RealizerSpec,
    RepresentationRef,
    SharedStructuralState,
    SourceRef,
    SourceScope,
    StructuralContribution,
)


def main() -> None:
    source = SourceRef.from_bytes(
        b"the exact source shared by both observers",
        source_id="example:shared-subject",
        revision="1",
        scope=SourceScope.COMPLETE_INLINE_BYTES,
    )
    ground = GroundSpec(
        ground_id="example-structural-ground",
        revision="1",
        language="structural-graph.v1",
        state_space={"domain": "finite-structural-graph"},
        transitions=("none",),
        invariants=("source-linked",),
        observers=("nodes", "edges"),
        evidence={"purpose": "peer exchange demonstration"},
    )
    representation = RepresentationRef.from_payload(
        "structural-graph",
        "1",
        {"schema": "structural-graph.v1", "coordinates": "shared"},
    )
    intention = ObserverIntention(
        ground=ground.ref,
        subject=source,
        task="describe graph topology",
        observation={"fields": ["nodes", "edges"]},
        coordinate_domain="structural-graph.v1",
        projection=("nodes", "edges"),
    )
    realizer = RealizerSpec(
        "example-peer-observer",
        "1",
        ("structural-graph.v1",),
        numerical_semantics="deterministic",
        evidence_tier="peer-asserted",
    )

    def contribute(peer_id: str, nodes: list[str]) -> StructuralContribution:
        return StructuralContribution.create(
            peer=PeerIdentity(peer_id, "example-agent", "1"),
            source=source,
            representation=representation,
            ground=ground.ref,
            intention=intention,
            realizer=realizer,
            status=EpistemicStatus.HEURISTIC,
            evidence_scope="peer-supplied-structural-observation",
            payload_schema="structural-graph.v1",
            payload={"nodes": nodes, "edges": []},
            metadata={"example": True},
        )

    left = SharedStructuralState.empty(source).add(
        contribute("agent-a", ["north", "south"])
    )
    right = SharedStructuralState.empty(source).add(
        contribute("agent-b", ["north", "east"])
    )
    combined = left.merge(right)

    print("Shared state:", combined.state_digest)
    for comparison in combined.comparisons:
        print(
            comparison.relation,
            "peers=" + ",".join(comparison.peer_ids),
            "distinct_outputs=" + str(len(comparison.output_digests)),
        )

    # Snapshots are portable and revalidated on import.
    restored = SharedStructuralState.from_json(combined.to_json())
    assert restored.state_digest == combined.state_digest
    assert restored.comparisons[0].relation == "divergence"


if __name__ == "__main__":
    main()

from copy import deepcopy

import json
import pytest

from structural_vision.contracts import (
    EpistemicStatus,
    GroundRef,
    ObserverIntention,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    SourceRef,
    SourceScope,
    ContractError,
)
from structural_vision.exchange import (
    MAX_STATE_BYTES,
    PeerIdentity,
    SharedStructuralState,
    StructuralContribution,
)


def fixture_contracts():
    raw = b"shared structural subject"
    source = SourceRef.from_bytes(
        raw,
        source_id="fixture:shared-subject",
        revision="r1",
        scope=SourceScope.COMPLETE_INLINE_BYTES,
    )
    ground = GroundRef("fixture-ground", "1", "a" * 64)
    representation = RepresentationRef.from_payload(
        "fixture-structure",
        "1",
        {"schema": "fixture-structure.v1", "coordinates": "canonical"},
    )
    intention = ObserverIntention(
        ground=ground,
        subject=source,
        task="compare structural interpretation",
        observation={"fields": ["nodes", "edges"]},
        coordinate_domain="fixture-graph-v1",
        projection=("nodes", "edges"),
        budget=ResourceVector(
            latency_ns=10_000,
            compute_ops=1_000,
            memory_bytes=65_536,
            bytes_read=4_096,
        ),
    )
    realizer = RealizerSpec(
        realizer_id="fixture-peer-observer",
        revision="1",
        capabilities=("fixture-graph-v1",),
        numerical_semantics="deterministic",
        evidence_tier="peer-asserted",
    )
    return source, ground, representation, intention, realizer


def contribution(
    peer_id: str,
    payload: dict,
    *,
    status: EpistemicStatus = EpistemicStatus.HEURISTIC,
    parents: tuple[str, ...] = (),
) -> StructuralContribution:
    source, ground, representation, intention, realizer = fixture_contracts()
    return StructuralContribution.create(
        peer=PeerIdentity(
            peer_id=peer_id,
            implementation="fixture-agent",
            revision="test-1",
        ),
        source=source,
        representation=representation,
        ground=ground,
        intention=intention,
        realizer=realizer,
        status=status,
        evidence_scope="complete-inline-fixture",
        payload_schema="fixture-structural-interpretation.v1",
        payload=payload,
        metadata={"method": "deterministic-test-fixture"},
        parents=parents,
    )


def test_peer_contribution_roundtrips_with_all_contract_bindings() -> None:
    item = contribution("peer-a", {"nodes": ["a", "b"], "edges": [["a", "b"]]})

    restored = StructuralContribution.from_dict(item.to_dict())

    assert restored == item
    assert restored.verify()
    assert restored.receipt.verify()
    assert restored.contribution_digest == item.contribution_digest


def test_shared_state_roundtrips_as_canonical_portable_json() -> None:
    source, *_ = fixture_contracts()
    first = contribution("peer-a", {"nodes": ["a"], "edges": []})
    second = contribution("peer-b", {"nodes": ["a"], "edges": []})
    state = SharedStructuralState.empty(source).add(first).add(second)

    restored = SharedStructuralState.from_json(state.to_json())

    assert restored == state
    assert restored.state_digest == state.state_digest
    assert restored.to_json() == state.to_json()


def test_independent_peers_agree_only_on_identical_payload_digests() -> None:
    source, *_ = fixture_contracts()
    left = contribution("peer-a", {"nodes": ["a"], "edges": []})
    right = contribution("peer-b", {"nodes": ["a"], "edges": []})
    state = SharedStructuralState.empty(source).add(left).add(right)

    comparison, = state.comparisons

    assert comparison.relation == "agreement"
    assert comparison.peer_ids == ("peer-a", "peer-b")
    assert len(comparison.output_digests) == 1


def test_disagreement_is_preserved_and_never_resolved_by_majority() -> None:
    source, *_ = fixture_contracts()
    first = contribution("peer-a", {"nodes": ["a"], "edges": []})
    second = contribution("peer-b", {"nodes": ["a", "b"], "edges": []})
    third = contribution("peer-c", {"nodes": ["a"], "edges": []})
    state = SharedStructuralState.empty(source).add(first).add(second).add(third)

    comparison, = state.comparisons

    assert comparison.relation == "divergence"
    assert len(state.contributions) == 3
    assert len(comparison.output_digests) == 2
    assert set(comparison.peer_ids) == {"peer-a", "peer-b", "peer-c"}


def test_merge_is_commutative_associative_and_idempotent() -> None:
    source, *_ = fixture_contracts()
    a = contribution("peer-a", {"nodes": ["a"], "edges": []})
    b = contribution("peer-b", {"nodes": ["b"], "edges": []})
    c = contribution("peer-c", {"nodes": ["c"], "edges": []})
    empty = SharedStructuralState.empty(source)
    left = empty.add(a)
    middle = empty.add(b)
    right = empty.add(c)

    assert left.merge(middle) == middle.merge(left)
    assert left.merge(middle).merge(right) == left.merge(middle.merge(right))
    assert left.merge(left) == left


def test_merge_rejects_different_source_identities_even_for_same_bytes() -> None:
    source, *_ = fixture_contracts()
    other = SourceRef.from_bytes(
        b"shared structural subject",
        source_id="different-logical-source",
        revision="r1",
        scope=SourceScope.COMPLETE_INLINE_BYTES,
    )

    with pytest.raises(ContractError, match="different SourceRefs"):
        SharedStructuralState.empty(source).merge(SharedStructuralState.empty(other))


def test_parent_references_remain_visible_when_parent_is_not_present() -> None:
    source, *_ = fixture_contracts()
    child = contribution("peer-b", {"nodes": ["b"], "edges": []}, parents=("f" * 64,))
    state = SharedStructuralState.empty(source).add(child)

    assert state.unresolved_parents == ("f" * 64,)


def test_integrity_checks_reject_payload_tampering() -> None:
    item = contribution("peer-a", {"nodes": ["a"], "edges": []})
    document = deepcopy(item.to_dict())
    document["payload"]["nodes"].append("tampered")

    with pytest.raises(ContractError, match="output_digest"):
        StructuralContribution.from_dict(document)


def test_integrity_checks_reject_receipt_or_contribution_digest_tampering() -> None:
    item = contribution("peer-a", {"nodes": ["a"], "edges": []})
    document = deepcopy(item.to_dict())
    document["receipt"]["metadata"]["method"] = "rewritten"

    with pytest.raises(ContractError, match="receipt_digest"):
        StructuralContribution.from_dict(document)


def test_json_parser_rejects_duplicate_keys() -> None:
    with pytest.raises(ContractError, match="duplicate JSON key"):
        SharedStructuralState.from_json('{"schema":"first","schema":"second"}')


def test_json_parser_rejects_oversized_document() -> None:
    with pytest.raises(ContractError, match="exceeds"):
        SharedStructuralState.from_json(" " * (MAX_STATE_BYTES + 1))


def test_untrusted_peer_identity_is_not_misrepresented_as_authentication() -> None:
    peer = PeerIdentity(
        "agent://example/peer-a",
        "external-model",
        "2026.12",
        metadata={"claimed_provider": "example"},
    )

    assert peer.to_dict()["peer_id"] == "agent://example/peer-a"
    assert "signature" not in peer.to_dict()


def test_shared_state_can_use_explicit_memory_authority_with_cas_revision() -> None:
    source, *_ = fixture_contracts()
    state = SharedStructuralState.empty(source).add(
        contribution("peer-a", {"nodes": ["a"], "edges": []})
    )

    class MemoryStub:
        def __init__(self):
            self.value = None
            self.revision = 0

        def put(self, key, value, *, expected_revision):
            assert key == "shared/subject"
            assert expected_revision == self.revision
            self.value = deepcopy(value)
            self.revision += 1
            return self.revision

        def get(self, key, *, revision=None):
            assert key == "shared/subject"
            assert revision in (None, self.revision)
            return deepcopy(self.value)

    memory = MemoryStub()
    assert state.persist(memory, "shared/subject", expected_revision=0) == 1
    assert SharedStructuralState.restore(memory, "shared/subject") == state


def test_shared_state_persists_and_restores_across_memory_restart(tmp_path) -> None:
    from structural_vision import MemoryConflict, PersistentStructuralMemory

    source, *_ = fixture_contracts()
    first = SharedStructuralState.empty(source).add(
        contribution("peer-a", {"nodes": ["a"], "edges": []})
    )
    second = first.add(
        contribution("peer-b", {"nodes": ["b"], "edges": []})
    )
    root = tmp_path / "shared-state-memory"
    key = "federation/subjects/shared-subject"

    memory = PersistentStructuralMemory(root)
    revision_one = first.persist(memory, key, expected_revision=0)
    assert revision_one.revision == 1
    memory.checkpoint()
    revision_two = second.persist(memory, key, expected_revision=1)
    assert revision_two.revision == 2

    with pytest.raises(MemoryConflict):
        first.persist(memory, key, expected_revision=1)

    reopened = PersistentStructuralMemory(root)
    assert SharedStructuralState.restore(reopened, key, revision=1) == first
    assert SharedStructuralState.restore(reopened, key) == second


def test_repeat_submission_by_one_peer_is_not_reported_as_multi_peer_agreement() -> None:
    source, *_ = fixture_contracts()
    first = contribution("peer-a", {"nodes": ["a"], "edges": []})
    repeated = contribution(
        "peer-a",
        {"nodes": ["a"], "edges": []},
        status=EpistemicStatus.BOUNDED,
    )
    state = SharedStructuralState.empty(source).add(first).add(repeated)

    comparison, = state.comparisons
    assert comparison.relation == "repeat"
    assert comparison.peer_ids == ("peer-a",)
    assert len(comparison.representation_digests) == 1
    assert len(comparison.realizer_digests) == 1


def test_import_rejects_excessive_json_nesting() -> None:
    source, *_ = fixture_contracts()
    document = SharedStructuralState.empty(source).to_dict()
    document["extra"] = None
    nested = None
    for _ in range(80):
        nested = [nested]
    document["contributions"] = nested

    with pytest.raises(ContractError, match="maximum depth"):
        SharedStructuralState.from_dict(document)


def test_import_rejects_string_where_intention_array_is_required() -> None:
    item = contribution("peer-a", {"nodes": ["a"], "edges": []})
    document = deepcopy(item.to_dict())
    document["receipt"]["intention"]["projection"] = "nodes"

    with pytest.raises(ContractError, match="projection must be an array"):
        StructuralContribution.from_dict(document)


def test_import_rejects_string_where_realizer_capabilities_array_is_required() -> None:
    item = contribution("peer-a", {"nodes": ["a"], "edges": []})
    document = deepcopy(item.to_dict())
    document["receipt"]["realizer"]["capabilities"] = "graph.v1"

    with pytest.raises(ContractError, match="capabilities must be an array"):
        StructuralContribution.from_dict(document)


def test_import_rejects_incomplete_source_identity_document() -> None:
    item = contribution("peer-a", {"nodes": ["a"], "edges": []})
    document = deepcopy(item.to_dict())
    del document["receipt"]["source"]["locator"]

    with pytest.raises(ContractError, match="missing fields"):
        StructuralContribution.from_dict(document)


def test_import_rejects_incomplete_peer_identity_document() -> None:
    item = contribution("peer-a", {"nodes": ["a"], "edges": []})
    document = deepcopy(item.to_dict())
    del document["peer"]["metadata"]

    with pytest.raises(ContractError, match="missing fields"):
        StructuralContribution.from_dict(document)

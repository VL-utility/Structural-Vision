# Shared structural state and peer exchange

Structural Vision can combine independently produced observations without forcing their interpretations into one mutable record. The exchange layer treats each peer result as an immutable contribution and a shared state as a deterministic union of contributions for one exact source identity.

This is an exchange format and reconciliation primitive. It is not a consensus protocol, identity provider, distributed database, or proof that a peer's claim is true.

## Core objects

### PeerIdentity

A peer identity records a stable peer label, implementation name, implementation revision, and optional descriptive metadata.

The peer label is self-asserted. It is not a public key, signature, credential, or proof of authorship. A content digest protects the bytes of the contribution against undetected modification; it does not authenticate who created them.

### StructuralContribution

A contribution binds one peer's payload to the existing canonical contracts:

- exact SourceRef;
- RepresentationRef;
- GroundRef;
- ObserverIntention;
- RealizerSpec;
- ObservationReceipt;
- epistemic status and evidence scope;
- payload schema and canonical payload digest;
- zero or more parent contribution digests.

The receipt's source and Ground must match the intention. The receipt's output digest must equal the domain-separated digest of the contribution payload. The contribution digest then covers the peer identity, receipt, payload schema, payload, and parent references.

A peer should submit structural measurements, relationships, interpretation results, or evidence references—not the original source bytes unless the sharing policy explicitly permits them. Structural Vision does not infer that a source is safe to share.

### SharedStructuralState

A shared state belongs to exactly one SourceRef. Its contributions are immutable, ordered by contribution digest, deduplicated by digest, mergeable by deterministic set union, and retained even when they conflict.

Two states can merge only when their complete SourceRef identities match. Matching only the raw content hash is not enough: source identifier, revision, observation scope, locator, and provenance are part of the logical source identity.

A state can expose unresolved parent digests when a contribution references an earlier contribution that has not yet been exchanged.

## Comparison semantics

Contributions are comparable only when all of the following agree:

1. exact subject SourceRef (enforced by the shared state);
2. Ground identity;
3. ObserverIntention identity;
4. representation identifier and revision;
5. payload schema.

Within a comparison group:

- single means only one contribution is present;
- agreement means multiple contributions have the same output digest;
- divergence means at least two output digests are present.

Divergence is preserved as data. No majority vote, recency rule, peer ranking, or automatic winner selection is applied. A group can contain contributions with different epistemic statuses; those statuses are retained separately from output equality.

Agreement means that peers supplied byte-identical canonical payloads under the same comparison contract. It does not independently establish that the shared output is correct. A stronger conclusion requires the relevant independent verifier, admissible evidence, and authority policy.

## Portable JSON

The canonical top-level document has schema structural-vision.shared-structural-state.v1 and contains the complete SourceRef document, complete contribution documents, and a state_digest: a domain-separated SHA-256 digest over the subject and ordered contributions.

Each contribution includes its own digest, receipt, peer record, payload schema, payload, and parent references. Import reconstructs the typed contracts and revalidates their digests; it does not trust digest strings copied from the sender.

The Python reference serializer uses sorted-key, compact UTF-8 JSON, finite numbers only, and domain-separated SHA-256 digests. This is the current reference wire profile. Independent language implementations should use the included schema and canonicalization rules, and should add cross-language conformance vectors before claiming full canonical-byte compatibility.

Current admission bounds are:

- 1 MiB per contribution payload;
- 8 MiB per serialized shared-state document;
- 4,096 contributions per state.

Duplicate JSON object keys and non-finite numeric constants are rejected.

## MCP tools

The optional MCP server exposes two stateless exchange tools.

### sv_compare_structural_state

Input: one state_json string.

Output: subject and state digests, contribution count, comparison groups, unresolved parents, and an explicit trust boundary.

### sv_merge_structural_state

Input: left_state_json and right_state_json.

Output: the merged state, comparison groups, and unresolved parent references.

The merge is deterministic and idempotent. These tools do not write memory, register peers, or authenticate senders. Agents exchange the returned JSON through their own transport or orchestration layer.

## Optional durable persistence

SharedStructuralState.persist(memory, key, expected_revision=...) writes the complete immutable snapshot through a caller-supplied memory authority. SharedStructuralState.restore(memory, key, revision=...) reconstructs and validates a snapshot from that authority.

This deliberately reuses PersistentStructuralMemory's expected-revision compare-and-swap interface rather than choosing a global storage path or creating a hidden shared database. The caller must choose the memory instance, key, and expected revision. A write conflict remains a conflict and must be resolved by fetching the current head, merging, and retrying with the new expected revision.

Persistence does not authenticate the peers represented inside the state. Admission policy must be established separately before external contributions are trusted for consequential operations.

## Example: build and merge two peer contributions

    from structural_vision import (
        EpistemicStatus,
        GroundRef,
        ObserverIntention,
        PeerIdentity,
        RealizerSpec,
        RepresentationRef,
        SharedStructuralState,
        SourceRef,
        SourceScope,
        StructuralContribution,
    )

    source = SourceRef.from_bytes(
        b"the exact bytes inspected",
        source_id="dataset:sample-1",
        revision="1",
        scope=SourceScope.COMPLETE_INLINE_BYTES,
    )
    ground = GroundRef("sample-ground", "1", "a" * 64)
    representation = RepresentationRef.from_payload(
        "structural-graph",
        "1",
        {"schema": "structural-graph.v1"},
    )
    intention = ObserverIntention(
        ground=ground,
        subject=source,
        task="describe graph structure",
        observation={"fields": ["nodes", "edges"]},
        coordinate_domain="structural-graph.v1",
    )

    def contribution(peer_id: str, nodes: list[str]) -> StructuralContribution:
        return StructuralContribution.create(
            peer=PeerIdentity(peer_id, "example-agent", "1"),
            source=source,
            representation=representation,
            ground=ground,
            intention=intention,
            realizer=RealizerSpec("example-observer", "1", ("structural-graph.v1",)),
            status=EpistemicStatus.HEURISTIC,
            evidence_scope="peer-supplied-structural-observation",
            payload_schema="structural-graph.v1",
            payload={"nodes": nodes, "edges": []},
        )

    left = SharedStructuralState.empty(source).add(contribution("peer-a", ["a", "b"]))
    right = SharedStructuralState.empty(source).add(contribution("peer-b", ["a", "c"]))
    combined = left.merge(right)

    assert combined.comparisons[0].relation == "divergence"
    wire_document = combined.to_json()
    restored = SharedStructuralState.from_json(wire_document)
    assert restored.state_digest == combined.state_digest

The example's Ground digest is illustrative. Production contributions must bind the actual canonical Ground document and verifier/evidence contracts used for the task.

## Next requirements before remote federation

This layer makes structural state portable and mergeable. It does not yet make a remote federation safe. Before enabling remote peer admission or shared services, add:

1. cryptographic peer keys and signed contribution envelopes;
2. authorization policies for subject scopes, payload schemas, and memory namespaces;
3. replay protection and revocation semantics;
4. bounded transport authentication and secure endpoint discovery;
5. verifier policies that distinguish claimed evidence from independently checked evidence;
6. cross-language canonicalization test vectors;
7. durable concurrent multi-writer tests for compare-and-swap, recovery, and merge replay.

The governing principle remains: exchange evidence and preserve provenance; do not mistake shared data for shared trust.

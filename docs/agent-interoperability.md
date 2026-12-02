# Agent interoperability

Structural Vision exposes a read-only [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server so independent assistants, local models, and other MCP clients can discover and use its existing observation pipeline without importing the Python package directly.

The initial peer interface is deliberately narrow. It accepts content supplied by the calling peer and returns a bounded, provenance-linked structural report. It does not open local paths, access the network, persist observations, or execute realizers.

## Install

Python 3.11 or newer is required.

From a checkout:

\`\`\`bash
python -m pip install -e ".[agents]"
\`\`\`

Add the optional image dependency when image inspection is needed:

\`\`\`bash
python -m pip install -e ".[agents,image]"
\`\`\`

The MCP SDK remains an optional extra. Installing or importing Structural Vision's core package does not require it.

## Connect a local MCP client

The recommended transport is standard input/output (stdio):

\`\`\`bash
python -m structural_vision mcp
\`\`\`

A typical MCP client configuration is:

\`\`\`json
{
  "mcpServers": {
    "structural-vision": {
      "command": "python",
      "args": ["-m", "structural_vision", "mcp"]
    }
  }
}
\`\`\`

Use the Python interpreter from the environment where the optional extra was installed. A client may instead invoke the installed console script:

\`\`\`bash
structural-vision mcp
\`\`\`

For a local HTTP client, Streamable HTTP is also available:

\`\`\`bash
python -m structural_vision mcp --transport streamable-http --host 127.0.0.1 --port 8000
\`\`\`

The endpoint is hosted on loopback. The initial bridge intentionally refuses non-loopback binding: it does not yet provide remote authentication. Do not expose it through a reverse proxy, tunnel, container port publication, or public interface as an unauthenticated service. A later remote deployment profile must add an explicit authentication and authorization layer before relaxing this boundary.

## Discover the interface

Peers should call \`sv_capabilities\` first, or read the resource:

\`structural-vision://capabilities\`

The manifest describes the versioned contract, package version, tools, modalities, size limits, and safety properties. Tool discovery and invocation use standard MCP mechanisms, so peers do not need a VL-specific client library.

### Tool: \`sv_inspect_content\`

The tool accepts:

| Argument | Type | Default | Meaning |
|---|---|---|---|
| \`content\` | string | required | Caller-supplied text or encoded bytes |
| \`encoding\` | \`utf-8\` or \`base64\` | \`utf-8\` | How to decode content |
| \`modality\` | \`auto\`, \`bytes\`, \`text\`, \`html\`, \`table\`, \`json\`, \`image\` | \`auto\` | Explicit adapter or conservative format detection |
| \`source\` | string | \`agent-input\` | Opaque provenance label, never treated as a path |
| \`top_k\` | integer | 8 | Maximum attention targets, from 0 to 64 |
| \`latent_dim\` | integer | 64 | Latent projection dimension, from 1 to 256 |

The initial limits are 256 KiB of decoded input and 1,024 observation units per response. Requests that exceed the output-unit limit are refused rather than silently truncated. The image modality additionally requires the optional Pillow dependency.

### Returned structure

The result includes:

- The existing inspection summary, predictions, residuals, and ranked attention targets.
- A versioned \`structural_graph\` containing observation units, numeric features, positions, provenance locators, typed relationships, neighbor identifiers, and deterministic latent vectors.
- A \`peer_contract\` marker identifying the interface version and confirming that raw source content was not returned.

The latent vectors are outputs of the repository's deterministic feature-hash reference encoder. They are useful as reproducible structural coordinates, not as pretrained semantic embeddings. Prediction residuals and attention priorities are heuristic inspection signals; they are not calibrated probabilities or independent correctness proofs.

The response deliberately does not include the raw source content. Peers retain ownership of the submitted source and can use provenance locators to relate returned units to their own copy.

## Safety and trust boundary

The first MCP surface is read-only:

- It only processes content explicitly passed in a tool call.
- A source label is provenance metadata and is never opened or resolved.
- It does not read or write arbitrary host files.
- It does not create durable memory revisions.
- It does not invoke a realizer, perform external I/O, or trigger downstream effects.
- It bounds input size, output unit count, attention targets, and latent dimension.

This transport connection does not make a peer trusted. Returned observations remain claims produced by the selected adapter and observer. The existing SourceRef, Ground, ObserverIntention, RealizerSpec, ResourceVector, ObservationReceipt, and independent verifier contracts remain the stronger path for evidence-bearing operations. Receipt content integrity must not be confused with a cryptographic signature or execution authorization.

## Shared structural state

Peers can now exchange immutable contribution envelopes and combine them into a portable shared state. The exchange contract binds each contribution to one exact SourceRef, Ground, ObserverIntention, representation schema/revision, and ObservationReceipt.

Two additional tools are available:

- sv_compare_structural_state compares contributions and reports single, repeat, agreement, or divergence groups.
- sv_merge_structural_state performs a deterministic, idempotent union of two snapshots for the same SourceRef.

Divergent interpretations are retained. The tools do not select a winner, perform majority voting, authenticate peer identities, or write durable memory. The exchange format, canonical digest rules, import validation, contribution limits, optional compare-and-swap persistence, and trust boundaries are specified in [Shared structural state](shared-structural-state.md).

Peer identifiers are self-asserted labels. SHA-256 content digests prove integrity of the exchanged envelope, not the sender's identity or the truth of a claim. The optional Ed25519 contribution-signing profile is now complemented by an authority-signed peer trust lifecycle and persistent sequence admission.

### Signed and sequenced peer contributions

Install the optional security implementation:

```bash
python -m pip install -e ".[security]"
```

**PeerSigningKey** can sign the original immutable contribution format or create a **SequencedSignedContribution** using a key generation and monotonic sequence. The latter is the format admitted by **PeerTrustStore**.

A separately provisioned operations authority signs the peer registry. Peer membership, grants, current key generation, revocation status, sequence floor and complete key-rotation history are bound into each signed registry version. Rotations require authorization by the retiring key and proof of possession by the replacement key. Revocation is terminal for a peer ID.

**PeerTrustStore** requires a caller-selected **PersistentStructuralMemory** authority. It verifies registry continuity, signature, current peer status, capability grants and sequence freshness, then commits admission and the new sequence high-water through one compare-and-swap memory revision. A replay or stale submission is refused. The caller remains responsible for protecting the trust-authority root and memory files.

### MCP peer trust tools

- **sv_verify_signed_contribution** checks the original envelope against a separately supplied trust anchor.
- **sv_inspect_peer_registry** verifies an authority-signed registry and returns a compact peer-policy projection.
- **sv_check_sequenced_contribution** preflights a sequenced envelope against a signed registry.

The last two tools are stateless and read-only. They do not install a registry or consume a replay sequence. Actual replay admission requires the host application's **PeerTrustStore** backed by **PersistentStructuralMemory**. Existing shared-state compare/merge remains signature-unaware, so clients must admit each contribution before adding it to an authenticated workflow.

The local memory journal provides crash-safe append-only revisions and detects stale or forked writes, but rollback of the entire memory root still requires an independent checkpoint, quorum, hardware monotonic storage, or another fault domain. Authenticated remote transport and private-key custody are also separate deployment obligations. See [Authenticated peer contributions and trust lifecycle](peer-authentication.md) for the full wire contract and boundaries.

## Interoperability roadmap

The MCP bridge is an adapter over the canonical Structural Vision contracts, not a second domain model. The first read-only inspection and stateless shared-state comparison/merge surfaces are implemented. The next surfaces should be added incrementally and tested against the same contracts:

1. Read-only access to content-addressed Ground and receipt resources, with explicit scope and redaction.
2. Intention-scoped finite observer operations that return their existing receipts and distinguishing witnesses.
3. Explicitly authorized persistent memory operations using compare-and-swap revisions and caller-selected namespaces.
4. Realizer discovery and execution only when a peer can provide a bounded intention and the registered independent verifier is available.
5. Authenticated remote transport, signed peer identity, authorization, revocation, and replay protection before any network-reachable deployment.

The goal is for agents implemented in different languages and hosted by different providers to exchange source identities, structural observations, intentions, resource costs, and verifiable evidence without requiring shared process memory or implementation internals.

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

Peer identifiers are self-asserted labels. SHA-256 content digests prove integrity of the exchanged envelope, not the sender's identity or the truth of a claim. Signed contributions are now available as an optional authentication layer; broader federation still requires authorization, revocation, replay protection, and independent verifier policy.

### Signed peer contributions

Install the optional Ed25519 implementation with:

```bash
python -m pip install -e ".[security]"
```

A peer can use **PeerSigningKey** to sign an immutable contribution. The receiver verifies the **SignedContribution** against a separately provisioned **PeerTrustAnchor**. The anchor binds the peer ID, exact public key, and key generation. Never copy the public key embedded in the envelope into the trust-anchor configuration: that would make self-assertion look like authentication.

The MCP tool **sv_verify_signed_contribution** accepts a signed envelope and an explicit trust-anchor document. It performs a stateless cryptographic check. It does not install or remember trust policy, authorize an operation, persist the contribution, or certify payload correctness.

Existing compare and merge tools remain signature-unaware. A client must verify contributions against its own pinned anchors before adding them to a workflow that requires authenticated peers. Key rotation, signed trust registries, revocation, replay/sequence admission, private-key storage, and authenticated remote transport are not yet implemented. See [Authenticated peer contributions](peer-authentication.md) for the wire contract and limitations.

## Interoperability roadmap

The MCP bridge is an adapter over the canonical Structural Vision contracts, not a second domain model. The first read-only inspection and stateless shared-state comparison/merge surfaces are implemented. The next surfaces should be added incrementally and tested against the same contracts:

1. Read-only access to content-addressed Ground and receipt resources, with explicit scope and redaction.
2. Intention-scoped finite observer operations that return their existing receipts and distinguishing witnesses.
3. Explicitly authorized persistent memory operations using compare-and-swap revisions and caller-selected namespaces.
4. Realizer discovery and execution only when a peer can provide a bounded intention and the registered independent verifier is available.
5. Authenticated remote transport, signed peer identity, authorization, revocation, and replay protection before any network-reachable deployment.

The goal is for agents implemented in different languages and hosted by different providers to exchange source identities, structural observations, intentions, resource costs, and verifiable evidence without requiring shared process memory or implementation internals.

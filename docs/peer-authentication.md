# Authenticated peer contributions and trust lifecycle

Structural Vision separates three questions that must not be collapsed:

1. **Integrity:** do the contribution and receipt still match their content digests?
2. **Identity and policy:** did the peer key sign the contribution, and is that key currently admitted for this capability?
3. **Freshness:** has this key generation's sequence already been consumed?

The original `SignedContribution` profile answers the first two only when combined with an independently provisioned `PeerTrustAnchor`. The trust-lifecycle profile below adds an authority-signed registry, dual-key rotation, terminal revocation, and persistent sequence admission.

## Install and use

Install the optional security and agent dependencies:

    python -m pip install -e ".[agents,security]"

Run the complete multi-peer example:

    python examples/peer_trust_lifecycle.py

The core observer remains dependency-light. Ed25519 is provided by the maintained `cryptography` package and loaded only when the security API is used.

## Trust authority and registry

`build_signed_peer_trust_registry` creates a versioned snapshot signed by a separate operations authority. The verifier must pin both `trusted_authority_id` and its public key outside the registry. A public key embedded in the registry is never its own trust anchor.

A registry contains:
- stable registry ID, version, and exact predecessor digest;
- external authority ID and Ed25519 public key;
- issue and expiry times;
- a canonical, sorted set of peer records;
- registry digest and authority signature.

A peer record binds its stable peer ID, genesis and current public key, generation, explicit grants, active/revoked status, sequence floor/high-water, and complete key-transition chain. Grants are capability labels, not transport endpoints. The first implemented grant is `structural.contribution.submit`.

The registry authority can change grants by publishing a new signed registry version. It cannot silently rewrite a peer's identity key or delete a peer record. Existing peers remain in the registry; revocation is explicit. A revoked peer ID cannot be reactivated. Re-admission requires a new peer ID and a new genesis identity.

## Key rotation

`build_signed_peer_key_transition` creates a predecessor-linked key transition with two independent signatures:

- the retiring key authorizes the transition away from the current generation;
- the replacement key proves possession of the new private key.

The transition binds the stable peer ID, exact generation step, old and new public keys, last accepted sequence under the old key, next sequence floor, predecessor transition digest, and issuance time.

The registry verifier walks the complete chain from the genesis key. It checks both signatures, every predecessor, strict generation increments, increasing transition times, and sequence continuity. A registry cannot rewrite or truncate an earlier transition.

The sequence is monotonic across generations. If key generation 1 ended at sequence 41, generation 2 must start at sequence 42 or later. The trust store checks the transition against its live sequence high-water before installing it.

## Durable admission and replay protection

`PeerTrustStore` requires an explicit `PersistentStructuralMemory` instance and a caller-selected memory key. It does not choose a storage location or create a hidden database.

Install the initial registry:

    from structural_vision import PersistentStructuralMemory, PeerTrustStore

    memory = PersistentStructuralMemory(data_dir / "peer-trust")
    store = PeerTrustStore(
        memory,
        "trust:production-peers",
        trusted_authority_id=authority_id,
        trusted_authority_public_key_hex=authority_public_key_hex,
    )
    store.install_registry(registry)

Sign a contribution with a sequence:

    signed = peer_signing_key.sign_sequenced(
        contribution,
        sequence=1,
        key_generation=1,
    )
    admission = store.admit_signed_contribution(signed)

The store verifies the signed registry, active peer status, current key and generation, grant, contribution integrity, signature, sequence floor, and live sequence high-water. It then advances the sequence and records the latest admission in one compare-and-swap memory revision. Two concurrent submissions cannot both consume the same stored sequence: one wins the CAS; the other receives `PeerTrustConflict` and must reload before retrying.

The signed envelope contains a 32-byte random nonce as well as its monotonically increasing sequence. The durable replay rule is sequence-based; the nonce provides a unique signed challenge coordinate but is not a substitute for the persistent sequence ledger.

`PersistentStructuralMemory` supplies the crash-safe content-addressed object store, append-only hash-linked journal, and checkpoints. Reopening the memory and trust store restores the registry version and accepted sequence high-waters.

This is **local monotonicity**, not distributed consensus. An attacker who can roll back the entire memory root can roll back its journal head as well. Protecting against whole-root rollback requires an independently held checkpoint, quorum, hardware monotonic storage, or another fault domain. The current profile does not claim that protection.

## MCP interoperability

The MCP server now advertises two stateless peer-trust tools:

- `sv_inspect_peer_registry` verifies a supplied registry using a caller-pinned authority and returns a compact peer-policy projection.
- `sv_check_sequenced_contribution` checks a sequenced envelope's signature, active status, grant, generation, and registry sequence floor.

These are **preflight tools only**. The server does not retain a trust root, install a registry, inspect the live sequence high-water, or persist replay admission. Actual admission must be performed by a host application that configures `PeerTrustStore` with its own durable memory authority. This preserves the existing read-only MCP boundary.

Existing `sv_merge_structural_state` and `sv_compare_structural_state` remain signature-unaware. A caller must admit each sequenced contribution before adding it to an authenticated workflow. Agreement and divergence continue to describe payload equality under the shared comparison contract; they do not establish truth.

## Wire contracts

The signing profile uses RFC 8032 Ed25519 with 32-byte raw public keys and 64-byte signatures in lowercase hexadecimal. Canonical digests use the Structural Vision reference profile: sorted-key compact UTF-8 JSON with SHA-256 domain separation. The Ed25519 primitive and raw key/signature layout are compatible with The Virtual Layer's `vl.canonical.Ed25519Keypair` implementation. The Structural Vision registry and transition schema names/domains are distinct wire protocols; compatibility of the cryptographic primitive does not imply the registries are interchangeable.

Machine-readable schemas:
- [Peer trust registry](peer-trust-registry.schema.json)
- [Sequenced signed contribution](sequenced-signed-contribution.schema.json)
- [Shared structural state](shared-structural-state.schema.json)

## Explicitly unimplemented

This increment does not provide:
- private-key persistence, hardware-backed custody, or key escrow;
- registry-authority root rotation;
- distributed quorum replication or whole-memory-root rollback protection;
- remote MCP authentication, TLS/mTLS, or transport endpoint authorization;
- automatic trust registry distribution, live reload, or peer discovery;
- proof that a signed observation is correct or that a named realizer executed.

These remain separate deployment and evidence obligations.

## Ecosystem scaffolding

The design borrows the trust-state-machine structure from [The Virtual Layer's trust lifecycle](https://github.com/VL-utility/The-Virtual-Layer/blob/main/The%20Virtual%20Layer/python/vl/trust_lifecycle.py) and its RFC 8032 implementation in [vl.canonical](https://github.com/VL-utility/The-Virtual-Layer/blob/main/The%20Virtual%20Layer/python/vl/canonical.py). Structural Vision uses its own canonical contracts, `PeerSigningKey`, and existing `PersistentStructuralMemory` rather than importing the larger runtime.

E-CPU remains a candidate source for later transport or multi-fault-domain recovery work. Its structural-memory and recovery-lineage machinery are deliberately not embedded in this trust package.

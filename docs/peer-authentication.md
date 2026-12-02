# Authenticated peer contributions

Structural Vision's shared-state exchange is content-addressed, but a digest
alone does not authenticate the peer that produced a contribution. This
optional layer adds Ed25519 signatures while leaving the exchange model,
canonical contribution digest, and trust decisions separate.

## Objects and verification

- PeerSigningKey holds an Ed25519 private key in memory and signs one immutable StructuralContribution.
- SignedContribution wraps that contribution, its signing peer ID, key generation, public key, signing digest, and Ed25519 signature.
- PeerTrustAnchor is verifier-owned configuration binding one peer ID and key generation to one exact 32-byte public key.
- SignedContribution.admit(anchor) returns the typed contribution only after the signature and every binding verify.

The signature commits to the contribution digest and signer identity fields.
The contribution digest already binds the complete receipt, source, Ground,
intention, realizer, payload schema, payload, and parent links. The signing
message itself is a small canonical record containing a domain tag and the
signing digest, so Ed25519 implementations do not need to reproduce the
contribution's JSON encoding merely to verify the signature.

Install the optional dependency:

    python -m pip install -e ".[security]"

Example:

    python examples/signed_peer_exchange.py

The wire signature scheme is RFC 8032 Ed25519 with 32-byte raw public keys and
64-byte signatures, lowercase hexadecimal encoding, and the domain
"structural-vision.signed-contribution.signature.v1". The implementation uses
the maintained cryptography package rather than copying a cryptographic
primitive into the core. Its raw seed/public-key/signature profile is
compatible with The Virtual Layer's vl.canonical.Ed25519Keypair profile.
A pinned RFC 8032 test vector guards the byte-level signature behavior.

## Trust and limits

A public key included in a signed envelope is not a trust anchor. The verifier
must obtain PeerTrustAnchor from its own configuration or another independently
authenticated channel. Passing a peer's self-supplied key as the anchor defeats
the purpose of verification.

This first profile is intentionally smaller than The Virtual Layer's full
transport trust lifecycle. It does not implement key generation persistence,
key rotation, signed trust registries, revocation, per-message nonces,
monotonic sequence admission, TLS/mTLS, authorization, or distributed
anti-rollback storage. Callers own private-key protection, trust-anchor
distribution, revocation policy, and replay policy. A static signed contribution
can be replayed; state union remains idempotent by contribution digest.

Signature verification authenticates control of the pinned signing key for
the given peer ID and key generation. It does not certify observation
correctness, validate the truth of payload claims, prove independent operators,
or prove that a named realizer executed. Those remain separate verifier and
evidence obligations.

The MCP tool sv_verify_signed_contribution performs the same cryptographic
check when supplied a signed envelope and a trust anchor. The anchor is an
explicit tool input; this tool does not install or remember trust policy.
Existing state compare/merge tools remain signature-unaware. A client must
verify each signed contribution before adding it to an authenticated workflow.

## Ecosystem scaffolding

This design uses The Virtual Layer's RFC 8032 Ed25519 identity and
trust-lifecycle work as an architectural reference, especially vl.canonical
and vl.trust_lifecycle. E-CPU's durable Structural Memory, transport and
effect-authority systems remain separate realizer/runtime candidates; this
authentication package does not import them or replace Structural Vision's
existing persistent-memory authority.

The inspected source snapshots for this bridge are:
- Structural Vision base: 9e1cdf3003ab0a66375812972008901339bc1269.
- The Virtual Layer: bfacbd827e03039090105cd0840daddb040c2c64.
- E-CPU: dc359d8f9e4f1f29fef7de4ee9ff51e3f63fe145.

Relevant upstream reference components are [The Virtual Layer identity](https://github.com/VL-utility/The-Virtual-Layer/blob/main/The%20Virtual%20Layer/python/vl/canonical.py),
[its trust lifecycle](https://github.com/VL-utility/The-Virtual-Layer/blob/main/The%20Virtual%20Layer/python/vl/trust_lifecycle.py),
and [E-CPU's mutual-TLS transport](https://github.com/VL-utility/E-CPU/blob/main/mailcpu/mtls_transport.py).

# Canonical Structural Vision contracts

The shared contract package lives in `structural_vision.contracts`. It gives source adapters, observer algorithms, memory, and realizers a common identity and evidence vocabulary.

## Identity chain

`SourceRef` identifies observed material and its coverage. The source scope is one of:

- `complete-inline-bytes`
- `complete-object`
- `verified-range`
- `partial-capture`
- `synthetic-fixture`

A verified range requires explicit byte start and end coordinates. The content digest identifies the observed content; the SourceRef digest also binds source ID, revision, scope, locator, and provenance.

`RepresentationRef` identifies one versioned interpretation. Its content digest is generated from a canonical payload with a domain that includes representation ID and revision.

`GroundSpec` describes a language, state-space declaration, transitions, invariants, observers, cost model, and evidence. Its `ref` is an immutable `GroundRef` containing the canonical spec digest.

## Lens and intention

`LensSpec` declares source and target schemas, mapping description, observation-equivalence contract, context, invertibility class, and evidence. Invertibility is one of `exact`, `partial`, or `observational`.

`ObserverIntention` binds a Ground to a SourceRef and records the task, requested observation, coordinate domain, projection, action alphabet, horizon, resource budget, and authority requirements. Different intentions over the same Ground produce different identities and may induce different observer quotients.

## Resource and result

`ResourceVector` keeps latency, compute operations, memory, bytes read, communication, verification, and recovery as separate non-negative integer dimensions. `within` checks a measured vector against a ceiling componentwise.

`EpistemicStatus` records `exact`, `bounded`, `heuristic`, `indeterminate`, `unknown`, `refused`, or `failed`.

`RealizerSpec` binds an implementation identity and revision to its declared capabilities, numerical semantics, and evidence tier.

`ObservationReceipt` binds source, representation, Ground, intention, realizer, result digest, epistemic status, evidence scope, witness digests, resources, and metadata. Its canonical receipt digest is computed on construction and checked when an externally supplied digest is present. The receipt is a content-integrity record; any stronger signature or execution authority belongs to a separate policy layer.

## Canonicalization

Contract payloads use sorted-key, compact UTF-8 JSON with finite numbers. Mappings are recursively frozen at admission and sequences are converted to tuples, keeping the digest stable during the object's lifetime. Digests are domain-separated SHA-256 values:

[
H_d(x)=operatorname{SHA256}(d parallel 0x00 parallel operatorname{canonicalJSON}(x)).
]

These definitions establish the Python reference serialization. Cross-language conformance vectors will be added with native and WASM realizer integration.

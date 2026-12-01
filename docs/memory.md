# Durable structural memory

Structural Vision stores source bytes, Grounds, receipts, and deterministic observation results through one persistent memory authority.

## Storage layers

### Content-addressed source pages

`ContentAddressedPageStore` divides raw byte blobs into immutable 4 KiB pages. Each page identity is domain-separated and binds both the payload length and its SHA-256 digest after zero padding to the page width.

A stored `BlobRef` contains the complete blob SHA-256, byte length, and ordered page digests. Reads verify each page's domain digest and its expected position-dependent length, then verify the reconstructed blob length and content digest.

The page store supports exact range reads across page boundaries. An empty blob has a zero-page manifest with the SHA-256 digest of the empty byte string.

### Content-addressed objects

Ground specifications, receipts, and other JSON-compatible artifacts are encoded through the canonical contract serializer. The object filename is the SHA-256 digest of those exact canonical bytes. Reads verify the content digest and canonical encoding before returning an object.

### Append-only revision journal

`PersistentStructuralMemory` maintains:

- immutable content-addressed JSON objects;
- a global append-only `journal.jsonl`;
- per-key monotonic revisions;
- explicit parent-object digests;
- a global event sequence;
- a hash chain linking each event to the prior event;
- an atomic checkpoint bound to a specific journal prefix;
- an integrated CAS page store for byte material.

Every write requires an `expected_revision`. The write is committed only when the current key revision equals that expected head. A different revision produces `MemoryConflict`.

An identical latest object is idempotent and returns the existing revision. A changed object creates a new immutable object and journal event.

## Recovery protocol

On startup and before a memory operation, the registry:

1. Reads the append-only journal.
2. Truncates an unterminated final record to the preceding line boundary.
3. Parses every complete record using strict UTF-8 JSON and duplicate-key rejection.
4. Verifies canonical serialization, schema, global sequence, prior-event hash, and event digest.
5. Checks per-key revision increments and parent-object lineage.
6. Reads every referenced object and verifies its content digest and canonical encoding.
7. Verifies any checkpoint against the exact journal sequence, head hash, and reconstructed key state.
8. Publishes the restored in-memory index only after all checks pass.

Complete malformed or hash-invalid records stop recovery with `MemoryIntegrityError`. Only an incomplete final record is discarded.

A checkpoint is an atomic, checksummed snapshot of one journal prefix. The journal remains the source of truth; the checkpoint supplies a compact state assertion that is independently compared with the journal replay.

The append operation flushes and fsyncs the complete journal record. If the append raises, the file is truncated to its pre-append size and fsynced before the failure is returned. Cross-process writes are serialized through native file locks and a process-local reentrant lock.

## Crash-boundary validation

`tests/test_memory_crash_recovery.py` injects interruptions at the persistence
boundaries and reopens the registry to check the recovered state:

- A page or content-object write interrupted before atomic replacement leaves
  no published target. An interruption after replacement leaves a complete,
  digest-verifiable immutable object that can be safely reused.
- A failed journal fsync rolls the file back to its exact prior byte length and
  fsyncs that rollback. Previously committed events remain intact.
- An interruption after journal fsync but before the in-memory index is
  refreshed is recovered as a committed revision by a fresh registry instance.
- An interrupted checkpoint replacement leaves either the previous valid
  journal-prefix checkpoint or the new complete checkpoint. Journal replay
  produces the same logical state in both cases.

These tests exercise deterministic software fault points; they do not claim to
simulate physical power loss, filesystem bugs, controller caches, or media
failure on every supported storage device. The separate integrity tests cover
content tampering, malformed complete records, and torn journal tails.




## Predecessor VL store migration

`migrate_vl_store_v1(source_memory_root, target, page_store_root=...)` reads the
on-disk format used by The Virtual Layer's
`vl.store.PersistentStructuralMemory` and `DiskPageSpace`:

- `structural_memory.jsonl`: canonical JSONL records whose identity is
  `domain_digest("vl.structural-memory.v1", {law_family, record_id, spec, status})`.
- `pages/<prefix>/<digest>.vlpage`: a four-byte little-endian payload length
  followed by at most 4096 bytes; the digest is
  `domain_digest("vl.m1-page.v1", {len, raw_sha256})`, where
  `raw_sha256` hashes the payload padded with zero bytes to 4096 bytes.

The reader rejects incomplete JSONL tails, non-canonical or duplicate-key JSON,
non-certified source records, invalid record digests, absent/corrupt pages,
wrong page counts/lengths, and page sequences that do not reproduce the
canonical legacy record. It performs a read-only validation pass before any
destination writes.

Old M1 page identities are not reused as Structural Vision page identities:
the digest domains intentionally differ. The importer writes verified payloads
through the current CAS and stores an explicit old-digest to new `BlobRef`
mapping. Ledger records are preserved with their source line and digest
provenance. A deterministic source-bundle key and immutable per-item CAS writes
make interrupted imports safe to resume.

**Epistemic boundary:** source records are stored as archival records with
`archival_only_not_re_admitted`. The legacy `certified_ground` label is
preserved, but the importer does not reinterpret it as a current Structural
Vision Ground or re-run its original law verifier. Consumers must explicitly
reconstruct and revalidate a Ground under the current contracts before using it.

The source memory and page-store roots must remain offline/immutable during the
import. The legacy `memory_stats.json` counters are operational telemetry and
are intentionally not migrated as semantic memory.


## E-CPU checkpoint and page-backing migration

`migrate_mailcpu_checkpoint_v1(checkpoint_path, target)` reads E-CPU's
`mailcpu-checkpoint-v1` envelope. It reproduces the predecessor checkpoint
state hash using its exact sorted/compact JSON profile, then verifies every
`EventJournal` record using
`SHA256(bytes(previous_digest) || canonical_event_bytes)`. The archived
`mailcpu.structural-memory-registry.v1` snapshot is checked against the
journal anchor and proposal/admission event identities.

When the VM carries a `structural_memory_page_backing` v1 descriptor, the
reader validates its exact page-reference fields and local-page identities.
Local pages are copied into the current content-addressed store with explicit
old-digest to new-`BlobRef` mappings. Revision-pinned structural page
references are retained exactly as descriptors, not activated as executable
providers.

The complete predecessor checkpoint state, registry snapshot, journal and
page-backing descriptor are retained as content-addressed archival objects.
The report binds the checkpoint digest, raw checkpoint hash, journal head,
record counts and page totals.

**Activation boundary:** this importer does not call E-CPU's runtime
`HeadlessOS.from_snapshot` or `StructuralMemoryRegistry.from_snapshot`.
It does not transfer host callbacks, admission policies, generator
implementations, or witness-verification authority. It confirms envelope
integrity, journal-chain integrity, registry/journal identity consistency, and
page descriptor integrity; it does not independently re-prove the old law
certificates. Re-activation requires a separate current-contract verifier and
an explicit host authority decision.

## Measured operation receipts

Use `memory.measure(operation)` to measure one high-level operation without
changing its ordinary return or exception behavior:

```python
with memory.measure("memory.put") as measured:
    revision = memory.put("ground/main", value, expected_revision=0)
    measured.record_result(revision)

receipt = measured.receipt
assert receipt is not None and receipt.verify()
```

The digest-bound `MemoryOperationReceipt` separates three dimensions:

- `resources`: elapsed latency, bytes read, verification work, and recovery work
  expressed through the shared `ResourceVector` contract.
- `io`: page, content-object, journal, and checkpoint read/write operation
  counts and serialized byte counts. Bytes written remain explicit here rather
  than changing the existing shared `ResourceVector` schema.
- `recovery`: restore runs, journal events replayed, content objects verified,
  checkpoint validations, and torn-tail repairs.

A failed operation still produces a receipt with its error type; the original
exception continues to propagate. Call `record_result()` to bind a canonical
result digest. Binary results are bound by byte length and SHA-256 digest.
`PersistentStructuralMemory.open_measured(root)` additionally returns a
startup receipt for the initial journal replay and checkpoint validation,
which occur before a normal measurement scope can be opened.

Receipts can be persisted as ordinary immutable memory revisions through
`put_operation_receipt()` and reconstructed with
`get_operation_receipt()`. Their canonical payload and digest are checked
again on read.

**Measurement boundary:** these are application-visible serialized/page-file
byte counts and operation counts. They do not represent physical device
sectors, filesystem metadata, controller write amplification, or memory
high-water allocation. The corresponding unmeasured `ResourceVector`
dimensions remain zero and must not be interpreted as measured zero-cost work.

## Typed artifact helpers

`put_ground_spec` accepts a validated `GroundSpec` and stores its canonical payload and Ground digest. `get_ground_spec` reconstructs the typed object and recomputes the digest.

`put_model_ground` stores a `ModelGroundSpec` with its model ID, revision, architecture metadata, pinned file/header identities, tensor-directory digest, and canonical ModelGround digest. `get_model_ground` checks the schema and digest before returning the serialized model Ground.

Tensor payload windows use `store_blob` and are linked by immutable journal records carrying the tensor descriptor, observed-range SourceRef, DataGround digest, and BlobRef.

`put_receipt` admits an `ObservationReceipt` after its content identity verifies. `get_receipt` rechecks the nested receipt digest before returning the serialized receipt.

Causal model state uses the typed `put_model_state()`, `get_model_state()`, and `restore_model_state()` methods. The journal record binds a `ModelStateSnapshot` to its capture receipt, input-prefix SourceRef, ModelGround, graph, realizer, tensor payload digest, and immediate parent position. Restore verifies each 4 KiB page and the complete tensor digest, then returns a bounded page-backed reader. See [Causal model-state memory](model-state.md).

These helpers protect artifact shape and identity. Ground certification, observer evidence, and receiver execution authority remain distinct contracts supplied by their respective producers and realizers.

## Deterministic cache

A `CacheIdentity` includes:

- source identity;
- selected representation identity;
- Ground identity;
- observer intention identity;
- realizer identity;
- operation-contract digest;
- evidence scope.

Cache admission requires an internally valid receipt with `EXACT` or `BOUNDED` epistemic status and an operation declared both pure and deterministic. The stored entry contains the full identity and receipt. A repeated identical computation returns its existing immutable cache revision; a contradictory result under the same identity raises an integrity error.

A cache hit is scoped to the precise source, interpretation, Ground, intention, realizer, operation, and evidence scope. Effectful operations, heuristic results, and unresolved observations do not enter this cache path.

## API

```python
from pathlib import Path

from structural_vision import (
    DataGround,
    PersistentStructuralMemory,
)

memory = PersistentStructuralMemory(Path(".structural-vision-memory"))

source = DataGround.from_bytes(
    b'{"states":["a","b"]}',
    source_id="experiment:input",
    revision="snapshot-1",
)
blob = memory.store_blob(source.data)

revision = memory.put(
    "experiment/source-ground",
    {
        "source_ref": source.source.to_dict(),
        "data_ground_digest": source.digest,
        "blob_ref": blob.to_dict(),
    },
    expected_revision=0,
)

memory.checkpoint()
report = memory.verify()
print(revision.revision, report["status"])
```

## Source lineage

The storage implementation composes three predecessor ideas:

- **The Virtual Layer:** 4 KiB content-addressed pages, on-disk digest verification, atomic replacement, cross-process file locking, and range-based page access.
- **VL-Buildout:** immutable content-addressed objects, append-only hash-chained journal, torn-tail recovery, and checkpoint verification against journal history.
- **E-CPU:** immutable structural descriptions, explicit revisions and parents, and separation between stored evidence and semantic admission.

Structural Vision owns the combined schema and persistence authority; the predecessor systems remain source references and backend integration targets.

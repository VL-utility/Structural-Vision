# Model Grounds and Safetensors observation

Structural Vision represents a model as a versioned Ground built from source-linked model files, architecture metadata, tensor directories, and observed parameter ranges.

## Four distinct model identities

1. **Model identity:** the logical model identifier and immutable repository/snapshot revision.
2. **File identity:** a path within that model revision, declared file size, and the exact observed header capture.
3. **Architecture identity:** configuration and architecture metadata interpreted under a declared schema.
4. **Parameter identity:** each tensor's file, dtype, shape, relative data offsets, absolute file coordinates, and content digest for every range actually acquired.

These identities compose into a ModelGroundSpec. A header observation establishes tensor names and coordinates; supplied tensor parameter bytes acquire their own observed-range DataGround identities. They are not called cryptographically verified against the full file unless an acquisition layer supplies a proof of inclusion or an independently trusted file digest.

## Safetensors header admission

`SafetensorsHeader.from_prefix()` consumes caller-supplied bytes containing:

- the eight-byte little-endian header length;
- the complete JSON header;
- the declared total model-file size;
- the model ID, pinned revision, and file path.

Header length is bounded at 16 MiB. The first header byte must be `{`. The JSON parser rejects duplicate keys, invalid UTF-8, non-finite values, and malformed roots. `__metadata__` must be a string-to-string mapping.

Each tensor descriptor requires exactly:
- `dtype`: a non-empty dtype label;
- `shape`: an array of non-negative integer dimensions;
- `data_offsets`: a pair of non-negative byte offsets relative to the Safetensors data section.

The parser derives absolute file offsets by adding `8 + header_length`. It checks file bounds, overlapping ranges, and complete coverage of the data buffer: tensor ranges must have no gaps and the final range must end exactly at EOF. Known dtype sizes are represented in bits, not rounded bytes. This includes sub-byte F4/F6 values, the FP8 variants, and C64. Shape bit counts must be byte-aligned and match the declared range length. Unknown dtype labels retain their addressability and byte range while remaining outside numerical dtype admission.

The parser follows the [Safetensors file-format contract](https://github.com/safetensors/safetensors/blob/main/README.md#format), including duplicate-key rejection and full data-buffer coverage.

The header capture is stored as a SourceRef with `PARTIAL_CAPTURE` scope and exact prefix coordinates. ModelFileRef binds that capture to its pinned file path, model revision, file size, and data-section start.

## Bounded tensor windows

`SafetensorsHeader.tensor_range_ground(name, data, range_offset=...)` admits a supplied byte window within a declared tensor. Each window is bounded by DataGround's 65,536-byte limit and carries:

- absolute file byte start and end;
- the full tensor's declared start and end;
- its offset within the tensor;
- model-file and header identities;
- the tensor descriptor digest.

A caller may acquire a large tensor through a sequence of windows. Every window remains separately addressable and can be persisted as a CAS blob. The SourceRef uses `OBSERVED_RANGE` scope and binds the supplied byte count to exact file/tensor coordinates. This records what was observed; it does not prove that an arbitrary byte sequence came from the declared model file. A trusted acquisition adapter may use `VERIFIED_RANGE` only when it supplies the additional verification evidence required by that contract.

## ModelGroundSpec

`ModelGroundSpec.from_headers()` composes one or more source-bound Safetensors headers under a model ID, immutable revision, and architecture mapping. ModelGroundSpec v2 includes the actual typed TensorDescriptor records. Its tensor-directory digest is recomputed from the pinned model files and the canonical descriptor list, so a graph can resolve every parameter reference to an exact descriptor within this model revision.

The typed memory API `PersistentStructuralMemory.put_model_ground()` / `get_model_ground()` persists and verifies the ModelGroundSpec. Tensor-window bytes can be stored through the same memory authority's `store_blob()` / `load_blob()` APIs, with the matching source and tensor descriptors stored as an immutable journal record.


## Offline pinned Hugging Face snapshot import

\`import_pinned_huggingface_snapshot(capture, memory)\` admits a caller-supplied
Hugging Face snapshot under a **40-character immutable Git commit SHA**. Branch
names and tags are rejected. The importer is offline: it does not resolve
\`main\`, query the Hub, follow LFS pointers, or download files.

The capture contains:
- the complete \`config.json\` bytes;
- complete optional tokenizer files, such as \`tokenizer.json\` and
  \`tokenizer_config.json\`;
- an optional complete \`model.safetensors.index.json\`;
- one bounded Safetensors header prefix and declared whole-file size per shard.

Config, tokenizer, index, and auxiliary metadata are stored as complete
content-addressed blobs. Safetensors shard files are **not** copied in full by
this importer; only each exact bounded header prefix is stored, while the
existing tensor-window APIs remain responsible for parameter payload ranges.

### Shard-index reconciliation

For indexed snapshots, the reader strictly parses \`metadata\` and
\`weight_map\`, then reconstructs the tensor-name-to-shard map from the actual
Safetensors headers. It requires exact equality: no missing tensor names, extra
tensor names, duplicate tensor names across shards, or wrong shard assignments.
If \`metadata.total_size\` is supplied, it must equal the sum of the tensor byte
ranges described by the parsed headers. Multi-shard snapshots require an
index; a single-shard snapshot may omit it.

This matches the documented Hugging Face sharded-checkpoint index model: the
index maps parameter names to shard files, and its metadata may include the
total parameter size. See the
[Transformers sharded-checkpoint documentation](https://huggingface.co/docs/transformers/main/models)
and the [Hugging Face Hub model-file documentation](https://huggingface.co/docs/hub/transformers)
for the upstream file conventions.

### Import and restore

\`\`\`python
from structural_vision import (
    PersistentStructuralMemory,
    PinnedHuggingFaceSnapshotCapture,
    RepositoryFileCapture,
    SafetensorsShardCapture,
    import_pinned_huggingface_snapshot,
    get_pinned_huggingface_snapshot_receipt,
)

memory = PersistentStructuralMemory("model-memory")
capture = PinnedHuggingFaceSnapshotCapture(
    model_id="org/model",
    revision="<40-character-commit-sha>",
    config_file=RepositoryFileCapture("config.json", config_bytes),
    shards=(SafetensorsShardCapture(
        "model.safetensors",
        file_size=declared_file_size,
        header_prefix=observed_header_prefix,
    ),),
    tokenizer_files=(
        RepositoryFileCapture("tokenizer.json", tokenizer_bytes),
    ),
)
imported = import_pinned_huggingface_snapshot(capture, memory)
assert imported.receipt.verify_artifacts(memory, imported.model_ground)

reopened = PersistentStructuralMemory("model-memory")
receipt = get_pinned_huggingface_snapshot_receipt(
    reopened, imported.receipt_key
)
assert receipt.verify_artifacts(reopened, imported.model_ground)
\`\`\`

The immutable snapshot key is derived from model ID and commit SHA. Metadata
artifacts, shard header prefixes, ModelGround, index identity and the snapshot
receipt are persisted in CAS and append-only memory revisions. Re-importing
the same bytes is idempotent; conflicting bytes for the same model ID and
revision are refused.

### Acquisition and trust boundary

The caller supplies the bytes and the claimed revision. Each complete metadata
file receives a \`COMPLETE_INLINE_BYTES\` SourceRef; each shard header remains a
\`PARTIAL_CAPTURE\` SourceRef created by the Safetensors parser. All source
records explicitly carry \`repository_origin_authenticated=false\`.

A 40-character SHA is a pinned revision **claim**, not proof that the
caller-supplied files came from that repository commit. This adapter does not
authenticate Hub origin, verify Git/LFS objects, prove whole-shard file hashes,
or upgrade parameter ranges to \`VERIFIED_RANGE\`. An acquisition adapter with
trusted repository access must supply those additional proofs before such
claims are made.

The importer enforces bounded sizes, strict UTF-8 JSON with duplicate-key and
non-finite-number rejection, safe relative POSIX paths, unique repository
paths, exact shard/index consistency, and a bounded aggregate of metadata and
header captures. It preserves tokenizer and auxiliary files as opaque,
source-addressable blobs instead of pretending to interpret every tokenizer
implementation.

## Example

```python
from structural_vision import ModelGroundSpec, SafetensorsHeader

header = SafetensorsHeader.from_prefix(
    observed_prefix,
    model_id="org/model",
    revision="pinned-commit",
    file_path="model.safetensors",
    file_size=declared_file_size,
)

model_ground = ModelGroundSpec.from_headers(
    model_id="org/model",
    revision="pinned-commit",
    architecture={"model_type": "example"},
    headers=(header,),
)

tensor = header.tensor("model.layers.0.weight")
window = header.tensor_range_ground(
    tensor.name,
    observed_tensor_bytes,
    range_offset=0,
)
```

See `examples/model_ground.py` for a complete synthetic example and durable-memory round trip.

## Source lineage

- **VL-I:** distinct model-source, architecture, parameter-snapshot, and execution identities; verified pretrained range memory and causal-state memory.
- **VL-64:** hosted model addressing, bounded file ranges, and tensor-coordinate navigation.
- **E-CPU:** Hugging Face model Grounds and model-weight Grounds.
- **Structural Vision:** canonical SourceRef, DataGround, CAS blob, Ground, and receipt contracts used to compose model observations.

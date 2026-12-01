# Model Grounds and Safetensors observation

Structural Vision represents a model as a versioned Ground built from source-linked model files, architecture metadata, tensor directories, and observed parameter ranges.

## Four distinct model identities

1. **Model identity:** the logical model identifier and immutable repository/snapshot revision.
2. **File identity:** a path within that model revision, declared file size, and the exact observed header capture.
3. **Architecture identity:** configuration and architecture metadata interpreted under a declared schema.
4. **Parameter identity:** each tensor's file, dtype, shape, relative data offsets, absolute file coordinates, and content digest for every range actually acquired.

These identities compose into a ModelGroundSpec. A header observation establishes tensor names and coordinates; tensor parameter bytes acquire their own verified-range DataGround identities.

## Safetensors header admission

`SafetensorsHeader.from_prefix()` consumes caller-supplied bytes containing:

- the eight-byte little-endian header length;
- the complete JSON header;
- the declared total model-file size;
- the model ID, pinned revision, and file path.

Header length is bounded at 16 MiB. The JSON parser rejects duplicate keys, invalid UTF-8, non-finite values, and malformed roots. `__metadata__` must be a string-to-string mapping.

Each tensor descriptor requires exactly:
- `dtype`: a non-empty dtype label;
- `shape`: an array of non-negative integer dimensions;
- `data_offsets`: a pair of non-negative byte offsets relative to the Safetensors data section.

The parser derives absolute file offsets by adding `8 + header_length`. It checks file bounds, overlapping ranges, and exact shape-times-dtype-width byte size for the admitted scalar dtype table. Unknown dtype labels retain their addressability and byte range while remaining outside numerical dtype admission.

The header capture is stored as a SourceRef with `PARTIAL_CAPTURE` scope and exact prefix coordinates. ModelFileRef binds that capture to its pinned file path, model revision, file size, and data-section start.

## Bounded tensor windows

`SafetensorsHeader.tensor_range_ground(name, data, range_offset=...)` admits a supplied byte window within a declared tensor. Each window is bounded by DataGround's 65,536-byte limit and carries:

- absolute file byte start and end;
- the full tensor's declared start and end;
- its offset within the tensor;
- model-file and header identities;
- the tensor descriptor digest.

A caller may acquire a large tensor through a sequence of windows. Every window remains separately addressable and can be persisted as a CAS blob. A range receipt records the bytes that were actually supplied to the observer.

## ModelGroundSpec

`ModelGroundSpec.from_headers()` composes one or more source-bound Safetensors headers under a model ID, immutable revision, and architecture mapping. Its digest binds the architecture identity, ordered file identities, and the digest of the combined tensor directory.

The typed memory API `PersistentStructuralMemory.put_model_ground()` / `get_model_ground()` persists and verifies the ModelGroundSpec. Tensor-window bytes can be stored through the same memory authority's `store_blob()` / `load_blob()` APIs, with the matching source and tensor descriptors stored as an immutable journal record.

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

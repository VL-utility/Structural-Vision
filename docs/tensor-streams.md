# Tensor window streams

A `TensorWindowStream` is a complete tensor parameter represented as a set of bounded `DataGround` byte windows.

## Admission

`assemble_tensor_windows(header, tensor_name, windows)` verifies:

- each window is a DataGround with `OBSERVED_RANGE` or `VERIFIED_RANGE` scope;
- source ID and revision identify the same pinned model file and tensor;
- file path/size, tensor start/end, model-file-reference digest, header digest, and TensorDescriptor digest match;
- `tensor_range_offset` maps to the exact absolute `byte_start` and `byte_end`;
- the observed bytes match the locator length (DataGround invariant);
- after sorting by relative offset, windows provide a gap-free, non-overlapping cover of the entire declared tensor range.

The stream retains its original windows. It does not concatenate the tensor into an unbounded byte allocation. Its digest binds the tensor descriptor, model/header identity, content SHA-256, and all observed window SourceRef identities.

## Operations

- `read_range(offset, length)` returns a range no larger than DataGround's 65,536-byte window ceiling.
- `iter_chunks(chunk_size)` yields a complete tensor in bounded chunks.
- `to_bytes(max_bytes)` materializes a tensor only after an explicit caller-provided limit check.
- `decode_f32(max_bytes)` decodes only a known F32 tensor with verified shape/byte-size consistency, little-endian encoding, and finite values.

A complete window cover establishes that the supplied observations cover the tensor's declared coordinate interval. It does not authenticate arbitrary supplied bytes against the original full model file. The stream preserves `OBSERVED_RANGE` provenance unless a separate acquisition layer provides a valid authenticity proof and supplies `VERIFIED_RANGE` evidence.

See `examples/f32_linear.py` for a synthetic parameter stream, and `tests/test_tensor_stream.py` for gap, overlap, identity-substitution, and bounded-read cases.

# Causal model-state memory

Structural Vision stores recurrent, KV, attention, convolution, and hidden-intermediate tensors as immutable page-backed state snapshots. Each snapshot is bound to one pinned ModelGround, one NeuralGraphSpec, one input-prefix identity, one realizer receipt, and one position in a named sequence.

This contract addresses durable state identity and recovery. It does **not** by itself establish that the state was correctly produced by a model transition. That claim requires the capture realizer and its independent verifier to demonstrate the model-specific transition semantics.

## State tensor identity

A `ModelStateTensor` records:

- tensor name and declared state role by snapshot kind;
- dtype and bit width;
- exact shape and byte length;
- SHA-256 of the supplied tensor bytes;
- a `BlobRef` containing ordered 4 KiB page digests.

Dtype and shape must imply an integral byte count equal to the observed byte length. The BlobRef must name the same content digest and byte length.

Tensor bytes are inserted through Structural Memory's content-addressed page store. The snapshot itself contains only immutable page references and tensor metadata. It does not embed a complete recurrent/KV tensor in the journal object.

## Snapshot identity and sequence lineage

A `ModelStateSnapshot` binds:

- model ID and pinned model revision;
- ModelGround spec digest and NeuralGraphSpec digest;
- sequence ID and state kind;
- token/state position;
- input-prefix digest;
- realizer identity and ObservationReceipt digest;
- the complete typed tensor set;
- parent snapshot digest and parent position;
- an immutable model-specific runtime cursor for continuation metadata such as head ID, native position, causal chain, or source-index identity.

A genesis snapshot has position zero and no parent. Each child must immediately follow its parent. The persistent memory key is scoped by model Ground, neural graph, sequence ID, and state kind. Snapshot schema v2 adds the required cursor field; v1 snapshot records are not silently reinterpreted as v2.

The state payload digest is computed from the exact typed tensor descriptors and their content-addressed BlobRefs. The capture receipt's output digest must equal that state payload digest. Its ObserverIntention must name the sequence, position, input prefix, model Ground, graph, tensor names, state payload digest, and exact runtime cursor. The cursor is immutable and contributes to the snapshot digest but is not confused with the tensor payload. The intention's subject must be the exact SourceRef for the input prefix.

## Append and recovery

`PersistentStructuralMemory.put_model_state(snapshot, receipt, expected_revision=...)` performs the following checks before appending:

1. Valid ObservationReceipt and EXACT/BOUNDED epistemic status.
2. Receipt source equals intention subject and matches the declared input-prefix digest.
3. Receipt Ground and intention Ground agree with the pinned ModelGround.
4. Receipt realizer matches the snapshot realizer identity.
5. Receipt output digest equals the exact state tensor-set digest.
6. Receipt intention binds the same graph, sequence, state kind, position, tensor names, and prefix.
7. Compare-and-swap expected revision is the current journal head.
8. The snapshot's parent digest/position and stream identity match the immediately preceding state revision.

Every accepted snapshot is a content-addressed journal object with an immutable parent link. A stale, skipped, substituted, or forked snapshot is refused.

`get_model_state()` verifies the selected revision and its immediate parent. `restore_model_state()` pins one exact journal revision, revalidates the receipt and lineage, and verifies each tensor by reading its page digests in 4 KiB increments.

## Bounded state restoration

The returned `RestoredModelState` does not eagerly materialize all tensors.

- `verify_tensor(name)` verifies each physical CAS page and streams the full tensor SHA-256.
- `verify_all()` verifies the complete snapshot's tensor set.
- `read_tensor_range(name, offset, length)` reads no more than 65,536 bytes at once.
- `iter_tensor_chunks(name, chunk_size)` streams the complete state tensor in bounded chunks.
- `materialize_tensor(name, max_bytes=...)` requires an explicit byte ceiling.

This allows KV and recurrent state larger than one DataGround window to remain addressable without unbounded restore allocations.

## State kinds

The current schema recognizes `recurrent`, `kv-cache`, `attention-cache`, `convolution`, `hidden-intermediate`, and `custom`. These are labels, not architecture claims. A realizer must supply the correct tensor names, dtype/shape, transition identity, and independent capture evidence for each model family.

## Scope and limits

A valid memory restore establishes that the exact accepted state bytes, descriptors, receipt, and parent-linked sequence have been preserved and reloaded. It does not establish:

- that the tensor values are the original pretrained model's actual causal state;
- that a claimed hidden-state transfer occurred between named layers;
- that replaying the model from this state reproduces the same next output;
- that the model's transition law is mathematically correct;
- that the underlying host or execution authority is trusted;
- that state is replicated across independent machines.

Those stronger claims require a model-specific realizer/verifier pair, such as the native causal-chain witnesses studied in VL-I and the original layer-state/page checkpoint path studied in E-CPU.

## Source lineage

- **VL-I SHAPE-009/010:** source-qualified causal positions, immutable parent Ground expansion, actual interlayer state witnesses, and the distinction between real causal states and hypothetical manifold mixtures.
- **E-CPU:** typed tensor checkpoints, content-addressed page backing, original Qwen GDN recurrent/convolution states and GQA key/value state snapshots, and process-death recovery.
- **Structural Vision:** ModelGround/NeuralGraph identity, ObservationReceipt, 4 KiB CAS pages, append-only revisions, and compare-and-swap journal semantics.

The first implementation deliberately brings the storage and identity contract across without claiming to have ported the Qwen model runtime.


## Native VL-I Qwen adapter

The optional `structural_vision.integrations.QwenCausalStateAdapter` bridges the native VL-I selected-head checkpoint to ModelStateSnapshot v2. It stores convolution history and the 128×128 recurrent matrix as F64 CAS tensors, with the upstream checkpoint digest, model/index identity, head ID, native position, genesis, and chain preserved in the runtime cursor.

On restore, Structural Vision verifies its own receipt and pages, reconstructs the native checkpoint envelope, recomputes the VL-I checkpoint digest, and invokes the supplied native class's `restore()` method. The adapter can then compare one subsequent step between an uninterrupted and resumed native head.

See [VL-I Qwen state integration](integrations/vli-qwen-state.md). The core test uses a deterministic protocol fixture; an actual pinned pretrained-weight continuation run remains separate and is not claimed by that fixture.

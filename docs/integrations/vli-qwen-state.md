# VL-I Qwen causal-head state adapter

This integration connects Structural Vision's ModelStateSnapshot v2 and durable CAS memory to the native `vli.qwen_causal_head.QwenCausalHead` checkpoint protocol. It is optional: Structural Vision does not import or install VL-I or VL-64 as a core dependency.

## Native state contract

The VL-I causal head checkpoint contains:

- the native checkpoint schema and trained Ground digest;
- selected head ID;
- native causal position;
- genesis identity and predecessor chain head;
- causal convolution history (up to three 384-wide rows);
- gated-delta recurrent state (128 × 128);
- independent VL-64 state digests for history and recurrent state;
- a native checkpoint digest.

The integration reads these fields through `checkpoint()`. It does not reimplement the Qwen operator path.

## Structural Vision representation

The adapter stores two F64 ModelStateTensors:

| Tensor | Shape | Meaning |
|---|---:|---|
| `qwen.head.NN.convolution_history` | `[history_rows, 384]` | Native causal depthwise-convolution history |
| `qwen.head.NN.recurrent_state` | `[128, 128]` | Native selected-head gated-delta state |

At position zero, both tensors use canonical empty shapes `[0,384]` and `[0,128]`; presence flags in the runtime cursor distinguish an uninitialized state from an empty initialized tensor.

The v2 runtime cursor retains the native schema, native checkpoint digest, trained Ground digest, immutable model revision, weight-index digest, selected head, native position, genesis, causal chain, state-presence flags, and both native state digests.

The capture receipt binds the typed state payload digest and the complete cursor. Structural Memory then persists the tensors as 4 KiB content-addressed pages, with append-only parent-linked revisions and compare-and-swap.

## Capture

After creating a native `QwenCausalHead`, a pinned ModelGround and graph, and a SourceRef for the exact consumed token prefix:

```python
from structural_vision import PersistentStructuralMemory
from structural_vision.integrations import QwenCausalStateAdapter
from vli.qwen_causal_head import QwenCausalHead

adapter = QwenCausalStateAdapter()
memory = PersistentStructuralMemory("./structural-memory")

# The native head must already be bound to the exact trained Ground.
head = QwenCausalHead(trained_ground, head=7)

# Persist a genesis checkpoint before token advancement.
snapshot0, receipt0 = adapter.capture(
    head,
    trained_ground=trained_ground,
    model_ground=model_ground,
    graph=neural_graph,
    input_prefix=empty_prefix_source,
    sequence_id="conversation-0001",
    page_store=memory.pages,
)
memory.put_model_state(snapshot0, receipt0, expected_revision=0)

# After each successful native head.next(...), capture the new prefix/state.
snapshot1, receipt1 = adapter.capture(
    head,
    trained_ground=trained_ground,
    model_ground=model_ground,
    graph=neural_graph,
    input_prefix=prefix_after_token_1,
    sequence_id="conversation-0001",
    page_store=memory.pages,
    parent=snapshot0,
)
memory.put_model_state(snapshot1, receipt1, expected_revision=1)
```

The native head's own transition must succeed before `capture()` is called. The caller supplies a SourceRef for the exact prefix consumed by that state. The first stored revision is a native genesis checkpoint at position zero; subsequent native positions extend it one at a time.

## Restore and parity

A replacement process reopens Structural Memory, restores one immutable revision, and passes its page-backed state to the adapter:

```python
restored_memory = PersistentStructuralMemory("./structural-memory")
restored = restored_memory.restore_model_state(snapshot1.memory_key)
resumed_head = adapter.restore(
    restored,
    native_head_type=QwenCausalHead,
    trained_ground=trained_ground,
)

# Use independent navigators over the same pinned weight index.
parity = adapter.compare_next_step(
    uninterrupted_head,
    resumed_head,
    uninterrupted_nav=nav_a,
    resumed_nav=nav_b,
    hidden=next_hidden,
    row_witness=next_embedding_witness,
)
assert parity["status"] == "PASS"
```

Restore verifies every CAS page and tensor digest, reconstructs the original native checkpoint envelope, verifies its upstream domain-separated digest, and then calls `QwenCausalHead.restore()`. The native implementation performs its own schema, Ground, genesis, position, chain, shape, and state-digest checks.

`compare_next_step()` executes the same next token through two independently initialized navigators. It requires exact equality of the native observation and the complete next checkpoint—not just a rounded output scalar.

## Evidence scope

A successful parity result means one selected native Qwen Gated DeltaNet value head resumed with the same output and next recurrent/convolution state as an uninterrupted instance, under the same pinned source identity and input.

It does **not** mean:
- a complete 48-head layer was executed;
- the layer FFN or the remaining 63 layers were executed;
- the full model's vocabulary logits or generated token were reproduced;
- the complete Qwen model was run;
- an independent machine or host is trusted.

The VL-I native operator path and its own recurrence reference remain the authorities for the selected head. Structural Vision adds durable, content-addressed state identity and a process-reopen boundary.

## Coordinated head-set snapshots

`QwenCausalHeadSetAdapter` groups a declared set of native head IDs into one ModelStateSnapshot, one receipt, one journal revision, and one causal position. Its default configuration is all 48 Gated DeltaNet value heads. A deliberately smaller `head_ids` tuple is allowed for partial research, and the cursor labels that result `declared_head_subset`; only the exact IDs 0 through 47 receive `complete_48_value_heads` coverage.

Each head contributes its native convolution-history and recurrent-state tensors plus its own upstream checkpoint digest, genesis, chain, and state digests. The group cursor binds the common native Ground, weight index, source revision, and position.

`advance_transactionally()` clones every configured native head using its upstream `restore()` method, then runs the next token across the clones. The caller's original head mapping is never mutated. If any head refuses or raises, all staged clones are discarded. On success, the caller should:
1. capture the returned staged mapping as one head-set snapshot;
2. append it to Structural Memory using the current expected revision;
3. replace the live mapping with the staged mapping only after the memory append succeeds.

Thus neither a failed head transition nor a failed memory append publishes a partial live-head update. The read-only weight navigator may still have acquired/cache-populated source ranges before a failure; that is evidence acquisition, not model-state publication.

`compare_next_step()` first requires identical initial native checkpoints for every configured head. It then advances independent clones through separate navigators and compares every per-head observation plus every full next native checkpoint.

This is a coordinated **Gated DeltaNet value-head state** path. It does not yet execute the rest of Qwen's layer, the FFN, full attention, the 64-layer stack, final logits, or token generation. Even a complete 48-head set is not a complete Transformer layer.
 
## Tests

`tests/test_vli_qwen_state_adapter.py` uses a protocol-compatible deterministic head so the core CI can test the bridge without vendoring or silently installing external model repositories. It verifies:
- genesis snapshots with uninitialized history/state;
- F64 page-backed serialization and native checkpoint reconstruction;
- process-style memory reopen;
- exact next-step output and next-state parity;
- refusal when the pinned index identity is substituted;
- refusal when a native checkpoint digest is changed.

A separate integration run with the actual VL-I and VL-64 checkouts is still required to certify the live trained Qwen operator path. The deterministic fixture is an adapter test, not pretrained-model evidence.

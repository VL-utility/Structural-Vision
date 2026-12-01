from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct

import pytest

from structural_vision import (
    DataGround,
    ModelGroundSpec,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    MemoryIntegrityError,
    PersistentStructuralMemory,
    SafetensorsHeader,
)
from structural_vision.integrations import QwenCausalHeadSetAdapter, QwenCausalStateAdapter
from structural_vision.integrations.vli_qwen import (
    QWEN_CAUSAL_CHECKPOINT_SCHEMA,
    QWEN_CAUSAL_HEAD_SCHEMA,
    QwenStateAdapterRefused,
    _native_digest,
    _native_state_digest,
)


NATIVE_GROUND = {
    "route": "qwen-27b",
    "model": "Qwen/Qwen3.8-27B",
    "revision": "a" * 40,
    "ground_digest": "1" * 64,
    "index_sha256": "2" * 64,
    "index_ground_digest": "3" * 64,
}


class FakeNativeQwenHead:
    """A deterministic 128x128 stateful head implementing the VL-I checkpoint protocol."""

    def __init__(self, trained_ground, *, head=7):
        self.g = dict(trained_ground)
        self.head_id = head
        self.position = 0
        self.history = None
        self.state = None
        self.genesis = _native_digest(
            QWEN_CAUSAL_HEAD_SCHEMA,
            {"model_ground": trained_ground["ground_digest"], "head_id": head},
        )
        self.chain = self.genesis

    def next(self, nav, hidden, row_witness, *, expected_head):
        if expected_head != self.chain or self.position >= 32:
            raise ValueError("stale native predecessor")
        if len(hidden) != 5120 or row_witness.get("token_id") is None:
            raise ValueError("invalid native token input")
        token = int(row_witness["token_id"])
        prior = self.state
        factor = (token + 1.0) / 1000.0
        if prior is None:
            state = [[factor + (row + column) / 1_000_000 for column in range(128)]
                     for row in range(128)]
        else:
            state = [
                [prior[row][column] * 0.99 + factor for column in range(128)]
                for row in range(128)
            ]
        history_row = [factor + (index / 10_000_000) for index in range(384)]
        history = (self.history or []) + [history_row]
        history = history[-3:]

        result = {
            "schema": QWEN_CAUSAL_HEAD_SCHEMA,
            "model": self.g["model"],
            "revision": self.g["revision"],
            "position": self.position,
            "head": self.head_id,
            "token_id": token,
            "embedding_sha256": row_witness["embedding_sha256"],
            "output_row0_selected_head_contribution": round(
                math.fsum(state[0][column] * hidden[column] for column in range(128)),
                12,
            ),
            "head_beta": round(factor, 12),
            "head_log_decay": round(-factor, 12),
            "independent_recurrence_max_abs_error": 0.0,
            "causal_convolution_history_digest": _native_state_digest(history),
            "causal_recurrent_state_digest": _native_state_digest(state),
            "new_weight_ranges": 1,
            "range_chain": nav.chain,
            "scope": "test-native-protocol-fixture",
        }
        result["observation_digest"] = _native_digest(QWEN_CAUSAL_HEAD_SCHEMA, result)
        next_head = _native_digest(
            QWEN_CAUSAL_HEAD_SCHEMA,
            {"previous": self.chain, "observation_digest": result["observation_digest"]},
        )
        self.state = state
        self.history = history
        self.position += 1
        self.chain = next_head
        return result

    def checkpoint(self):
        payload = {
            "schema": QWEN_CAUSAL_CHECKPOINT_SCHEMA,
            "ground_digest": self.g["ground_digest"],
            "head_id": self.head_id,
            "position": self.position,
            "genesis": self.genesis,
            "chain": self.chain,
            "history": self.history,
            "state": self.state,
            "history_state_digest": _native_state_digest(self.history),
            "recurrent_state_digest": _native_state_digest(self.state),
        }
        return {
            **payload,
            "checkpoint_digest": _native_digest(QWEN_CAUSAL_CHECKPOINT_SCHEMA, payload),
        }

    @classmethod
    def restore(cls, ground, checkpoint, *, expected_checkpoint_digest):
        payload = {
            key: value for key, value in checkpoint.items()
            if key != "checkpoint_digest"
        }
        if (
            checkpoint.get("schema") != QWEN_CAUSAL_CHECKPOINT_SCHEMA
            or checkpoint.get("checkpoint_digest") != expected_checkpoint_digest
            or _native_digest(QWEN_CAUSAL_CHECKPOINT_SCHEMA, payload) != expected_checkpoint_digest
        ):
            raise ValueError("native checkpoint integrity failure")
        head = cls(ground, head=checkpoint["head_id"])
        head.position = checkpoint["position"]
        head.genesis = checkpoint["genesis"]
        head.chain = checkpoint["chain"]
        head.history = checkpoint["history"]
        head.state = checkpoint["state"]
        if (
            _native_state_digest(head.history) != checkpoint["history_state_digest"]
            or _native_state_digest(head.state) != checkpoint["recurrent_state_digest"]
        ):
            raise ValueError("native state digest failure")
        return head


class FakeNav:
    def __init__(self):
        self.chain = "4" * 64
        self.range_count = 100
        self.index = {
            "model": NATIVE_GROUND["model"],
            "revision": NATIVE_GROUND["revision"],
            "index_sha256": NATIVE_GROUND["index_sha256"],
            "ground_digest": NATIVE_GROUND["index_ground_digest"],
        }


def model_and_graph():
    header_data = {
        "layer.weight": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, 16],
        }
    }
    raw = json.dumps(header_data, separators=(",", ":")).encode()
    header_length = ((len(raw) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + raw + b" " * (header_length - len(raw))
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id=NATIVE_GROUND["model"],
        revision=NATIVE_GROUND["revision"],
        file_path="model.safetensors",
        file_size=8 + header_length + 16,
    )
    model = ModelGroundSpec.from_headers(
        model_id=NATIVE_GROUND["model"],
        revision=NATIVE_GROUND["revision"],
        architecture={"model_type": "qwen3_5", "native_scope": "selected-head-fixture"},
        headers=(header,),
    )
    descriptor = header.tensor("layer.weight")
    graph = NeuralGraphSpec(
        model_ground=model,
        values={
            "x": NeuralValueSpec("x", "F32", (2,), "input"),
            "w": NeuralValueSpec(
                "w", "F32", (2, 2), "parameter",
                tensor_descriptor_digest=descriptor.digest,
            ),
            "y": NeuralValueSpec(
                "y", "F32", (2,), "activation", producer_node="linear",
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="linear",
                operation="linear",
                semantics_id="fixture.linear.v1",
                semantics_status="declared",
                inputs=("x", "w"),
                outputs=("y",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    return model, graph


def input_prefix(position):
    return DataGround.from_bytes(
        f"native token prefix through position {position}".encode(),
        source_id="example:qwen-token-prefix",
        revision=f"prefix-{position}",
    ).source


def test_native_qwen_state_survives_memory_restart_and_next_step_matches(tmp_path):
    root = tmp_path / "structural-memory"
    memory = PersistentStructuralMemory(root)
    model, graph = model_and_graph()
    adapter = QwenCausalStateAdapter()
    original = FakeNativeQwenHead(NATIVE_GROUND, head=7)

    genesis, genesis_receipt = adapter.capture(
        original,
        trained_ground=NATIVE_GROUND,
        model_ground=model,
        graph=graph,
        input_prefix=input_prefix(0),
        sequence_id="native-qwen-sequence-01",
        page_store=memory.pages,
    )
    assert genesis.position == 0
    assert genesis.cursor["native_position"] == 0
    assert genesis.cursor["history_present"] is False
    assert genesis.cursor["recurrent_state_present"] is False
    memory.put_model_state(genesis, genesis_receipt, expected_revision=0)

    # Advance the uninterrupted native runtime by one token.
    first_result = original.next(
        FakeNav(),
        [0.125] * 5120,
        {"token_id": 17, "embedding_sha256": "5" * 64},
        expected_head=original.chain,
    )
    first_snapshot, first_receipt = adapter.capture(
        original,
        trained_ground=NATIVE_GROUND,
        model_ground=model,
        graph=graph,
        input_prefix=input_prefix(1),
        sequence_id="native-qwen-sequence-01",
        page_store=memory.pages,
        parent=genesis,
    )
    assert first_snapshot.position == 1
    assert first_snapshot.cursor["chain"] == original.chain
    assert first_snapshot.cursor["native_checkpoint_digest"] == original.checkpoint()["checkpoint_digest"]
    memory.put_model_state(first_snapshot, first_receipt, expected_revision=1)

    # Reopen the journal and CAS pages as a replacement process would.
    recovered_memory = PersistentStructuralMemory(root)
    restored_state = recovered_memory.restore_model_state(first_snapshot.memory_key)
    resumed = adapter.restore(
        restored_state,
        native_head_type=FakeNativeQwenHead,
        trained_ground=NATIVE_GROUND,
    )
    assert resumed.checkpoint() == original.checkpoint()

    # The next token is executed once on each independent native runtime.
    hidden = [0.25] * 5120
    witness = {"token_id": 23, "embedding_sha256": "6" * 64}
    parity = adapter.compare_next_step(
        original,
        resumed,
        uninterrupted_nav=FakeNav(),
        resumed_nav=FakeNav(),
        hidden=hidden,
        row_witness=witness,
    )
    assert parity["status"] == "PASS"
    assert parity["output_and_next_state_equal"] is True
    assert parity["uninterrupted_state_digest"] == parity["resumed_state_digest"]
    assert original.checkpoint() == resumed.checkpoint()
    assert first_result["position"] == 0
    assert recovered_memory.verify()["status"] == "PASS"


def test_native_qwen_adapter_refuses_index_or_model_revision_substitution(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    model, graph = model_and_graph()
    adapter = QwenCausalStateAdapter()
    head = FakeNativeQwenHead(NATIVE_GROUND, head=0)
    snapshot, receipt = adapter.capture(
        head,
        trained_ground=NATIVE_GROUND,
        model_ground=model,
        graph=graph,
        input_prefix=input_prefix(0),
        sequence_id="native-qwen-sequence-02",
        page_store=memory.pages,
    )
    memory.put_model_state(snapshot, receipt, expected_revision=0)
    restored = memory.restore_model_state(snapshot.memory_key)

    wrong_ground = {**NATIVE_GROUND, "index_sha256": "9" * 64}
    with pytest.raises(QwenStateAdapterRefused, match="cursor source"):
        adapter.restore(
            restored,
            native_head_type=FakeNativeQwenHead,
            trained_ground=wrong_ground,
        )


def test_native_qwen_checkpoint_digest_tampering_is_refused_before_storage(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    model, graph = model_and_graph()
    adapter = QwenCausalStateAdapter()
    head = FakeNativeQwenHead(NATIVE_GROUND, head=3)
    snapshot, receipt = adapter.capture(
        head,
        trained_ground=NATIVE_GROUND,
        model_ground=model,
        graph=graph,
        input_prefix=input_prefix(0),
        sequence_id="native-qwen-sequence-03",
        page_store=memory.pages,
    )
    cursor = dict(snapshot.cursor)
    cursor["native_checkpoint_digest"] = "f" * 64
    forged = type(snapshot)(
        model_id=snapshot.model_id,
        model_revision=snapshot.model_revision,
        model_ground_digest=snapshot.model_ground_digest,
        neural_graph_digest=snapshot.neural_graph_digest,
        sequence_id=snapshot.sequence_id,
        state_kind=snapshot.state_kind,
        position=snapshot.position,
        input_prefix_digest=snapshot.input_prefix_digest,
        realizer_digest=snapshot.realizer_digest,
        observation_receipt_digest=snapshot.observation_receipt_digest,
        tensors=snapshot.tensors,
        parent_snapshot_digest=snapshot.parent_snapshot_digest,
        parent_position=snapshot.parent_position,
        cursor=cursor,
    )
    with pytest.raises(MemoryIntegrityError, match="intention"):
        memory.put_model_state(forged, receipt, expected_revision=0)


class FailingNativeQwenHead(FakeNativeQwenHead):
    def next(self, nav, hidden, row_witness, *, expected_head):
        if self.head_id == 1:
            raise RuntimeError("injected second-head transition failure")
        return super().next(nav, hidden, row_witness, expected_head=expected_head)


def test_qwen_head_set_is_one_atomic_snapshot_and_resumes_all_heads(tmp_path):
    root = tmp_path / "head-set-memory"
    memory = PersistentStructuralMemory(root)
    model, graph = model_and_graph()
    adapter = QwenCausalHeadSetAdapter(head_ids=(0, 1))
    heads = {
        0: FakeNativeQwenHead(NATIVE_GROUND, head=0),
        1: FakeNativeQwenHead(NATIVE_GROUND, head=1),
    }
    genesis, genesis_receipt = adapter.capture(
        heads,
        trained_ground=NATIVE_GROUND,
        model_ground=model,
        graph=graph,
        input_prefix=input_prefix(0),
        sequence_id="qwen-head-set-01",
        page_store=memory.pages,
    )
    assert len(genesis.tensors) == 4
    assert genesis.cursor["head_ids"] == (0, 1)
    assert genesis.cursor["coverage"] == "declared_head_subset"
    memory.put_model_state(genesis, genesis_receipt, expected_revision=0)

    # Stage the token step on clones. The original heads remain at position zero.
    staged, first_results = adapter.advance_transactionally(
        heads,
        native_head_type=FakeNativeQwenHead,
        trained_ground=NATIVE_GROUND,
        nav=FakeNav(),
        hidden=[0.125] * 5120,
        row_witness={"token_id": 17, "embedding_sha256": "5" * 64},
    )
    assert set(first_results) == {0, 1}
    assert all(head.position == 0 for head in heads.values())
    assert all(head.position == 1 for head in staged.values())

    second_snapshot, second_receipt = adapter.capture(
        staged,
        trained_ground=NATIVE_GROUND,
        model_ground=model,
        graph=graph,
        input_prefix=input_prefix(1),
        sequence_id="qwen-head-set-01",
        page_store=memory.pages,
        parent=genesis,
    )
    memory.put_model_state(second_snapshot, second_receipt, expected_revision=1)

    restored_memory = PersistentStructuralMemory(root)
    restored_state = restored_memory.restore_model_state(second_snapshot.memory_key)
    resumed = adapter.restore(
        restored_state,
        native_head_type=FakeNativeQwenHead,
        trained_ground=NATIVE_GROUND,
    )
    assert set(resumed) == {0, 1}
    assert all(
        resumed[head_id].checkpoint() == staged[head_id].checkpoint()
        for head_id in (0, 1)
    )

    parity = adapter.compare_next_step(
        staged,
        resumed,
        native_head_type=FakeNativeQwenHead,
        trained_ground=NATIVE_GROUND,
        uninterrupted_nav=FakeNav(),
        resumed_nav=FakeNav(),
        hidden=[0.25] * 5120,
        row_witness={"token_id": 23, "embedding_sha256": "6" * 64},
    )
    assert parity["status"] == "PASS"
    assert parity["head_ids"] == [0, 1]
    assert parity["all_outputs_and_next_states_equal"] is True
    assert restored_memory.verify()["status"] == "PASS"


def test_qwen_head_set_transition_failure_does_not_mutate_live_heads():
    adapter = QwenCausalHeadSetAdapter(head_ids=(0, 1))
    heads = {
        0: FailingNativeQwenHead(NATIVE_GROUND, head=0),
        1: FailingNativeQwenHead(NATIVE_GROUND, head=1),
    }
    before = {head_id: head.checkpoint() for head_id, head in heads.items()}
    with pytest.raises(RuntimeError, match="second-head"):
        adapter.advance_transactionally(
            heads,
            native_head_type=FailingNativeQwenHead,
            trained_ground=NATIVE_GROUND,
            nav=FakeNav(),
            hidden=[0.125] * 5120,
            row_witness={"token_id": 17, "embedding_sha256": "5" * 64},
        )
    assert {head_id: head.checkpoint() for head_id, head in heads.items()} == before


def test_qwen_head_set_requires_exact_declared_head_coverage():
    adapter = QwenCausalHeadSetAdapter(head_ids=(0, 1))
    heads = {0: FakeNativeQwenHead(NATIVE_GROUND, head=0)}
    with pytest.raises(QwenStateAdapterRefused, match="declared head IDs"):
        adapter._validate_heads(heads, NATIVE_GROUND)


def test_default_qwen_head_set_explicitly_covers_all_48_value_heads():
    adapter = QwenCausalHeadSetAdapter()
    assert adapter.is_complete_48_head_set is True
    assert adapter.head_ids == tuple(range(48))

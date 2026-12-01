from dataclasses import replace
import hashlib
import json
import struct

import pytest

from structural_vision import (
    DataGround,
    MemoryAdmissionError,
    MemoryConflict,
    MemoryIntegrityError,
    ModelGroundSpec,
    ModelStateRefused,
    ModelStateSnapshot,
    ModelStateTensor,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    ObserverIntention,
    ObservationReceipt,
    PersistentStructuralMemory,
    RealizerSpec,
    RepresentationRef,
    ResourceVector,
    SafetensorsHeader,
)
from structural_vision.contracts import EpistemicStatus, canonical_digest


def model_and_graph():
    header_value = {
        "layer.weight": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, 16],
        }
    }
    raw = json.dumps(header_value, separators=(",", ":")).encode("utf-8")
    header_length = ((len(raw) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + raw + b" " * (header_length - len(raw))
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/causal-state",
        revision="pinned-model-r1",
        file_path="model.safetensors",
        file_size=8 + header_length + 16,
    )
    model = ModelGroundSpec.from_headers(
        model_id="example/causal-state",
        revision="pinned-model-r1",
        architecture={"model_type": "state-fixture", "hidden_size": 2},
        headers=(header,),
    )
    weight = header.tensor("layer.weight")
    graph = NeuralGraphSpec(
        model_ground=model,
        values={
            "x": NeuralValueSpec("x", "F32", (2,), "input"),
            "W": NeuralValueSpec(
                "W", "F32", (2, 2), "parameter",
                tensor_descriptor_digest=weight.digest,
            ),
            "y": NeuralValueSpec(
                "y", "F32", (2,), "activation", producer_node="linear",
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="linear",
                operation="linear",
                semantics_id="state-fixture.linear.v1",
                semantics_status="declared",
                inputs=("x", "W"),
                outputs=("y",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    return model, graph


def state_payload_digest(tensors):
    ordered = tuple(sorted(tensors, key=lambda item: item.name))
    return canonical_digest(
        "structural-vision.model-state-payload.v1",
        {"tensors": [tensor.to_dict() for tensor in ordered]},
    )


def capture_state(memory, model, graph, *, position, parent=None, state_kind="recurrent", prefix=None, large=False, cursor=None):
    prefix_bytes = prefix or f"sequence input prefix through token {position}".encode()
    cursor_value = dict(cursor or {})
    source = DataGround.from_bytes(
        prefix_bytes,
        source_id="example:causal-sequence",
        revision=f"prefix-{position}",
    )
    hidden_shape = (20_000,) if large else (4,)
    hidden_bytes = (
        struct.pack("<20000f", *([float(position + 1)] * 20_000))
        if large
        else struct.pack("<4f", float(position + 1), 0.25, -0.5, 2.0)
    )
    first_tensor_name = (
        "attention.key_cache" if state_kind == "kv-cache" else "layer0.recurrent.hidden"
    )
    second_tensor_name = (
        "attention.value_cache" if state_kind == "kv-cache" else "layer0.convolution.history"
    )
    hidden = ModelStateTensor.from_bytes(
        first_tensor_name,
        "F32",
        hidden_shape,
        hidden_bytes,
        memory.pages,
    )
    conv_bytes = struct.pack("<4f", 0.0, float(position), 1.0, -1.0)
    conv = ModelStateTensor.from_bytes(
        second_tensor_name,
        "F32",
        (4,),
        conv_bytes,
        memory.pages,
    )
    tensors = (hidden, conv)
    payload_digest = state_payload_digest(tensors)
    realizer = RealizerSpec(
        "structural-vision.fixture-causal-state-capture",
        "1",
        ("model-state.capture.v1",),
        numerical_semantics="exact-discrete",
        evidence_tier="local",
    )
    observation = {
        "kind": "model-state-snapshot",
        "sequence_id": "sequence-001",
        "state_kind": state_kind,
        "position": position,
        "input_prefix_digest": source.source.content_digest,
        "model_ground_digest": model.digest,
        "neural_graph_digest": graph.digest,
        "state_payload_digest": payload_digest,
        "tensors": sorted(tensor.name for tensor in tensors),
        "runtime_cursor": cursor_value,
    }
    intention = ObserverIntention(
        ground=model.ref,
        subject=source.source,
        task="model-state.capture.v1",
        observation=observation,
        coordinate_domain="model-state.v1",
        projection=tuple(sorted(tensor.name for tensor in tensors)),
        action_alphabet=(),
        horizon=None,
        budget=ResourceVector(
            latency_ns=10_000_000_000,
            compute_ops=100_000,
            memory_bytes=2_000_000,
            bytes_read=2_000_000,
            verification_ops=100_000,
            recovery_ops=10_000,
        ),
        authority_requirements=("read-model-input", "capture-runtime-state"),
    )
    receipt = ObservationReceipt(
        source=source.source,
        representation=RepresentationRef.from_payload(
            "structural-vision.causal-state-capture",
            "1",
            {
                "model_ground": model.digest,
                "neural_graph": graph.digest,
                "sequence_id": "sequence-001",
                "position": position,
                "tensors": [tensor.to_dict() for tensor in sorted(tensors, key=lambda item: item.name)],
            },
        ),
        ground=model.ref,
        intention=intention,
        realizer=realizer,
        status=EpistemicStatus.BOUNDED,
        output_digest=payload_digest,
        evidence_scope="complete-observed-recurrent-and-convolution-state-tensor-set",
        resources=ResourceVector(
            latency_ns=1000,
            compute_ops=10,
            memory_bytes=sum(tensor.byte_length for tensor in tensors),
            bytes_read=sum(tensor.byte_length for tensor in tensors),
            verification_ops=5,
        ),
        metadata={
            "capture_kind": state_kind,
            "position": position,
            "parameter_scope": "observed-range",
            "causal_transition_parity_claim": False,
        },
    )
    snapshot = ModelStateSnapshot.create(
        model_ground=model,
        graph=graph,
        sequence_id="sequence-001",
        state_kind=state_kind,
        position=position,
        input_prefix_digest=source.source.content_digest,
        receipt=receipt,
        tensors=tensors,
        parent=parent,
        cursor=cursor_value,
    )
    return snapshot, receipt, source, (hidden_bytes, conv_bytes)


def test_model_state_tensors_are_content_addressed_and_shape_bound(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    data = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    tensor = ModelStateTensor.from_bytes(
        "kv.key", "F32", (4,), data, memory.pages
    )
    assert tensor.byte_length == 16
    assert tensor.blob_ref.content_digest == hashlib.sha256(data).hexdigest()
    assert tensor.restore(memory.pages, max_bytes=16) == data
    with pytest.raises(ModelStateRefused, match="materialization ceiling"):
        tensor.restore(memory.pages, max_bytes=8)
    with pytest.raises(ModelStateRefused, match="dtype and shape"):
        ModelStateTensor.from_bytes(
            "kv.bad", "F32", (3,), data, memory.pages
        )


def test_state_snapshot_receipt_binds_exact_tensor_set_and_position(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    model, graph = model_and_graph()
    snapshot, receipt, _, _ = capture_state(memory, model, graph, position=0)

    assert snapshot.state_payload_digest == receipt.output_digest
    assert snapshot.observation_receipt_digest == receipt.receipt_digest
    assert snapshot.position == 0
    assert snapshot.parent_snapshot_digest is None
    assert snapshot.memory_key.startswith("model-state/")
    assert ModelStateSnapshot.from_dict(snapshot.to_record()) == snapshot


def test_state_snapshot_refuses_receipt_with_an_unbound_output_digest(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    model, graph = model_and_graph()
    snapshot, receipt, source, _ = capture_state(memory, model, graph, position=0)
    bad_receipt = replace(receipt, output_digest="0" * 64, receipt_digest="")
    with pytest.raises(ModelStateRefused, match="exact state tensor set"):
        ModelStateSnapshot.create(
            model_ground=model,
            graph=graph,
            sequence_id="sequence-001",
            state_kind="recurrent",
            position=0,
            input_prefix_digest=source.source.content_digest,
            receipt=bad_receipt,
            tensors=snapshot.tensors,
        )


def test_model_state_memory_persists_two_positions_and_restores_after_restart(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    model, graph = model_and_graph()
    first, first_receipt, _, first_bytes = capture_state(
        memory, model, graph, position=0
    )
    first_revision = memory.put_model_state(
        first, first_receipt, expected_revision=0
    )
    second, second_receipt, _, second_bytes = capture_state(
        memory, model, graph, position=1, parent=first
    )
    second_revision = memory.put_model_state(
        second, second_receipt, expected_revision=1
    )

    assert first_revision.revision == 1
    assert second_revision.revision == 2
    assert second.parent_snapshot_digest == first.digest
    assert second.parent_position == 0

    restored_memory = PersistentStructuralMemory(root)
    restored = restored_memory.restore_model_state(second.memory_key)
    assert restored.snapshot == second
    assert restored.verify_all()["status"] == "PASS"
    assert restored.read_tensor_range("layer0.recurrent.hidden", 0, 16) == second_bytes[0][:16]
    assert b"".join(
        restored.iter_tensor_chunks("layer0.convolution.history", chunk_size=7)
    ) == second_bytes[1]
    assert restored.materialize_tensor(
        "layer0.convolution.history", max_bytes=16
    ) == second_bytes[1]
    with pytest.raises(ModelStateRefused, match="materialization ceiling"):
        restored.materialize_tensor("layer0.recurrent.hidden", max_bytes=8)

    report = restored_memory.verify()
    assert report["status"] == "PASS"
    assert report["journal_events"] == 2


def test_model_state_history_rejects_stale_writes_and_wrong_parent(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    model, graph = model_and_graph()
    first, first_receipt, _, _ = capture_state(memory, model, graph, position=0)
    memory.put_model_state(first, first_receipt, expected_revision=0)
    second, second_receipt, _, _ = capture_state(
        memory, model, graph, position=1, parent=first
    )

    with pytest.raises(MemoryConflict, match="stale"):
        memory.put_model_state(second, second_receipt, expected_revision=0)

    forged = replace(second, parent_snapshot_digest="f" * 64)
    forged_receipt = replace(
        second_receipt,
        intention=second_receipt.intention,
        receipt_digest="",
    )
    # The snapshot's receipt digest is unchanged; the parent mismatch is rejected
    # by the memory stream before a new revision can be committed.
    with pytest.raises(MemoryAdmissionError, match="causal parent"):
        memory.put_model_state(forged, forged_receipt, expected_revision=1)


def test_model_state_restore_refuses_corrupted_cas_page(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    model, graph = model_and_graph()
    snapshot, receipt, _, _ = capture_state(memory, model, graph, position=0)
    memory.put_model_state(snapshot, receipt, expected_revision=0)
    page_digest = snapshot.tensors[0].blob_ref.page_digests[0]
    path = memory.pages._page_path(page_digest)
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0x01
    path.write_bytes(raw)

    restored_memory = PersistentStructuralMemory(root)
    with pytest.raises(MemoryIntegrityError, match="tensor pages"):
        restored_memory.restore_model_state(snapshot.memory_key)


def test_large_kv_state_is_verified_and_read_in_bounded_chunks(tmp_path):
    root = tmp_path / "memory"
    memory = PersistentStructuralMemory(root)
    model, graph = model_and_graph()
    snapshot, receipt, _, state_bytes = capture_state(
        memory, model, graph, position=0, state_kind="kv-cache", large=True
    )
    memory.put_model_state(snapshot, receipt, expected_revision=0)
    restored = PersistentStructuralMemory(root).restore_model_state(snapshot.memory_key)

    tensor = restored.tensors["attention.key_cache"]
    assert tensor.byte_length > 65_536
    chunks = tuple(restored.iter_tensor_chunks(tensor.name, chunk_size=8192))
    assert sum(len(chunk) for chunk in chunks) == tensor.byte_length
    assert b"".join(chunks[:2]) == state_bytes[0][:16_384]
    assert restored.verify_tensor(tensor.name)["status"] == "PASS"
    with pytest.raises(ModelStateRefused, match="bounded"):
        restored.read_tensor_range(tensor.name, 0, 65_537)


def test_model_state_future_expected_revision_returns_explicit_conflict(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    model, graph = model_and_graph()
    first, receipt, _, _ = capture_state(memory, model, graph, position=0)
    with pytest.raises(MemoryConflict, match="stale model-state head"):
        memory.put_model_state(first, receipt, expected_revision=1)


def test_model_state_runtime_cursor_is_immutable_digest_bound_and_persistent(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    model, graph = model_and_graph()
    cursor = {
        "runtime_schema": "vl-i.qwen-causal-head-checkpoint.v1",
        "head_id": 7,
        "genesis_digest": "a" * 64,
        "causal_chain_digest": "b" * 64,
        "native_position": 0,
    }
    snapshot, receipt, _, _ = capture_state(
        memory, model, graph, position=0, cursor=cursor
    )
    with pytest.raises(TypeError):
        snapshot.cursor["head_id"] = 8
    memory.put_model_state(snapshot, receipt, expected_revision=0)

    restored_memory = PersistentStructuralMemory(tmp_path / "memory")
    restored = restored_memory.get_model_state(snapshot.memory_key)
    assert dict(restored.cursor) == cursor
    assert restored.digest == snapshot.digest


def test_model_state_v2_refuses_snapshot_record_without_runtime_cursor(tmp_path):
    memory = PersistentStructuralMemory(tmp_path / "memory")
    model, graph = model_and_graph()
    snapshot, _, _, _ = capture_state(memory, model, graph, position=0)
    legacy_shape = snapshot.to_record()
    legacy_shape.pop("cursor", None)
    with pytest.raises(ModelStateRefused, match="fields are invalid"):
        ModelStateSnapshot.from_dict(legacy_shape)

"""Persist two source-bound causal state positions and restore their tensor pages."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile

from structural_vision import (
    DataGround,
    EpistemicStatus,
    ModelGroundSpec,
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
from structural_vision.contracts import canonical_digest


def fixture_model():
    header_payload = {
        "layer.weight": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, 16],
        }
    }
    raw = json.dumps(header_payload, separators=(",", ":")).encode("utf-8")
    header_length = ((len(raw) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + raw + b" " * (header_length - len(raw))
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/state-memory",
        revision="pinned-model-r1",
        file_path="model.safetensors",
        file_size=8 + header_length + 16,
    )
    model = ModelGroundSpec.from_headers(
        model_id="example/state-memory",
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
                "y", "F32", (2,), "activation", producer_node="linear"
            ),
        },
        nodes=(
            NeuralOperatorNode(
                "linear", "linear", "state-fixture.linear.v1", "declared",
                ("x", "W"), ("y",), {"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    return model, graph


def capture(memory, model, graph, position, parent):
    prefix = f"prompt tokens through position {position}".encode()
    input_ground = DataGround.from_bytes(
        prefix,
        source_id="example:state-memory-sequence",
        revision=f"prefix-{position}",
    )
    hidden = ModelStateTensor.from_bytes(
        "layer0.recurrent.hidden",
        "F32",
        (4,),
        struct.pack("<4f", float(position + 1), 0.25, -0.5, 2.0),
        memory.pages,
    )
    convolution = ModelStateTensor.from_bytes(
        "layer0.convolution.history",
        "F32",
        (4,),
        struct.pack("<4f", 0.0, float(position), 1.0, -1.0),
        memory.pages,
    )
    tensors = tuple(sorted((hidden, convolution), key=lambda item: item.name))
    state_payload_digest = canonical_digest(
        "structural-vision.model-state-payload.v1",
        {"tensors": [tensor.to_dict() for tensor in tensors]},
    )
    observation = {
        "kind": "model-state-snapshot",
        "sequence_id": "example-sequence-001",
        "state_kind": "recurrent",
        "position": position,
        "input_prefix_digest": input_ground.source.content_digest,
        "model_ground_digest": model.digest,
        "neural_graph_digest": graph.digest,
        "state_payload_digest": state_payload_digest,
        "tensors": [tensor.name for tensor in tensors],
        "runtime_cursor": {},
    }
    intention = ObserverIntention(
        ground=model.ref,
        subject=input_ground.source,
        task="model-state.capture.v1",
        observation=observation,
        coordinate_domain="model-state.v1",
        projection=tuple(tensor.name for tensor in tensors),
        budget=ResourceVector(
            latency_ns=5_000_000_000,
            compute_ops=100_000,
            memory_bytes=1_000_000,
            bytes_read=1_000_000,
            verification_ops=100_000,
        ),
        authority_requirements=("read-sequence-prefix", "capture-runtime-state"),
    )
    receipt = ObservationReceipt(
        source=input_ground.source,
        representation=RepresentationRef.from_payload(
            "structural-vision.causal-state-capture",
            "1",
            {
                "model_ground": model.digest,
                "graph": graph.digest,
                "position": position,
                "tensors": [tensor.to_dict() for tensor in tensors],
            },
        ),
        ground=model.ref,
        intention=intention,
        realizer=RealizerSpec(
            "example.causal-state-capture",
            "1",
            ("model-state.capture.v1",),
            numerical_semantics="exact-discrete",
            evidence_tier="local",
        ),
        status=EpistemicStatus.BOUNDED,
        output_digest=state_payload_digest,
        evidence_scope="complete-observed-recurrent-state-tensor-set",
        resources=ResourceVector(
            latency_ns=1000,
            compute_ops=10,
            memory_bytes=sum(tensor.byte_length for tensor in tensors),
            bytes_read=sum(tensor.byte_length for tensor in tensors),
            verification_ops=5,
        ),
        metadata={"model_transition_independently_verified": False},
    )
    return ModelStateSnapshot.create(
        model_ground=model,
        graph=graph,
        sequence_id="example-sequence-001",
        state_kind="recurrent",
        position=position,
        input_prefix_digest=input_ground.source.content_digest,
        receipt=receipt,
        tensors=tensors,
        parent=parent,
    ), receipt


def main(root: Path) -> None:
    memory = PersistentStructuralMemory(root)
    model, graph = fixture_model()
    first, first_receipt = capture(memory, model, graph, 0, None)
    memory.put_model_state(first, first_receipt, expected_revision=0)
    second, second_receipt = capture(memory, model, graph, 1, first)
    memory.put_model_state(second, second_receipt, expected_revision=1)
    memory.checkpoint()

    restored_memory = PersistentStructuralMemory(root)
    state = restored_memory.restore_model_state(second.memory_key)
    tensor_report = state.verify_all()
    sample = state.read_tensor_range("layer0.recurrent.hidden", 0, 8)
    print({
        "position": state.snapshot.position,
        "parent_digest": state.snapshot.parent_snapshot_digest,
        "state_payload_digest": state.snapshot.state_payload_digest,
        "tensor_count": tensor_report["tensor_count"],
        "pages_verified": tensor_report["pages_verified"],
        "sample_values": struct.unpack("<2f", sample),
        "memory_status": restored_memory.verify()["status"],
        "transition_replay_proven": False,
    })


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="structural-vision-state-") as directory:
        main(Path(directory))

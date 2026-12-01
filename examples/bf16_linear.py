"""Run a bounded BF16 linear graph through candidate and exact-rational verifier."""

from __future__ import annotations

import json
import struct

from structural_vision import (
    BF16LinearPlan,
    BF16LinearRealizer,
    BF16LinearVerifier,
    BF16_LINEAR_OPERATION,
    BF16_LINEAR_SEMANTICS,
    DataGround,
    ModelGroundSpec,
    NeuralGraphSpec,
    NeuralOperatorNode,
    NeuralValueSpec,
    ObserverIntention,
    RealizationRequest,
    RealizerRegistry,
    ResourceVector,
    SafetensorsHeader,
    assemble_tensor_windows,
)


def main() -> None:
    weights = struct.pack("<4H", 0x3F80, 0x4000, 0x4040, 0x4080)
    bias = struct.pack("<2H", 0x3F00, 0xBF80)
    header_value = {
        "projection.weight": {
            "dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]
        },
        "projection.bias": {
            "dtype": "BF16", "shape": [2], "data_offsets": [8, 12]
        },
    }
    header_json = json.dumps(header_value, separators=(",", ":")).encode("utf-8")
    header_length = ((len(header_json) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + header_json + b" " * (
        header_length - len(header_json)
    )
    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/bf16-linear",
        revision="pinned-fixture",
        file_path="model.safetensors",
        file_size=8 + header_length + 12,
    )
    weight_stream = assemble_tensor_windows(
        header,
        "projection.weight",
        (header.tensor_range_ground("projection.weight", weights),),
    )
    bias_stream = assemble_tensor_windows(
        header,
        "projection.bias",
        (header.tensor_range_ground("projection.bias", bias),),
    )
    model = ModelGroundSpec.from_headers(
        model_id="example/bf16-linear",
        revision="pinned-fixture",
        architecture={"model_type": "dense", "hidden_size": 2},
        headers=(header,),
    )

    weight = header.tensor("projection.weight")
    bias_descriptor = header.tensor("projection.bias")
    graph = NeuralGraphSpec(
        model_ground=model,
        values={
            "x": NeuralValueSpec("x", "BF16", (2,), "input"),
            "W": NeuralValueSpec(
                "W", "BF16", (2, 2), "parameter",
                tensor_descriptor_digest=weight.digest,
            ),
            "b": NeuralValueSpec(
                "b", "BF16", (2,), "parameter",
                tensor_descriptor_digest=bias_descriptor.digest,
            ),
            "y": NeuralValueSpec(
                "y", "BF16", (2,), "activation", producer_node="projection"
            ),
        },
        nodes=(
            NeuralOperatorNode(
                node_id="projection",
                operation="linear",
                semantics_id=BF16_LINEAR_SEMANTICS,
                semantics_status="declared",
                inputs=("x", "W", "b"),
                outputs=("y",),
                attributes={"transpose": False},
            ),
        ),
        graph_inputs=("x",),
        graph_outputs=("y",),
    )
    plan = BF16LinearPlan(
        graph=graph,
        node_id="projection",
        weight_stream=weight_stream,
        bias_stream=bias_stream,
    )

    input_data = DataGround.from_bytes(
        struct.pack("<2H", 0x3FC0, 0xC000),
        source_id="example:bf16-input",
        revision="input-r1",
    )
    intention = ObserverIntention(
        ground=model.ref,
        subject=input_data.source,
        task=BF16_LINEAR_OPERATION,
        observation=plan.observation(),
        coordinate_domain="tensor-vector.bf16.v1",
        projection=("y",),
        budget=ResourceVector(
            latency_ns=10_000_000_000,
            compute_ops=10_000,
            memory_bytes=1_000_000,
            bytes_read=1_000_000,
            verification_ops=10_000,
        ),
    )
    request = RealizationRequest(BF16_LINEAR_OPERATION, input_data, intention)
    realizer = BF16LinearRealizer(plan)
    verifier = BF16LinearVerifier(plan, realizer)
    registry = RealizerRegistry()
    registry.register(realizer, verifier=verifier)
    report = registry.realize(request)

    output_bytes = bytes.fromhex(report.response.output_payload["values_le_hex"])
    output_bits = struct.unpack("<2H", output_bytes)
    print(json.dumps({
        "result_bf16_bits_le": [f"0x{value:04x}" for value in output_bits],
        "result_values": [-2.0, -4.5],
        "status": report.response.receipt.status.value,
        "receipt_verified": report.response.receipt.verify(),
        "verifier": report.verifier.verifier_id,
        "accumulation_contract": "exact-dyadic-dot-product-plus-bias",
        "output_rounding": "one-bfloat16-round-to-nearest-ties-to-even",
        "parameter_scope": "observed-range",
        "output_digest": report.response.output_digest,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

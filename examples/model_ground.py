"""Admit a Safetensors header, observe bounded tensor bytes, and persist a model Ground."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from structural_vision import (
    ModelGroundSpec,
    PersistentStructuralMemory,
    SafetensorsHeader,
)


def main(root: Path) -> None:
    header_value = {
        "__metadata__": {"format": "pt"},
        "model.embed.weight": {
            "dtype": "F16",
            "shape": [4],
            "data_offsets": [0, 8],
        },
    }
    header_json = json.dumps(header_value, separators=(",", ":")).encode("utf-8")
    padded_length = ((len(header_json) + 7) // 8) * 8
    padded = header_json + b" " * (padded_length - len(header_json))
    data_start = 8 + padded_length
    tensor_bytes = b"\x01\x00\x02\x00\x03\x00\x04\x00"
    file_size = data_start + len(tensor_bytes)
    prefix = padded_length.to_bytes(8, "little") + padded

    header = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/tiny-model",
        revision="fixture-commit-1",
        file_path="model.safetensors",
        file_size=file_size,
    )
    model_ground = ModelGroundSpec.from_headers(
        model_id="example/tiny-model",
        revision="fixture-commit-1",
        architecture={"model_type": "synthetic", "hidden_size": 4},
        headers=(header,),
    )
    tensor = header.tensor("model.embed.weight")
    observed = header.tensor_range_ground(tensor.name, tensor_bytes)

    memory = PersistentStructuralMemory(root)
    memory.put_model_ground("models/tiny", model_ground, expected_revision=0)
    blob = memory.store_blob(observed.data)
    memory.put(
        "models/tiny/tensors/model.embed.weight/range-0",
        {
            "source_ref": observed.source.to_dict(),
            "data_ground_digest": observed.digest,
            "tensor_descriptor": tensor.to_dict(),
            "blob_ref": blob.to_dict(),
        },
        expected_revision=0,
    )

    restored = PersistentStructuralMemory(root)
    recovered_model = restored.get_model_ground("models/tiny")
    recovered_range = restored.load_blob(blob)
    print({
        "model_ground_digest": model_ground.digest,
        "tensor_byte_length": tensor.byte_length,
        "window_source_digest": observed.source.digest,
        "model_identity_preserved": recovered_model == model_ground.to_dict(),
        "tensor_bytes_preserved": recovered_range == tensor_bytes,
        "memory_verification": restored.verify()["status"],
    })


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="structural-vision-model-") as directory:
        main(Path(directory))

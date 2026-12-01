import hashlib
import json

import pytest

from structural_vision.contracts import ContractError, SourceScope
from structural_vision.model_ground import (
    ModelGroundRefused,
    ModelGroundSpec,
    SafetensorsHeader,
)


def safetensors_prefix(header: dict, payload_bytes: int) -> tuple[bytes, int]:
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    padded_length = ((len(raw) + 7) // 8) * 8
    padded = raw + b" " * (padded_length - len(raw))
    data_start = 8 + padded_length
    return padded_length.to_bytes(8, "little") + padded, data_start + payload_bytes


def test_safetensors_header_binds_model_file_and_tensor_coordinates():
    header = {
        "__metadata__": {"format": "pt", "source": "fixture"},
        "layer.0.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
        "layer.0.bias": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]},
    }
    prefix, file_size = safetensors_prefix(header, 24)
    parsed = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/model",
        revision="commit-a1",
        file_path="model.safetensors",
        file_size=file_size,
    )

    weight = parsed.tensor("layer.0.weight")
    bias = parsed.tensor("layer.0.bias")
    assert parsed.model_file.data_start + weight.relative_start == weight.absolute_start
    assert weight.byte_length == 16
    assert weight.element_count == 4
    assert weight.numerical_dtype_admitted
    assert bias.absolute_start == weight.absolute_end
    assert parsed.model_file.header_source.scope is SourceScope.PARTIAL_CAPTURE
    assert parsed.model_file.header_source.content_digest
    assert parsed.header_digest
    assert parsed.representation().digest


def test_header_capture_is_not_confused_with_parameter_payload():
    header = {
        "weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
    }
    prefix, file_size = safetensors_prefix(header, 8)
    parsed = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/model",
        revision="r1",
        file_path="weights.safetensors",
        file_size=file_size,
    )
    assert parsed.model_file.header_source.content_digest != hashlib.sha256(
        prefix + b"\x00" * 8
    ).hexdigest()
    assert parsed.model_file.file_size == file_size
    assert parsed.tensor("weight").byte_length == 8


def test_tensor_range_ground_binds_exact_verified_range():
    header = {"embedding": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}
    prefix, file_size = safetensors_prefix(header, 8)
    parsed = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/model",
        revision="r2",
        file_path="model.safetensors",
        file_size=file_size,
    )
    tensor_bytes = b"\x01\x02\x03\x04\x05\x06\x07\x08"
    observed = parsed.tensor_range_ground("embedding", tensor_bytes)

    descriptor = parsed.tensor("embedding")
    assert observed.source.scope is SourceScope.OBSERVED_RANGE
    assert observed.source.locator["byte_start"] == descriptor.absolute_start
    assert observed.source.locator["byte_end"] == descriptor.absolute_end
    assert observed.source.locator["model_file_ref_digest"] == parsed.model_file.digest
    assert observed.source.locator["byte_end"] - observed.source.locator["byte_start"] == len(tensor_bytes)
    assert observed.data == tensor_bytes


def test_large_tensor_can_be_observed_in_separate_bounded_windows():
    header = {
        "large.weight": {
            "dtype": "F32",
            "shape": [20_000],
            "data_offsets": [0, 80_000],
        }
    }
    prefix, file_size = safetensors_prefix(header, 80_000)
    parsed = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/large",
        revision="r3",
        file_path="large.safetensors",
        file_size=file_size,
    )
    first = parsed.tensor_range_ground("large.weight", b"a" * 65_536, range_offset=0)
    second = parsed.tensor_range_ground("large.weight", b"b" * 14_464, range_offset=65_536)
    assert first.source.locator["byte_end"] == second.source.locator["byte_start"]
    assert first.source.digest != second.source.digest
    assert first.source.locator["tensor_start"] == second.source.locator["tensor_start"]
    assert len(first.data) + len(second.data) == parsed.tensor("large.weight").byte_length


def test_tensor_range_rejects_wrong_length_and_out_of_tensor_window():
    header = {"weight": {"dtype": "U8", "shape": [5], "data_offsets": [0, 5]}}
    prefix, file_size = safetensors_prefix(header, 5)
    parsed = SafetensorsHeader.from_prefix(
        prefix, model_id="m", revision="r", file_path="f.safetensors", file_size=file_size
    )
    with pytest.raises(ModelGroundRefused, match="exceeds"):
        parsed.tensor_range_ground("weight", b"123456", range_offset=0)
    with pytest.raises(ModelGroundRefused, match="exceeds"):
        parsed.tensor_range_ground("weight", b"123", range_offset=4)


@pytest.mark.parametrize("header", [
    {"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}},
    {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 8]},
     "bias": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}},
    {"weight": {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]}},
    {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 999]}},
])
def test_safetensors_header_rejects_invalid_shape_dtype_or_ranges(header):
    prefix, file_size = safetensors_prefix(header, 16)
    with pytest.raises(ModelGroundRefused):
        SafetensorsHeader.from_prefix(
            prefix, model_id="m", revision="r", file_path="f.safetensors", file_size=file_size
        )


def test_safetensors_header_rejects_duplicate_json_keys():
    raw = b'{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
    padded_length = ((len(raw) + 7) // 8) * 8
    padded = raw + b" " * (padded_length - len(raw))
    prefix = padded_length.to_bytes(8, "little") + padded
    with pytest.raises(ModelGroundRefused, match="duplicate JSON key"):
        SafetensorsHeader.from_prefix(
            prefix,
            model_id="m",
            revision="r",
            file_path="f.safetensors",
            file_size=len(prefix) + 1,
        )


def test_unknown_dtype_retains_addressability_without_numeric_admission():
    header = {"weight": {"dtype": "FUTURE_DTYPE", "shape": [3], "data_offsets": [0, 12]}}
    prefix, file_size = safetensors_prefix(header, 12)
    parsed = SafetensorsHeader.from_prefix(
        prefix, model_id="m", revision="r", file_path="f.safetensors", file_size=file_size
    )
    descriptor = parsed.tensor("weight")
    assert descriptor.byte_length == 12
    assert descriptor.element_width is None
    assert not descriptor.numerical_dtype_admitted


def test_model_ground_spec_combines_headers_and_freezes_architecture():
    header = {"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    prefix, file_size = safetensors_prefix(header, 8)
    parsed = SafetensorsHeader.from_prefix(
        prefix, model_id="example/model", revision="r4",
        file_path="model.safetensors", file_size=file_size,
    )
    architecture = {"model_type": "fixture", "hidden_size": 2}
    model = ModelGroundSpec.from_headers(
        model_id="example/model",
        revision="r4",
        architecture=architecture,
        headers=(parsed,),
    )
    digest = model.digest
    architecture["hidden_size"] = 99
    assert model.digest == digest
    assert model.to_dict()["architecture"]["hidden_size"] == 2
    with pytest.raises(TypeError):
        model.architecture["hidden_size"] = 7


def test_model_ground_spec_requires_matching_model_revision():
    header = {"weight": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}
    prefix, file_size = safetensors_prefix(header, 1)
    parsed = SafetensorsHeader.from_prefix(
        prefix, model_id="example/model", revision="r4",
        file_path="model.safetensors", file_size=file_size,
    )
    with pytest.raises(ContractError, match="match model identity"):
        ModelGroundSpec(
            model_id="other/model",
            revision="r4",
            architecture={},
            files=(parsed.model_file,),
            tensors=(),
            tensor_directory_digest="0" * 64,
        )


def test_model_ground_and_tensor_window_persist_with_source_identity(tmp_path):
    from structural_vision import PersistentStructuralMemory

    header = {"embedding": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}
    prefix, file_size = safetensors_prefix(header, 8)
    parsed = SafetensorsHeader.from_prefix(
        prefix,
        model_id="example/persisted-model",
        revision="commit-7",
        file_path="model.safetensors",
        file_size=file_size,
    )
    model_ground = ModelGroundSpec.from_headers(
        model_id="example/persisted-model",
        revision="commit-7",
        architecture={"model_type": "fixture", "hidden_size": 4},
        headers=(parsed,),
    )
    tensor_data = b"\x00\x01\x02\x03\x04\x05\x06\x07"
    observed = parsed.tensor_range_ground("embedding", tensor_data)

    memory = PersistentStructuralMemory(tmp_path / "memory")
    memory.put_model_ground("models/example", model_ground, expected_revision=0)
    blob = memory.store_blob(observed.data)
    memory.put(
        "models/example/tensors/embedding/range-0",
        {
            "source_ref": observed.source.to_dict(),
            "data_ground_digest": observed.digest,
            "tensor_descriptor": parsed.tensor("embedding").to_dict(),
            "blob_ref": blob.to_dict(),
        },
        expected_revision=0,
    )

    restored = PersistentStructuralMemory(tmp_path / "memory")
    assert restored.get_model_ground("models/example") == model_ground.to_dict()
    tensor_record = restored.get("models/example/tensors/embedding/range-0")
    assert restored.load_blob(blob) == tensor_data
    assert tensor_record["source_ref"]["content_digest"] == observed.source.content_digest
    assert tensor_record["tensor_descriptor"]["model_file_ref_digest"] == parsed.model_file.digest


def test_model_ground_memory_rejects_wrong_record_kind(tmp_path):
    from structural_vision import MemoryIntegrityError, PersistentStructuralMemory

    memory = PersistentStructuralMemory(tmp_path / "memory")
    memory.put("ordinary", {"value": 1}, expected_revision=0)
    with pytest.raises(MemoryIntegrityError, match="not a ModelGroundSpec"):
        memory.get_model_ground("ordinary")


def test_safetensors_header_directory_is_immutable_after_admission():
    header = {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    prefix, file_size = safetensors_prefix(header, 4)
    parsed = SafetensorsHeader.from_prefix(
        prefix, model_id="m", revision="r", file_path="f.safetensors", file_size=file_size
    )
    with pytest.raises(TypeError):
        parsed.tensors["other"] = parsed.tensor("weight")
    with pytest.raises(TypeError):
        parsed.metadata["format"] = "modified"


@pytest.mark.parametrize(
    "header,payload_bytes,expected_dtype,expected_bits",
    [
        ({"weight": {"dtype": "F4", "shape": [2], "data_offsets": [0, 1]}}, 1, "F4", 4),
        ({"weight": {"dtype": "F6_E3M2", "shape": [4], "data_offsets": [0, 3]}}, 3, "F6_E3M2", 6),
        ({"weight": {"dtype": "F8_E8M0", "shape": [3], "data_offsets": [0, 3]}}, 3, "F8_E8M0", 8),
        ({"weight": {"dtype": "C64", "shape": [2], "data_offsets": [0, 16]}}, 16, "C64", 64),
    ],
)
def test_safetensors_dtype_bit_widths_include_subbyte_and_current_types(
    header, payload_bytes, expected_dtype, expected_bits
):
    prefix, file_size = safetensors_prefix(header, payload_bytes)
    parsed = SafetensorsHeader.from_prefix(
        prefix, model_id="m", revision="r", file_path="f.safetensors", file_size=file_size
    )
    descriptor = parsed.tensor("weight")
    assert descriptor.dtype == expected_dtype
    assert descriptor.element_bits == expected_bits
    assert descriptor.numerical_dtype_admitted
    assert descriptor.byte_size_verified_from_shape


def test_safetensors_rejects_subbyte_tensor_with_unaligned_bit_count():
    header = {"weight": {"dtype": "F4", "shape": [3], "data_offsets": [0, 2]}}
    prefix, file_size = safetensors_prefix(header, 2)
    with pytest.raises(ModelGroundRefused, match="shape/dtype byte size"):
        SafetensorsHeader.from_prefix(
            prefix, model_id="m", revision="r", file_path="f.safetensors", file_size=file_size
        )


@pytest.mark.parametrize(
    "header,payload_bytes,match",
    [
        (
            {
                "first": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                "second": {"dtype": "U8", "shape": [4], "data_offsets": [8, 12]},
            },
            12,
            "unindexed gap",
        ),
        (
            {"only": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}},
            8,
            "complete Safetensors data buffer",
        ),
    ],
)
def test_safetensors_requires_tensor_ranges_to_cover_the_complete_buffer(
    header, payload_bytes, match
):
    prefix, file_size = safetensors_prefix(header, payload_bytes)
    with pytest.raises(ModelGroundRefused, match=match):
        SafetensorsHeader.from_prefix(
            prefix, model_id="m", revision="r", file_path="f.safetensors", file_size=file_size
        )


def test_safetensors_rejects_header_that_does_not_begin_with_object_brace():
    raw = b' {"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
    header_length = ((len(raw) + 7) // 8) * 8
    prefix = header_length.to_bytes(8, "little") + raw + b" " * (header_length - len(raw))
    with pytest.raises(ModelGroundRefused, match="must begin"):
        SafetensorsHeader.from_prefix(
            prefix, model_id="m", revision="r", file_path="f.safetensors",
            file_size=len(prefix) + 1,
        )


def test_model_ground_tensor_directory_digest_is_derived_from_actual_descriptors():
    parsed = model_ground_header()
    model = ModelGroundSpec.from_headers(
        model_id="example/model",
        revision="r9",
        architecture={"model_type": "fixture"},
        headers=(parsed,),
    )
    assert {tensor.digest for tensor in model.tensors} == {
        tensor.digest for tensor in parsed.tensors.values()
    }
    assert model.to_dict()["schema"] == ModelGroundSpec.SCHEMA
    with pytest.raises(ContractError, match="tensor directory digest"):
        ModelGroundSpec(
            model_id=model.model_id,
            revision=model.revision,
            architecture=model.architecture,
            files=model.files,
            tensors=(),
            tensor_directory_digest=model.tensor_directory_digest,
        )


def model_ground_header():
    header = {
        "weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
    }
    prefix, file_size = safetensors_prefix(header, 16)
    return SafetensorsHeader.from_prefix(
        prefix, model_id="example/model", revision="r9",
        file_path="weights.safetensors", file_size=file_size,
    )


def test_observed_tensor_window_is_not_mislabeled_as_cryptographically_verified():
    header = {"weight": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}
    prefix, file_size = safetensors_prefix(header, 2)
    parsed = SafetensorsHeader.from_prefix(
        prefix, model_id="m", revision="r", file_path="f.safetensors", file_size=file_size
    )
    window = parsed.tensor_range_ground("weight", b"xx")
    assert window.source.scope is SourceScope.OBSERVED_RANGE
    assert window.source.scope is not SourceScope.VERIFIED_RANGE

import json
import struct

import pytest

from structural_vision import DataGround, SafetensorsHeader, SourceScope
from structural_vision.data_ground import MAX_WINDOW
from structural_vision.tensor_stream import (
    TensorStreamRefused,
    TensorWindowStream,
    assemble_tensor_windows,
)


def header_for(dtype="F32", shape=(4,), byte_length=16, *, model_id="stream/model"):
    raw_header = {
        "values": {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [0, byte_length],
        }
    }
    raw = json.dumps(raw_header, separators=(",", ":")).encode("utf-8")
    header_length = ((len(raw) + 7) // 8) * 8
    padded = raw + b" " * (header_length - len(raw))
    prefix = header_length.to_bytes(8, "little") + padded
    return SafetensorsHeader.from_prefix(
        prefix,
        model_id=model_id,
        revision="pinned-r1",
        file_path="weights.safetensors",
        file_size=8 + header_length + byte_length,
    )


def test_tensor_stream_assembles_out_of_order_windows_and_reads_ranges():
    header = header_for(shape=(4,), byte_length=16)
    raw = struct.pack("<4f", 1.0, -2.0, 3.5, 4.25)
    windows = (
        header.tensor_range_ground("values", raw[8:], range_offset=8),
        header.tensor_range_ground("values", raw[:5], range_offset=0),
        header.tensor_range_ground("values", raw[5:8], range_offset=5),
    )
    stream = assemble_tensor_windows(header, "values", windows)

    assert stream.byte_length == len(raw)
    assert stream.to_bytes(max_bytes=16) == raw
    assert stream.read_range(3, 10) == raw[3:13]
    assert b"".join(stream.iter_chunks(chunk_size=5)) == raw
    assert stream.content_digest
    assert stream.digest
    assert stream.decode_f32() == (1.0, -2.0, 3.5, 4.25)
    assert stream.to_dict()["complete_cover"] is True


def test_tensor_stream_refuses_incomplete_or_overlapping_coverage():
    header = header_for(shape=(4,), byte_length=16)
    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)

    missing = (
        header.tensor_range_ground("values", raw[:8], range_offset=0),
    )
    with pytest.raises(TensorStreamRefused, match="cover"):
        TensorWindowStream(header, "values", missing)

    overlap = (
        header.tensor_range_ground("values", raw[:9], range_offset=0),
        header.tensor_range_ground("values", raw[8:], range_offset=8),
    )
    with pytest.raises(TensorStreamRefused, match="overlap"):
        TensorWindowStream(header, "values", overlap)


def test_tensor_stream_refuses_a_window_from_a_different_model_identity():
    first = header_for(model_id="stream/model-a")
    second = header_for(model_id="stream/model-b")
    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    window = first.tensor_range_ground("values", raw, range_offset=0)

    with pytest.raises(TensorStreamRefused, match="source identity"):
        TensorWindowStream(second, "values", (window,))


def test_tensor_stream_refuses_tampered_range_offset_or_provenance():
    header = header_for()
    raw = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    valid = header.tensor_range_ground("values", raw[:8], range_offset=0)
    wrong_locator = {
        **dict(valid.source.locator),
        "tensor_range_offset": 4,
    }
    wrong_source = type(valid.source)(
        source_id=valid.source.source_id,
        revision=valid.source.revision,
        content_digest=valid.source.content_digest,
        scope=valid.source.scope,
        locator=wrong_locator,
        provenance=valid.source.provenance,
    )
    altered = DataGround(valid.data, wrong_source)
    second = header.tensor_range_ground("values", raw[8:], range_offset=8)
    with pytest.raises(TensorStreamRefused, match="absolute coordinates"):
        TensorWindowStream(header, "values", (altered, second))


def test_tensor_stream_decode_is_dtype_bound_and_rejects_non_finite_f32():
    integer_header = header_for(dtype="I32", shape=(4,), byte_length=16)
    integer = integer_header.tensor_range_ground("values", b"\x00" * 16)
    integer_stream = TensorWindowStream(integer_header, "values", (integer,))
    with pytest.raises(TensorStreamRefused, match="requires an admitted F32"):
        integer_stream.decode_f32()

    float_header = header_for(shape=(1,), byte_length=4)
    nan_window = float_header.tensor_range_ground("values", struct.pack("<f", float("nan")))
    nan_stream = TensorWindowStream(float_header, "values", (nan_window,))
    with pytest.raises(TensorStreamRefused, match="NaN or infinity"):
        nan_stream.decode_f32()


def test_tensor_stream_keeps_materialization_and_read_ranges_bounded():
    header = header_for(shape=(20_000,), byte_length=80_000)
    raw = b"x" * 80_000
    first = header.tensor_range_ground("values", raw[:MAX_WINDOW], range_offset=0)
    second = header.tensor_range_ground("values", raw[MAX_WINDOW:], range_offset=MAX_WINDOW)
    stream = TensorWindowStream(header, "values", (first, second))

    with pytest.raises(TensorStreamRefused, match="materialization ceiling"):
        stream.to_bytes(max_bytes=MAX_WINDOW)
    with pytest.raises(TensorStreamRefused, match="bounded"):
        stream.read_range(0, MAX_WINDOW + 1)
    assert sum(len(chunk) for chunk in stream.iter_chunks()) == 80_000


def test_tensor_stream_accepts_verified_range_only_when_supplied_by_source_contract():
    header = header_for(shape=(2,), byte_length=8)
    raw = struct.pack("<2f", 0.5, 1.5)
    observed = header.tensor_range_ground("values", raw, range_offset=0)
    assert observed.source.scope is SourceScope.OBSERVED_RANGE
    assert TensorWindowStream(header, "values", (observed,)).decode_f32() == (0.5, 1.5)

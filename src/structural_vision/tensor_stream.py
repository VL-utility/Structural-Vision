"""Complete, source-bound tensor streams assembled from bounded observed windows."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
import hashlib
import math
import struct
from typing import Any, Iterator

from .contracts import ContractError, SourceScope, canonical_digest
from .data_ground import DataGround, MAX_WINDOW
from .model_ground import SafetensorsHeader, TensorDescriptor


TENSOR_STREAM_SCHEMA = "structural-vision.tensor-window-stream.v1"


class TensorStreamRefused(ValueError):
    """A tensor window set does not prove a complete, coherent byte cover."""


@dataclass(frozen=True, slots=True)
class TensorWindowStream:
    """A complete tensor payload represented as individually bounded DataGround windows.

    The stream verifies range identity, model/header/descriptor binding, and exact
    contiguous coverage. It intentionally preserves the underlying windows instead
    of materializing the entire tensor as one byte string.
    """

    header: SafetensorsHeader
    tensor_name: str
    windows: tuple[DataGround, ...]
    window_offsets: tuple[int, ...] = field(init=False, repr=False, compare=False)

    SCHEMA = TENSOR_STREAM_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.header, SafetensorsHeader):
            raise ContractError("header must be a SafetensorsHeader")
        if type(self.tensor_name) is not str or not self.tensor_name:
            raise ContractError("tensor_name must be a non-empty string")
        descriptor = self.header.tensor(self.tensor_name)
        if isinstance(self.windows, (str, bytes)):
            raise ContractError("windows must be a sequence of DataGround objects")
        windows = tuple(self.windows)
        if any(not isinstance(window, DataGround) for window in windows):
            raise ContractError("every tensor window must be a DataGround")

        model_file = self.header.model_file
        expected_source_id = (
            f"{model_file.model_id}:{model_file.file_path}:{self.tensor_name}"
        )
        segments: list[tuple[int, int, DataGround]] = []
        for window in windows:
            source = window.source
            if source.scope not in {
                SourceScope.OBSERVED_RANGE,
                SourceScope.VERIFIED_RANGE,
            }:
                raise TensorStreamRefused("tensor windows require observed-range or verified-range scope")
            locator = source.locator
            expected_static = {
                "file_path": model_file.file_path,
                "file_size": model_file.file_size,
                "tensor_name": self.tensor_name,
                "tensor_start": descriptor.absolute_start,
                "tensor_end": descriptor.absolute_end,
                "model_file_ref_digest": model_file.digest,
            }
            if source.source_id != expected_source_id or source.revision != model_file.revision:
                raise TensorStreamRefused("tensor window source identity differs from the pinned model file")
            if any(locator.get(key) != value for key, value in expected_static.items()):
                raise TensorStreamRefused("tensor window locator differs from the pinned descriptor")
            offset = locator.get("tensor_range_offset")
            start = locator.get("byte_start")
            end = locator.get("byte_end")
            if type(offset) is not int or offset < 0:
                raise TensorStreamRefused("tensor_range_offset must be a non-negative integer")
            if offset > descriptor.byte_length or len(window.data) > descriptor.byte_length - offset:
                raise TensorStreamRefused("tensor window extends beyond the descriptor")
            expected_start = descriptor.absolute_start + offset
            expected_end = expected_start + len(window.data)
            if start != expected_start or end != expected_end:
                raise TensorStreamRefused("tensor window absolute coordinates do not match its relative offset")
            provenance = source.provenance
            expected_provenance = {
                "model_file_ref_digest": model_file.digest,
                "header_digest": self.header.header_digest,
                "tensor_descriptor_digest": descriptor.digest,
            }
            if any(provenance.get(key) != value for key, value in expected_provenance.items()):
                raise TensorStreamRefused("tensor window provenance differs from the header or descriptor")
            segments.append((offset, offset + len(window.data), window))

        segments.sort(key=lambda item: (item[0], item[1]))
        cursor = 0
        for start, end, _window in segments:
            if start != cursor:
                relation = "overlap" if start < cursor else "gap"
                raise TensorStreamRefused(f"tensor windows contain a {relation} at relative byte {cursor}")
            cursor = end
        if cursor != descriptor.byte_length:
            raise TensorStreamRefused(
                f"tensor windows cover {cursor} of {descriptor.byte_length} declared bytes"
            )
        if descriptor.byte_length == 0 and segments:
            raise TensorStreamRefused("zero-byte tensors use an empty window sequence")
        ordered_windows = tuple(item[2] for item in segments)
        object.__setattr__(self, "windows", ordered_windows)
        object.__setattr__(
            self,
            "window_offsets",
            tuple(window.source.locator["tensor_range_offset"] for window in ordered_windows),
        )

    @property
    def descriptor(self) -> TensorDescriptor:
        return self.header.tensor(self.tensor_name)

    @property
    def model_file_ref_digest(self) -> str:
        return self.header.model_file.digest

    @property
    def byte_length(self) -> int:
        return self.descriptor.byte_length

    @property
    def window_source_digests(self) -> tuple[str, ...]:
        return tuple(window.source.digest for window in self.windows)

    @property
    def content_digest(self) -> str:
        digest = hashlib.sha256()
        for window in self.windows:
            digest.update(window.data)
        return digest.hexdigest()

    @property
    def digest(self) -> str:
        return canonical_digest(
            self.SCHEMA,
            {
                "header_digest": self.header.header_digest,
                "model_file_ref_digest": self.model_file_ref_digest,
                "tensor_descriptor_digest": self.descriptor.digest,
                "tensor_name": self.tensor_name,
                "byte_length": self.byte_length,
                "content_digest": self.content_digest,
                "window_source_digests": list(self.window_source_digests),
                "complete_cover": True,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "header_digest": self.header.header_digest,
            "model_file_ref_digest": self.model_file_ref_digest,
            "tensor_descriptor": self.descriptor.to_dict(),
            "tensor_name": self.tensor_name,
            "byte_length": self.byte_length,
            "content_digest": self.content_digest,
            "window_source_digests": list(self.window_source_digests),
            "stream_digest": self.digest,
            "complete_cover": True,
        }

    def read_range(self, offset: int, length: int) -> bytes:
        """Read at most one DataGround window from a complete tensor stream."""
        if type(offset) is not int or type(length) is not int or offset < 0 or length < 0:
            raise TensorStreamRefused("range offset and length must be non-negative integers")
        if length > MAX_WINDOW:
            raise TensorStreamRefused(f"range reads are bounded to {MAX_WINDOW} bytes")
        if offset > self.byte_length or length > self.byte_length - offset:
            raise TensorStreamRefused("requested range exceeds the tensor byte length")
        if length == 0:
            return b""

        end = offset + length
        result = bytearray()
        window_index = max(0, bisect_right(self.window_offsets, offset) - 1)
        for index in range(window_index, len(self.windows)):
            window = self.windows[index]
            window_start = self.window_offsets[index]
            window_end = window_start + len(window.data)
            if window_start >= end:
                break
            overlap_start = max(offset, window_start)
            overlap_end = min(end, window_end)
            if overlap_start < overlap_end:
                local_start = overlap_start - window_start
                local_end = overlap_end - window_start
                result.extend(window.data[local_start:local_end])
        if len(result) != length:
            raise TensorStreamRefused("assembled tensor range is incomplete")
        return bytes(result)

    def iter_chunks(self, chunk_size: int = MAX_WINDOW) -> Iterator[bytes]:
        """Yield a complete tensor as bounded byte chunks."""
        if type(chunk_size) is not int or not 1 <= chunk_size <= MAX_WINDOW:
            raise TensorStreamRefused(f"chunk_size must be between 1 and {MAX_WINDOW}")
        for offset in range(0, self.byte_length, chunk_size):
            yield self.read_range(offset, min(chunk_size, self.byte_length - offset))

    def to_bytes(self, *, max_bytes: int = MAX_WINDOW) -> bytes:
        """Materialize only when the caller explicitly supplies a sufficient byte ceiling."""
        if type(max_bytes) is not int or max_bytes < 0:
            raise TensorStreamRefused("max_bytes must be a non-negative integer")
        if self.byte_length > max_bytes:
            raise TensorStreamRefused("tensor exceeds the caller's materialization ceiling")
        return b"".join(self.iter_chunks())

    def decode_f32(self, *, max_bytes: int = MAX_WINDOW) -> tuple[float, ...]:
        """Decode a bounded little-endian F32 tensor; rejects non-finite payload values."""
        descriptor = self.descriptor
        if descriptor.dtype != "F32" or descriptor.element_bits != 32:
            raise TensorStreamRefused("decode_f32 requires an admitted F32 tensor")
        if not descriptor.byte_size_verified_from_shape:
            raise TensorStreamRefused("F32 tensor shape and byte range are inconsistent")
        raw = self.to_bytes(max_bytes=max_bytes)
        if len(raw) % 4:
            raise TensorStreamRefused("F32 byte length is not divisible by four")
        count = len(raw) // 4
        values = struct.unpack(f"<{count}f", raw) if count else ()
        if any(not math.isfinite(value) for value in values):
            raise TensorStreamRefused("F32 tensor contains NaN or infinity")
        return tuple(values)


def assemble_tensor_windows(
    header: SafetensorsHeader,
    tensor_name: str,
    windows: tuple[DataGround, ...],
) -> TensorWindowStream:
    """Validate and assemble a tensor's bounded DataGround observations."""
    return TensorWindowStream(header=header, tensor_name=tensor_name, windows=windows)

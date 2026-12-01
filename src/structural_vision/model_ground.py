"""Model-file Grounds and bounded Safetensors header/range interpretation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
import hashlib
import json
import math
from typing import Any

from .contracts import (
    ContractError,
    GroundRef,
    RepresentationRef,
    SourceRef,
    SourceScope,
    canonical_digest,
)
from .contracts.canonical import freeze_mapping, thaw_json
from .data_ground import DataGround, DataGroundRefused, MAX_WINDOW


SAFETENSORS_HEADER_SCHEMA = "structural-vision.safetensors-header.v1"
MODEL_FILE_SCHEMA = "structural-vision.model-file-ref.v1"
TENSOR_SCHEMA = "structural-vision.tensor-descriptor.v2"
MODEL_GROUND_SCHEMA = "structural-vision.model-ground-spec.v2"
MAX_HEADER_BYTES = 16 * 1024 * 1024

# Bit widths supported by the current Safetensors reference dtype enum.
# Sub-byte dtypes are represented in bits; they are not rounded up per element.
DTYPE_BITS: dict[str, int] = {
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "F64": 64,
    "I64": 64,
    "U64": 64,
    "C64": 64,
}
DTYPE_WIDTHS: dict[str, int] = {
    name: bits // 8
    for name, bits in DTYPE_BITS.items()
    if bits >= 8
}
MAX_FILE_SIZE = (1 << 48) - 1
MAX_TENSOR_RANK = 64


class ModelGroundRefused(ValueError):
    """Model metadata, tensor coordinates, or source-range evidence is inadmissible."""


def _strict_json_object(raw: bytes) -> dict[str, Any]:
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ModelGroundRefused(f"duplicate JSON key {key!r} in Safetensors header")
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise ModelGroundRefused(f"non-finite JSON constant {value!r} in Safetensors header")

    try:
        result = json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=unique_pairs,
            parse_constant=reject_constant,
        )
    except ModelGroundRefused:
        raise
    except (UnicodeError, json.JSONDecodeError, RecursionError, ValueError, TypeError) as exc:
        raise ModelGroundRefused("Safetensors header is not strict UTF-8 JSON") from exc
    if not isinstance(result, dict):
        raise ModelGroundRefused("Safetensors header root must be an object")
    return result


def _strict_nonnegative_int(value: Any, name: str) -> int:
    if type(value) is not int or not 0 <= value <= MAX_FILE_SIZE:
        raise ModelGroundRefused(f"{name} must be a non-negative 48-bit integer")
    return value


@dataclass(frozen=True, slots=True)
class ModelFileRef:
    """Pinned model file identity plus the exact observed Safetensors header capture."""

    model_id: str
    revision: str
    file_path: str
    file_size: int
    header_source: SourceRef
    data_start: int
    header_length: int

    SCHEMA = MODEL_FILE_SCHEMA

    def __post_init__(self) -> None:
        for value, name in (
            (self.model_id, "model_id"),
            (self.revision, "revision"),
            (self.file_path, "file_path"),
        ):
            if type(value) is not str or not value.strip():
                raise ContractError(f"{name} must be a non-empty string")
        if type(self.file_size) is not int or self.file_size < 8:
            raise ContractError("file_size must be an integer of at least 8 bytes")
        if type(self.data_start) is not int or type(self.header_length) is not int:
            raise ContractError("data_start and header_length must be integers")
        if self.header_length < 2 or self.data_start != 8 + self.header_length:
            raise ContractError("Safetensors data_start must equal 8 + header_length")
        if self.data_start > self.file_size:
            raise ContractError("Safetensors header extends beyond the declared file size")
        if not isinstance(self.header_source, SourceRef):
            raise ContractError("header_source must be a SourceRef")
        if self.header_source.scope is not SourceScope.PARTIAL_CAPTURE:
            raise ContractError("model header source must use partial-capture scope")
        locator = self.header_source.locator
        if (
            self.header_source.source_id != f"{self.model_id}:{self.file_path}:header"
            or self.header_source.revision != self.revision
        ):
            raise ContractError("header source identity differs from the pinned model file")
        if locator.get("byte_start") != 0 or locator.get("byte_end") != self.data_start:
            raise ContractError("header source locator must cover the exact Safetensors prefix")
        if locator.get("file_path") != self.file_path or locator.get("file_size") != self.file_size:
            raise ContractError("header source locator differs from model file identity")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "model_id": self.model_id,
            "revision": self.revision,
            "file_path": self.file_path,
            "file_size": self.file_size,
            "header_source": self.header_source.to_dict(),
            "data_start": self.data_start,
            "header_length": self.header_length,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())


@dataclass(frozen=True, slots=True)
class TensorDescriptor:
    """Typed tensor identity and absolute byte coordinates within one pinned model file."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    relative_start: int
    relative_end: int
    absolute_start: int
    absolute_end: int
    data_start: int
    model_file_ref_digest: str
    element_bits: int | None

    SCHEMA = TENSOR_SCHEMA

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            raise ContractError("tensor name must be a non-empty string")
        if type(self.dtype) is not str or not self.dtype:
            raise ContractError("tensor dtype must be a non-empty string")
        shape = tuple(self.shape)
        if any(type(dim) is not int or dim < 0 for dim in shape):
            raise ContractError("tensor shape dimensions must be non-negative integers")
        object.__setattr__(self, "shape", shape)
        for value, name in (
            (self.relative_start, "relative_start"),
            (self.relative_end, "relative_end"),
            (self.absolute_start, "absolute_start"),
            (self.absolute_end, "absolute_end"),
            (self.data_start, "data_start"),
        ):
            if type(value) is not int or value < 0:
                raise ContractError(f"{name} must be a non-negative integer")
        if self.relative_end < self.relative_start or self.absolute_end < self.absolute_start:
            raise ContractError("tensor byte range has negative length")
        if self.absolute_start != self.data_start + self.relative_start:
            raise ContractError("absolute tensor start is inconsistent with data_start")
        if self.absolute_end != self.data_start + self.relative_end:
            raise ContractError("absolute tensor end is inconsistent with data_start")
        if self.element_bits is not None and (
            type(self.element_bits) is not int or not 1 <= self.element_bits <= 64
        ):
            raise ContractError("element_bits must be between 1 and 64 or None")
        digest = self.model_file_ref_digest
        if type(digest) is not str or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ContractError("model_file_ref_digest must be a lowercase SHA-256 digest")

    @property
    def byte_length(self) -> int:
        return self.absolute_end - self.absolute_start

    @property
    def element_count(self) -> int:
        return math.prod(self.shape)

    @property
    def element_width(self) -> int | None:
        """Whole-byte element width; sub-byte dtypes intentionally return None."""
        if self.element_bits is None or self.element_bits % 8:
            return None
        return self.element_bits // 8

    @property
    def byte_size_verified_from_shape(self) -> bool:
        if self.element_bits is None:
            return False
        total_bits = self.element_count * self.element_bits
        return total_bits % 8 == 0 and total_bits // 8 == self.byte_length

    @property
    def numerical_dtype_admitted(self) -> bool:
        return self.element_bits is not None and self.byte_size_verified_from_shape

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "relative_start": self.relative_start,
            "relative_end": self.relative_end,
            "absolute_start": self.absolute_start,
            "absolute_end": self.absolute_end,
            "data_start": self.data_start,
            "model_file_ref_digest": self.model_file_ref_digest,
            "element_bits": self.element_bits,
            "element_width": self.element_width,
            "byte_length": self.byte_length,
            "element_count": self.element_count,
            "numerical_dtype_admitted": self.numerical_dtype_admitted,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())


@dataclass(frozen=True, slots=True)
class SafetensorsHeader:
    """Parsed, source-bound Safetensors header and non-overlapping tensor directory."""

    model_file: ModelFileRef
    metadata: Mapping[str, str]
    tensors: Mapping[str, TensorDescriptor]
    header_digest: str

    SCHEMA = SAFETENSORS_HEADER_SCHEMA

    def __post_init__(self) -> None:
        metadata = dict(self.metadata)
        if any(type(key) is not str or type(value) is not str for key, value in metadata.items()):
            raise ModelGroundRefused("Safetensors metadata entries must be string-to-string")
        tensors = dict(self.tensors)
        if any(name != descriptor.name for name, descriptor in tensors.items()):
            raise ModelGroundRefused("tensor directory keys must match descriptor names")
        if any(descriptor.model_file_ref_digest != self.model_file.digest for descriptor in tensors.values()):
            raise ModelGroundRefused("tensor descriptor belongs to a different model file")
        expected = canonical_digest(
            self.SCHEMA,
            {
                "model_file": self.model_file.to_dict(),
                "metadata": metadata,
                "tensors": {name: descriptor.to_dict() for name, descriptor in sorted(tensors.items())},
            },
        )
        if self.header_digest != expected:
            raise ModelGroundRefused("Safetensors header identity digest mismatch")
        object.__setattr__(self, "metadata", freeze_mapping(dict(sorted(metadata.items())), "metadata"))
        object.__setattr__(self, "tensors", MappingProxyType(dict(sorted(tensors.items()))))

    @classmethod
    def from_prefix(
        cls,
        prefix: bytes,
        *,
        model_id: str,
        revision: str,
        file_path: str,
        file_size: int,
    ) -> "SafetensorsHeader":
        if type(prefix) is not bytes or len(prefix) < 8:
            raise ModelGroundRefused("Safetensors prefix requires immutable bytes and an 8-byte length field")
        if type(file_size) is not int or not 8 <= file_size <= MAX_FILE_SIZE:
            raise ModelGroundRefused("declared model file size is outside the 48-bit format domain")
        if file_size < len(prefix):
            raise ModelGroundRefused("declared model file size is smaller than observed prefix")
        header_length = int.from_bytes(prefix[:8], "little", signed=False)
        if not 2 <= header_length <= MAX_HEADER_BYTES:
            raise ModelGroundRefused("Safetensors header length is outside the bounded header domain")
        data_start = 8 + header_length
        if data_start > file_size or len(prefix) < data_start:
            raise ModelGroundRefused("observed prefix does not contain the complete declared Safetensors header")
        if len(prefix) != data_start:
            raise ModelGroundRefused("prefix must end exactly after the declared Safetensors header")
        header_bytes = prefix[8:data_start]
        if not header_bytes.startswith(b"{"):
            raise ModelGroundRefused("Safetensors JSON header must begin with '{'")
        raw_header = _strict_json_object(header_bytes)
        metadata_raw = raw_header.pop("__metadata__", {})
        if not isinstance(metadata_raw, dict):
            raise ModelGroundRefused("Safetensors __metadata__ must be an object")
        metadata: dict[str, str] = {}
        for key, value in metadata_raw.items():
            if type(key) is not str or type(value) is not str:
                raise ModelGroundRefused("Safetensors metadata must contain string-to-string entries")
            metadata[key] = value

        header_source = SourceRef.from_bytes(
            prefix[:data_start],
            source_id=f"{model_id}:{file_path}:header",
            revision=revision,
            scope=SourceScope.PARTIAL_CAPTURE,
            locator={
                "byte_start": 0,
                "byte_end": data_start,
                "file_path": file_path,
                "file_size": file_size,
            },
            provenance={"adapter": "safetensors-header.v1", "model_id": model_id},
        )
        model_file = ModelFileRef(
            model_id=model_id,
            revision=revision,
            file_path=file_path,
            file_size=file_size,
            header_source=header_source,
            data_start=data_start,
            header_length=header_length,
        )

        descriptors: dict[str, TensorDescriptor] = {}
        intervals: list[tuple[int, int, str]] = []
        for name, raw_descriptor in raw_header.items():
            if type(name) is not str or not name:
                raise ModelGroundRefused("tensor names must be non-empty strings")
            if not isinstance(raw_descriptor, dict):
                raise ModelGroundRefused(f"tensor {name!r} descriptor must be an object")
            if set(raw_descriptor) != {"dtype", "shape", "data_offsets"}:
                raise ModelGroundRefused(f"tensor {name!r} descriptor fields are invalid")
            dtype = raw_descriptor["dtype"]
            shape_raw = raw_descriptor["shape"]
            offsets = raw_descriptor["data_offsets"]
            if type(dtype) is not str or not dtype:
                raise ModelGroundRefused(f"tensor {name!r} dtype must be a non-empty string")
            if not isinstance(shape_raw, list) or len(shape_raw) > MAX_TENSOR_RANK:
                raise ModelGroundRefused(
                    f"tensor {name!r} shape must be an array with at most {MAX_TENSOR_RANK} dimensions"
                )
            shape = tuple(_strict_nonnegative_int(value, f"tensor {name!r} dimension") for value in shape_raw)
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ModelGroundRefused(f"tensor {name!r} data_offsets must contain [start, end]")
            start = _strict_nonnegative_int(offsets[0], f"tensor {name!r} start")
            end = _strict_nonnegative_int(offsets[1], f"tensor {name!r} end")
            if end < start or data_start + end > file_size:
                raise ModelGroundRefused(f"tensor {name!r} data range exceeds the declared model file")
            element_bits = DTYPE_BITS.get(dtype)
            descriptor = TensorDescriptor(
                name=name,
                dtype=dtype,
                shape=shape,
                relative_start=start,
                relative_end=end,
                absolute_start=data_start + start,
                absolute_end=data_start + end,
                data_start=data_start,
                model_file_ref_digest=model_file.digest,
                element_bits=element_bits,
            )
            if element_bits is not None and not descriptor.byte_size_verified_from_shape:
                raise ModelGroundRefused(f"tensor {name!r} shape/dtype byte size differs from its range")
            intervals.append((start, end, name))
            descriptors[name] = descriptor

        ordered_intervals = sorted(intervals, key=lambda item: (item[0], item[1], item[2]))
        previous_end = 0
        previous_name = ""
        for start, end, name in ordered_intervals:
            if start < previous_end:
                raise ModelGroundRefused(
                    f"tensor ranges overlap: {previous_name!r} and {name!r}"
                )
            if start > previous_end:
                raise ModelGroundRefused(
                    f"tensor data buffer contains an unindexed gap before {name!r}"
                )
            previous_end = end
            previous_name = name
        data_buffer_length = file_size - data_start
        if previous_end != data_buffer_length:
            raise ModelGroundRefused(
                "tensor ranges do not cover the complete Safetensors data buffer"
            )

        header_digest = canonical_digest(
            cls.SCHEMA,
            {
                "model_file": model_file.to_dict(),
                "metadata": metadata,
                "tensors": {name: descriptor.to_dict() for name, descriptor in sorted(descriptors.items())},
            },
        )
        return cls(model_file, metadata, descriptors, header_digest)

    def tensor(self, name: str) -> TensorDescriptor:
        try:
            return self.tensors[name]
        except KeyError as exc:
            raise ModelGroundRefused(f"tensor {name!r} is absent from the observed header") from exc

    def tensor_range_ground(
        self,
        name: str,
        data: bytes,
        *,
        range_offset: int = 0,
    ) -> DataGround:
        """Bind one bounded observed window to its exact absolute tensor coordinates."""
        descriptor = self.tensor(name)
        if type(data) is not bytes:
            raise ModelGroundRefused("tensor range data must be immutable bytes")
        if len(data) > MAX_WINDOW:
            raise ModelGroundRefused(f"tensor range window exceeds {MAX_WINDOW} bytes")
        if type(range_offset) is not int or range_offset < 0:
            raise ModelGroundRefused("tensor range_offset must be a non-negative integer")
        if range_offset > descriptor.byte_length or len(data) > descriptor.byte_length - range_offset:
            raise ModelGroundRefused("observed tensor window exceeds its declared tensor range")
        absolute_start = descriptor.absolute_start + range_offset
        absolute_end = absolute_start + len(data)
        try:
            return DataGround.from_bytes(
                data,
                source_id=f"{self.model_file.model_id}:{self.model_file.file_path}:{name}",
                revision=self.model_file.revision,
                scope=SourceScope.OBSERVED_RANGE,
                locator={
                    "byte_start": absolute_start,
                    "byte_end": absolute_end,
                    "file_path": self.model_file.file_path,
                    "file_size": self.model_file.file_size,
                    "tensor_name": name,
                    "tensor_start": descriptor.absolute_start,
                    "tensor_end": descriptor.absolute_end,
                    "tensor_range_offset": range_offset,
                    "model_file_ref_digest": self.model_file.digest,
                },
                provenance={
                    "adapter": "safetensors-tensor-range.v1",
                    "model_file_ref_digest": self.model_file.digest,
                    "header_digest": self.header_digest,
                    "tensor_descriptor_digest": descriptor.digest,
                },
            )
        except DataGroundRefused as exc:
            raise ModelGroundRefused("tensor range failed DataGround admission") from exc

    def representation(self) -> RepresentationRef:
        return RepresentationRef.from_payload(
            "structural-vision.safetensors-header",
            "1",
            {
                "model_file": self.model_file.to_dict(),
                "metadata": dict(self.metadata),
                "tensors": {name: descriptor.to_dict() for name, descriptor in self.tensors.items()},
                "header_digest": self.header_digest,
            },
        )


@dataclass(frozen=True, slots=True)
class ModelGroundSpec:
    """Versioned model architecture Ground linked to pinned file headers and tensor schemas."""

    model_id: str
    revision: str
    architecture: Mapping[str, Any]
    files: tuple[ModelFileRef, ...]
    tensors: tuple[TensorDescriptor, ...]
    tensor_directory_digest: str

    SCHEMA = MODEL_GROUND_SCHEMA

    def __post_init__(self) -> None:
        if type(self.model_id) is not str or not self.model_id.strip():
            raise ContractError("model_id must be a non-empty string")
        if type(self.revision) is not str or not self.revision.strip():
            raise ContractError("revision must be a non-empty string")
        if not isinstance(self.architecture, Mapping):
            raise ContractError("architecture must be a mapping")
        if (
            type(self.tensor_directory_digest) is not str
            or len(self.tensor_directory_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.tensor_directory_digest)
        ):
            raise ContractError("tensor_directory_digest must be a lowercase SHA-256 digest")
        object.__setattr__(self, "architecture", freeze_mapping(self.architecture, "architecture"))
        files = tuple(self.files)
        if not files or any(not isinstance(item, ModelFileRef) for item in files):
            raise ContractError("ModelGroundSpec requires at least one ModelFileRef")
        if len({item.file_path for item in files}) != len(files):
            raise ContractError("ModelGroundSpec file paths must be unique")
        if any(item.model_id != self.model_id or item.revision != self.revision for item in files):
            raise ContractError("ModelGroundSpec files must match model identity and revision")
        tensors = tuple(self.tensors)
        if any(not isinstance(item, TensorDescriptor) for item in tensors):
            raise ContractError("ModelGroundSpec tensors must be TensorDescriptor objects")
        file_digests = {item.digest for item in files}
        if any(item.model_file_ref_digest not in file_digests for item in tensors):
            raise ContractError("ModelGroundSpec tensor belongs to an unbound model file")
        if len({(item.model_file_ref_digest, item.name) for item in tensors}) != len(tensors):
            raise ContractError("ModelGroundSpec tensor names must be unique within each model file")
        ordered_files = tuple(sorted(files, key=lambda item: item.file_path))
        ordered_tensors = tuple(sorted(tensors, key=lambda item: (item.model_file_ref_digest, item.name)))
        expected_directory_digest = canonical_digest(
            "structural-vision.model-tensor-directory.v2",
            {
                "files": [item.to_dict() for item in ordered_files],
                "tensors": [item.to_dict() for item in ordered_tensors],
            },
        )
        if self.tensor_directory_digest != expected_directory_digest:
            raise ContractError("tensor directory digest does not match its model files and descriptors")
        object.__setattr__(self, "files", ordered_files)
        object.__setattr__(self, "tensors", ordered_tensors)

    @classmethod
    def from_headers(
        cls,
        *,
        model_id: str,
        revision: str,
        architecture: Mapping[str, Any],
        headers: tuple[SafetensorsHeader, ...],
    ) -> "ModelGroundSpec":
        if not isinstance(headers, (list, tuple)):
            raise ContractError("headers must be a sequence of SafetensorsHeader objects")
        if any(not isinstance(item, SafetensorsHeader) for item in headers):
            raise ContractError("headers must contain only SafetensorsHeader objects")
        ordered_headers = tuple(sorted(headers, key=lambda item: item.model_file.file_path))
        if not ordered_headers:
            raise ContractError("ModelGroundSpec requires at least one Safetensors header")
        ordered_files = tuple(header.model_file for header in ordered_headers)
        ordered_tensors = tuple(
            descriptor
            for header in ordered_headers
            for descriptor in header.tensors.values()
        )
        ordered_tensors = tuple(
            sorted(ordered_tensors, key=lambda item: (item.model_file_ref_digest, item.name))
        )
        tensor_directory_digest = canonical_digest(
            "structural-vision.model-tensor-directory.v2",
            {
                "files": [item.to_dict() for item in ordered_files],
                "tensors": [item.to_dict() for item in ordered_tensors],
            },
        )
        return cls(
            model_id=model_id,
            revision=revision,
            architecture=architecture,
            files=ordered_files,
            tensors=ordered_tensors,
            tensor_directory_digest=tensor_directory_digest,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "model_id": self.model_id,
            "revision": self.revision,
            "architecture": thaw_json(self.architecture),
            "files": [item.to_dict() for item in self.files],
            "tensors": [item.to_dict() for item in self.tensors],
            "tensor_directory_digest": self.tensor_directory_digest,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())

    @property
    def ref(self) -> GroundRef:
        """Expose this immutable model Ground through the shared GroundRef contract."""
        return GroundRef(self.model_id, self.revision, self.digest)

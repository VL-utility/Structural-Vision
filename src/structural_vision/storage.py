"""Crash-safe content-addressed page storage for Structural Vision memory."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import threading
import time
from typing import Any, Iterator, Mapping

from .contracts import canonical_bytes, canonical_digest

PAGE_SIZE = 4096
PAGE_SCHEMA = "structural-vision.cas-page.v1"
BLOB_SCHEMA = "structural-vision.cas-blob.v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class StorageError(ValueError):
    """A page or blob request violates its storage contract."""


class StorageIntegrityError(StorageError):
    """A persisted page or blob failed content verification."""


def require_digest(value: str, name: str = "digest") -> str:
    if type(value) is not str or _HEX64.fullmatch(value) is None:
        raise StorageError(f"{name} must be a lowercase SHA-256 digest")
    return value


def strict_json(data: bytes, *, label: str) -> Any:
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise StorageIntegrityError(f"{label} contains duplicate JSON key {key!r}")
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise StorageIntegrityError(f"{label} contains non-finite JSON constant {value!r}")

    try:
        return json.loads(
            data.decode("utf-8", errors="strict"),
            object_pairs_hook=unique_pairs,
            parse_constant=reject_constant,
        )
    except StorageIntegrityError:
        raise
    except (UnicodeError, json.JSONDecodeError, RecursionError, ValueError, TypeError) as exc:
        raise StorageIntegrityError(f"{label} is not valid strict UTF-8 JSON") from exc


def atomic_write(path: Path, data: bytes) -> None:
    """Write and fsync a sibling temporary file before atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    except BaseException:
        try:
            temp_path.unlink(missing_ok=True)
        finally:
            raise


@contextmanager
def exclusive_file_lock(
    lock_path: Path,
    thread_lock: threading.RLock,
    *,
    timeout_seconds: float = 30.0,
) -> Iterator[None]:
    """Serialize threads and processes with a native POSIX or Windows file lock."""
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds < 0:
        raise ValueError("timeout_seconds must be finite and non-negative")
    with thread_lock:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as handle:
            if os.name == "nt":
                import msvcrt

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\x00")
                    handle.flush()
                deadline = time.monotonic() + timeout_seconds
                while True:
                    handle.seek(0)
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EDEADLK, errno.EAGAIN):
                            raise
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"timed out acquiring memory lock {lock_path}") from exc
                        time.sleep(0.005)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                while True:
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                        break
                    except InterruptedError:
                        continue
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True, slots=True)
class BlobRef:
    """Immutable manifest for a byte blob distributed across content-addressed pages."""

    content_digest: str
    byte_length: int
    page_digests: tuple[str, ...]

    SCHEMA = BLOB_SCHEMA

    def __post_init__(self) -> None:
        require_digest(self.content_digest, "content_digest")
        if type(self.byte_length) is not int or self.byte_length < 0:
            raise StorageError("byte_length must be a non-negative integer")
        pages = tuple(self.page_digests)
        for digest in pages:
            require_digest(digest, "page_digest")
        expected = (self.byte_length + PAGE_SIZE - 1) // PAGE_SIZE
        if len(pages) != expected:
            raise StorageError("page count does not match blob byte length")
        object.__setattr__(self, "page_digests", pages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.SCHEMA,
            "content_digest": self.content_digest,
            "byte_length": self.byte_length,
            "page_digests": list(self.page_digests),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BlobRef":
        expected = {"schema", "content_digest", "byte_length", "page_digests"}
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise StorageError("blob manifest fields are invalid")
        if payload["schema"] != cls.SCHEMA:
            raise StorageError("unsupported blob manifest schema")
        if not isinstance(payload["page_digests"], (list, tuple)):
            raise StorageError("page_digests must be a sequence")
        return cls(
            content_digest=payload["content_digest"],
            byte_length=payload["byte_length"],
            page_digests=tuple(payload["page_digests"]),
        )

    @property
    def digest(self) -> str:
        return canonical_digest(self.SCHEMA, self.to_dict())


class ContentAddressedPageStore:
    """Persistent 4 KiB CAS pages with exact blob reconstruction and range reads."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.pages_dir = self.root / "pages"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.root / ".pages.lock"
        self._lock = threading.RLock()
        self.disk_reads = 0
        self.disk_writes = 0
        # Application-visible page-file bytes, including the four-byte header.
        # These are not physical device-sector or filesystem metadata counts.
        self.disk_bytes_read = 0
        self.disk_bytes_written = 0

    @staticmethod
    def _page_digest(data: bytes) -> str:
        if type(data) is not bytes or len(data) > PAGE_SIZE:
            raise StorageError(f"page must be immutable bytes of length <= {PAGE_SIZE}")
        padded = data + b"\x00" * (PAGE_SIZE - len(data))
        return canonical_digest(
            PAGE_SCHEMA,
            {"byte_length": len(data), "padded_sha256": hashlib.sha256(padded).hexdigest()},
        )

    def _page_path(self, digest: str) -> Path:
        require_digest(digest, "page_digest")
        return self.pages_dir / digest[:2] / f"{digest}.svpage"

    def _read_page_path(self, digest: str, path: Path) -> bytes:
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise StorageIntegrityError(f"missing CAS page {digest}") from exc
        self.disk_reads += 1
        self.disk_bytes_read += len(raw)
        if len(raw) < 4:
            raise StorageIntegrityError(f"truncated CAS page {digest}")
        length = struct.unpack_from("<I", raw, 0)[0]
        if length > PAGE_SIZE or len(raw) != 4 + length:
            raise StorageIntegrityError(f"invalid CAS page length {digest}")
        data = raw[4:]
        if self._page_digest(data) != digest:
            raise StorageIntegrityError(f"CAS page digest mismatch {digest}")
        return data

    def put_page(self, data: bytes) -> str:
        digest = self._page_digest(data)
        path = self._page_path(digest)
        with exclusive_file_lock(self.lock_path, self._lock):
            if path.exists():
                existing = self._read_page_path(digest, path)
                if existing != data:
                    raise StorageIntegrityError("content-addressed page collision")
            else:
                encoded = struct.pack("<I", len(data)) + data
                # Count the complete payload submitted to the atomic writer,
                # including attempts that later fail before replacement.
                self.disk_writes += 1
                self.disk_bytes_written += len(encoded)
                atomic_write(path, encoded)
        return digest

    def get_page(self, digest: str) -> bytes:
        path = self._page_path(digest)
        with self._lock:
            return self._read_page_path(digest, path)

    def put_blob(self, data: bytes) -> BlobRef:
        if type(data) is not bytes:
            raise StorageError("put_blob requires immutable bytes")
        digests = tuple(
            self.put_page(data[offset:offset + PAGE_SIZE])
            for offset in range(0, len(data), PAGE_SIZE)
        )
        return BlobRef(
            content_digest=hashlib.sha256(data).hexdigest(),
            byte_length=len(data),
            page_digests=digests,
        )

    def get_blob(self, ref: BlobRef | Mapping[str, Any]) -> bytes:
        manifest = ref if isinstance(ref, BlobRef) else BlobRef.from_dict(ref)
        pages = [self.get_page(digest) for digest in manifest.page_digests]
        for index, page in enumerate(pages):
            expected_length = min(PAGE_SIZE, manifest.byte_length - index * PAGE_SIZE)
            if len(page) != expected_length:
                raise StorageIntegrityError("page length differs from blob manifest")
        data = b"".join(pages)
        if len(data) != manifest.byte_length:
            raise StorageIntegrityError("reassembled blob length mismatch")
        if hashlib.sha256(data).hexdigest() != manifest.content_digest:
            raise StorageIntegrityError("reassembled blob content digest mismatch")
        return data

    def read_range(self, ref: BlobRef | Mapping[str, Any], offset: int, length: int) -> bytes:
        manifest = ref if isinstance(ref, BlobRef) else BlobRef.from_dict(ref)
        if type(offset) is not int or type(length) is not int or offset < 0 or length < 0:
            raise StorageError("range offset and length must be non-negative integers")
        if offset > manifest.byte_length or length > manifest.byte_length - offset:
            raise StorageError("range exceeds blob bounds")
        if length == 0:
            return b""
        first = offset // PAGE_SIZE
        last = (offset + length - 1) // PAGE_SIZE
        chunks = [
            self.get_page(manifest.page_digests[index])
            for index in range(first, last + 1)
        ]
        for index, chunk in enumerate(chunks, start=first):
            expected_length = min(PAGE_SIZE, manifest.byte_length - index * PAGE_SIZE)
            if len(chunk) != expected_length:
                raise StorageIntegrityError("page length differs from blob manifest")
        joined = b"".join(chunks)
        local_start = offset - first * PAGE_SIZE
        return joined[local_start:local_start + length]

    def list_pages(self) -> tuple[str, ...]:
        found: list[str] = []
        if not self.pages_dir.exists():
            return ()
        for folder in self.pages_dir.iterdir():
            if folder.is_dir() and len(folder.name) == 2:
                found.extend(
                    path.stem
                    for path in folder.glob("*.svpage")
                    if _HEX64.fullmatch(path.stem)
                )
        return tuple(sorted(set(found)))

    def verify_all_pages(self) -> dict[str, int | str]:
        pages = self.list_pages()
        total = sum(len(self.get_page(digest)) for digest in pages)
        return {"status": "PASS", "pages_verified": len(pages), "payload_bytes": total}

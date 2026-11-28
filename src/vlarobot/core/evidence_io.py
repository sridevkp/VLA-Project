"""Lossless, versioned evidence persistence with optional Zstandard compression.

Compression is applied at the evidence file boundary only. Msgpack serialization
and ZMQ wire protocol are unchanged. Compressed files are byte-identical to the
original serialized evidence after decompression.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import os
from pathlib import Path
from typing import Any

# Explicit, versioned container: MAGIC + VER + FLAGS + RESERVED + zstd payload
MAGIC = b"VLAE"
VERSION = 1
HEADER = MAGIC + bytes([VERSION, 0, 0, 0])  # 8 bytes
HEADER_LEN = len(HEADER)
ZSTD_LEVEL = 3
MIN_FREE_BYTES_DEFAULT = 20 * 1024**3


def configured_zstd_level() -> int:
    raw = os.environ.get("VLAROBOT_EVIDENCE_ZSTD_LEVEL", str(ZSTD_LEVEL))
    try:
        level = int(raw)
    except ValueError as exc:
        raise EvidenceIOError(f"invalid VLAROBOT_EVIDENCE_ZSTD_LEVEL={raw!r}") from exc
    if not 1 <= level <= 19:
        raise EvidenceIOError(f"VLAROBOT_EVIDENCE_ZSTD_LEVEL must be 1..19, got {level}")
    return level


def configured_min_free_bytes() -> int:
    raw = os.environ.get("VLAROBOT_EVIDENCE_MIN_FREE_GIB", "20")
    try:
        gib = float(raw)
    except ValueError as exc:
        raise EvidenceIOError(f"invalid VLAROBOT_EVIDENCE_MIN_FREE_GIB={raw!r}") from exc
    if gib < 0:
        raise EvidenceIOError("VLAROBOT_EVIDENCE_MIN_FREE_GIB must be >= 0")
    return int(gib * 1024**3)


def configured_compress() -> bool:
    # Production default is opt-in until explicit activation approval.
    return os.environ.get("VLAROBOT_EVIDENCE_COMPRESS", "0") != "0"


class EvidenceIOError(ValueError):
    """Corrupt, unsupported, or incomplete evidence payload."""


class EvidenceStorageError(RuntimeError):
    """Filesystem/storage safeguard failure."""


_libzstd = None


def _lib():
    global _libzstd
    if _libzstd is not None:
        return _libzstd
    name = ctypes.util.find_library("zstd") or "libzstd.so.1"
    lib = ctypes.CDLL(name)
    lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.ZSTD_compress.restype = ctypes.c_size_t
    lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
    lib.ZSTD_getErrorName.restype = ctypes.c_char_p
    # optional CCtx API for explicit checksum
    try:
        lib.ZSTD_createCCtx.argtypes = []
        lib.ZSTD_createCCtx.restype = ctypes.c_void_p
        lib.ZSTD_freeCCtx.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeCCtx.restype = ctypes.c_size_t
        lib.ZSTD_CCtx_setParameter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.ZSTD_CCtx_setParameter.restype = ctypes.c_size_t
        lib.ZSTD_compress2.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        lib.ZSTD_compress2.restype = ctypes.c_size_t
        lib._has_cctx = True
    except Exception:
        lib._has_cctx = False
    _libzstd = lib
    return lib


def _zstd_error(code: int) -> str:
    lib = _lib()
    name = lib.ZSTD_getErrorName(ctypes.c_size_t(code))
    return name.decode("utf-8", errors="replace") if name else "unknown"


ZSTD_c_compressionLevel = 100
ZSTD_c_checksumFlag = 201


def zstd_compress(raw: bytes, level: int = ZSTD_LEVEL) -> bytes:
    lib = _lib()
    if not isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw)
    bound = lib.ZSTD_compressBound(len(raw))
    dst = ctypes.create_string_buffer(bound)
    if getattr(lib, "_has_cctx", False):
        cctx = lib.ZSTD_createCCtx()
        if not cctx:
            raise EvidenceIOError("zstd createCCtx failed")
        try:
            for param, val in ((ZSTD_c_compressionLevel, int(level)), (ZSTD_c_checksumFlag, 1)):
                r = lib.ZSTD_CCtx_setParameter(cctx, param, val)
                if lib.ZSTD_isError(r):
                    raise EvidenceIOError(f"zstd setParameter failed: {_zstd_error(r)}")
            n = lib.ZSTD_compress2(cctx, dst, bound, raw, len(raw))
        finally:
            lib.ZSTD_freeCCtx(cctx)
    else:
        n = lib.ZSTD_compress(dst, bound, raw, len(raw), int(level))
    if lib.ZSTD_isError(n):
        raise EvidenceIOError(f"zstd compress failed: {_zstd_error(n)}")
    return dst.raw[:n]


def zstd_decompress(comp: bytes) -> bytes:
    lib = _lib()
    if not isinstance(comp, (bytes, bytearray)):
        comp = bytes(comp)
    size = lib.ZSTD_getFrameContentSize(comp, len(comp))
    # ZSTD_CONTENTSIZE_UNKNOWN = -1ULL, ZSTD_CONTENTSIZE_ERROR = -2ULL
    if size >= 0xFFFFFFFFFFFFFFFE:
        raise EvidenceIOError("zstd frame has unknown/error content size")
    dst = ctypes.create_string_buffer(size)
    n = lib.ZSTD_decompress(dst, size, comp, len(comp))
    if lib.ZSTD_isError(n):
        raise EvidenceIOError(f"zstd decompress failed: {_zstd_error(n)}")
    if n != size:
        raise EvidenceIOError(f"zstd decompressed size mismatch: {n} != {size}")
    return dst.raw[:n]


def is_compressed_evidence(raw: bytes) -> bool:
    return len(raw) >= HEADER_LEN and raw[:4] == MAGIC and raw[4] == VERSION


def pack_evidence(raw_msgpack: bytes, *, compress: bool = True, level: int = ZSTD_LEVEL) -> bytes:
    if not compress:
        return raw_msgpack
    return HEADER + zstd_compress(raw_msgpack, level=level)


def unpack_evidence(raw: bytes) -> bytes:
    """Return original serialized evidence bytes. Accepts legacy uncompressed msgpack."""
    if not raw:
        raise EvidenceIOError("empty evidence payload")
    if raw[:4] == MAGIC:
        if len(raw) < HEADER_LEN:
            raise EvidenceIOError("truncated evidence header")
        ver = raw[4]
        if ver != VERSION:
            raise EvidenceIOError(f"unsupported evidence container version: {ver}")
        payload = zstd_decompress(raw[HEADER_LEN:])
        if not payload:
            raise EvidenceIOError("decompressed evidence is empty")
        return payload
    # Legacy uncompressed evidence (msgpack) - pass through.
    return raw


def evidence_sha256(raw_file_bytes: bytes) -> str:
    """SHA-256 of the logical original serialized evidence, regardless of container."""
    return hashlib.sha256(unpack_evidence(raw_file_bytes)).hexdigest()


def sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_free_space(path: Path, min_free_bytes: int = MIN_FREE_BYTES_DEFAULT) -> None:
    target = path if path.exists() else path.parent
    usage = os.statvfs(target)
    free = usage.f_bavail * usage.f_frsize
    if free < min_free_bytes:
        raise EvidenceStorageError(
            f"insufficient free space at {target}: {free} bytes < required {min_free_bytes}"
        )


def free_space_bytes(path: Path) -> int:
    target = path if path.exists() else path.parent
    usage = os.statvfs(target)
    return usage.f_bavail * usage.f_frsize


def storage_preflight(path: Path, *, min_free_bytes: int | None = None, warn_below_gib: float = 40.0) -> dict[str, Any]:
    """Early warning/check before campaign launch. Raises if below reserve."""
    reserve = configured_min_free_bytes() if min_free_bytes is None else min_free_bytes
    free = free_space_bytes(path)
    warn_below = int(warn_below_gib * 1024**3)
    status = "ok"
    if free < reserve:
        status = "insufficient"
    elif free < warn_below:
        status = "low"
    report = {"status": status, "free_bytes": free, "reserve_bytes": reserve, "path": str(path)}
    if status == "insufficient":
        raise EvidenceStorageError(
            f"insufficient free space at {path}: {free} bytes < reserve {reserve}"
        )
    return report


def write_evidence_bytes(
    path: Path,
    raw_msgpack: bytes,
    *,
    compress: bool | None = None,
    level: int | None = None,
    min_free_bytes: int | None = None,
    sync: bool = True,
) -> str:
    """Atomically write evidence; returns SHA-256 of original serialized evidence."""
    do_compress = configured_compress() if compress is None else compress
    zstd_level = configured_zstd_level() if level is None else level
    reserve = configured_min_free_bytes() if min_free_bytes is None else min_free_bytes
    out = pack_evidence(raw_msgpack, compress=do_compress, level=zstd_level)
    if reserve > 0:
        # Reserve + temp file + final file + small overhead.
        needed = reserve + (2 * len(out)) + (1024 * 1024)
        check_free_space(path, needed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    try:
        with tmp.open("xb") as stream:
            stream.write(out)
            stream.flush()
            if sync:
                os.fsync(stream.fileno())
        os.replace(tmp, path)
        if sync:
            sync_dir(path.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    # Corruption detection: read back and verify logical content
    back = path.read_bytes()
    restored = unpack_evidence(back)
    if restored != raw_msgpack:
        raise EvidenceIOError(f"evidence readback mismatch after write: {path}")
    return hashlib.sha256(raw_msgpack).hexdigest()


def read_evidence_bytes(path: Path) -> bytes:
    """Read and decompress evidence file; returns original serialized bytes."""
    return unpack_evidence(path.read_bytes())


def decode_evidence_message(raw: bytes) -> dict[str, Any]:
    """Decode evidence file bytes: accepts legacy msgpack or VLAE compressed container."""
    from vlarobot.core.wire import decode_message

    return decode_message(unpack_evidence(raw))


def read_evidence_message(path: Path) -> dict[str, Any]:
    return decode_evidence_message(path.read_bytes())

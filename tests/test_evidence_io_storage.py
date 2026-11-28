import hashlib
from pathlib import Path

import pytest

from vlarobot.core.evidence_io import (
    EvidenceIOError,
    EvidenceStorageError,
    decode_evidence_message,
    evidence_sha256,
    is_compressed_evidence,
    pack_evidence,
    read_evidence_bytes,
    unpack_evidence,
    write_evidence_bytes,
)
from vlarobot.core.wire import decode_message, encode_message, make_message


def _sample():
    return encode_message(make_message("x", 1, {"n": 1, "s": "ok"}))


def test_compression_on_off_roundtrip(tmp_path, monkeypatch):
    raw = _sample()
    monkeypatch.setenv("VLAROBOT_EVIDENCE_MIN_FREE_GIB", "0")
    p1 = tmp_path / "on.msgpack"
    p2 = tmp_path / "off.msgpack"
    write_evidence_bytes(p1, raw, compress=True, min_free_bytes=0)
    write_evidence_bytes(p2, raw, compress=False, min_free_bytes=0)
    assert is_compressed_evidence(p1.read_bytes())
    assert not is_compressed_evidence(p2.read_bytes())
    assert read_evidence_bytes(p1) == raw
    assert read_evidence_bytes(p2) == raw
    assert decode_evidence_message(p1.read_bytes()) == decode_message(raw)


def test_legacy_and_mixed(tmp_path, monkeypatch):
    monkeypatch.setenv("VLAROBOT_EVIDENCE_MIN_FREE_GIB", "0")
    raw1 = _sample()
    raw2 = encode_message(make_message("y", 2, {"k": "v"}))
    legacy = tmp_path / "legacy.msgpack"
    comp = tmp_path / "comp.msgpack"
    legacy.write_bytes(raw1)
    write_evidence_bytes(comp, raw2, compress=True, min_free_bytes=0)
    assert decode_evidence_message(legacy.read_bytes()) == decode_message(raw1)
    assert decode_evidence_message(comp.read_bytes()) == decode_message(raw2)


def test_hash_semantics(tmp_path, monkeypatch):
    monkeypatch.setenv("VLAROBOT_EVIDENCE_MIN_FREE_GIB", "0")
    raw = _sample()
    p = tmp_path / "e.msgpack"
    sha = write_evidence_bytes(p, raw, compress=True, min_free_bytes=0)
    on_disk = p.read_bytes()
    assert sha == hashlib.sha256(raw).hexdigest()
    assert evidence_sha256(on_disk) == sha
    assert hashlib.sha256(on_disk).hexdigest() != sha  # stored-file hash differs


def test_corrupt_truncated_unsupported(tmp_path):
    raw = _sample()
    packed = pack_evidence(raw, compress=True, level=3)
    with pytest.raises(Exception):
        unpack_evidence(packed[:10])
    with pytest.raises(Exception):
        unpack_evidence(packed[:-5])
    bad_ver = b"VLAE" + b"\x02\x00\x00\x00" + packed[8:]
    with pytest.raises(EvidenceIOError):
        unpack_evidence(bad_ver)
    # corruption inside compressed payload should be detected
    bad = bytearray(packed)
    bad[-2] ^= 1
    with pytest.raises(Exception):
        unpack_evidence(bytes(bad))


def test_free_space_reserve_and_upcoming_write(tmp_path, monkeypatch):
    raw = _sample()
    monkeypatch.setenv("VLAROBOT_EVIDENCE_MIN_FREE_GIB", "0")
    # reserve enforcement
    with pytest.raises(EvidenceStorageError):
        write_evidence_bytes(tmp_path / "x.msgpack", raw, compress=False, min_free_bytes=10**18)
    # upcoming write allocation: reserve + 2*out + 1MiB enforced
    with pytest.raises(EvidenceStorageError):
        write_evidence_bytes(tmp_path / "z.msgpack", raw, compress=False, min_free_bytes=10**15)


def test_production_defaults(monkeypatch):
    monkeypatch.delenv("VLAROBOT_EVIDENCE_COMPRESS", raising=False)
    monkeypatch.delenv("VLAROBOT_EVIDENCE_MIN_FREE_GIB", raising=False)
    from vlarobot.core.evidence_io import configured_compress, configured_min_free_bytes

    assert configured_compress() is False
    assert configured_min_free_bytes() == 20 * 1024**3

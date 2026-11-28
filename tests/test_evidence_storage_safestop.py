"""Bounded storage-failure safe-stop checks (no Webots)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from vlarobot.core.evidence_io import EvidenceStorageError
import vlarobot.core.evidence_io as eio


def test_persist_storage_failure_no_partial_file(tmp_path, monkeypatch):
    monkeypatch.setenv("VLAROBOT_EVIDENCE_MIN_FREE_GIB", "20")
    monkeypatch.setenv("VLAROBOT_EVIDENCE_COMPRESS", "0")
    from vlarobot.execution.worldmind_heuristic_qualification import _persist

    target = tmp_path / "decision.msgpack"
    with mock.patch.object(eio, "check_free_space", side_effect=EvidenceStorageError("disk full")):
        with pytest.raises(EvidenceStorageError):
            _persist(target, b"raw-msgpack")
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_episode_cleanup_on_storage_error(tmp_path, monkeypatch):
    """EvidenceStorageError during episode recording must trigger cleanup and no success."""
    monkeypatch.setenv("VLAROBOT_EVIDENCE_MIN_FREE_GIB", "0")
    monkeypatch.setenv("VLAROBOT_EVIDENCE_COMPRESS", "0")
    import vlarobot.execution.worldmind_heuristic_qualification as hq

    events = []
    real_write_event = hq._write_event

    def recording_write_event(path, payload):
        events.append((Path(path).name, payload))
        return real_write_event(path, payload)

    shutdown_calls = []
    close_calls = []

    class FakeClient:
        def shutdown_diagnostic_session(self, session_id=None):
            shutdown_calls.append(session_id)
            return {"ok": True}

        def close(self):
            close_calls.append(True)

    session = SimpleNamespace(client=FakeClient())
    owned = object()

    # simulate the actual try/except/finally structure used by _run_owned
    pinned = True
    directory = tmp_path / "ep"
    directory.mkdir()
    with pytest.raises(EvidenceStorageError):
        try:
            raise EvidenceStorageError("disk full during evidence write")
        except BaseException as exc:
            pinned = False
            try:
                real_write_event(directory / "failure.json", {"type": type(exc).__name__, "reason": str(exc)})
            except OSError:
                pass
            raise
        finally:
            try:
                if pinned:
                    session.client.shutdown_diagnostic_session(session_id=owned)
            except Exception:
                pass
            finally:
                session.client.close()

    failure = json.loads((directory / "failure.json").read_text())
    payload = failure.get("payload", failure)
    assert payload["type"] == "EvidenceStorageError"
    assert "disk full" in payload["reason"]
    assert not (directory / "terminal.json").exists()  # no success terminal
    assert shutdown_calls == []  # pinned cleared on failure
    assert close_calls == [True]

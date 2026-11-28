# Storage Evidence Persistence — Controlled Opt-In Acceptance

Date: 2026-11-28 (week3 `work/v3-waypoint-vla`)
Status: **Accepted for controlled opt-in use. CLOSED.** Production-default activation **not** approved.

## Scope
Preventive storage engineering only. Historical archival Phase 5 remains CLOSED. No main VLA scientific development, no V3 policy/model/risk changes, no holdout/admission/frozen-definition changes.

## Implementation (storage-only)
- `src/vlarobot/core/evidence_io.py`: VLAE v1 container (`VLAE`+ver+reserved, 8B header) + zstd compressed original msgpack bytes; libzstd ctypes; explicit `ZSTD_c_checksumFlag=201`; atomic tmp+replace, flush/fsync/dirsync, readback logical verify; logical SHA; reserve+upcoming-write+temp allocation check; configurable env.
- `src/vlarobot/core/wire.py`: pure msgpack transport decode (VLAE hook removed).
- `src/vlarobot/execution/worldmind_heuristic_qualification.py`: `_persist` uses `write_evidence_bytes`; evidence integrity checks use logical `evidence_sha256`.
- `src/vlarobot/execution/worldmind_nov24_campaign.py`: storage preflight; evidence_io decode.
- `src/vlarobot/eval/worldmind_offline_evidence.py`: evidence_io decode with canonical logical check.
- `tools/render_worldmind_report.py`, `tools/render_worldmind_demo.py`: evidence_io decode.
- Tests: `tests/test_evidence_io_storage.py`, `tests/test_evidence_storage_safestop.py`, `tests/conftest.py` (test-env defaults for reserve/compress).

## Physical measurement (Btrfs zstd:1, same fs, bounded 20 files: 10 post-tick + 10 decision)
Uncompressed (original serialized msgpack, normal writes, synced):
- 20 files, 161 regular extents
- Physical disk usage: ~11 MiB (compsize, rounded)
- Uncompressed size: ~20 MiB
- Btrfs compression ratio: 55%

Application-level VLAE Zstd:3 evidence:
- 20 files, 20 regular extents
- Physical disk usage: ~7.6 MiB (compsize, rounded)
- No additional Btrfs compression applied

Results:
- ~30.9% incremental physical storage savings relative to existing Btrfs compression.
- 62.39% logical storage reduction (container/logical: 7,985,343 / 21,229,247 bytes).
- All 20 payloads restored byte-identically.
- compsize values rounded; small 20-file sample.

## End-to-end persistence overhead (Btrfs, 20 post-tick ~925KB avg, fsync+dirsync+readback)
| Path | write median ms | write p95 ms | read median ms | read p95 ms |
|---|---:|---:|---:|---:|
| Legacy uncompressed | 10.02 | 12.90 | 0.20 | 0.47 |
| Compressed VLAE zstd3 | 19.13 | 24.54 | 2.21 | 2.63 |

Additional median persistence latency: 9.11 ms (bounded sample).

## Validation
- Focused regression: 34 passed, 4 warnings (`test_core_wire`, `test_evidence_io_storage`, `test_evidence_storage_safestop`, `test_worldmind_offline_evidence`).
- Prior full non-Webots run: 1090 passed, 1 failed, 3 skipped; sole failure unrelated `tests/test_drive_handoff_notebook.py::test_v7_current_session_cells_and_helper_manifest` (`tools/recovery/restore_gate.py` hash drift, outside storage scope). Full suite not rerun after final focused corrections.
- Corruption/truncated/unsupported-version rejected; zstd checksum explicitly enabled and verified.
- Legacy/mixed/compressed read compatibility verified. Logical SHA preserved; stored-file hash differs for compressed containers.

## Approved controlled opt-in configuration
Default remains unchanged:
```bash
VLAROBOT_EVIDENCE_COMPRESS=0
```
Approved for explicitly controlled new campaigns only:
```bash
VLAROBOT_EVIDENCE_COMPRESS=1
VLAROBOT_EVIDENCE_ZSTD_LEVEL=3
VLAROBOT_EVIDENCE_MIN_FREE_GIB=20
```

## Remaining limitations
- Episode-level safe-stop verification is structural/bounded, not full fault-injection through the actual episode loop.
- Full regression suite not rerun after final focused corrections.
- Unrelated drive-handoff hash mismatch remains outside storage scope.
- Independent archival backup remains unconfirmed.
- Campaign-wide runtime overhead remains unmeasured.
- Per-file compression gives smaller incremental physical savings on Btrfs zstd:1 than logical ratio suggests.

## Rollback
Set `VLAROBOT_EVIDENCE_COMPRESS=0` to stop compressed writes. Keep readers for existing compressed evidence; do not remove compressed-evidence readers while compressed artifacts may exist.

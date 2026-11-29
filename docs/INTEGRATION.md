# Final integration manifest

## Selection and provenance

| Source or milestone | Disposition |
|---|---|
| `main` at `e9bbb26` | Historical base and intended merge target. No direct updates. |
| PR #2 and frozen V1 `b2d67b0` | Integration base. Existing remote PR #2 heads from `pr/worldmind-consolidated` to `main`. The final branch advances its head by fast-forward. PR #1 tracks foundation history and is left alone. |
| `work/v1-integration-fixes` | Cherry-picked `dd52884`, `efb5cc0`, `f843c46` as `7dcd85b`, `0172cb5`, `c725f95`. Includes telemetry/metric guards and typing for shared campaign and geometry adapters. The pipeline portion of the typing series was restored to V1 bytes after the historical source-hash test detected a conflict. The complete original series remains on its remote branch. V1 exact evaluation remains on the archive tag. |
| `work/vla-recovery`, V2 tag | The later learned runtime and recovered diagnostic remain available by reference. This avoids overriding the evaluated V1 executor. |
| `work/v3-waypoint-vla`, V3 tag | The final waypoint policy and compact models stay at `33962ad`. Local-only storage commit `6157c49` is now published as `worldmind-evidence-io-v1`. Its opt-in persistence does not change defaults in integration. |
| `work/v4-skill-vla` | Frozen admission `bbb3b61` and final development `af17309` remain separately tagged. Skill runtime, outcome fitting and vision remain at their original revisions. Copied the admission and final-recovery documentation into integration. |
| `docs/final-submission` at `f90b962` | Checked in its exact submission directory and external backup runbook. Historical artifact links into `runs/` resolve only after restoration from the correct version. |
| `pr/worldmind-consolidated` local name at `aea2a87` before integration | Detached remediation worktree ancestry, distinct from the remote PR head. Its CI/recovery work is preserved locally and where already present in the evaluated ancestry. The active CI file is inherited from the actual remote V1 head. |
| Foundation, staging, analytic follow-up, executor parity and old checkpoints | Existing branches/worktrees retained. The archive tags, remote branches and Git bundle preserve historical revisions without folding parallel experiments into the current runtime. |

The frozen V1 manifest pinned `configs/report/definitions.approved.json`, which
was missing from Git. The integration tree restores the original 5,516-byte
local file, byte-for-byte with the expected SHA-256
`457617762e8952796cd1f2fcfb0f3cf649735c727e91f7f1f179a103750dde14`.
Use this pinned copy when restoring the archived V1 worktree. The frozen tag
and its configuration manifest are unchanged.

## Source machine inventory

The shared repository had 15 local branch heads before adding the integration branch including the main, foundation, checkpoint/regression, archive, integration-fix, recovery, staging, parity, V3, V4 and submission lines. Remote refs independently anchored main, V1 archive/PR, integration fixes, recovery, V3/V4 and submission. No stash was reported. The owner’s primary, analytic, original M1 and Week3 worktrees had dirty files. The primary tree includes untracked earlier runtime and training work. The analytic tree has untracked PR preparation documents. The detached M1 tree has simulator/controller edits. Week3 includes local runtime and report/archive helpers. Those snapshots were left intact and require the source-machine external copy. They have no verified status as evaluated inputs. The V4 and pinned V4 worktrees were clean.

Detached persistent M1, remediation and V4 replay worktrees are preserved by the backup runbook. Older temporary detached worktree entries were listed as prunable. Keep their object IDs in the backup bundle where available. `git worktree list --porcelain`, `git for-each-ref`, the byte-verified worktree copies and the destination bundle are the canonical complete inventory. The main checkout was never used for integration writes.

Gitignored pieces include raw runs, model exports, local environments and large data and feature caches. Git tracks small documentation and evidence artifacts, the archived demo and simulator resources. The largest active tracked file observed was the 2.2 MB execution montage. See [artifacts](ARTIFACTS.md) and [backup procedure](EXTERNAL_BACKUP.md).

## Verification

- `uv sync --locked --extra sim --extra dev` installed the lock. `uv run ruff check .` and `uv run ruff format --check .` passed.
- `uv run ty check src` reported 66 diagnostics after the historical fix series and restoration of the byte-pinned pipeline. Frozen V1 source under the same toolchain reported 101. Remaining findings include IKPy array annotations, fixed-shape geometry tuples, optional assessment values and historic execution adapters. CI is unchanged and type-check is still blocking.
- Local history-pointer check and safe-CI selection check passed. The latter verifies 38 exact node IDs, and all 38 tests passed with existing marker-registration warnings. Original comparison test passed. A focused active production, FakeBackend, report-contract and finger-admission set passed 37 tests after restoring the pipeline source. The V4 archive passed all 21 focused skill-selection, progress, proxy and demonstration tests using archived configs and worlds. Active CLI discovery, historical campaign help, and V4 admission help from the exact archived source and config were checked without Webots.
- Rechecked the historical source-hash test after restoration. Source checks passed and the remaining failure was an absent archived campaign tree. Geometry-reconciliation tests also require missing pinned run files in a fresh clone. No pinned expected hashes or tests were changed.
- The V1 frozen execution manifest and all nine configuration pins matched. V4 model, plan, summary, archived calibration and four module hashes matched. All 24 V4 episode summaries are present. The onboarding links and both figure/submission checksum sets were checked.
- An independent agent using documentation only located the evaluated and experimental revisions, restore paths, launch boundaries and first extension task. Its feedback prompted the architecture status banner and direct final-development link.
- Original Phase I PDF, portable step-020000 ZIP, V2 export manifest and recovered model bytes matched their existing SHA-256 checksums. Local verification covered the named files, not a complete external backup.
- `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run pytest -m "not webots"` reached 758 passed, 13 failed and 5 skipped before interruption in the historical Packet B geometry tests. A separate run of the test modules lexically after `test_worldmind_packet_b_scope.py`, using the same marker, produced 289 passed and 14 failed. No module was counted twice. Packet B completion remains unverified. Failures comprised the notebook-helper digest and missing pinned run trees or diagnostics. The archival geometry test attempted a read-only calculation on the existing canonical VALIDATION fixture. No simulator or campaign was launched.
- GitHub Actions on initial integration commit `a6fb29c` passed lock install, lint and format, then failed at the type-check gate on [Ubuntu](https://github.com/sridevkp/VLA-Project/actions/runs/46255256186/job/141322306429) and [Windows](https://github.com/sridevkp/VLA-Project/actions/runs/46255256186/job/141322306285). The workflow therefore skipped its downstream CI test steps. The follow-up changes are documentation only.
- No training, live manipulation, new evaluation, TEST or sealed holdout work was performed. Repository results are previously published aggregate evidence. Webots runtime was not exercised for integration.

# WorldMind agent onboarding

WorldMind investigates forecast-based candidate ranking and risk-aware execution for Webots TIAGo manipulation. Development is closed. The integration tree is based on V1 and includes archive pointers for V2–V4. The authoritative proposal is the original Phase I PDF identified in [ARTIFACTS](docs/ARTIFACTS.md).

## Reading order

1. [Architecture plan](docs/ARCHITECTURE.md), the architectural constraints and interface source of truth.
2. [Start here](docs/START_HERE.md), [implemented system](docs/IMPLEMENTED_SYSTEM.md) and [experiment registry](docs/EXPERIMENTS.md).
3. [Integration inventory](docs/INTEGRATION.md), [artifact registry](docs/ARTIFACTS.md), [continuation roadmap](docs/CONTINUATION.md) and relevant [ADRs](docs/DECISIONS.md).

## Working rules

- Begin with a brief task card identifying goal, files and acceptance check. Use a small reviewable change, report actual verification and update the relevant decision or setup documents. Stop on architectural conflicts.
- Python 3.11.18, pinned uv lock, Linux and Windows design. Use pathlib, UTF-8, subprocess argument lists, explicit seeds and portable process spawning. Write typed public functions. Keep simulator/ROS imports inside backends and cross-module dependencies on core interfaces. Update the architecture and ADRs for public core schema or wire changes.
- Runtime map: `cli.py` entry points, `core/` types and wire, `backends/` simulation and IK, `execution/` commands and safety, `world_model/` forecasts, `planning/` candidates, `risk/` veto/rank, `eval/` verification and evidence, `vla/` inference/training. Historical V3 and V4 module paths are in the implemented-system document.
- Default units are metres, radians and seconds. Explicitly label world versus robot-base frames and transform at the correct observation timestamp. Use registered URDF and calibration for the named revision. Identity camera extrinsics are an unvalidated placeholder. Use ground truth only in declared oracle mode, diagnostics or metrics.
- Never dispatch unvalidated actions. Predictive geometry checks and independent command-time safety are authoritative. Reaudit changed trajectories. Preserve fail-closed coverage contracts. A tool proxy does not certify an arm sweep. Keep independent placement, grasp evidence, HOME and termination requirements. Use numeric evidence in rationales.
- Fetch tags, use a dedicated worktree and fresh output directory. Keep frozen refs, pinned manifests, thresholds, safety profiles and failed runs intact. Historical replay can vary with simulator and execution state. Avoid accidental file writes into restored evidence.
- TRAIN experiments require approval during the freeze. VALIDATION, TEST and sealed holdout require explicit permission and a frozen protocol. Do not use protected outcomes as development feedback. Also require permission for scientific changes, live manipulation beyond approved demos, sensitive artifact publication, merging or rewriting history.
- Restore artifacts using documented relative destinations. Keep raw runs and large/private files outside Git. Preserve logical SHA-256 separately from stored-file hashes. At the archive with VLAE support, use `vlarobot.core.evidence_io` for compatible reads. Do not globally enable compression.
- Prior recurring problems include endpoint-vs-waypoint feasibility disagreements, base motion during contact, unstable grasps and post-release displacement, repeated low-value skills and poor lateral localization. Read the failure analysis before proposing extensions. Work package A in the roadmap comes first.

## Checks

```text
uv sync --locked --extra sim --extra dev
uv run ruff check .
uv run ruff format --check .
uv run ty check src
uv run pytest -m "not webots"
```

CI runs a protected `safe_ci` subset on Linux and Windows. See [integration verification](docs/INTEGRATION.md) for commands and known failures. Webots R2025a requires assets, a simulator/controller process with an appropriate port, and the brain-side lifecycle documented in [SETUP](docs/SETUP.md). Use `--help` before invoking an entry point. Playback is the supported first demonstration. Keep a fresh path for all authorized output, and document unverified behavior.

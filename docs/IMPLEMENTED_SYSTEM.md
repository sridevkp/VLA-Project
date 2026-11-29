# Implemented system and code map

[Architecture plan](ARCHITECTURE.md) preserves the original engineering plan. [Phase I conformance](REPORT_CONFORMANCE.md) distinguishes the proposal from the evaluated implementation. [Mathematics](MATH.md) records the frozen V1 horizons, dynamics, objective, thresholds and paired statistics.

```mermaid
flowchart LR
    W["Webots supervisor and devices"] -->|"ZeroMQ / MessagePack observation and state"| B["Brain: state, proposals, forecasts, veto and rank"]
    B -->|"Validated command and step request"| W
    B -. "Experimental inference requests" .-> M["Separate model server"]
    W --> E["Evidence and independent outcome verification"]
    B --> E
```

Webots owns simulation time. The brain issues explicit bounded steps after commands and reads fresh observations at decision boundaries. Seeds and scene definitions identify the reset. Repeated runs can diverge due to measured initial state and changes during contact. The separate model server loads a checkpoint in its own environment. V1’s evaluated path uses scripted proposals, so that server is optional for the reference path.

| Responsibility | Active source and interfaces |
|---|---|
| Transport and contract | [Core interfaces](../src/vlarobot/core/interfaces.py), [types](../src/vlarobot/core/types.py), [wire](../src/vlarobot/core/wire.py). Webots owns device ingestion, base/world poses and the simulator clock. |
| Backend and registration | [Webots backend](../src/vlarobot/backends/webots/backend.py), [IK](../src/vlarobot/backends/webots/kinematics.py), [URDF registration](../src/vlarobot/backends/webots/urdf_registration.py). Transform world observations through the current measured base transform. Recheck placement windows in their declared frame. |
| Candidate generation and execution | [Candidate draws](../src/vlarobot/planning/candidates.py), [scripted chunk source](../src/vlarobot/execution/scripted_chunk_adapter.py), [stateful chunk executor](../src/vlarobot/execution/worldmind_stateful_chunk.py). Waypoint holds close the loop on observations. |
| Prediction, ranking and hard veto | [AnalyticSurrogate](../src/vlarobot/world_model/rollout.py), [phase-specific scoring](../src/vlarobot/execution/worldmind_stateful_proxy.py), [RiskGate](../src/vlarobot/risk/gate.py), [SafetyMonitor](../src/vlarobot/execution/safety_monitor.py). Predictive feasibility is scoped. Command-time checks remain independent. |
| Learning and inference | [VLA package](../src/vlarobot/vla), [VLA episode](../src/vlarobot/execution/vla_episode.py), [CLI](../src/vlarobot/cli.py). Training, checkpoint export, adapter and transport are available. The pretrained policy failed qualification. |
| Scientific evidence | [Scenarios](../src/vlarobot/eval/scenarios.py), [recorder](../src/vlarobot/eval/recorder.py), [report contract](../src/vlarobot/eval/report_contract.py), [verification tools](../tools). The frozen manifest identifies settings and checked hashes. |

## Historical learned runtimes

- V2 at `worldmind-v2-negative` retains the decoder, endpoint mapping, IK continuity and warm-start recovery path.
- V3 at `worldmind-v3-negative` adds `src/vlarobot/v3/`. `features.py` extracts frozen DINOv2 features, `localization.py` fits CAN localization, `object_policy.py` and `hierarchical.py` fit offline variants, and `closed_loop.py` runs the diagnostic.
- V4 at `worldmind-v4-train-admission` adds `src/vlarobot/execution/skills.py`, `skill_proxy.py`, `skill_selection.py` and `skill_live.py`. Candidates have physically grounded eligibility and command paths, forecasts supply candidate-specific context, and the selected skill executes with command-time checks. `skill_collection.py` and `skill_empirical.py` collect and fit empirical outcomes. `skill_vision.py` supports the localization comparison in the development history.

V4 tracks current grasp evidence using measured finger-midpoint attachment in registered tool axes. Clearance recovery requires an observed valid grasp and audit of the intended path. Candidate scoring does not confer safety permission. Independent verification tests final placement distance, height, tilt, HOME and terminal state. See [V4 frozen plan and failure record](V4_TRAIN_ADMISSION_REVIEW.md). The strict full-arm contract fails closed without appropriate evidence. The evaluated proxy declares more limited coverage.

For changes to planning, alter candidate or objective code behind the relevant interface and verify on inert fixtures before owner-approved live work. When investigating contact, compare the planned and executed path plus timestamps, registration identity, base pose and object motion. Keep policy changes separate from executor changes.

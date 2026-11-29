# WorldMind

WorldMind studies whether short-horizon forecasts can expose execution risks before a simulated TIAGo robot commits to a tabletop pick-and-place action, and what those checks cost. Phase I proposed a pretrained vision-language-action policy consuming observations, instructions and predicted future state. The evaluated V1 instead uses a scripted candidate source, analytic forecasts, risk gating and independent command checks. Pretrained, visually grounded VLA integration remains incomplete.

| Version | Supported role | Preserved result |
|---|---|---|
| [V1](https://github.com/sridevkp/VLA-Project/tree/worldmind-v1-evaluated) | Stable evaluated reference. Use its exact tag for reproduction. | Independent TEST, 24/30 scripted baseline, 23/30 each for heuristic, predictive ranking and predictive ranking with veto. No demonstrated completion or collision-reduction advantage. [Results](docs/RESULTS.md) |
| [V2](https://github.com/sridevkp/VLA-Project/tree/worldmind-v2-negative) | Archived SmolVLA recovery | TRAIN diagnostic 0/3, no verified grasp. |
| [V3](https://github.com/sridevkp/VLA-Project/tree/worldmind-v3-negative) | Archived visual localization and learned waypoint policies | Final TRAIN recovery stalled before approach and grasp. |
| [V4](https://github.com/sridevkp/VLA-Project/tree/worldmind-v4-train-admission) | Experimental oracle-assisted learned skill selector | TRAIN 7/24 verified, 9/24 placed, failed 10/24 admission. Wilson 95% interval 14.9–49.2%. Clear 4/9, cluttered 3/9, reach-limited 0/6. [Admission record](docs/V4_TRAIN_ADMISSION_REVIEW.md). [Separate final development archive](https://github.com/sridevkp/VLA-Project/tree/worldmind-v4-final-development). |

V4 uses privileged CAN pose, obstacle poses and base transform. HOME scoring and clearance eligibility are rule-based. Forecasts influenced choices without an established performance benefit. Learned localization produced no measurable lift. Language dependence was unmeasured. Safety coverage is limited to the declared geometric scope. [Proposal conformance](docs/REPORT_CONFORMANCE.md) · [Final report](docs/final-submission/REPORT.md)

## Quick start

With Python 3.11.18 and [uv](https://docs.astral.sh/uv/) installed, run from the repository root:

```text
uv sync --locked --extra sim --extra dev
uv run python -m vlarobot.cli --help
uv run pytest -q tests/test_core_wire.py tests/test_eval_settings.py -m safe_ci
```

For an offline demonstration, play the [archived V1 recording](docs/figures/demo-arm5-equal.mp4) and use the [recording guide](docs/DEMONSTRATION.md). The recording is a selected development episode using the profile later frozen. The [separate V4 walkthrough](docs/final-submission/V4-DEMO.md) is oracle-assisted archived telemetry without continuous RGB.

The active tree provides V1 software and training infrastructure. The historical V2–V4 runtime paths are available at the tags above. Webots R2025a, checkpoint exports and most raw evidence are external. Worktree paths in historical records are provenance only. Development is frozen and additional runtime experiments require owner approval.

## Next steps

[Start here](docs/START_HERE.md) · [Agent instructions](AGENTS.md) · [Implemented architecture](docs/IMPLEMENTED_SYSTEM.md) · [Mathematics](docs/MATH.md) · [Project history](docs/PROJECT_HISTORY.md) · [Experiments](docs/EXPERIMENTS.md) · [Artifacts](docs/ARTIFACTS.md) · [Limitations and extension roadmap](docs/CONTINUATION.md) · [Integration manifest](docs/INTEGRATION.md) · [Submission handover](docs/final-submission/HANDOVER.md)

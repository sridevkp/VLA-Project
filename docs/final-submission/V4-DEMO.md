# V4 recorded telemetry walkthrough

Selected successful TRAIN episode, train-clear-i00-s0, seed 0, at the frozen admission revision. This walkthrough shows recorded decisions and simulator measurements from an oracle-assisted run. The archive supplies no continuous RGB recording.

| Decision | Selected skill | Feasible skill count | Measured CAN rise at decision boundary (mm) |
|---:|---|---:|---:|
| [0](../../runs/v4/finger-frame-train-admission/episode-00/decision-00.json) | OPEN | 2 | 0.0 |
| [1](../../runs/v4/finger-frame-train-admission/episode-00/decision-01.json) | PREGRASP | 2 | 0.0 |
| [2](../../runs/v4/finger-frame-train-admission/episode-00/decision-02.json) | RETREAT | 3 | 0.0 |
| [3](../../runs/v4/finger-frame-train-admission/episode-00/decision-03.json) | PREGRASP | 2 | 0.0 |
| [4](../../runs/v4/finger-frame-train-admission/episode-00/decision-04.json) | DESCEND | 3 | 0.0 |
| [5](../../runs/v4/finger-frame-train-admission/episode-00/decision-05.json) | CLOSE | 1 | 0.0 |
| [6](../../runs/v4/finger-frame-train-admission/episode-00/decision-06.json) | LIFT | 3 | 1.1 |
| [7](../../runs/v4/finger-frame-train-admission/episode-00/decision-07.json) | CLEARANCE_LIFT | 2 | 116.1 |
| [8](../../runs/v4/finger-frame-train-admission/episode-00/decision-08.json) | TRANSIT | 2 | 123.0 |
| [9](../../runs/v4/finger-frame-train-admission/episode-00/decision-09.json) | PLACE_DESCEND | 2 | 129.6 |
| [10](../../runs/v4/finger-frame-train-admission/episode-00/decision-10.json) | RELEASE | 2 | 18.8 |
| [11](../../runs/v4/finger-frame-train-admission/episode-00/decision-11.json) | HOME | 3 | 0.0 |
| [12](../../runs/v4/finger-frame-train-admission/episode-00/decision-12.json) | terminate | 2 | -0.0 |

Independent verification passed. Final target error was 15.55 mm. HOME and verified termination passed. This selected example comes from a campaign with 7/24 verified completions.

[Terminal verification](../../runs/v4/finger-frame-train-admission/episode-00/learned-summary.json) · [Campaign summary](../../runs/v4/finger-frame-train-admission/admission-summary.json)

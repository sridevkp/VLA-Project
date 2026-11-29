# Phase I report conformance

Reference: submitted *WorldMind: World Model-Based Robot Simulation*,
SHA-256 `23d5ff15e39c49890e6e20dc1d09b861c072fe5ac8cbc0f0e5aeed8eafa1522b`.
The report's Chapters 3–6 define the comparison, model, planned evaluation and
milestones. ADR-0029 and its later owner decisions bound the evaluated design.
Terms used here are **OBSERVED** for recorded values, **INFERRED** for conclusions
supported by implementation or trace structure, and **UNKNOWN** for unmeasured
claims. All 120 frozen TEST identities produced eligible outcomes.

## Chapter 3 architecture and Chapter 4 implementation

| Requirement | Disposition and evidence |
|---|---|
| §3.4.1, §4.2 reproducible simulation and control | **Implemented and verified in Webots.** The pinned R2025a TIAGo factory world ran all 18 planned identities under each corrected VALIDATION profile. One arm-3 identity required an approved repair after two staging failures. Both failed starts remain in the record. |
| §3.4.2, §4.3 task state from perception | **Implemented with approved oracle state.** Pinned task and scene identities, full base pose and recorded CAN/HAM/APP states supply evaluation input. Learned scene perception and robustness to its errors are **unmeasured**. |
| §3.4.3, Eq. 3.2 VLA policy and candidate proposal | **Deviation.** SmolVLA cannot accept the predicted state as a native input. Prediction is external to the proposer. The VLA-only promotion gate failed at 0/24 TRAIN, so arms 3–5 use the scripted primary. End-to-end competent-VLA improvement is **unmeasured**. |
| §3.4.4, §4.5 future-state model | **Implemented and measured on aligned simulated prefixes.** The analytic model replaced the earlier MuJoCo plan. No learned residual, calibrated outcome-probability model or contact dynamics are claimed. |
| §3.4.5, §4.6 risk and selection | **Implemented and measured within the approved geometric scope.** Arm 5 applies predictive hard checks ahead of Eq. 3.8. Arm 4 removes that veto. The ADR-0084 arm 3 uses a prediction-free prefilter and draw-order selection. |
| §3.4.6, §4.7 control | **Implemented and verified in recorded simulation.** Stateful phase progress, bounded verification recovery, independent command admission and configured HOME verification. Full-body sweep certification and real-robot transfer are **unmeasured**. |
| §3.4.7, §§4.8–4.9 feedback and integration | **Implemented and measured.** Decisions, commands, simulator receipts, observations, timing, failures and verification are recorded. Some raw finger coordinates read around 10⁻⁶ m outside the motor range. Logging classifies the numerical excursions under the approved 10⁻⁴ m logging allowance. Motor, task and safety thresholds retain their original meaning. |

## Chapter 5 and Table 5.1

| Metric | Frozen measurement and status |
|---|---|
| Task success | Complete placements / eligible trials. Every task failure remains in the denominator. A software failure is unreliable and its attempts are retained. VALIDATION arms 1/3/4/5 equal recorded 15/14/15/14 successes out of 18 each. |
| Prediction error | Quantity-specific RMSE and MAE on confirmed matched prefixes, by family and horizon. Arms 1 and 3 have no applicable predictions. Arm 3 has a null value, reason `arm_has_no_prediction`, and zero valid pairs. |
| Collision rate | Actual collision reduction **not measured**. The backend contact channel recorded zero nonrobot contacts and is limited in coverage of physical interaction. The separate HAM/APP displacement or tilt proxy (strictly above 5 mm or 5°) was positive in every eligible episode, including the baseline. |
| Path length | Observed sum of successive base-frame TCP distances in metres. All eligible and successful-only populations are reported separately. |
| Execution time | Observed simulated seconds from timestamps. Baseline inner wall time and comparison-arm attempt wall time are reported separately with their timer boundaries. |
| Planning latency | Observed decision time to generate and evaluate the pool, summarized with p50/p95. Baseline has no comparable pool timing. The earlier nominal-kernel benchmark is separate evidence. |
| Risk rejection | Hard vetoes / (hard vetoes + safe unselected + selected), excluding invalid and unevaluable rows. A zero evaluated denominator is undefined. Arm 3 measures its prefilter, arm 4 has no candidate veto, and execution motor vetoes are separate. |
| Reliability | Eligible task outcomes and terminal categories alongside unreliable attempts. One repaired VALIDATION startup identity is retained as an explicit exception history, with its eventual eligible outcome. |

The §5.5 supplemental minimum-clearance and no-acceptable-candidate measures appear
in the [VALIDATION evidence report](RESULTS.md). The success, metric and paired
results are split-specific. Independent TEST observations are reported in the Results chapter. A zero
observation count or unsupported quantity carries its missingness explicitly.

## Chapter 6 milestones and limitations

The reproducible world, task-state module, scripted baseline, measurable world-model
predictions, integrated selection, logged closed-loop execution and development
comparison are evidenced. The independent four-arm TEST comparison is complete. The
Phase I twelve-week Gantt was replaced operationally by the owner schedule, with
frozen TEST launch advanced by owner decision to November 25 and report completion due by December 12.

Figures 4.1–4.7 are remapped to real recorded images, traces or evidence summaries
in [REPORT_FIGURES.md](REPORT_FIGURES.md). Equations and operating limits are in
[MATH.md](MATH.md). Phase I proposed a general world-model-based VLA framework.
The actual experiment tests a scripted-primary comparison in a single simulated
task. Its evidence cannot establish improved performance over a competent VLA.

## Independent TEST completion

See [Results](RESULTS.md#test-independent-evaluation) for eligible and planned outcomes,
measurement coverage, unreliability, and the scene-level statistical comparison.

## Remaining scope limits

The analytic surrogate made no calibrated probability or model-uncertainty claim.
The owner approved zero uncertainty weight in the absence of a justified scale
bundle. The 10⁻⁴ rad predictive joint tolerance applies only inside RiskGate.
The separate 10⁻⁴ m finger allowance is for logging. Independent motor checks
retain their original thresholds. Failed startup attempts and interrupted
records are archived. The observed trial reliability covers this simulator
protocol and sample. Long-term reliability, robustness on a physical robot,
and perception-based state estimation remain unmeasured.

The scored TEST baseline used the scripted expert with the same frozen
30 identities and pinned factory runtime as the comparison arms. The
VALIDATION baseline is the earlier canonical recording under the scripted
expert. Its inner execution wall time and the stateful attempts' lifecycle
wall time cover different intervals.

## V4 late prototype and final disposition

The Phase I PDF remains authoritative. V4 changes the action representation
to parameterized task skills and ranks those skills using learned utility with
candidate-specific analytic forecasts. This is a partial implementation of
prediction-conditioned selection at a different abstraction. See
[historical code entry points](IMPLEMENTED_SYSTEM.md#historical-learned-runtimes)
and the [frozen admission](V4_TRAIN_ADMISSION_REVIEW.md).

| Phase I requirement | V4 evidence and remaining gap |
|---|---|
| Observation and instruction grounded VLA (Eq. 3.2) | Privileged CAN pose, obstacle poses and base transform sustain the oracle-assisted arm. The separate DINOv2 diagnostic failed to lift. Meaningful language dependence was unmeasured. |
| Predict outcomes before choosing actions (Eq. 3.1, 3.6–3.8) | Candidate forecasts enter a utility fit at skill boundaries. Controlled perturbations show sensitivity. Matched comparisons do not establish a performance gain. |
| Safe action execution and verification (Eq. 3.3) | Audited tool-envelope geometry and independent command checks have bounded scope. HOME scoring and clearance recovery eligibility use rules. Full arm coverage and collision-rate reduction remain unestablished. |
| Controlled evaluation of the complete system | 7/24 independent TRAIN completions, 9/24 placements, below 10/24 admission. No independent V4 evaluation followed. Final development and perception results remain separate. |

The reasons for stopping and the owner approval required for future work are
recorded in the [final freeze decision](DECISIONS.md#final-engineering-consolidation-and-scientific-freeze).

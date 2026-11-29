# Project history

The original Phase I report is preserved separately. [Conformance](REPORT_CONFORMANCE.md) maps the proposal to measured implementation. [Experiments](EXPERIMENTS.md) gives revision and reproduction entry points. The archived commits include development attempts and negative evidence.

## V1 — Establish a controlled reference

- Repaired baseline reset, calibration and grasp evidence. Introduced seeded scenes, independent verification, explicit command stepping and replay diagnostics. Exact simulator outcomes still depend on measured execution state. [Baseline](REPAIRED_BASELINE_REPORT.md) · [Reset forensics](DETERMINISM_FORENSICS_2026-11-10.md)
- Curated demonstration collection and the SmolVLA step-020000 checkpoint. Learned actions failed the 0/24 TRAIN gate. Retained scripted primary across predictive arms so candidate generation had a competent controlled reference. [Training diagnosis](VLA_TRAIN_POSTMORTEM.md) · [Gate](VLA_TRAIN_STEP20000_RESULTS.md)
- Evaluated heuristic selection, analytic ranking and ranking with hard veto, with phase-specific geometry, observed-state feedback, stateful chunks and final HOME verification. Archived development VALIDATION and independent TEST separately. On the 18-identity VALIDATION selection set, baseline and analytic ranking each scored 15/18, heuristic and both Arm 5 profiles 14/18. The frozen equal Arm 5 profile was chosen by the predeclared tie break. Frozen TEST achieved 24/30 for baseline and 23/30 each for arms 3–5. Arm 5 TCP RMSE 21.19 mm, object-position RMSE 66.85 mm, decision p50/p95 47.1/1166.2 ms and 196 vetoes from 347,616 assessments. Paired comparisons support no completion advantage. Backend contact observations do not establish collision reduction. [Results and analysis](RESULTS.md) · [Math and coverage](MATH.md)
- Stable reference `worldmind-v1-evaluated` at `b2d67b0`. The integration tree incorporates later typing follow-up and is separate from the frozen executor identity.

## V2 — Recover direct learned execution

- Investigated decoded action scaling, saturated gripper range and continuity of IK. Applied bounded endpoint mapping, IK recovery, and a transition-focused warm start from step-020000.
- Recovered step-021000 from 1,000 recorded additional updates, with export and optimizer evidence. The unchanged three TRAIN diagnostics gave 0/3, no close target or observed hold and effectively unchanged final CAN position. One scene approached closer, but the policy remained open and vetoes persisted.
- Stopped before admission and preserved the sealed holdout. Anchor `worldmind-v2-negative` at `d62f313`. Read the detailed gate, data and loader provenance at `docs/V2_NEGATIVE_RESULT.md` on that tag. Learning a better offline loss or reaching closer does not establish grasp competence.

## V3 — Predict intermediate waypoints from visual features

- At `1d7ac09` and `6d0674c`, froze DINOv2 features, tested scene-grouped offline baselines and refined gripper semantics. The waypoint attempt at `f71f200` ran into IK tolerance failures. Smaller 1 cm steps at `e625989` still yielded no meaningful progress.
- Added visual CAN estimates and an object-relative policy (`833f93f`, `3829799`, `c53c784`). The clear TRAIN run left the CAN unmoved. The final hierarchical recovery with decision-boundary hold at `33962ad` stalled in INIT and ended at a workspace-z veto. Offline localization and policy metrics did not transfer to autonomous approach.
- Archived at `worldmind-v3-negative`. The tag contains the compact models, offline summaries and diagnostic verdicts in `runs/v3/`, plus `docs/V3_DAILY_REPORT.md` and `src/vlarobot/v3/`. The feature and raw dataset caches are separate.

## V4 — Learner selects executable skills

- Extracted parameterized skills and isolated their execution. The staged 115 mm lift and 23.8 mm placement were executor controls. Later versions fitted utility to measured outcomes and compared context, no context, shuffled context and interventions. Reference imitation and score changes were implementation checks.
- A single 12.5 mm placement at `fbb2dcb` ended without HOME and was not a verified success. Pinned replay exposed registration and forecast differences. Registration closed a 71.2 mm starting tool discrepancy. Command-time proxy checks followed audited paths. Clearance recovery preserved the transit floor. Finger-midpoint attachment resolved a wrist-frame measurement discrepancy under the existing threshold, enabling verified autonomous episodes.
- Frozen `bbb3b61` admission yielded **7/24 full**, **9/24 placements** (threshold 10/24). Vetoes, feasibility, post-release displacements and low-value selections all contributed. The V4 matched experiments did not establish an improvement from prediction context. The separate DINOv2 diagnostic produced no measurable lift and lateral p95 was 99.3 mm.
- `af17309` final development recovered one of three failures, already recoverable under legacy descent and cap, and regressed both successful controls. Stopped with both histories preserved. [Admission review](V4_TRAIN_ADMISSION_REVIEW.md) · [Final recovery](V4_FINAL_RECOVERY.md) · [Submission package](final-submission/HANDOVER.md)

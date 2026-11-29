# V4 final targeted recovery

## Preserved results

The original TRAIN admission remains 7/24 against the fixed 10/24 threshold.
Its 24 outcomes, the first development recovery and the frozen DINOv2
diagnostic remain under their original run paths. The failure matrix is in
[V4 TRAIN admission review](V4_TRAIN_ADMISSION_REVIEW.md).

## Table-veto audit

The seven original rejected commands and both later development rejections
used the same joint targets as their accepted previews. The safety profile
and registered URDF digest were identical. The live preview start differed
from the nominal preview by 4.28–8.57 mm in tool base coordinates for the
seven original rejections. The six original terminal DESCEND commands used
the existing 828.836 mm world-Z path floor and a 828.836–833.507 mm terminal
window. The original nonterminal PREGRASP rejection used the 886.826 mm
floor. Actual command-time table vetoes remained authoritative.

The original audit serialized tool points in the base frame but lacked
the base transform and simulation time used at each command. Reprojecting
the rejected paths using the earlier decision snapshot puts their terminal
DESCEND heights near 830.8 mm and gives a false pass. That reconstruction
cannot provide an exact live slack. V4 now records the base transform,
observation timestamp, applicable floor and terminal window, predicted world
minimum and endpoint, measured starting tool pose in the trajectory,
and the exact audited target together.

In recorded diagnostic 06, a passing example, the final DESCEND preview at
6.080 s predicted 830.796 mm. Its command-time counterpart at 6.368 s
predicted 831.198 mm from the updated base and tool observations. In 20,
also passing in the instrumented attempt, the corresponding values were
830.797 mm at 5.024 s and 831.065 mm at 5.408 s. Both remained within the
pinned window. These repeats show the effect of the changing base frame.
They do not reproduce the archived rejections.

The [episode 09 instrumented replay](../runs/v4/final-table-diagnosis-09/decision-02.json)
did reject the identical final joint target. Preview at 5.024 s predicted
830.797 mm. The 5.728 s live audit predicted a minimum and endpoint of
847.937 mm, 14.430 mm above the window. Applying the preview base transform
to the live base-frame endpoint gives 830.810 mm. The endpoint veto came
from the observed base pose change, while the lower path floor passed.
The CAN was already at 57.26° at the rejected boundary. The correction
checks the existing CAN tilt ceiling before every live DESCEND dispatch.

The development correction holds the selected DESCEND contact point in
world coordinates and re-expresses it using the current base pose at each
waypoint. Each regenerated command receives the existing independent and
predictive joint, table, obstacle and contact-window checks. PREGRASP and
other skill paths keep their existing planning logic. The earlier scoped
audited-waypoint forecast correction is retained.

## Budget audit

| Archived episode | Settled skills | Candidate forecasts / rejected | Recovery and repeated actions | Executed ticks after reset | Simulated execution time | Decisions left / ticks left against 1,140 |
|---|---:|---:|---|---:|---:|---:|
| 01 | 16 | 82 / 52 | 1 clearance lift and 7 zero-score repeated CLOSE actions | 483 | 15.456 s | 0 / 657 |
| 20 | 16 | 67 / 31 | 1 retreat, 3 additional approaches, 1 reopen, 1 clearance lift and 1 zero-score repeated CLOSE | 741 | 23.712 s | 0 / 399 |

Both episodes settled RELEASE on the final decision. Candidate rejections
occur within a decision and advance zero simulator ticks. A selected
nonproductive CLOSE does consume a decision and simulator time.

The 16 limit originated as a bounded V4 diagnostic guard in `a4662ad`.
The previous approved TRAIN VLA protocol used 1,140 actions, derived from
the longest approved TRAIN demonstration. That tick-level contract is
distinct from the 1,059 ticks in the approved WorldMind diagnostic and
from V4's multi-tick learned skill decisions. The development configuration
allows 20 skill decisions, caps execution at 1,140 post-reset ticks, retains
per-waypoint stalls and stops after four consecutive repetitions with no
measurable tool, CAN or aperture progress. The four additional decisions
are globally available. The independent HOME and termination predicates
and the archived admission budget remain unchanged.

## Bounded perception assessment

The Webots observation publishes RGB, focal length inferred from the
configured field of view, an identity placeholder for the camera-to-base
transform and no depth. The mounted Astra model and CAN dimensions are
available in the project, but there is no calibrated moving head-to-optical
chain or validated CAN silhouette detector in the observation pipeline.
Known size can constrain range in camera coordinates under visibility
assumptions. It does not recover a reliable base-frame CAN center with the
available calibration. No additional live perception run or encoder
training was started. The frozen DINOv2 result remains 79.9 mm median 3D
error, 66.0 mm median lateral error and 99.3 mm lateral p95, with no
measurable lift. Oracle pose remains an identified safety and evaluation
input. Language dependence remains unmeasured.

## Development and admission decision

| Episode | Archived full verification | Revised full verification | Revised result |
|---|---|---|---|
| 01 | Fail | Fail | CAN reached 54.40° before the next DESCEND command |
| 06 | Fail | Fail | CAN reached 60.05° before the next DESCEND command |
| 20 | Fail | Pass | Independent verification in 10 decisions and 462 ticks |
| 00 | Pass | Fail | RELEASE settled, then the CAN tipped to 90° during HOME |
| 04 | Pass | Fail | CAN reached 31.86° before the next DESCEND command |

Raw records are in [final guarded development](../runs/v4/final-guarded-recovery-development/development-summary.json).
An instrumented run of episode 20 with the legacy descent and the 16-decision
cap also passed, in 11 decisions and 505 ticks. None of the five guarded runs
reached decision 16. The new budget therefore had no observed effect on their
outcomes, and the episode 20 recovery cannot be attributed to re-anchoring
alone. Pose variation between simulator launches limits the causal comparison.
The two regression controls failed, so the second 24-trial admission did not
start. The preserved 7/24 remains the only admission result.

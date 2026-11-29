# V4 TRAIN admission failure matrix

The frozen oracle-assisted campaign completed 24 TRAIN trials at commit `bbb3b61`. Seven passed independent verification. The nine object-placement passes are scored separately. The 10/24 threshold remains unchanged. Raw evidence remains in `runs/v4/finger-frame-train-admission`.

## Placement-positive failures

- Episode 01, `train-cluttered-i01-s0`, seed 0, passed distance at 15.48 mm, height at −1.84 mm and tilt at 0.64°. Seven zero-score CLOSE actions delayed carry and lowering. RELEASE settled on the last decision. The verified HOME criterion was false and termination was never selected.
- Episode 20, `train-cluttered-i04-s2`, seed 2, passed distance at 15.77 mm, height at +0.21 mm and tilt at 0.73°. The first endpoint veto blocked a preflight-valid DESCEND. A later lowering veto consumed a further decision. RELEASE settled on the last decision. The verified HOME criterion was false and termination was never selected.
- The pair provides evidence of budget consumption upstream of HOME. HOME and termination scoring remain rule-based, with independent verification unchanged.

## First causal failure or blocking decision

Decision indices are zero-based. Alternatives are all other enumerated candidates at the cited boundary. A plus means the full preflight passed. A minus means it failed. Repeated skill names are distinct parameterizations. D/H/T are final distance, height and tilt checks. HOME is the final independent predicate. Term is whether termination was selected.

| Episode, scene, seed | Family | Last settled stage before cited decision | Decision and selected skill | Alternatives | First measured cause and safety evidence | D/H/T | HOME / Term |
|---|---|---|---|---|---|---|---|
| 01, `train-cluttered-i01-s0`, 0 | cluttered | clearance lift | [06 CLOSE](../runs/v4/finger-frame-train-admission/episode-01/decision-06.json) | −PREGRASP, −TRANSIT, −RETREAT, −PREGRASP, +terminate | **Endpoint IK veto.** TRANSIT passed all eight waypoint audits. Three repeated CLOSEs delayed carry and four more delayed lowering. Release used the last decision. | pass / pass / pass | no / no |
| 02, `train-reach-limited-i02-s0`, 0 | reach-limited | open gripper | [01 terminate](../runs/v4/finger-frame-train-admission/episode-02/decision-01.json) | −PREGRASP, +CLOSE, −PREGRASP | **Predictive safety / reachability unresolved.** Both PREGRASP options failed table checks and nominal safety. CLOSE scored below termination. These paths do not establish physical impossibility. | fail / pass / pass | yes / yes |
| 03, `train-clear-i03-s0`, 0 | clear | clearance lift | [06 CLOSE](../runs/v4/finger-frame-train-admission/episode-03/decision-06.json) | −PREGRASP, −TRANSIT, −RETREAT, −PREGRASP, +terminate | **Endpoint IK veto.** TRANSIT passed all seven waypoint audits. The nominal IK joint veto left zero-score CLOSE and termination. Ten CLOSEs used the budget. | fail / fail / pass | no / no |
| 05, `train-reach-limited-i05-s0`, 0 | reach-limited | open gripper | [01 PREGRASP](../runs/v4/finger-frame-train-admission/episode-05/decision-01.json) | +CLOSE, −PREGRASP, +terminate | **Live table rejection.** The planned PREGRASP cleared preview. The seventh live waypoint was rejected by the table check. | fail / pass / pass | no / no |
| 06, `train-clear-i06-s0`, 0 | clear | clearance lift | [06 CLOSE](../runs/v4/finger-frame-train-admission/episode-06/decision-06.json) | −PREGRASP, −TRANSIT, −RETREAT, −PREGRASP, +terminate | **Endpoint IK veto.** TRANSIT passed the waypoint audits. The nominal veto left zero-score CLOSE tied with termination. | fail / fail / pass | no / no |
| 09, `train-cluttered-i01-s1`, 1 | cluttered | approach | [02 DESCEND](../runs/v4/finger-frame-train-admission/episode-09/decision-02.json) | +PREGRASP, +RETREAT, +CLOSE, +PREGRASP, +terminate | **Live table rejection.** DESCEND passed preview. The live command guard rejected a table transition. | fail / pass / fail | no / no |
| 10, `train-reach-limited-i02-s1`, 1 | reach-limited | approach | [02 DESCEND](../runs/v4/finger-frame-train-admission/episode-10/decision-02.json) | +PREGRASP, +RETREAT, +CLOSE, +PREGRASP, +terminate | **Live table rejection.** DESCEND passed preview. The table guard rejected the third live waypoint and the CAN had already tilted. | fail / pass / fail | no / no |
| 12, `train-cluttered-i04-s1`, 1 | cluttered | local retreat after approach | [03 DESCEND](../runs/v4/finger-frame-train-admission/episode-12/decision-03.json) | +PREGRASP, +CLOSE, +PREGRASP, +terminate | **Live table rejection.** DESCEND passed preview. The table guard rejected the fourth live waypoint. | fail / pass / fail | no / no |
| 13, `train-reach-limited-i05-s1`, 1 | reach-limited | release | [09 HOME](../runs/v4/finger-frame-train-admission/episode-13/decision-09.json) | −PREGRASP, +DESCEND, +RETREAT, +CLOSE, −PREGRASP, +terminate | **Post-release object displacement.** HOME settled and the CAN moved 131.8 mm in world XY during execution. The next boundary lost placement eligibility and the selector alternated CLOSE and OPEN. | fail / pass / pass | yes / no |
| 14, `train-clear-i06-s1`, 1 | clear | approach | [02 DESCEND](../runs/v4/finger-frame-train-admission/episode-14/decision-02.json) | +PREGRASP, +RETREAT, +CLOSE, +PREGRASP, +terminate | **Live table rejection.** DESCEND passed preview. The live command guard rejected a table transition. | fail / pass / fail | no / no |
| 15, `train-cluttered-i07-s1`, 1 | cluttered | release | [12 HOME](../runs/v4/finger-frame-train-admission/episode-15/decision-12.json) | −PREGRASP, +DESCEND, −RETREAT, +CLOSE, −PREGRASP, +terminate | **Post-release object displacement.** Earlier clearance and endpoint-veto delays cleared. During HOME the CAN moved about 131 mm in XY and tilted to 90°. The independent tilt guard stopped the run. | fail / fail / fail | yes / no |
| 16, `train-clear-i00-s2`, 2 | clear | approach | [02 DESCEND](../runs/v4/finger-frame-train-admission/episode-16/decision-02.json) | +PREGRASP, +RETREAT, +CLOSE, +PREGRASP, +terminate | **Live table rejection.** DESCEND passed preview. The third live waypoint hit a table veto and the CAN had already tilted. | fail / pass / fail | no / no |
| 17, `train-cluttered-i01-s2`, 2 | cluttered | clearance lift | [06 CLOSE](../runs/v4/finger-frame-train-admission/episode-17/decision-06.json) | −PREGRASP, −TRANSIT, −RETREAT, −PREGRASP, +terminate | **Endpoint IK veto.** TRANSIT passed the waypoint audits. The nominal veto left zero-score CLOSE tied with termination. | fail / fail / pass | no / no |
| 18, `train-reach-limited-i02-s2`, 2 | reach-limited | clearance lift | [08 CLOSE](../runs/v4/finger-frame-train-admission/episode-18/decision-08.json) | −PREGRASP, −TRANSIT, −RETREAT, −PREGRASP, +terminate | **Waypoint IK feasibility.** Earlier descent veto cleared. TRANSIT also failed its actual waypoint rehearsal within the joint trust region. The best target error was 15.695 mm against 15 mm. | fail / fail / pass | no / no |
| 19, `train-clear-i03-s2`, 2 | clear | clearance lift | [07 CLOSE](../runs/v4/finger-frame-train-admission/episode-19/decision-07.json) | −PREGRASP, −TRANSIT, −RETREAT, −PREGRASP, +terminate | **Endpoint IK veto.** Earlier descent veto cleared. TRANSIT passed the waypoint audits, but the persistent nominal veto left a zero-score CLOSE tie. | fail / fail / pass | no / no |
| 20, `train-cluttered-i04-s2`, 2 | cluttered | approach | [02 RETREAT](../runs/v4/finger-frame-train-admission/episode-20/decision-02.json) | +PREGRASP, −DESCEND, +CLOSE, +PREGRASP, +terminate | **Endpoint IK veto.** The exact DESCEND preview passed. The endpoint veto first selected RETREAT and later led to an empty-close/reopen loop. A separate lowering veto delayed release until the final decision. | pass / pass / pass | no / no |
| 21, `train-reach-limited-i05-s2`, 2 | reach-limited | approach | [02 DESCEND](../runs/v4/finger-frame-train-admission/episode-21/decision-02.json) | +PREGRASP, +RETREAT, +CLOSE, +PREGRASP, +terminate | **Live table rejection.** DESCEND passed preview. The live table guard rejected the third waypoint. | fail / pass / pass | no / no |

## Grouped failures

- 7 live table rejections.
- 6 endpoint IK vetoes.
- 2 post-release object displacements.
- 1 unresolved predictive safety and reachability case.
- 1 waypoint IK feasibility failure.

The eleven clear and cluttered failures comprise six endpoint IK veto cases, four live table rejections and one post-release displacement. The table rejections and HOME-associated object motion persist as separate measured limitations. The endpoint-veto correction is limited to the observed open-hand DESCEND and held-object TRANSIT and PLACE_DESCEND cases. It preserves the earlier open-hand rule and requires complete accepted independent joint, IK, table and obstacle waypoint checks. Command-time re-audits remain authoritative.

All seven live table rejections used the same joint target that passed preview. The measured starting tool pose for the live rejected command differed from its preview start by 4.28 to 8.57 mm in base coordinates. This isolates the discrepancy to the re-audited live transition. The command-time veto remains authoritative.

The preserved successful controls are 00 `train-clear-i00-s0`, 04 `train-cluttered-i04-s0`, 07 `train-cluttered-i07-s0`, 08 `train-clear-i00-s1`, 11 `train-clear-i03-s1`, 22 `train-clear-i06-s2` and 23 `train-cluttered-i07-s2`.

## Bounded development result

The correction recovered episode 01 with 23.95 mm final placement error and
independent HOME and termination verification. It selected the audited
TRANSIT and PLACE_DESCEND alternatives and used eleven decisions. Episodes
06 and 20 re-failed on live DESCEND table checks. Both previously successful
controls, episodes 00 and 04, verified again. These were targeted development
runs with matching identities and seeds, with no changes to the archived
admission counts. One recovery in three targeted failures did not justify
another full admission campaign.

The separate frozen DINOv2 diagnostic exhausted 16 decisions without a
measurable lift. The median 3D error was 79.9 mm, the median lateral error was
66.0 mm, and the lateral p95 was 99.3 mm. Oracle CAN pose remained available
for grasp and release safety, completion scoring and verification. Obstacle
poses and the base transform remained privileged. Language dependence was
unmeasured.

# WorldMind: Final system consolidation, experimental results and continuation-ready engineering handover

## Scope

Final engineering consolidation for a Webots TIAGo research project on predictive planning and risk-aware candidate selection. Target is `main`. This update advances the prior consolidated V1 PR. Scientific development is closed and archived evaluations are intact.

## Implementation and research results

- **V1** is the evaluated scripted-primary reference. The pretrained SmolVLA gate failed 0/24 TRAIN. Frozen TEST completed 24/30 baseline and 23/30 each for heuristic, predictive ranking and predictive ranking with veto. The Arm 5 median decision latency was 47.1 ms and TCP RMSE was 21.19 mm. There was no demonstrated benefit to completion or collision rate.
- **V2** recovered a checkpoint but completed 0/3 TRAIN diagnostics, with no verified grasp. **V3** visual waypoint recovery stalled before approach and grasp.
- **V4** uses verified parameterized skills and prediction-conditioned learned utility with privileged CAN pose, obstacle poses and base transform. HOME scoring and clearance eligibility are rule-based. Frozen TRAIN admission at `bbb3b61` produced 7/24 verified and 9/24 placements, below 10/24. Later development at `af17309` regressed both controls, and learned localization produced no lift. Forecast sensitivity is established, task benefit is not. Language dependence and full pretrained VLA conformance remain unresolved.

Read [README](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/README.md), [architecture and code](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/docs/IMPLEMENTED_SYSTEM.md), [math](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/docs/MATH.md), [history](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/docs/PROJECT_HISTORY.md) and [proposal conformance](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/docs/REPORT_CONFORMANCE.md).

## Integration and verification

Active V1 tree plus the existing telemetry and geometry typing fixes. Exact runtime revisions and submission materials are retained by tags and preserved branches. See [integration inventory and engineering verification](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/docs/INTEGRATION.md) for check results, including known type-check failures. No experiments were run.

## Reproduction and next owner actions

[Start here](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/docs/START_HERE.md) and [agent onboarding](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/AGENTS.md) identify offline entry points and approval boundaries. [Experiment registry](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/docs/EXPERIMENTS.md) and [artifact registry](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/docs/ARTIFACTS.md) specify sources, hashes and restore paths. The external backup is pending a suitable owner-provided mount and destination verification. Institutional formatting requires the templates and final front matter. [Submission package](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/docs/final-submission/HANDOVER.md) preserves the V1 recording and separately labeled oracle-assisted V4 telemetry. [Roadmap](https://github.com/sridevkp/VLA-Project/blob/integration/worldmind-final/docs/CONTINUATION.md) starts with environment and evidence restoration.

## Reviewer checklist

- [ ] Confirm frozen V1 and V4 tags, manifests and threshold are intact.
- [ ] Confirm archived executors remain available and later development is clearly labeled.
- [ ] Review integration scope and open engineering checks.
- [ ] Verify external backup and institutional deliverables after the owner supplies the inputs.

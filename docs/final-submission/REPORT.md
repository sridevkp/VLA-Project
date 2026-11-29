# WorldMind — Predictive planning and risk-aware manipulation in simulation

## 1. Introduction and research motivation

An action can be reachable at its endpoint and still be unsafe or ineffective along its path. WorldMind investigates whether predicting candidate consequences before executing a robot action can expose these problems, and what that prediction costs. The study uses Webots TIAGo tabletop pick-and-place. The original Phase I report remains the authority for the proposal and its simulation scope.

## 2. Literature review

The Phase I survey connects three lines of work. PaLM-E, RT-2 and OpenVLA motivate connecting visual observations and task language to robot actions. IRASim and LaDi-WM motivate predicting action consequences for manipulation. Visual Language Maps and ConceptFusion motivate spatial grounding. WorldMind tests a smaller question in a fixed tabletop task using geometric state and explicit candidate vetoes. Carry forward the complete bibliography from the submitted Phase I report and retain its distinctions between manipulation and navigation.

## 3. Original proposed architecture

Phase I §3.3 proposed environment observations feeding a state representation, a world model predicting outcomes for alternative action sequences, and a pretrained VLA policy consuming observations, instructions and predicted state. Risk checks and execution feedback close the loop. The conceptual comparison below records the proposal and what was evaluated.

```mermaid
flowchart LR
    subgraph Proposal["Original proposal · conceptual"]
      O["Vision, robot sensors, instruction"] --> V["Pretrained VLA"]
      W["Predicted future states"] --> V --> A["Action sequence and execution"]
    end
    subgraph Evaluated["Evaluated implementation · conceptual"]
      S["Scripted expert"] --> R["V1 geometric forecast and risk gate"]
      C["Oracle state and skill alternatives"] --> P["V4 candidate forecast"]
      P --> U["Learned utility with safety veto"]
    end
```

## 4. Implemented system architecture

V1 used a scripted primary with heuristic alternatives, analytic forecasts in Arms 4 and 5, predictive hard vetoes in Arm 5, and independent execution checks. The VLA-only TRAIN gate yielded 0/24, so the pretrained proposer was not promoted. [Implemented V1 architecture figure](../figures/architecture.pdf) · [Conformance record](../REPORT_CONFORMANCE.md)

```mermaid
flowchart LR
    SIM["Webots · TIAGo devices and physics"] -->|Observations and state over ZeroMQ/MessagePack| B["Brain · planning, safety, execution, verification"]
    B -->|Guarded motor commands and step requests| SIM
    M["Separate model server · experimental proposer"] -. inference interface .- B
    B --> E["Recorded candidate, prediction and outcome evidence"]
```

The model-server interface supported learned-policy experiments. The evaluated V1 scripted-primary arm did not depend on a model-server prediction.

## 5. World-model formulation and predictive planning

For state \(s_t\) and candidate action sequence \(a_{t:t+H-1}\), the proposal expresses predicted state as \(\hat{s}_{t+1:t+H}=W(s_t,a_{t:t+H-1})\). The evaluated V1 version uses analytic geometric and kinematic forecasts. We compare paired forecast and observed rollout prefixes only over valid predicted steps. Observed state is used at the next decision boundary. Contact and object prediction error materially limit interpretation. [Prediction-prefix figure](../figures/prediction-prefix.pdf) · [Frozen metrics](../RESULTS.md)

## 6. Risk-aware candidate evaluation and safety scope

```mermaid
flowchart LR
    A["Enumerate candidate motions"] --> B["Predict candidate consequences"]
    B --> C{"Applicable predictive checks pass?"}
    C -->|No| D["Record veto"]
    C -->|Yes| E["Rank feasible candidates"]
    E --> F{"Independent command-time guard passes?"}
    F -->|No| G["Stop or replan"]
    F -->|Yes| H["Execute and verify observed state"]
```

Hard gates retain authority over utility. Coverage is limited to the declared geometric checks. The experimental evidence does not certify full-body collision freedom, establish calibrated uncertainty, or show collision reduction. [Risk and latency plot](../figures/latency-and-veto.pdf)

## 7. Simulation environment and methodology

The Webots scene uses TIAGo, a CAN and modeled obstacles. Scene families vary clearance, clutter and reach. Frozen V1 compares matched episode identities across four arms with 30 eligible outcomes per arm. Archived development runs and startup interruptions are tracked separately. V4 admission uses 24 TRAIN identities with a 10/24 predeclared threshold and separate object-placement and independent full-task predicates. V4 results describe development performance. [V1 methodology and outcomes](../RESULTS.md) · [V4 admission manifest](../../runs/v4/finger-frame-train-admission/admission-plan.json)

## 8. V1 controlled evaluation

| Arm | Task success | Decision median / p95 (ms) | Path, all (m) | Simulated time, all (s) | Mean attempt wall time (s) |
|---|---:|---:|---:|---:|---:|
| 1 Scripted baseline | 24/30 | Unavailable | 2.40 | 22.35 | 498.30 |
| 3 Heuristic | 23/30 | 14.2 / 21.8 | 2.43 | 21.40 | 484.62 |
| 4 Predictive ranking | 23/30 | 44.8 / 1093.8 | 2.44 | 22.86 | 676.94 |
| 5 Predictive ranking and veto | 23/30 | 47.1 / 1166.2 | 2.35 | 21.05 | 621.15 |

Arm 5 vetoed 196 of 347,616 evaluated candidates. TCP prediction RMSE was 20.51 mm in Arm 4 and 21.19 mm in Arm 5. Object-position RMSE was 68.64 mm and 66.85 mm respectively. Joint RMSE was 0.02714 and 0.02757 rad. Recorded backend contact counts were zero in all arms under limited observation. Task totals and paired comparisons establish no benefit in completion. [Frozen aggregate, uncertainty and paired comparisons](../RESULTS.md) · [Family outcome plot](../figures/test-family-success.pdf)

## 9. Learned-policy recovery across V2–V4

| Evolution | Measured finding |
|---|---|
| V1 pretrained proposer promotion | 0/24 TRAIN, so the controlled evaluation used the scripted primary. |
| V2 recovered step-021000 | 0/3 TRAIN. No grasp and negligible CAN motion. |
| V3 visually conditioned waypoint policy | Final bounded recovery stalled before approach and grasp at `33962ad`. |
| V4 executable skill ranking | Complete manipulation demonstrated in seven TRAIN episodes. Admission failed. |

[V1 conformance](../REPORT_CONFORMANCE.md) · [V2 evidence](../V2_NEGATIVE_RESULT.md) · [V3 milestone record](../V3_DAILY_REPORT.md) · [V4 admission review](../V4_TRAIN_ADMISSION_REVIEW.md)

## 10. V4 learned skill-selection architecture and admission results

```mermaid
flowchart LR
    O["Oracle CAN, obstacles, base transform, robot state and causal history"] --> C["Parameterized task-level candidates"]
    C --> P["Analytic future-state features for each candidate"]
    C --> U["Learned candidate utility"]
    P --> U
    C --> S["Audited waypoint safety checks"]
    S --> Q["Select eligible candidate"]
    U --> Q
    Q --> X["Execute selected skill with command-time veto"]
    X --> I["Independent placement, HOME and termination checks"]
    X --> O
```

Candidate generation exposes different skills when their physical preconditions permit them. Current grasp evidence gates carrying. Clearance recovery eligibility and HOME completion scoring are rule-based. Utility supervision uses measured simulator outcomes with analytic forecasts distinguished from observations. The admission used prediction context, oracle CAN and obstacle poses and the base transform, with scoped tool-envelope checking.

**7/24 independently verified TRAIN successes** (95% Wilson 14.9–49.2%) and **9/24 object-placement successes**. Clear was 4/9, cluttered 3/9 and reach-limited 0/6. The 10/24 admission threshold was missed. The 17 first-cause categories were seven live table vetoes, six endpoint IK vetoes, two post-release displacements, one waypoint IK failure and one unresolved predictive-safety/reachability case. [Admission distribution](v4-admission.pdf) · [Failure-cause distribution](v4-failures.pdf) · [Episode records](../V4_TRAIN_ADMISSION_REVIEW.md)

## 11. Comparative analysis and discussion

V1 isolates the cost and behavior of adding predictive ranking and vetoes to scripted action generation. V4 tests a different question about learned task-level skill selection. Its TRAIN result cannot be compared directly with the independent V1 outcome totals. Forecast interventions demonstrated selection sensitivity. The matched comparisons failed to establish a task-performance benefit. The final development correction recovered one of three failed cases and regressed both controls. The recovered case also succeeded with the legacy descent and decision cap. [Final recovery record](../V4_FINAL_RECOVERY.md)

## 12. Proposal conformance and limitations

| Phase I requirement | Final evidence and status |
|---|---|
| Simulated state and action forecasts | Implemented and evaluated with an analytic surrogate and measured prediction errors. |
| Risk-aware candidate evaluation and execution | Implemented within the geometric proxy scope with independent command checks. Collision reduction and full-body safety remain unestablished. |
| Pretrained VLA conditioned on observations, instruction and predicted state | Incomplete. V1 uses scripted proposals. V4 uses an oracle-assisted skill ranker with candidate forecasts. |
| Visually grounded manipulation | Incomplete. Frozen DINOv2 produced no measurable lift, with 79.9 mm median 3D error, 66.0 mm median lateral error and 99.3 mm lateral p95. |
| Language-dependent decisions | Unmeasured for the fixed instruction and destination. |
| Controlled evaluation of the integrated approach | V1 provides controlled prediction and gating comparisons. V4 failed TRAIN admission and has no independent generalization estimate. |

[Phase I conformance and source identity](../REPORT_CONFORMANCE.md) · [Final recovery and perception assessment](../V4_FINAL_RECOVERY.md)

## 13. Conclusion and future work

WorldMind demonstrates measurable predictive planning and veto behavior in a controlled scripted-primary study, and partial closed-loop manipulation with an oracle-assisted learned skill selector. Better contact forecasting, validated camera calibration and localization, and controlled destination-changing instructions are needed to evaluate the original integrated VLA hypothesis. These are future research directions. The experimental development phase is closed.

# WorldMind final presentation

Use the numbered sections as slides. Put the corresponding archived figures on screen and keep the speaker notes available for viva.

## 1. Research question

Can forecasts of alternative robot actions expose execution risks in tabletop manipulation, and what do those forecasts cost? Explain the difference between predicting an outcome and observing it.

## 2. Original Phase I proposal

Show the proposal comparison from the [report](REPORT.md). The intended pretrained policy would consume observations, instructions and predictions. The project remained simulation-scoped.

## 3. Implemented runtime

Show the [V1 architecture](../figures/architecture.pdf). Explain the Webots–brain lockstep, scripted candidate source, analytic predictor, hard risk gate and independent motor checks. Identify the separate model server as experimental.

## 4. Controlled study design

Explain matched V1 identities and the four arms, from scripted baseline through predictive ranking with a veto. State that pretrained VLA promotion failed the TRAIN gate. Explain that policy substitution limits the research claim.

## 5. V1 measurements

Show [frozen family outcomes](../figures/test-family-success.pdf) and the table in the [report](REPORT.md). Baseline completed 24/30 and the other three arms 23/30 each. Arm 5 median decision latency was 47.1 ms, and its TCP prediction RMSE was 21.19 mm. The hard gate vetoed 196 candidates. Explain the limits of the contact channel.

## 6. Learned-policy recovery

V2 recovered a checkpoint but had no grasp in three diagnostics. V3 waypoint recovery stalled before grasp. V4 ranked parameterized task-level skills from predicted consequences with simulator-state assistance. Show the V4 decision diagram.

## 7. V4 results and limitations

Show [admission](v4-admission.pdf) and [failure causes](v4-failures.pdf). Separate 7/24 verified completions from 9/24 placements. Explain the failed 10/24 gate, the negative perception result and the development regressions. Use the [demo](V4-DEMO.md) as one example of verified execution.

## 8. Conclusion

Lead with bounded V1 measurement and partial V4 learned manipulation. Cite the failed controls and matched comparisons when explaining why the experiments ended. Keep the original vision, language and causal performance requirements visible.

## Viva questions

**Is this a VLA system?** WorldMind implements the planning, prediction and safety side of the proposed VLA stack. V1 used scripted proposals. V4 learned task-level skill utility from candidate forecasts and privileged simulator observations. The intended pretrained multimodal integration remains incomplete.

**Why was V1 scripted?** The pretrained proposer achieved 0/24 at the promotion gate. A scripted primary supplied a competent shared action source for testing predictive ranking and gating. The substitution limits conclusions to that source.

**Did the world model improve outcomes?** V1 produced measurable forecasts and vetoes without an observed completion advantage. V4 forecast interventions affected decisions, but matched comparisons established no completion gain.

**Did collisions decrease?** The contact channel recorded zero across arms under limited coverage. Vetoes are counterfactual safety decisions, and they do not measure prevented physical collisions.

**Why did V4 miss admission?** It completed seven of the required ten. The leading measured failure categories were live table vetoes and endpoint IK vetoes. Some contact and post-release failures occurred even after useful placement progress. The final development revision regressed both previously successful controls.

**Why allow simulator state?** It isolated skill selection and execution from localization. CAN pose, obstacle poses and base transform were privileged. The separate learned-localization run produced no lift, so the oracle result cannot establish vision competency.

**What would close the proposal gaps?** Validate perception and camera transforms, demonstrate language-dependent actions with different instructions, integrate a competent learned proposer with candidate forecasts and verify performance in a matched comparison with stronger contact evidence. These are future experiments.

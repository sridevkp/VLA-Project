# Final submission and engineering handover

| Archive reference | Revision | Evidence |
|---|---|---|
| `worldmind-v1-evaluated` | `b2d67b0109eabfbc9e70a35aeec061ab50d41967` | [Frozen executor manifest](../../configs/worldmind_frozen_execution.json), [evidence inventory](../SUBMISSION_HANDOVER.md), [model manifest](../evidence/local-model-validation-step20000.json) |
| `worldmind-v2-negative` | `d62f313c4d65f2dee9da5d6031ddcf9e527d2120` | [Recovered checkpoint evidence](../V2_NEGATIVE_RESULT.md), [training receipt](../evidence/v2-recovered-step21000-receipt.json) |
| `worldmind-v3-negative` | `33962ada3373130c7a75ca6eea2927c412c76840` | Week3 worktree, [V3 report](../V3_DAILY_REPORT.md), [additional collection plan](../evidence/v3-demo-plan-80.json) |
| `worldmind-v4-train-admission` | `bbb3b61d8cdbe9c0ebfd699cfa33dd503156c876` | [Frozen plan and runtime hashes](../../runs/v4/finger-frame-train-admission/admission-plan.json), [summary](../../runs/v4/finger-frame-train-admission/admission-summary.json) |
| `worldmind-v4-final-development` | `af1730972b8cc0ddcb0ed24a601cff022f98be48` | [Final recovery](../V4_FINAL_RECOVERY.md), [development runs](../../runs/v4/final-guarded-recovery-development), [negative perception run](../../runs/v4/admission-review-vision-clear) |

The published annotated V4 admission tag contains SHA-256 digests for the model, calibration, run plan and summary. The plan pins the four executor module digests. The Phase I source is `~/Downloads/Project_Report.pdf` with SHA-256 `23d5ff15e39c49890e6e20dc1d09b861c072fe5ac8cbc0f0e5aeed8eafa1522b`. The raw evidence directories are local or in the verified external copy once made. This submission branch holds derived material.

## Reproduction and demonstration

1. From the V4 worktree, inspect the V4 archive identity with `git show worldmind-v4-train-admission`. Check the published tag identities with `git ls-remote --tags origin 'worldmind-v*'`. Compare the V4 model, plan and summary using `sha256sum runs/v4/finger-frame-train-admission/{frozen-model,admission-plan,admission-summary}.json`.
2. Use the Python 3.11 and `uv.lock` at the selected archived revision. The evaluated simulator is Webots R2025a with the repository TIAGo world and controller. Use the frozen manifest and the setup documentation at that revision for Webots discovery, simulator assets and controller dependencies. Frozen V1 evaluation reproduction requires explicit approval for evaluation splits. The V4 admission is closed. [Setup](../SETUP.md)
3. For the demo, use the frozen V1 results and play the existing [recorded V1 fallback](../figures/demo-arm5-equal.mp4). This selected development episode used the executor profile later frozen. Show the [execution montage](../figures/webots-execution.png) and frozen results alongside it. See the [original recorded-demo guide](../DEMONSTRATION.md) for the archived run identity. If playback fails, use the montage and recorded verification. Test the video with the presentation machine's offline player ahead of time.
4. Open the separate [V4 telemetry walkthrough](V4-DEMO.md). Its links target one genuine archived verified episode. If raw evidence links are unavailable on the presentation machine, show the rendered table and the V4 admission figures. No V4 RGB movie is supplied for that episode.

## Claim and evidence mapping

- V1 timing, errors, paired outcomes and veto counts come from the archived reconciled [frozen tables](../RESULTS.md). Existing figures remain under [figure provenance](../REPORT_FIGURES.md).
- V4 result plots use the family and first-cause counts in the [admission failure matrix](../V4_TRAIN_ADMISSION_REVIEW.md), reconciled against the [campaign summary](../../runs/v4/finger-frame-train-admission/admission-summary.json). The walkthrough uses the decision JSON and independent terminal verification.
- Demonstration and checkpoint provenance is in the [V1 inventory](../SUBMISSION_HANDOVER.md), [V2 recovery record](../V2_NEGATIVE_RESULT.md), the [V3 collection manifest](../evidence/v3-demo-plan-80.json) and the [V4 TRAIN decision ledger](../../runs/v4/eligible-demonstration-decisions.json). The latter includes the scene-grouped partition. Demonstration decisions, analytic forecasts and simulator-observed utility supervision have separate provenance in the preserved V4 artifacts. The later V4 result has no independent evaluation split.
- V1 handover records a notebook-helper hash mismatch in the non-Webots suite. The V4 regression triage left archived parent-reproducing report and notebook failures unresolved. No new full-suite pass or live demo launch is claimed.
- [External backup runbook](../EXTERNAL_BACKUP.md) is authoritative for the full copy. No external destination is mounted and verification is pending. Copy this submission branch and rendered submission files with the other protected material, then retain bundle and content-verification outputs.

## Submission checklist

- [x] Frozen versions and V4 hash-bearing archive reference.
- [x] Report manuscript, architecture diagrams, measured result sources, presentation source, viva answers and archived demo guide.
- [ ] Owner supplies a suitable mounted off-machine destination. Run and verify the protected backup from that destination.
- [ ] Owner supplies the institutional report and presentation templates and required front matter. Apply formatting, render the diagrams, export and proofread PDF and slides.
- [ ] Verify playback on the presentation machine and submit the institutional package.

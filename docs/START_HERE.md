# Start here

WorldMind is a simulation study of predictive planning and risk gating for TIAGo tabletop manipulation. V1 is the stable evaluated reference with scripted proposals. V2 and V3 are negative learned-policy results. V4 can complete manipulation under oracle assistance and missed TRAIN admission. [History](PROJECT_HISTORY.md)

## First day

1. Read [README](../README.md), [system map](IMPLEMENTED_SYSTEM.md), [scientific limitations](CONTINUATION.md) and, for agent work, [AGENTS](../AGENTS.md).
2. Install Python 3.11.18 and uv. From the active repository root:

   ```text
   git fetch origin --tags
   uv sync --locked --extra sim --extra dev
   uv run python -m vlarobot.cli --help
   uv run pytest -q tests/test_core_wire.py tests/test_eval_settings.py -m safe_ci
   ```

3. Watch the [V1 recording](figures/demo-arm5-equal.mp4) and use the [walkthrough](DEMONSTRATION.md). Read the [frozen V1 results](RESULTS.md), then the [V4 telemetry demo](final-submission/V4-DEMO.md). The V4 trace links resolve after restoring V4 evidence.
4. Use the [artifact registry](ARTIFACTS.md) and [experiment registry](EXPERIMENTS.md) to verify artifacts and build the environment in a **separate** worktree. For example, from the active repository:

   ```text
   git worktree add --detach ../worldmind-v1 worldmind-v1-evaluated
   git worktree add --detach ../worldmind-v4 worldmind-v4-train-admission
   git -C ../worldmind-v1 restore --source=origin/integration/worldmind-final --worktree -- configs/report/definitions.approved.json
   git show worldmind-v4-train-admission
   ```

   The restore command supplies the exact pinned V1 report-definitions file, which was historically external to the frozen tag. Use the lockfile from each worktree. The active integrated tree is the engineering starting point. The tags are the exact execution references. Viewing summaries and playback requires no simulator. Simulator runs require Webots R2025a with the registered assets and manual authorization for any manipulation or evaluation.
5. Read [verification](INTEGRATION.md) for expected engineering checks. If extended, start with [package A](CONTINUATION.md) and establish baseline reliability before policy or perception changes.

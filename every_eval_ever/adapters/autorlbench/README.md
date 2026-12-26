# AutoRLBench

Converts the [AutoRLBench](https://github.com/Thinking-Space/AutoRLBench) leaderboard into `data/autorlbench/`.

AutoRLBench gives a coding agent (a model driven by a harness such as Codex or Claude Code) a frozen workspace of a failed reinforcement-learning training run with a real defect. The **Issue** tier asks for a diagnosis, scored `strict_pass` against a hidden ground truth; the **Solution** tier asks for a repair, scored by the task's grader. The leaderboard page reads `page/latest-results.json` from the repository, and this adapter reads the same file at the commit that last changed it.

## Records

One `EvaluationLog` per leaderboard row (model + agent), with three results:

| `evaluation_name` | `metric_id` | Score |
| --- | --- | --- |
| `autorlbench.issue` | `autorlbench.issue_strict_pass_rate` | Issue avg@3 |
| `autorlbench.solution` | `autorlbench.solution_pass_rate` | Solution avg@3 |
| `autorlbench.overall` | `autorlbench.overall_tier_mean` | (Issue + Solution) / 2 |

avg@3 is the mean over up to three evaluation rounds per task, then over tasks. Missing rounds are skipped, and a configuration with partial coverage is averaged over the tasks it ran, so `tier_tasks` (the size of the tier) is not always the denominator.

Scores stay on the source's 0-1 scale and carry the published standard errors, except where a row has a placeholder 0.0 next to a non-zero score. `tasks_passed_in_any_round` is the published pass@3 count. The adapter checks that the overall is the mean of the two tiers and that no score contradicts its pass@3 count.

The source moved to avg@3 on 2026-12-24. Before that, scores were passes / tasks and the overall pooled both tiers (`autorlbench.overall_pass_rate`); this adapter no longer reads those files.

## Identity

- `evaluation_id` = `autorlbench/<agent>__<model>/<protocol>@<commit>`, so re-reading the same commit gives the same ids.
- The source names models by display name only. The developer is the family namespace from `helpers.get_developer`, canonicalized through the eval-card-registry; the model id is marked unverified. A model with no recognizable family is reported as a failure instead of filed under a guessed developer.
- `model_availability` is `closed_weights` only for families whose frontier models are API-only (Anthropic, Google, OpenAI, xAI) and `unknown` otherwise.

## Usage

```bash
uv run python -m every_eval_ever.adapters.autorlbench.adapter               # latest main
uv run python -m every_eval_ever.adapters.autorlbench.adapter --ref <sha>   # a pinned commit
uv run python -m every_eval_ever.adapters.autorlbench.adapter \
    --input-json latest-results.json --commit <sha>                         # offline replay
```

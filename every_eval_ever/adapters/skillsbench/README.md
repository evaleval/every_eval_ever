# SkillsBench

Converts the [SkillsBench](https://www.skillsbench.ai) leaderboard into `data/skillsbench/`.

SkillsBench measures how much reusable Skills (instructions, scripts and resources packaged for an agent) help a coding agent on realistic professional tasks. Each leaderboard row is one agent harness + model, run on the same task roster with and without Skills. The board's numbers live in `website/src/data/leaderboard-data.ts` in [benchflow-ai/skillsbench](https://github.com/benchflow-ai/skillsbench); the adapter reads that file at the commit that last changed it and parses its data literal without evaluating any code.

## Records

One `EvaluationLog` per row:

| `evaluation_name` | When | Score |
| --- | --- | --- |
| `skillsbench-<version>.with_skills` | always | task-macro mean of per-task mean rewards, x100 |
| `skillsbench-<version>.no_skills` | paired rows only | the same without Skills |

Both use `metric_id` `skillsbench.mean_task_reward` on the board's 0-100 scale. Each carries the board's 95% task-level interval (1.96 x stdev of per-task means / sqrt(tasks)), the matching standard error, the usable trials and completion. The published delta and normalized gain are details of the with-Skills result, since both follow from the two scores.

## Identity

- `evaluation_id` = `skillsbench-<version>/<harness>__<model>/<recomputedDate>@<commit>`.
- The developer is the board's own `family`, canonicalized through the eval-card-registry; the model id (a display name such as `Opus 4.7`) is marked unverified.
- Rows the board marks `complete: false` are reported as exclusions.

## Usage

```bash
uv run python -m every_eval_ever.adapters.skillsbench.adapter
uv run python -m every_eval_ever.adapters.skillsbench.adapter --input-ts leaderboard-data.ts --commit <sha>
```

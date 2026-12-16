# ClawBench

Converts the [ClawBench](https://claw-bench.com) leaderboard into `data/clawbench/`.

ClawBench gives a browser agent (a model driven by a harness such as Hermes or OpenClaw) an everyday task on a live website: booking, ordering, posting, filing. A request interceptor blocks the task's final HTTP request, so nothing is submitted for real. The adapter reads `https://claw-bench.com/api/leaderboard.json`, the file the website's leaderboard page reads.

## Records

One `EvaluationLog` per leaderboard row (corpus + harness + model). The two corpora are scored differently ([`eval/scoring.md`](https://github.com/TIGER-AI-Lab/ClawBench/blob/main/eval/scoring.md)), so each gets its own results:

| Corpus | `evaluation_name` | Score |
| --- | --- | --- |
| V2 (130 tasks) | `clawbench-v2.interception_rate` | tasks whose final request was intercepted / n |
| V2 | `clawbench-v2.reward` | intercepted and accepted by the LLM judge, lenient rubric / n |
| V2 | `clawbench-v2.reward_strict` | intercepted and accepted by the LLM judge, strict rubric / n |
| V1 (153 tasks) | `clawbench-v1.pass_rate` | passed under the paper's original rubric / n |

`metric_id` equals `evaluation_name`. Scores stay on the source's 0-1 scale; each result keeps its `count` and `n`, and the adapter checks every published rate against them (the source rounds to 4 decimals).

## Identity

- `evaluation_id` = `clawbench-<corpus>/<harness>__<model>/<generated_at>`.
- The developer is the family namespace from `helpers.get_developer`, canonicalized through the eval-card-registry; the model id is marked unverified. A model with no recognizable family is reported as a failure.
- Rows the leaderboard marks `partial` are reported as exclusions.

## Usage

```bash
uv run python -m every_eval_ever.adapters.clawbench.adapter
uv run python -m every_eval_ever.adapters.clawbench.adapter --input-json leaderboard.json   # offline replay
```

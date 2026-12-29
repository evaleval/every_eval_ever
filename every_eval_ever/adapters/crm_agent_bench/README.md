# CRM-Agent-Bench

Converts Salesforce's [CRM-Agent-Bench](https://crm-agent-bench.github.io) leaderboard ([code](https://github.com/salesforce-misc/crm-agent-bench), [arXiv:2610.32004](https://arxiv.org/abs/2610.32004)) into `data/crm-agent-bench/`.

The adapter reads `data/results.json`, the file the leaderboard page loads, from the [site repository](https://github.com/crm-agent-bench/crm-agent-bench.github.io) at the commit that last changed it. That repository states no licence; the benchmark's code repository is Apache-2.0.

## Records

One `EvaluationLog` per model, aggregate only:

| `evaluation_name` | `metric_id` | Meaning |
| --- | --- | --- |
| `crm-agent-bench.round_1` | `task-success-rate` | strict success in round 1, **the paper's official figure** |
| `crm-agent-bench.round_2`, `.round_3` | `task-success-rate` | the two additional runs |
| `crm-agent-bench.three_round_mean` | `task-success-rate` | equal-weight mean of the three rounds |
| `crm-agent-bench.three_round_mean.<domain>` | `task-success-rate` | the same mean within one of nine domains |
| `crm-agent-bench.all_three_rounds` | `pass-hat-3` | tasks that succeed in every round |
| `crm-agent-bench.round_1` | `total-cost`, `crm_agent_bench.mean_*_per_task` | round 1 cost of the whole suite; LLM seconds, tokens and tool calls per task |

- Rates are kept as the source's 0-1 proportions. The overall, round and domain figures cover the same tasks: do not add them up.
- Rates leave out tasks without an eligible verdict, and the file does not say how many. The scheduled task counts (555 and per domain) are details, not sample sizes.
- Only the three-round mean has an uncertainty: the published sample SD, over `num_samples` = 3 rounds. The source gives it in percentage points; it is divided by 100 to match the score, with the original in the details. No interval or standard error is published, so none is added.
- A self-hosted model has no published cost (`null`). It gets no cost result.
- A row whose mean, SD or domain means do not follow from its rounds is reported as a failure.

## Model ids

The model id is the board's own id under the organization the site credits. For 13 of the 16 models that is a reviewed eval-card-registry id. The registry has no exact match for `inkling-small-nvfp4`, `nemotron-3-super-120b` and `nemotron-3.5-lightning-30b`; they are marked `model_id_verified: false`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.crm_agent_bench.adapter
uv run python -m every_eval_ever.adapters.crm_agent_bench.adapter --input-json results.json --commit <sha>
```

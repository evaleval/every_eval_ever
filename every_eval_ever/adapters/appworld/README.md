# AppWorld

Converts the [AppWorld](https://appworld.dev/appworld/leaderboard) official interactive coding-agent leaderboard ([ACL 2024 Best Resource Paper, arXiv:2407.18901](https://arxiv.org/abs/2407.18901), [`StonyBrookNLP/appworld-leaderboard`](https://github.com/StonyBrookNLP/appworld-leaderboard)) into `data/appworld/`.

AppWorld evaluates autonomous coding and tool-use agents across a controllable environment of 9 apps and 457 APIs on two hidden test splits (`test_normal` and `test_challenge`), each stratified into difficulty levels 1–3.

## Records

One `EvaluationLog` per leaderboard submission in `experiments/outputs/_leaderboard.json` (keyed by its immutable upstream submission `id`, e.g. `appworld/77f25849-862250c4`), resolved at the latest commit touching the file. Up to 18 results per submission:

| `evaluation_name` | `metric_id` | Scale / Bounds |
| --- | --- | --- |
| `appworld.<split>.{all,level_1,level_2,level_3}.tgc` | `appworld.task_goal_completion` | `[0, 100]` percent |
| `appworld.<split>.{all,level_1,level_2,level_3}.sgc` | `appworld.scenario_goal_completion` | `[0, 100]` percent |
| `appworld.<split>.all.interactions` | `appworld.mean_interactions` | `[0, +inf)` interactions (lower is better) |

- Split-wide `interactions` is emitted as an `EvaluationResult` on `all` only. Upstream `src/appworld/leaderboard.py` omitted the difficulty filter when collecting per-level interaction logs, causing 24 of 26 published submissions to repeat the split-wide mean under `level 1`–`level 3`; raw per-level `interactions` values are preserved in `score_details.details["upstream_interactions"]` without emitting duplicated level-scoped interaction metrics.
- Agent method (`method.name`, `method.tooltip`) is recorded in `generation_config.generation_args.agentic_eval_config.additional_details`, with `max_attempts=1` reflecting AppWorld's pass@1 single-attempt submission policy.

## Identity & Deployment Axes

- Exact Hugging Face model IDs in `llm.tooltip` (e.g. `meta-llama/Llama-3-70b-chat-hf`, `deepseek-ai/deepseek-coder-33b-instruct`) are preserved as `model_info.id` with `model_availability="open_weights"` and `model_id_verified="true"`.
- Closed API families (`openai`, `anthropic`, `google`) are marked `deployment_type="externally_managed"` / `model_availability="closed_weights"`; third-party OpenAI-compatible gateways carrying non-OpenAI model IDs (e.g. LongjiTech `gpt-5.6-luna`) are filed under `unattributed/<slug>` with `deployment_type="externally_managed"` rather than being misattributed to OpenAI.
- Multiple agent methods sharing one underlying LLM share `model_info.id` and datastore directory while keeping distinct `evaluation_id`s keyed on the submission `id`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.appworld.adapter
uv run python -m every_eval_ever.adapters.appworld.adapter \
    --input-json tests/data/appworld/snapshot.json
```

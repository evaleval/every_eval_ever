# WildBench v2 Leaderboard Adapter

Converts the official **WildBench v2** leaderboard ([ICLR 2025, arXiv:2406.04770](https://arxiv.org/abs/2406.04770), [Allen Institute for AI](https://allenai.org)) into the Every Eval Ever schema.

## Source

- Leaderboard Space: <https://huggingface.co/spaces/allenai/WildBench>
- Dataset: <https://huggingface.co/datasets/allenai/WildBench>
- Primary JSON artifacts:
  - `data_dir/all_stat_wildbench.-1.json` (overall, task-macro, category, pairwise reward, and Elo results for `K=-1`)
  - `model_info.json` (display names and Hugging Face model IDs / vendor links)
  - `data_dir/score.json` (evaluated sample counts and raw 1–10 checklist scores)

Third-party cross-reference columns in `all_stat_wildbench.-1.json` (Arena-Hard, AlpacaEval 2.0, LMSYS Arena Elo) are intentionally excluded because WildBench is not their primary source.

## Emitted Metrics

Each model produces one `EvaluationLog` under `data/wildbench/<developer>/<model>/<uuid>.json` with up to 11 WildBench v2 metrics:

- `wildbench.wb_score` — Overall WB-Score, rescaled from GPT-4o's 1–10 checklist rating via `(score - 5) * 20` on `[-80, 100]`.
- `wildbench.wb_score.task_macro` — Task-weighted macro WB-Score across the 5 task groups on `[-80, 100]`.
- `wildbench.category.{creative_tasks,planning_and_reasoning,math_and_data_analysis,information_advice_seeking,coding_and_debugging}` — Per-category WB-Score on `[-80, 100]`.
- `wildbench.task_macro_reward` — Task-macro pairwise win-rate reward (`K=-1`, averaged across 3 baseline models) on `[-100, 100]`.
- `wildbench.reward_score_avg` — Combined mean of `WB_score.task_macro` and `task_macro_reward.K=-1` on `[-90, 100]`.
- `wildbench.wb_elo` — WildBench Elo rating (unbounded).
- `wildbench.wb_elo_lc` — Length-controlled WildBench Elo rating (`LM=1500`, unbounded).

## Usage

```bash
# Live smoke run
uv run python -m every_eval_ever.adapters.wildbench.adapter \
  --output-dir /tmp/wildbench-smoke/data/wildbench

# Freshness check
uv run python -m every_eval_ever.adapters.wildbench.adapter --emit-source-version

# Offline replay
uv run python -m every_eval_ever.adapters.wildbench.adapter \
  --input-json tests/data/wildbench/snapshot.json \
  --output-dir /tmp/wildbench-offline/data/wildbench
```

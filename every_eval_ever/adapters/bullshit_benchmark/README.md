# BullshitBench Adapter

Converts primary-source v1 (`data/latest/leaderboard.csv`, 55 questions) and v2 (`data/v2/latest/leaderboard.csv`, 100 questions) leaderboards from [`petergpt/bullshit-benchmark`](https://github.com/petergpt/bullshit-benchmark) at a pinned commit SHA into Every Eval Ever records under `data/bullshit-benchmark/`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.bullshit_benchmark.adapter \
  --output-dir /tmp/eee-bullshit-benchmark/data/bullshit-benchmark
```

## Mapping Notes

- **Version separation:** v1 and v2 are kept strictly separate via `evaluation_name` (`bullshit-benchmark-v1` vs `bullshit-benchmark-v2`), `evaluation_id`, and `source_data` (`questions.json` vs `questions.v2.json`).
- **Metrics:** Emits `bullshit_benchmark.avg_score` (0–2, higher is better), `bullshit_benchmark.clear_pushback_rate` (`green_rate`, 0–1, higher is better), and `bullshit_benchmark.accepted_nonsense_rate` (`red_rate`, 0–1, **lower is better**). Refusal and per-grade counts are preserved in `score_details.details`.
- **LLM Judge Panel:** `metric_config.llm_scoring` carries the exact 3-judge panel from `panel_summary.json` (`anthropic/claude-sonnet-4.6`, `openai/gpt-5.2`, `google/gemini-3.1-pro-preview`, `aggregation_method="average"`) and the verbatim no-hint judge prompt extracted via AST from `scripts/openrouter_benchmark.py`.
- **Model Metadata:** `model_availability` is populated from `data/model_metadata/model_params.csv`, and `deployment_type` is `externally_managed` (`inference_platform="openrouter"`). Reasoning effort variants stay distinct via `evaluation_id` and `generation_config.additional_details.reasoning_effort`.
- **Cron readiness:** Supports `--commit latest` and `--emit-source-version` for no-op change detection, and omits volatile leaderboard rank columns so `normalized_hash` stays stable across rerankings.

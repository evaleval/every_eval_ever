# ForecastBench

Converts the [ForecastBench](https://www.forecastbench.org) tournament and baseline leaderboards from [forecastbench-datasets](https://github.com/forecastingresearch/forecastbench-datasets) (CC BY-SA 4.0).

ForecastBench (Forecasting Research Institute, arXiv 2409.19839) scores LLM probability forecasts on questions that had not resolved when the forecast was made. It uses two question types: questions generated from time-series datasets and questions taken from prediction markets. This adapter reads `leaderboards/csv/leaderboard_tournament.csv` and `leaderboard_baseline.csv`, each at the commit that last changed it. ForecastBench retired the baseline board in November 2026, so that board is frozen. Model names, provider, and call options come from `utils/llm` in [forecastingresearch/utils](https://github.com/forecastingresearch/utils), where the Python source is parsed with `ast` and never executed.

## Records

One record per leaderboard row that ForecastBench ran itself, with three results:

| `evaluation_name` | `metric_id` | Questions |
| --- | --- | --- |
| `forecastbench.<board>.overall` | `forecastbench.brier_index` | Overall |
| `forecastbench.<board>.dataset` | `forecastbench.brier_index` | Time-series datasets |
| `forecastbench.<board>.market` | `forecastbench.brier_index` | Prediction markets |

The Brier Index is `(1 - sqrt(difficulty-adjusted Brier score)) * 100`. A score of 100 is perfect, 50 is always answering 50%, and 0 is maximally wrong. Higher is better. Each result has a 95% percentile bootstrap interval (1,999 replicates) and the number of scored forecasts. A dataset question counts once per resolution horizon, so `num_samples` can exceed the number of distinct questions. An interval that does not contain its score is reported as a failure. Intervals can change between nightly rebuilds of the source.

## Identity

- `evaluation_id` = `forecastbench/<board>__<displayed name>/<commit>`.
- The displayed name is in `model_info.name` and in `evaluation_id`. Effort, tools, and token limits stay out of the model id and are placed in `generation_config`.
- A model name with no suffix means different prompts on the two boards. On `tournament`, the market prompt includes the crowd forecast (`zero-shot-with-freeze-values`). On `baseline`, it does not (`zero-shot`). Every record states `prompt_variant` and `market_prompt_includes_crowd_forecast` in `generation_config.additional_details`.
- Developer comes from `helpers.get_developer` or the source's organization, canonicalized through the eval-card-registry. A developer missing from the eval-card-registry is not a failure: the source spelling is kept. Separately, a row whose model name is not in ForecastBench's own model registry (`forecastingresearch/utils`) is reported as a failed row, and the other rows still convert.

## Excluded rows

- External team submissions that ForecastBench did not run itself (many anonymous).
- Human, constant, and ensemble comparison rows.

## Usage

```bash
uv run python -m every_eval_ever.adapters.forecastbench.adapter
uv run python -m every_eval_ever.adapters.forecastbench.adapter --board tournament
uv run python -m every_eval_ever.adapters.forecastbench.adapter --save-raw-json payload.json
uv run python -m every_eval_ever.adapters.forecastbench.adapter --input-json payload.json  # offline replay
```

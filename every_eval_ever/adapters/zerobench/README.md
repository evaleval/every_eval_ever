# ZeroBench

Converts the [ZeroBench](https://zerobench.github.io/) leaderboard (ICML 2026, [arXiv:2502.09696](https://arxiv.org/abs/2502.09696), [`jonathan-roberts1/zerobench`](https://huggingface.co/datasets/jonathan-roberts1/zerobench)) into `data/zerobench/`.

ZeroBench evaluates frontier multimodal reasoning on 100 hard main visual questions (`pass@1`, `pass@5`, and `pass^5` 5/5 reliability) plus 334 subquestions (`pass@1`), embedding its structured dataset inside `<script id="zb-results-data" type="application/json">` on `zerobench.github.io`.

## Records

By default, converts all first-party official evaluations (`ds == "official"`, `EvaluatorRelationship.first_party`), reporting externally reported third-party points (`ds == "reported"`) in `SourceConversionResult.exclusions`. Pass `--include-reported` to also emit externally reported entries (`EvaluatorRelationship.third_party`).

| `evaluation_name` | `metric_id` | Scale & Sample Count |
| --- | --- | --- |
| `zerobench.main.pass_at_1` | `zerobench.pass_at_1` | 0–100 percent, `k=1`, `num_samples=100` |
| `zerobench.main.pass_at_5` | `zerobench.pass_at_5` | 0–100 percent, `k=5`, `num_samples=100` |
| `zerobench.main.pass_hat_5` | `zerobench.pass_hat_5` | 0–100 percent, `k=5` (5/5 reliability), `num_samples=100` |
| `zerobench.sub.pass_at_1` | `zerobench.pass_at_1` | 0–100 percent, `k=1`, `num_samples=334` |

Per-question mean cost (`cost_q`, bootstrap 95% CI `cost_lo`..`cost_hi`), mean tokens (`tokens_q`, `tokens_lo`..`tokens_hi`), and release list prices (`price_in`, `price_out`) are preserved in `score_details.details`.

## Identity & Deployment Axes

- Reasoning mode suffixes (`(think)`, `(thinking)`, `(reasoning)`, `(non-reasoning)`) are separated into `generation_config.generation_args.reasoning` so thinking and non-thinking runs of the same model share `model_info.id` and directory while maintaining distinct `evaluation_id`s.
- Closed API families (`anthropic`, `google`, `openai`, `reka`, `xai`) are marked `deployment_type="externally_managed"` / `model_availability="closed_weights"`; open-weight families (`alibaba`, `meta`, `mistralai`, `nvidia`) are marked `model_availability="open_weights"` / `deployment_type="unknown"`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.zerobench.adapter
uv run python -m every_eval_ever.adapters.zerobench.adapter --include-reported
uv run python -m every_eval_ever.adapters.zerobench.adapter \
    --input-json tests/data/zerobench/snapshot.json
```

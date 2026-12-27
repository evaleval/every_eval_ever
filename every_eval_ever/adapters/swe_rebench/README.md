# SWE-rebench

Converts the [SWE-rebench](https://swe-rebench.com) leaderboard (Nebius AI, [arXiv:2505.20411](https://arxiv.org/abs/2505.20411)) into `data/swe-rebench/`.

SWE-rebench is a continuously refreshed, contamination-resistant software engineering benchmark whose leaderboard page embeds its structured state (`dates`, `problems`, `items[].rangeStats`) in Next.js App Router RSC chunks. By default this adapter converts the leaderboard's active published window (`dates.initialStartIndex` to `dates.initialEndIndex`), where every listed model is evaluated on the same task set.

## Records

One `EvaluationLog` per active model entry (`meta.instance_type == 'model'`). Non-model agent-product entries (`instance_type != 'model'`) are recorded in `SourceConversionResult.exclusions`.

Each log publishes:

| `evaluation_name` | `metric_id` | Scale & Uncertainty |
| --- | --- | --- |
| `swe-rebench.overall.resolved_rate` | `swe_rebench.resolved_rate` | 0–100 percent, reported `sem`, exact window task count `n` |
| `swe-rebench.overall.pass_at_<k>` | `swe_rebench.pass_at_k` | 0–100 percent, `metric_parameters={"k": k}`, task count `n` |
| `swe-rebench.<lang>.resolved_rate` | `swe_rebench.resolved_rate` | Per-language (`go`, `java`, `python`, `rust`, `typescript`), emitted only when >= 2 languages have results |
| `swe-rebench.<lang>.pass_at_<k>` | `swe_rebench.pass_at_k` | Per-language `pass@k`, emitted only when >= 2 languages have results |

Every result carries `aggregation_level` (`overall` or `language:<lang>`), `window_from`, `window_to`, and `runs_count` so overall and per-language rows are never double-counted.

## Identity & Deployment Axes

- Trailing bracketed reasoning-effort suffixes (`[high]`, `[max]`, `[xhigh]`, etc.) are stripped when forming `model_info.id` (`<developer>/<model_slug>`) and the datastore `<model>` directory so multiple reasoning settings of one model share the same model identity and directory.
- The full `modelName` (including effort suffix) is preserved in `model_info.name`, extracted into `generation_config` (`reasoning` / `reasoning_effort`), and kept in `evaluation_id` (`swe-rebench/<developer>/<eval_model_slug>/<agent_version>_<window_from>_<window_to>`), keeping reruns idempotent and separating distinct reasoning settings, date windows, or agent protocols (`tools` vs `text`).
- Developer names come from `item.meta.developer` and are canonicalized through `eval-card-registry` (e.g., `zhipu` -> `zai`, `moonshot` -> `moonshotai`). Model IDs are marked `model_id_verified: "false"`.
- `deployment_type` is `externally_managed` and `model_availability` is `closed_weights` for strictly API-only closed families (`anthropic`, `google`, `openai`, `xai`), and `unknown` otherwise.

## Usage

```bash
uv run python -m every_eval_ever.adapters.swe_rebench.adapter
uv run python -m every_eval_ever.adapters.swe_rebench.adapter --window 2026-07-01:2026-11-01
uv run python -m every_eval_ever.adapters.swe_rebench.adapter \
    --input-json tests/data/swe_rebench/snapshot.json
```

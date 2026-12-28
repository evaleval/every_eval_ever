# MathVista

Converts the official [MathVista Leaderboard](https://mathvista.github.io/) (`mathvista/mathvista.github.io/main/data/results/model_scores.js`, [ICLR 2024 Oral arXiv:2310.02255](https://arxiv.org/abs/2310.02255)) into `data/mathvista/`.

## Records

One `EvaluationLog` per model entry in `score_table`. Non-model reference baselines (`Human Performance*`, `Random Chance`) are excluded via `SourceConversionResult.exclusions`.

Each log publishes all reported `testmini` scores on the source's exact `0–100` percent scale (`metric_id="accuracy"`, `metric_unit="percent"`):

| `evaluation_name` | `source_data` | Scope & Details |
| --- | --- | --- |
| `mathvista.testmini.all` | `AI4Math/MathVista` (`testmini`) | Overall accuracy (`n=1000`, `aggregation_level="overall"`) |
| `mathvista.testmini.<task>` | `AI4Math/MathVista` (`testmini`) | 5 task types (`fqa`, `gps`, `mwp`, `tqa`, `vqa`; `aggregation_level="task:<slug>"`) |
| `mathvista.testmini.<skill>` | `AI4Math/MathVista` (`testmini`) | 7 mathematical reasoning skills (`alg`, `ari`, `geo`, `log`, `num`, `sci`, `sta`; `aggregation_level="reasoning:<slug>"`) |

Unreported breakdown cells (`"-"`) are omitted rather than zero-filled. Unrecognized keys in upstream row objects are preserved in `source_metadata.additional_details.unmapped_source_fields`.

## Identity & Normalization

- Transient leaderboard rank medals (`🥇`, `🥈`, `🥉`) and trailing spaces are stripped from the model label so `evaluation_id` (`mathvista/<slug>/<date>`) remains stable across leaderboard re-rankings; the original label is preserved in `model_info.additional_details.raw_source_model_label` when modified.
- When `Source` is a direct Hugging Face model repository URL (`https://huggingface.co/<org>/<repo>`) whose repository name agrees with the normalized model name (including truncated display names such as `Phi-4-multimodal-ins`), the repository id is preserved in `model_info.id` and `<org>` is canonicalized via `eval-card-registry`. Shared or non-matching Hugging Face URLs are kept only in `source_metadata.additional_details.source_url` to avoid colliding distinct models onto a single repository id.
- `--emit-source-version` hashes the normalized model rows and latest date independently of rank keys.

## Usage

```bash
uv run python -m every_eval_ever.adapters.mathvista.adapter
uv run python -m every_eval_ever.adapters.mathvista.adapter --emit-source-version
uv run python -m every_eval_ever.adapters.mathvista.adapter \
    --input-js tests/data/mathvista/snapshot.js
```

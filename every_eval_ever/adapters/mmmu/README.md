# MMMU & MMMU-Pro

Converts the official [MMMU Leaderboard](https://mmmu-benchmark.github.io/) (`MMMU-Benchmark/MMMU-Benchmark.github.io/main/leaderboard_data.json`, [MMMU CVPR 2024 arXiv:2311.16502](https://arxiv.org/abs/2311.16502), [MMMU-Pro arXiv:2409.02813](https://arxiv.org/abs/2409.02813)) into `data/mmmu/`.

## Records

One `EvaluationLog` per model entry (`info.type` in `proprietary`, `open_source`). Non-model reference baselines (`human_expert`, `random_frequent`) are excluded via `SourceConversionResult.exclusions`.

Each log publishes all scores reported on the source's exact `0–100` percent scale (`metric_id="accuracy"`, `metric_unit="percent"`):

| `evaluation_name` | `source_data` | Scope & Details |
| --- | --- | --- |
| `mmmu.validation.overall` | `MMMU/MMMU` (`validation`) | Overall validation accuracy (`n=900`, `aggregation_level="overall"`) |
| `mmmu.validation.<discipline>` | `MMMU/MMMU` (`validation`) | 6 disciplines (`art_design`, `business`, `science`, `health_medicine`, `human_social_sci`, `tech_eng`) |
| `mmmu.test.overall` | `MMMU/MMMU` (`test`) | Overall test accuracy (`n=10500`, `aggregation_level="overall"`) |
| `mmmu.test.<discipline>` | `MMMU/MMMU` (`test`) | 6 disciplines (`aggregation_level="discipline:<slug>"`) |
| `mmmu-pro.overall` | `MMMU/MMMU_Pro` (`test`) | Overall MMMU-Pro accuracy (`aggregation_level="overall"`) |
| `mmmu-pro.vision` | `MMMU/MMMU_Pro` (`test`) | Vision-only 10-option setting (`aggregation_level="setting:vision"`) |
| `mmmu-pro.standard` | `MMMU/MMMU_Pro` (`test`) | Standard 10-option setting (`aggregation_level="setting:standard"`) |

Every result records `reported_by` (`author` when the split carries `"source": "author"`, otherwise `mmmu_team`). Log-level `evaluator_relationship` is `first_party` when all splits are author-reported, `third_party` when all are MMMU-team evaluations, and `other` when mixed. Unrecognized keys in upstream split objects (for example `DeepSeek-VL2`'s unrendered `validation.vision`/`validation.standard`) are preserved in `source_metadata.additional_details.unmapped_source_fields` rather than silently misclassified.

## Identity & Deployment Axes

- `evaluation_id` is keyed strictly on the raw leaderboard name and date (`mmmu/<slug>/<date>`), keeping reruns idempotent.
- When `info.link` is a direct Hugging Face model repository URL (`https://huggingface.co/<org>/<repo>`), the repository id is preserved in `model_info.id` and `<org>` is canonicalized via `eval-card-registry`. Otherwise models remain `unattributed` unless `--registry-live` resolves an exact canonical id without creating drafts.
- `proprietary` rows set `deployment_type="externally_managed"` and `model_availability="closed_weights"`; `open_source` rows set `deployment_type="unknown"` and `model_availability="open_weights"`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.mmmu.adapter
uv run python -m every_eval_ever.adapters.mmmu.adapter --emit-source-version
uv run python -m every_eval_ever.adapters.mmmu.adapter \
    --input-json tests/data/mmmu/snapshot.json
```

# CharXiv

Converts the official [CharXiv Leaderboard](https://charxiv.github.io/) (`charxiv/charxiv.github.io/main/data/val_result.csv`, [NeurIPS 2024 Spotlight arXiv:2406.18521](https://arxiv.org/abs/2406.18521)) into `data/charxiv/`.

## Records

One `EvaluationLog` per model row in `val_result.csv`. Non-model reference baselines (`Human`, `Random (GPT-4o)` / `Weight == "N/A"`) are excluded via `SourceConversionResult.exclusions`.

The upstream CSV contains two columns named `Overall` (column 4 for Reasoning questions, column 9 for Descriptive questions); the adapter verifies the exact 14-column header before positional extraction and emits all reported scores on the source's exact `0–100` percent scale (`metric_id="accuracy"`, `metric_unit="percent"`):

| `evaluation_name` | `source_data` | Scope & Details |
| --- | --- | --- |
| `charxiv.validation.reasoning.overall` | `princeton-nlp/CharXiv` (`validation`) | Overall reasoning accuracy (`n=1000`, `aggregation_level="overall"`) |
| `charxiv.validation.reasoning.<type>` | `princeton-nlp/CharXiv` (`validation`) | 4 reasoning sub-types (`tc`, `tg`, `nc`, `ng`) |
| `charxiv.validation.descriptive.overall` | `princeton-nlp/CharXiv` (`validation`) | Overall descriptive accuracy (`n=4000`, `aggregation_level="overall"`) |
| `charxiv.validation.descriptive.<type>` | `princeton-nlp/CharXiv` (`validation`) | 5 descriptive sub-types (`inex`, `enum`, `patt`, `cntg`, `comp`) |

Unreported cells (`"-"`) are omitted rather than zero-filled.

## Identity & Deployment Axes

- `evaluation_id` is keyed strictly on the model label (`charxiv/<slug>`).
- `Proprietary` rows set `deployment_type="externally_managed"` and `model_availability="closed_weights"`; `Open` rows set `deployment_type="unknown"` and `model_availability="open_weights"`; `Domain-specific` rows preserve `source_weight_category="Domain-specific"` with `model_availability="unknown"`.
- Models remain `unattributed` unless `--registry-live` resolves an exact canonical id without creating drafts.
- `--emit-source-version` hashes the canonical sorted model rows independently of row ordering.

## Usage

```bash
uv run python -m every_eval_ever.adapters.charxiv.adapter
uv run python -m every_eval_ever.adapters.charxiv.adapter --emit-source-version
uv run python -m every_eval_ever.adapters.charxiv.adapter \
    --input-csv tests/data/charxiv/snapshot.csv
```

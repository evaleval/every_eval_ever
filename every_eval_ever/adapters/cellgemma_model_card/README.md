# CellGemma model card Adapter

Converts the **Benchmark Results** table of the [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) model card (pinned to revision `6212145`, 2026-12-01) into one Every Eval Ever aggregate record under `data/cellgemma-model-card/`.

CellGemma (Google DeepMind, Apache-2.0) predicts how a cell's gene expression changes under a perturbation. The card reports Pearson delta for 32 held-out splits (unseen perturbations, mechanisms, donors, cell lines, cell types and combinations) of 10 public perturbation datasets: Tahoe, EmeraldBay, SciPlex, L1000, Parse, Dong, Nadig/Replogle (4 cell lines), VCC, Norman and TISCH.

## Source Coverage

- 1 record, 32 results, `evaluation_name` `cellgemma_report.<dataset>.<split>`, metric `pearson-delta` on `[-1, 1]`.
- `source_type` is `documentation` and `evaluator_relationship` is `first_party`: these are the developer's own reported numbers, with no per-cell predictions published.
- The card prints each value as `x ± y` and does not say what `y` is, so `y` is kept as text in `score_details.details.reported_plus_minus` rather than as a typed uncertainty. The card's mean-shift baseline for the same split is kept beside it (`mean_shift_baseline`); it is not a model, so it gets no record of its own.
- `source_data` is `other`: the card names each dataset but links none, so each result points at the card's Model Data section.
- Generation settings are the card's stated evaluation setup (`do_sample=True`, `temperature=0.7`, `max_new_tokens=8192`).
- A parse that does not find exactly 32 rows is reported as a failure.

## Usage

```bash
uv run python -m every_eval_ever.adapters.cellgemma_model_card.adapter \
  --output-dir /tmp/eee-cellgemma/data/cellgemma-model-card
# offline: --input-file path/to/README.md
```

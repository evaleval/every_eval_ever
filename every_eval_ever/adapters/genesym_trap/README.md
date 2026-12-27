# GeneSym-Trap Adapter

Converts the nine model runs published with **GeneSym-Trap** ([`sham1011/genesym-trap`](https://huggingface.co/datasets/sham1011/genesym-trap), CC0, pinned to revision `628f7b7`) into Every Eval Ever aggregate records under `data/genesym-trap/`.

GeneSym-Trap asks a system to turn a gene string into the current HGNC gene, or to answer `AMBIGUOUS`, `WITHDRAWN` or `NOT_FOUND`. Inputs include renamed symbols, aliases shared by several genes, Excel-damaged symbols, withdrawn symbols, Ensembl and NCBI Gene IDs, and invented symbols. Answers come from one dated HGNC snapshot (2026-12-09) and are scored by exact matching; no judge model is used.

## Source Coverage

One record per model run (9), from `eval/results/gpu-2026-12-10/`: `summary.csv` lists the runs, and each run folder gives `meta.json`, `score_items_test.json` and `score_lists_test.json`.

| `evaluation_name` | n | metrics |
|---|---:|---|
| `genesym-trap.items` | 3,804 gene strings | `accuracy`, `genesym-trap.silent_wrong_rate`, `genesym-trap.wrong_flag_rate`, `genesym-trap.invalid_rate` |
| `genesym-trap.lists` | 4,146 genes in 200 lists | the same four, plus `genesym-trap.lists_without_silent_error` (n = 200 lists) |
| `genesym-trap.items.<category>` (12) | 73-545 | `accuracy`, `genesym-trap.silent_wrong_rate` |

The four outcome rates add up to 1. Only `accuracy` and `lists_without_silent_error` are higher-is-better.

- Runs: vLLM 0.35.0 on one NVIDIA L40S, 2026-12-10, greedy decoding, thinking off, context 4,096, one request per item (items) or per list (lists), no tools. Models of 14B and below in BF16; the 27-31B models in FP8 (`google/medgemma-27b-text-it` was quantized at load, recorded as `model_info.additional_details.quantization`).
- Strict answer policy, test split only. The dev split, a 120-item subset and two earlier CPU runs in the same dataset are not converted. The two script baselines (`first_match`, `identity`) are not models and are not converted.
- `source_type` is `evaluation_run`: every prediction with the raw model text is in the same folder. They are not re-hosted as `_samples.jsonl`.
- All nine HF repo ids resolved to themselves in the eval-card-registry on 2026-12-20.

## Usage

```bash
uv run python -m every_eval_ever.adapters.genesym_trap.adapter \
  --output-dir /tmp/eee-genesym-trap/data/genesym-trap
# offline, from a local copy of eval/results/gpu-2026-12-10/:
#   --input-dir path/to/gpu-2026-12-10
```

# GeneTuring revisited Adapter

Converts the per-model result tables of **GeneTuring revisited** (Ruslan Rust, Zilkha Neurogenetic Institute, USC; [rustlab1/genomic-hallucinations-revisited](https://github.com/rustlab1/genomic-hallucinations-revisited), pinned to commit `2c57d58`) into Every Eval Ever aggregate records under `data/geneturing-revisited/`.

The study re-asks the 450 published GeneTuring questions (Hou and Ji, 2023; [`vladimire/geneturing`](https://huggingface.co/datasets/vladimire/geneturing)) to 24 models released between June 2023 and November 2026, plus 150 new NCBI Gene / dbSNP questions and a 255-question extended set. All calls went through OpenRouter in November 2026 at temperature 0, with no web search or tools. Replies are scored by the GeneGPT rules (correct, confident wrong, "I don't know", no reply).

## Source Coverage

One record per model (24), 16 results each, read from `models.csv`, `results/summary_by_model.csv`, `results/score_by_task.csv` and `results/v2_summary_by_model.csv`:

| `evaluation_name` | questions | metrics |
|---|---:|---|
| `geneturing` | 450 | `geneturing.score` (mean of task means, with the study's 95% bootstrap interval), `accuracy` (share fully correct), `geneturing.confident_wrong_rate` (lower is better, with its interval) |
| `geneturing.<task>` (9 tasks) | 50 each | `geneturing.score` |
| `geneturing_revisited.ncbi_fresh` | 150 | `geneturing.score`, `geneturing.confident_wrong_rate` |
| `geneturing_revisited.extended` | 255 | `accuracy`, `geneturing.confident_wrong_rate` |

"I don't know" and no-reply shares and the run cost are kept in `score_details.details` of the `accuracy` results, since neither direction is "better" for them.

- `source_type` is `evaluation_run`: the repository publishes every raw reply (`results/raw/`, `results/raw_v2/`). This adapter converts the study's own aggregate tables and does not rescore; no `_samples.jsonl` sidecars are emitted.
- Model ids are pinned to eval-card-registry canonical ids resolved on 2026-12-20 (`CANONICAL_IDS`). `deepseek/deepseek-chat` and `meta-llama/llama-4-maverick` are mapped by hand to the reviewed HF canonicals (`deepseek-ai/DeepSeek-V3`, `meta-llama/Llama-4-Maverick-17B-128E-Instruct`); an OpenRouter id with no pinned entry is reported as a failure.

## Licence and credit

Questions, replies and tables are **CC BY 4.0, Ruslan Rust**; the scripts are MIT. The GeneTuring questions are Apache-2.0 (Hou and Ji). Every record carries the attribution in `source_metadata.additional_details`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.geneturing_revisited.adapter \
  --output-dir /tmp/eee-geneturing/data/geneturing-revisited
# offline, from a local clone:
#   --input-dir path/to/genomic-hallucinations-revisited
```

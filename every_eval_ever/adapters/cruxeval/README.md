# CRUXEval

Converts the [CRUXEval](https://crux-eval.github.io/leaderboard.html) official code-reasoning leaderboard ([ICML 2024, arXiv:2401.03065](https://arxiv.org/abs/2401.03065), [`facebookresearch/cruxeval`](https://github.com/facebookresearch/cruxeval), [`cruxeval-org/cruxeval`](https://huggingface.co/datasets/cruxeval-org/cruxeval)) into `data/cruxeval/`.

CRUXEval evaluates code reasoning, understanding, and execution across 800 Python functions on two complementary tasks: **CRUXEval-I** (input prediction) and **CRUXEval-O** (output prediction).

## Records

One `EvaluationLog` per row in `https://crux-eval.github.io/data.csv`. Scores are preserved on the source `[0.0, 100.0]` percent scale with `Uncertainty(num_samples=800)`. Up to 4 results per row:

| `evaluation_name` | `metric_id` | Temperature | Source Column |
| --- | --- | --- | --- |
| `cruxeval.input_prediction.pass_at_1` | `cruxeval.pass_at_1` | `0.2` | `i@1` |
| `cruxeval.input_prediction.pass_at_5` | `cruxeval.pass_at_5` | `0.8` | `i@5` |
| `cruxeval.output_prediction.pass_at_1` | `cruxeval.pass_at_1` | `0.2` | `o@1` |
| `cruxeval.output_prediction.pass_at_5` | `cruxeval.pass_at_5` | `0.8` | `o@5` |

- Missing cells (`-`, e.g. `pass@5` for `(n=1)` / `(n=3)` API runs) are omitted rather than imputed.
- Chain-of-thought runs (`+cot`) set `generation_args.reasoning = True` (direct prompting sets `False`) and share `model_info.id` and datastore directory with their direct-prompting counterparts while keeping distinct `evaluation_id`s.
- Sample-count overrides (`(n=1)`, `(n=3)`) and upstream verification annotations (`(under verification)`) are preserved in `generation_config.additional_details` and `score_details.details`.

## Identity & Deployment Axes

- Rows linking directly to a Hugging Face model repository (`https://huggingface.co/<owner>/<repo>`) preserve that exact `<owner>/<repo>` as `model_info.id` with `model_availability="open_weights"`, `deployment_type="unknown"`, and `model_id_verified="true"`.
- Rows linking to closed API providers (`openai.com`, `anthropic.com`, Google) use `<provider>/<base-slug>` with `deployment_type="externally_managed"` and `model_availability="closed_weights"`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.cruxeval.adapter
uv run python -m every_eval_ever.adapters.cruxeval.adapter \
    --input-json tests/data/cruxeval/snapshot.json
```

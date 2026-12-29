# LongBench v2

Converts the [LongBench v2](https://longbench2.github.io/) official leaderboard (THUDM, ACL 2025, [arXiv:2412.15204](https://arxiv.org/abs/2412.15204), [`THUDM/LongBench-v2`](https://huggingface.co/datasets/THUDM/LongBench-v2)) into `data/longbench-v2/`.

LongBench v2 evaluates deep long-context understanding and reasoning across 503 multiple-choice questions (8k to 2M words), reporting accuracy (%) across `overall`, difficulty splits (`easy`, `hard`), and context-length splits (`short`, `medium`, `long`) under both direct (without CoT) and Chain-of-Thought (`w/ CoT`) prompting protocols.

## Records

One `EvaluationLog` per model row in `<table id="results">`. Non-model reference baselines (`Human`, `Random`) are recorded in `SourceConversionResult.exclusions`.

Each log publishes up to 12 results (`6 slices × 2 protocols`, omitting `-` cells):

| `evaluation_name` | `metric_id` | Scale & Metadata |
| --- | --- | --- |
| `longbench-v2.overall.direct.accuracy` / `longbench-v2.overall.cot.accuracy` | `longbench_v2.accuracy` | 0–100 percent, `num_samples=503`, `aggregation_level="overall"` |
| `longbench-v2.{easy,hard}.{direct,cot}.accuracy` | `longbench_v2.accuracy` | 0–100 percent, `aggregation_level="difficulty:<split>"` |
| `longbench-v2.{short,medium,long}.{direct,cot}.accuracy` | `longbench_v2.accuracy` | 0–100 percent, `aggregation_level="length:<split>"` |

## Identity & Deployment Axes

- Rows whose model link points to a Hugging Face model repository (`https://huggingface.co/<owner>/<repo>`) take that exact `<owner>/<repo>` as `model_info.id` with `model_availability="open_weights"`, `deployment_type="unknown"`, and `model_id_verified="true"`.
- Google AI Studio links (`?model=<api_id>`) take `google/<api_id>` with `deployment_type="externally_managed"` and `model_availability="closed_weights"`.
- Rows sharing a display name with distinct release dates (e.g., `GPT-4o` `2024-11-20` vs `2024-08-06`) incorporate the release date into `model_info.id` (`openai/gpt-4o-2024-11-20`, `openai/gpt-4o-2024-08-06`) so dated snapshots remain distinct.
- Datastore `<developer>/<model>` paths are derived directly via `datastore_path_components(model_info)`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.longbench_v2.adapter
uv run python -m every_eval_ever.adapters.longbench_v2.adapter \
    --input-html tests/data/longbench_v2/snapshot.html \
    --output-dir /tmp/longbench-v2-smoke/data/longbench-v2
```

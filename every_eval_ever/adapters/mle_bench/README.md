# MLE-bench

Converts the [MLE-bench](https://github.com/openai/mle-bench) leaderboard into `data/mle-bench/`.

MLE-bench gives an ML-engineering agent 75 Kaggle competitions, split by difficulty into Low (22, also called Lite), Medium (38) and High (15). The leaderboard in the repository's README reports, for each agent and model, the percentage of competitions where a run would have won any medal, as the mean and standard error over at least three seeds. The adapter reads both tables in the README at the commit that last changed it.

## Records

One `EvaluationLog` per table row, with four results:

| `evaluation_name` | Split |
| --- | --- |
| `mle-bench.low` | 22 Low (Lite) competitions |
| `mle-bench.medium` | 38 Medium competitions |
| `mle-bench.high` | 15 High competitions |
| `mle-bench.all` | all 75 |

All use `metric_id` `mle-bench.any_medal_percentage` on a 0-100 scale, with the README's standard error as `uncertainty.standard_error`. A footnote on a score (for example "computed by padding incomplete seeds with failing scores") is kept in the result's details.

## Identity and coverage

- `evaluation_id` = `mle-bench/<agent>__<model>[__<setting>]/<date>@<commit>`. A bracketed setting after the model name, such as `gpt-5 (low verbosity/effort)`, is kept as `model_setting` rather than in the model id.
- The developer is the model family's namespace from `helpers.get_developer`, canonicalized through the eval-card-registry; the model id is marked unverified.
- The README's "Additional Leaderboard Submissions" are kept, with `table: additional` and the row's note in `source_metadata`, since the maintainers mark them as not directly comparable.
- Rows that name several models (`o3 + GPT-4.1`, an ensemble) or none (`undisclosed`) are reported as failures, not attributed to one model.

## Usage

```bash
uv run python -m every_eval_ever.adapters.mle_bench.adapter
uv run python -m every_eval_ever.adapters.mle_bench.adapter --input-md README.md --commit <sha>
```

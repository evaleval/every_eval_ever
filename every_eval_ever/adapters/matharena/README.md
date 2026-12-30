# MathArena

Converts [MathArena](https://matharena.ai)'s published model outputs into `data/matharena/`.

MathArena ([paper](https://arxiv.org/abs/2505.23281), [code](https://github.com/eth-sri/matharena), MIT) evaluates models on math competitions held after their training data was collected: AIME, HMMT, BRUMO, SMT, USAMO, IMO, Putnam, Kangaroo, monthly ArXivMath and BrokenArXiv sets, and others. Each model runs several times (usually four) on every problem. Final-answer competitions are graded by answer matching; proof competitions by a judge that awards points. For every competition, MathArena publishes every attempt as a Hugging Face dataset, `MathArena/<competition>_outputs`.

## What is read

- Every `MathArena/*_outputs` dataset at its current revision, except training splits. Only the score, cost and token columns are read, through DuckDB's `hf://` reader, so the transcripts never download.
- The model and competition YAML configs in `eth-sri/matharena` at a pinned commit: the model's API name, display name, release date, creator and whether its weights are open, and the competition's date.

## Records

One `EvaluationLog` per competition and model configuration, with one result:

| Competition kind | `metric_id` | Score |
| --- | --- | --- |
| final answer | `matharena.accuracy` | share of attempts with the gold answer, averaged per problem and then over problems, in percent |
| proof | `matharena.proof_score` | share of available points awarded, averaged over the judges that graded the attempt (USAMO 2025 and IMO 2025 have two) and then the same way, in percent (an ungraded attempt counts as zero) |

Each problem counts once even when an attempt failed to complete. `uncertainty.standard_error` is the binomial standard error over all n attempts, `sqrt(p(1-p)/n)`; matharena.ai shows 1.96 times this as its 95% interval. Scores and intervals match the site for all 86 models shown with an interval on AIME 2026, HMMT February 2026, USAMO 2026 and ArXivMath October 2026.

The result's details carry the number of problems, attempts and runs, mean cost and output tokens per attempt, and `model_released_after_competition` (the config's release date against the competition's date), which matched the site's warning sign for every model on AIME and USAMO 2026. The dataset revision, its licence and the competition date are in `source_data`.

## Identity and coverage

- `evaluation_id` = `matharena/<competition>/<model config>@<dataset revision>`.
- The model name is the config's API name without the setting after `--` (`gpt-5.5--xhigh` gives `gpt-5.5`, setting `xhigh`). Provider route prefixes (`google-ai-studio/`) are dropped. API aliases that have served several models (`deepseek-reasoner`, `deepseek-chat`) are replaced by the config's display name (`DeepSeek-v3.2`). The developer comes from `helpers.get_developer`, falling back to the config's `creator` and then its directory (`gemini/` gives `google`), canonicalized through the eval-card-registry; the model id is marked unverified.
- Some outputs name a config the repository does not have (agent scaffolds, models MathArena has not published a config for). Those records take the name the outputs carry (`GPT-6.2 Astra (max)` gives `GPT-6.2 Astra`, setting `max`), with `model_id_source: matharena_outputs_model_name` and no release date or weights flag.
- `model_availability` comes from the config's `open` flag.
- A model that did not attempt every problem is reported as a failure. matharena.ai fills such gaps with item-response-theory estimates, which are not in the outputs.

## Licensing

Licences differ by dataset and are read from each dataset card (for example `cc-by-nc-sa-4.0` for AIME and USAMO, `cc-by-sa-4.0` for ArXivMath). Each record names its dataset's licence in `source_data` and `source_metadata`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.matharena.adapter
uv run python -m every_eval_ever.adapters.matharena.adapter --competition aime_2026 --save-snapshot snapshot.json
uv run python -m every_eval_ever.adapters.matharena.adapter --input-json snapshot.json
```

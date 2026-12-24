## Automatic Evaluation Log Converters
A collection of scripts to convert evaluation logs from local evaluation frameworks (e.g., `Inspect AI` and `lm-eval-harness`) and public leaderboards (e.g., AlpacaEval) into the unified Every Eval Ever schema.

### Installation

Install dependencies for the converter(s) you need:

```bash
uv sync                   # core dependencies only (includes the lm-eval and deepeval converters)
uv sync --extra inspect   # + Inspect AI
uv sync --extra helm      # + HELM
uv sync --extra all       # + all
```

### Testing a converter

Add a `ConverterCase` to `tests/converter_cases.py` pointing at a log the upstream tool
really wrote, plus the CLI arguments a user would pass, and state what the conversion
should yield. `tests/test_converter_conversion.py` then converts it with the real CLI and
requires the published files to pass `validate` with the semantic checks on and no
warnings — which is what shows a converter's records are submittable, since
`validate_file()` runs with those checks off. There is no test file to write, and nothing
to regenerate when the schema changes.

A case whose converter is behind an optional extra skips when the extra is not installed,
so declaring one costs nothing in the core install.

This does not check semantics: a metric that changes from a percentage to a proportion
upstream passes it. Nor does it see a new upstream release — for that, a script under
`tools/upstream_smoke/` makes the upstream tool produce a log with its own fake-model
mode (`--model dummy` for lm-eval, `--model mockllm/model` for Inspect) and converts
that, on a schedule.

### Naming a metric

`metric_config.metric_id` is what a consumer joins on across sources, so the same
quantity has to reach the same id from every converter. `converters/common/metrics.py`
resolves that: a name the [eval-card-registry][registry] carries is published under the
registry's canonical slug, and anything else under `<harness>.<name>`, marked
`metric_id_status: unregistered` so it claims no global identity. Both forms record the
registry revision they were resolved against.

The map is resolved by hand rather than over the network, because a converter has to run
offline and give the same answer every time. To re-check it against a registry checkout,
and to list the metrics still waiting on an entry:

```bash
uv run python -m tools.verify_metric_ids --seed ../eval-card-registry/seed/metrics.yaml
```

It exits non-zero when a mapped id has left the registry, when a namespaced name has
become resolvable, or when a name resolves to two entries. Adding entries is a pull
request to the registry, not to this repository.

Two rules worth stating, because both are easy to get wrong:

- A parameter the harness spells into the name changes the metric's identity, not its
  scale. HELM's `exact_match@5` is exact match over the best of five completions, and the
  registry gives such metrics a slug of their own (`pass-at-1`, `recall-at-5`), so it
  resolves its bounds from `exact_match` but never that metric's id.
- Keeping two benchmarks' `accuracy` apart is `evaluation_name`'s job. Don't put the
  benchmark in `metric_id`.

[registry]: https://github.com/evaleval/eval-card-registry

### Inspect

The conversion script from `Inspect AI` to the unified schema can be run using `every_eval_ever/converters/inspect/__main__.py`.

Using the `--log_path` argument, you can choose one of three ways to specify evaluations to convert:
- Provide an `Inspect AI` evaluation log with the `.eval` extension (e.g., `2026-02-07T11-26-57+00-00_gaia_4V8zHbbRKpU5Yv2BMoBcjE.eval`)
- Provide an `Inspect AI` evaluation log with the `.json` extension (e.g., `2026-02-07T11-26-57+00-00_gaia_4V8zHbbRKpU5Yv2BMoBcjE.json`)
- Provide a directory containing multiple `Inspect AI` evaluation logs

The exact command for converting an example evaluation log is:

```bash
uv run --extra inspect every_eval_ever convert inspect --log_path tests/data/inspect/2026-02-07T11-26-57+00-00_gaia_4V8zHbbRKpU5Yv2BMoBcjE.json
```

Optional: pass `--supplemental_eval_details path/to/supplemental_eval_details.json` to enrich converted output. `additional_details` maps are extend-only (existing keys are preserved), while synthetic `metric_config` defaults can be overridden for these fields: `evaluation_description`, `lower_is_better`, `score_type`, `level_names`, `level_metadata`, `has_unknown_level`, `min_score`, `max_score`. Use top-level fields (`model_info`, `source_data`, `generation_config`, `agentic_eval_config`) for shared details and `evaluation_results` for per-result metric/score details.

An `evaluation_results` entry selects which results it applies to by either key:

| Key | Selects |
|---|---|
| `evaluation_result_id` | one result — `"<scorer>:<metric>"`, e.g. `choice:accuracy` |
| `evaluation_name` | every result of that evaluation, e.g. `inspect_evals/pubmedqa` |

`evaluation_result_id` wins where both match. An entry with neither key applies
positionally. Convert once without a supplement to see the available keys — a key
that selects nothing is logged as a warning rather than applied.

Example `supplemental_eval_details.json`:

```json
{
  "model_info": {
    "additional_details": {
      "num_parameters": 42000000000
    }
  },
  "source_data": {
    "additional_details": {
      "subset": "full"
    }
  },
  "generation_config": {
    "additional_details": {
      "runner": "inspect"
    }
  },
  "agentic_eval_config": {
    "additional_details": {
      "agent_mode": "tool_use"
    }
  },
  "evaluation_results": [
    {
      "evaluation_result_id": "choice:accuracy",
      "score_details": {
        "details": {
          "notes": [
            "internal-check"
          ]
        }
      },
      "metric_config": {
        "evaluation_description": "custom-accuracy",
        "lower_is_better": false,
        "score_type": "continuous",
        "min_score": 0.0,
        "max_score": 1.0,
        "additional_details": {
          "normalization": "none"
        }
      }
    }
  ]
}
```

Use it with:

```bash
uv run --extra inspect every_eval_ever convert inspect \
  --log_path tests/data/inspect/data_pubmedqa_gpt4o_mini.json \
  --supplemental_eval_details path/to/supplemental_eval_details.json
```


Full manual for conversion of your own Inspect evaluation log into unified is available below:

```bash
usage: __main__.py [-h] [--log_path LOG_PATH] [--output_dir OUTPUT_DIR]
                   [--source_organization_name SOURCE_ORGANIZATION_NAME]
                   [--evaluator_relationship {first_party,third_party,collaborative,other}]
                   [--source_organization_url SOURCE_ORGANIZATION_URL]
                   [--source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL]
                   [--eval_library_name EVAL_LIBRARY_NAME]
                   [--eval_library_version EVAL_LIBRARY_VERSION]

options:
  -h, --help            show this help message and exit
  --log_path LOG_PATH   Inspect evalaution log file with extension eval or
                        json.
  --output_dir OUTPUT_DIR
  --source_organization_name SOURCE_ORGANIZATION_NAME
                        Orgnization which pushed evaluation to the every-eval-
                        ever.
  --evaluator_relationship {first_party,third_party,collaborative,other}
                        Relationship of evaluation author to the model
  --source_organization_url SOURCE_ORGANIZATION_URL
  --source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL
  --eval_library_name EVAL_LIBRARY_NAME
                        Name of the evaluation library (e.g. inspect_ai,
                        lm_eval, helm)
  --eval_library_version EVAL_LIBRARY_VERSION
                        Version of the evaluation library
```

### RAGAS

You can convert a [RAGAS](https://github.com/vibrantlabsai/ragas) evaluation run into the unified schema via `every_eval_ever/converters/ragas/__main__.py`. The input is the CSV a user writes from the run's results DataFrame, which is the documented way to take results out of RAGAS:

```python
result.to_pandas().to_csv("ragas_results.csv", index=False)
```

Each row of the CSV is one evaluated sample: the dataset fields (`user_input`, `retrieved_contexts`, `response`, `reference`, ...) plus one score column per metric. Convert the export as RAGAS wrote it: any further column is read as a metric score column. An index column written by `to_csv` without `index=False` is recognized by its values, the row sequence itself, and dropped; it is never published as a metric. Its values must be exactly the row sequence (0, 1, 2, ...): an export of a filtered frame carries the frame's original index values instead and is rejected by name, so export it again with `index=False` or after `reset_index()`. One CSV becomes one EvaluationLog with one result per metric; the score is the mean of the scores recorded for each sample, skipping samples the metric did not score, which is the same mean RAGAS itself reports for the run, computed while skipping NaN values. The converter writes no JSONL at the level of single samples: RAGAS metrics are graded, and the library reports no correctness judgement for any sample, which a row at that level requires.

RAGAS exports do not record the model under test, so `--model_id` is required and nothing about the model is inferred from the file. `--dataset_name` names the evaluation; it defaults to the export file stem (the file name without its extension). The record's run key is a short hash of the file's bytes: it is the part of the `evaluation_id` that identifies the run, and the identical file produces it under any file name, while distinct export contents produce distinct run keys (up to hash collision). Exports with identical bytes are the same run by this keying, by design.

For example:

```bash
uv run every_eval_ever convert ragas --log_path ragas_results.csv --model_id meta-llama/Llama-3.1-8B
```

```
usage: __main__.py [-h] --log_path LOG_PATH [--output_dir OUTPUT_DIR]
                   --model_id MODEL_ID [--model_name MODEL_NAME]
                   [--dataset_name DATASET_NAME]
                   [--source_organization_name SOURCE_ORGANIZATION_NAME]
                   [--evaluator_relationship {first_party,third_party,collaborative,other}]
                   [--source_organization_url SOURCE_ORGANIZATION_URL]
                   [--source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL]
                   [--eval_library_name EVAL_LIBRARY_NAME]
                   [--eval_library_version EVAL_LIBRARY_VERSION]

options:
  -h, --help            show this help message and exit
  --log_path LOG_PATH   Path to a RAGAS export CSV file (written from
                        EvaluationResult.to_pandas()) or a directory
                        containing export CSVs
  --output_dir OUTPUT_DIR
                        Output directory for converted files
  --model_id MODEL_ID   HF format id of the model under test (e.g.
                        meta-llama/Llama-3.1-8B). RAGAS exports do not
                        record it, so it must be provided manually.
  --model_name MODEL_NAME
                        Display name of the model under test. Defaults
                        to --model_id.
  --dataset_name DATASET_NAME
                        Name of the evaluation dataset. Defaults to the export
                        file stem (the file name without its extension).
  --source_organization_name SOURCE_ORGANIZATION_NAME
                        Name of the organization that ran the evaluation
  --evaluator_relationship {first_party,third_party,collaborative,other}
                        Relationship of the evaluator to the model
  --source_organization_url SOURCE_ORGANIZATION_URL
                        URL of the source organization
  --source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL
                        Logo of the source organization
  --eval_library_name EVAL_LIBRARY_NAME
                        Name of the evaluation library (e.g. inspect_ai,
                        lm_eval, helm)
  --eval_library_version EVAL_LIBRARY_VERSION
                        Version of the evaluation library. It should be
                        extracted in the adapter if available in the
                        evaluation log.
```

### HELM

You can convert HELM evaluation log into unified schema via `every_eval_ever/converters/helm/__main__.py`. For example:

```bash
uv run --extra helm every_eval_ever convert helm --log_path tests/data/helm/commonsense-dataset=hellaswag,method=multiple_choice_joint,model=eleutherai_pythia-1b-v0
```

The automatic conversion script requires following files generated by HELM to work correctly:
- per_instance_stats.json
- run_spec.json
- scenario_state.json
- scenario.json
- stats.json

Full manual for conversion of your own HELM evaluation log into unified is available below:

```bash
usage: __main__.py [-h] [--log_path LOG_PATH] [--output_dir OUTPUT_DIR]
                   [--source_organization_name SOURCE_ORGANIZATION_NAME]
                   [--evaluator_relationship {first_party,third_party,collaborative,other}]
                   [--source_organization_url SOURCE_ORGANIZATION_URL]
                   [--source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL]
                   [--eval_library_name EVAL_LIBRARY_NAME]
                   [--eval_library_version EVAL_LIBRARY_VERSION]

options:
  -h, --help            show this help message and exit
  --log_path LOG_PATH   Path to directory with single evaluaion or multiple
                        evaluations to convert
  --output_dir OUTPUT_DIR
  --source_organization_name SOURCE_ORGANIZATION_NAME
                        Orgnization which pushed evaluation.
  --evaluator_relationship {first_party,third_party,collaborative,other}
                        Relationship of evaluation author to the model
  --source_organization_url SOURCE_ORGANIZATION_URL
  --source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL
  --eval_library_name EVAL_LIBRARY_NAME
                        Name of the evaluation library (e.g. inspect_ai,
                        lm_eval, helm)
  --eval_library_version EVAL_LIBRARY_VERSION
                        Version of the evaluation library
```

## lm-eval-harness

The conversion script from `lm-eval-harness` evaluation logs to the unified schema can be run using `every_eval_ever/converters/lm_eval/__main__.py`.

Using the `--log_path` argument, you can run a command like this:

```bash
uv run every_eval_ever convert lm_eval --log_path tests/data/lm_eval/results_2026-01-21T03-44-18.458309.json
```


Full manual for conversion of your own lm-eval evaluation log into unified is available below:

```bash
usage: __main__.py [-h] --log_path LOG_PATH [--output_dir OUTPUT_DIR]
                   [--source_organization_name SOURCE_ORGANIZATION_NAME]
                   [--evaluator_relationship {first_party,third_party,collaborative,other}]
                   [--source_organization_url SOURCE_ORGANIZATION_URL]
                   [--source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL]
                   [--include_samples] [--inference_engine INFERENCE_ENGINE]
                   [--inference_engine_version INFERENCE_ENGINE_VERSION]
                   [--eval_library_name EVAL_LIBRARY_NAME]
                   [--eval_library_version EVAL_LIBRARY_VERSION]

Convert lm-evaluation-harness output to every_eval_ever format

options:
  -h, --help            show this help message and exit
  --log_path LOG_PATH   Path to results JSON file or directory containing
                        results files
  --output_dir OUTPUT_DIR
                        Output directory for converted files
  --source_organization_name SOURCE_ORGANIZATION_NAME
                        Name of the organization that ran the evaluation
  --evaluator_relationship {first_party,third_party,collaborative,other}
                        Relationship of the evaluator to the model
  --source_organization_url SOURCE_ORGANIZATION_URL
                        URL of the source organization
  --source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL
                        Logo of the source organization
  --include_samples     Include instance-level sample data (requires
                        --log_samples in original eval)
  --inference_engine INFERENCE_ENGINE
                        Override inference engine name (e.g. 'vllm',
                        'transformers'). Auto-detected from model type when
                        possible.
  --inference_engine_version INFERENCE_ENGINE_VERSION
                        Inference engine version (e.g. '0.6.0'). Not available
                        from lm-eval logs, so must be provided manually.
  --eval_library_name EVAL_LIBRARY_NAME
                        Name of the evaluation library (e.g. inspect_ai,
                        lm_eval, helm)
  --eval_library_version EVAL_LIBRARY_VERSION
                        Version of the evaluation library
```

## DeepEval

The conversion script from `DeepEval` test-run logs to the unified schema can be run using `every_eval_ever/converters/deepeval/__main__.py`, or through the main CLI:

```bash
uv run every_eval_ever convert deepeval --log_path tests/data/deepeval/test_run_20261122_001137.json --model_id example/support-agent-7b
```

`--log_path` takes one test-run JSON file — a results-folder export (`test_run_<YYYYMMDD>_<HHMMSS>.json`), the rolling snapshot (`.deepeval/.latest_run_full.json`), or the wrapped `.deepeval/.latest_test_run.json` — or a directory, which is searched recursively for `test_run_*.json` exports plus the rolling snapshot at `.deepeval/.latest_run_full.json`. Files that are not valid test runs are reported as failures, never skipped silently.

DeepEval logs do not record the model under test, so `--model_id` is required; `--model_name` defaults to it. Nothing about the model is inferred from the file.

One test-run file becomes one `EvaluationLog`:

- `evaluation_name` is the run's `datasetAlias`, or the `testFile` stem when the run has no dataset. The record is keyed on the run time the export's file name carries, read as UTC (`evaluation_id` = `<evaluation_name>/<model_id>/<run time>`), so re-converting the same export is idempotent on any machine; the rolling snapshot, whose name carries no time, keys on its file stem instead.
- One `EvaluationResult` per metric in the run's own `metricsScores` summary. The score is the mean of the per-case scores DeepEval reports, with the analytic standard error and standard deviation of those scores as uncertainty, and the run's own pass/fail/error counts in `score_details.details`. The run's case-level outcome counts are carried in `source_metadata.additional_details` (`deepeval_test_passed` / `deepeval_test_failed`). A metric whose every case errored has no score to publish; it is counted in `source_metadata.additional_details.metrics_without_scores` instead.
- Metric names are normalized from DeepEval's display names to snake_case (`Exact Match` → `exact_match`); the verbatim display name is kept in `metric_config.additional_details.deepeval_metric_name`. Bounds are asserted only for `exact_match`, `pattern_match`, `tool_correctness` — the metrics whose own DeepEval implementation deterministically returns a 0/1 verdict or a ratio in [0, 1], verified in DeepEval's source. Judge metrics are left out deliberately (their scores are parsed from a model's output and no range was verified for them here); every other metric keeps unknown bounds, counted in `source_metadata`.
- A metric's threshold is recorded in `metric_parameters` when every case used the same one. The judge model a metric names (`evaluationModel`) is recorded in `metric_config.additional_details.evaluation_model`: the schema's `llm_scoring` block requires the judge's prompt template, which DeepEval run files do not carry, so the typed block is left unset rather than filled with a paraphrase.
- The instance-level sidecar carries one row per (test case, metric) pair with a numeric score, joined to the aggregate result by `evaluation_result_id`. Conversational test cases are counted in `source_metadata` but not expanded into rows: DeepEval scores them per turn, which does not map onto single-turn instance rows. Their scores are already inside the aggregate `metricsScores`.

```bash
usage: __main__.py [-h] --log_path LOG_PATH [--output_dir OUTPUT_DIR]
                   --model_id MODEL_ID [--model_name MODEL_NAME]
                   [--source_organization_name SOURCE_ORGANIZATION_NAME]
                   [--evaluator_relationship {first_party,third_party,collaborative,other}]
                   [--source_organization_url SOURCE_ORGANIZATION_URL]
                   [--source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL]
                   [--eval_library_name EVAL_LIBRARY_NAME]
                   [--eval_library_version EVAL_LIBRARY_VERSION]

Convert DeepEval output to every_eval_ever format

options:
  -h, --help            show this help message and exit
  --log_path LOG_PATH   Path to a DeepEval test-run JSON file or a directory
                        containing test_run_*.json exports
  --output_dir OUTPUT_DIR
                        Output directory for converted files
  --model_id MODEL_ID   HF-format id of the model under test (e.g. meta-
                        llama/Llama-3.1-8B). DeepEval logs do not record it,
                        so it must be provided manually.
  --model_name MODEL_NAME
                        Display name of the model under test. Defaults to
                        --model_id.
  --source_organization_name SOURCE_ORGANIZATION_NAME
                        Name of the organization that ran the evaluation
  --evaluator_relationship {first_party,third_party,collaborative,other}
                        Relationship of the evaluator to the model
  --source_organization_url SOURCE_ORGANIZATION_URL
                        URL of the source organization
  --source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL
                        Logo of the source organization
  --eval_library_name EVAL_LIBRARY_NAME
                        Name of the evaluation library (e.g. inspect_ai,
                        lm_eval, helm)
  --eval_library_version EVAL_LIBRARY_VERSION
                        Version of the evaluation library. It should be extracted in the adapter if available in the evaluation log.
```

## AlpacaEval

```bash
uv run every_eval_ever convert alpaca_eval --output_dir data          # both
uv run every_eval_ever convert alpaca_eval --version v2 --output_dir data
```

Fetches the leaderboards from the upstream `tatsu-lab/alpaca_eval` repository
and converts every model entry; no local log files. Semantically a source
adapter rather than a local-log converter, kept under `converters` to preserve
the existing `every_eval_ever convert alpaca_eval` API. Both AlpacaEval 1.0
(`alpaca_eval_gpt4` judge, `text_davinci_003` baseline) and 2.0
(`weighted_alpaca_eval_gpt4_turbo` judge, `gpt4_turbo` baseline) are supported.

One record per leaderboard entry, with one result per published column:

| Metric | Unit | Scope |
|---|---|---|
| `win_rate` | percent | Share of the 805 instructions where the judge preferred this model over the baseline |
| `length_controlled_win_rate` | percent | Win rate debiased for output length (Dubois et al., 2024) |
| `discrete_win_rate` | percent | Binary win rate, no partial credit for ties |
| `avg_length` | characters | Mean output length in **characters** (`output.str.len().mean()`), for length-bias context, not a quality score |

Scores are published on the scale the registry declares for the metric — `[0,
100]` for `win-rate`, which is what the CSV holds — with `score_scale_divisor`
recording any conversion. Standard errors are the upstream `preferences.sem()`,
so they are recorded as `analytic`, not bootstrap.

Beyond the score tables the converter reads the judge configuration and its
verbatim prompt template, the upstream package version, and one config per entry
(`models_configs/<slug>/configs.yaml`). Those configs are what `identity.py`
resolves each model's repo id, developer, availability and generation settings
from, recording which rung of its ladder fired as `identity_source`; an entry it
cannot resolve is reported as a failure rather than published under a guessed
name. `deployment_type` normally comes from the config's `fn_completions`, but
28 configs record none, and for those the `completions_kwargs` decide it — see
`local_generate_evidence`, which names the deciding kwarg on the record as
`deployment_evidence`.

### Canonical ids

Organization, metric, benchmark and harness ids come from the
[eval-card-registry](https://evaleval-entity-registry.hf.space) through
`helpers/eval_card_registry.py`, which every consumer in this repo shares, and
which reads a vendored snapshot of the registry's read-only list endpoints
(`helpers/data/eval_card_registry.json`). `model_info.developer` is the canonical
organization id while `model_info.id` keeps the HuggingFace namespace the weights
are published under; the registry records both (`meta` and `meta-llama`), so
these are two identities for one organization rather than drift.

A value the registry has no canonical for keeps a namespaced `alpaca_eval.*` id
and says so through `*_registry_strategy`, which also records how much of the
spelling had to be discarded to reach a canonical id. The CLI prints the current
gap list on every run. Refresh the snapshot with:

```bash
uv run python -m every_eval_ever.tools.refresh_eval_card_registry
uv run python -m every_eval_ever.tools.refresh_eval_card_registry --check
```

### Repo ids

The per-model configs are hand-written and the leaderboards are from 2023-2024,
so two things make a repo id in them differ from the id HuggingFace serves today.
Both are corrected after the identity ladder runs, and both change only *how a
repo is spelled*, never *which* repo a record points at:

- **Casing.** `01-ai/Yi-34b-Chat` in a `completions_kwargs` is the same repo as
  `01-ai/Yi-34B-Chat` in a `link`, because repo ids are case-insensitive. A link
  is a URL that resolved for whoever wrote it, so a link's spelling wins.
- **Renames.** `WizardLM` became `WizardLMTeam`, `THUDM` became `zai-org`,
  `cognitivecomputations` became `dphn`, and Meta dropped the `Meta-` prefix from
  the Llama 3.1 repos. The old id still answers via a redirect, so nothing looks
  broken, but the datastore already holds records under the current id from other
  sources and a stale id silently fails to join with them.
  `data/hf_canonical_ids.json` maps the referenced id to the current one, and
  `model_id_as_referenced` keeps the spelling the source used.

A rename applies only to the rungs in `HF_GROUNDED_SOURCES`, and is not
extrapolated to repos HuggingFace would not confirm: `WizardLM/WizardLM-13B-V1.1`
and `WizardLMTeam/WizardLM-13B-V1.1` both answer `401`, so guessing the new
namespace would publish an id that resolves nowhere. `developer` does not follow
the new namespace either, since a redirect cannot distinguish an organization
renaming itself from a repo transferred to someone else.

Refresh the map with (GET-only, unauthenticated — of 135 published repo ids the
last sweep confirmed 124 and left 11 as the source spells them, since `401`
conflates *gated* with *nonexistent*):

```bash
uv run python -m every_eval_ever.converters.alpaca_eval.refresh_hf_canonical_ids
uv run python -m every_eval_ever.converters.alpaca_eval.refresh_hf_canonical_ids --check
```

### Reruns

Two runs over the same upstream ref produce the same `evaluation_id`s, output
directories and record contents, with two repo-wide exceptions: the file name is
a fresh `uuid4()` per write (`helpers/io.py` requires a v4 UUID, so a
content-derived name would have to be a UUIDv5 the validator rejects), and
`retrieved_timestamp` is when the run fetched, one value per leaderboard. So
compare two runs on record contents minus `retrieved_timestamp`, not
byte-for-byte on the tree.

### Options

Beyond the shared converter arguments:

| Option | |
|---|---|
| `--version {v1,v2}` | Which leaderboard. Omit to convert both. |
| `--output_dir PATH` | Defaults to a temporary path, so a smoke run does not write a `data/` tree into the current directory. |
| `--ref REF` | Upstream git ref. Pinning a commit (the default) keeps `evaluation_id` stable across reruns; pass a branch to pick up new submissions. |
| `--save_raw_json PATH` | Write the fetched upstream artefacts to PATH. |
| `--input_json PATH` | Convert from such a snapshot, with no network access. |
| `--no_registry_resolve` | Skip registry resolution; records carry source-derived spellings, marked `registry_disabled`. |
| `--registry_live` | Also query the live registry for values the snapshot cannot place, in side-effect-free `mode=exact`. |

## sayf-eval

[sayf-eval](https://pypi.org/project/sayf-eval/) (`uv pip install sayf-eval`) is a
model-agnostic cybersecurity LLM-evaluation framework
([source](https://github.com/qcri/sayf-eval),
[paper](https://arxiv.org/abs/2609.08765)). Each run writes a canonical
*results record* (`<output_dir>/results/<model>/results_<ts>.json`) that embeds
the full pipeline configuration (decoding params, `<think>` handling,
denominator policy, judge model) and per-task dataset provenance alongside the
scores. The converter maps that record onto the unified schema, producing **one
aggregate log per task** (accuracy, plus CVSS MAD for VSP and micro-F1 for ATE),
with the judge recorded under `metric_config.llm_scoring`.

You produce a record by running sayf-eval; this converter then reads the record
as JSON (it does **not** import sayf-eval). `--log_path` accepts a single
`results_*.json` record or a run output directory (searched recursively for
`results_*.json`).

Each task is routed into its own namespaced collection (`data/sayf-eval-<task>/...`,
one collection per benchmark), while the upstream dataset name is preserved in each
log's `source_data`.

```bash
uv run every_eval_ever convert sayf_eval \
  --log_path outputs/gpt4o \
  --source_organization_name QCRI --evaluator_relationship third_party \
  --collection-prefix sayf-eval- --output_dir data
```

> **Aggregate-only (by design).** sayf-eval is a cybersecurity benchmark whose
> per-sample item text is dual-use and kept private, so this converter emits only
> aggregate score files — never instance-level `_samples.jsonl`. The results
> record contains no prompt/gold/response text, so its output is safe to publish.

```
usage: every_eval_ever convert sayf_eval [-h] --log_path LOG_PATH
                                         [--output_dir OUTPUT_DIR]
                                         [--source_organization_name ...]
                                         [--evaluator_relationship {first_party,third_party,collaborative,other}]
                                         [--source_organization_url ...]
                                         [--source_organization_logo_url ...]
                                         [--collection_prefix COLLECTION_PREFIX]
                                         [--eval_library_name ...]
                                         [--eval_library_version ...]

options:
  --collection_prefix PREFIX   Prefix for the per-task datastore collection
                               (data/<prefix><task>/...): one collection per
                               benchmark. Upstream dataset names are kept in each
                               log's source_data. Default: sayf-eval-.
```

## Harbor

The conversion script from [Harbor](https://github.com/harbor-framework/harbor) evaluation job outputs to the unified schema can be run through the main CLI or via `every_eval_ever/converters/harbor/__main__.py`:

```bash
uv run every_eval_ever convert harbor --log_path tests/data/harbor/sample_job
```

The converter reads Harbor's serialized JSON artifacts directly and requires no optional extra. `--log_path` accepts:

- A Harbor job directory containing `result.json` (plus optional `config.json` and per-trial `<trial_name>/result.json` subdirectories);
- A single Harbor job `result.json` file (sibling trial subdirectories and `config.json` are discovered automatically when `trial_results` is omitted on disk);
- A parent directory containing multiple Harbor job directories (each broken job is reported in a failure report rather than skipped silently).

One `EvaluationLog` is emitted per `(agent, model, dataset)` entry in `JobResult.stats.evals`:

- **Model identity.** Resolved from `TrialResult.agent_info.model_info` (`provider/name`) or the `evals` key when it already carries a `<developer>/` prefix. For agents that record no model (`oracle`, `nop`) or flat model names without a provider prefix, pass `--model_id <developer/model>`.
- **Metrics and bounds.** Emits one `EvaluationResult` per finite entry in `AgentDatasetStats.metrics` and one per entry in `AgentDatasetStats.pass_at_k`. Bounds are asserted for `pass@k` (`[0.0, 1.0]`, guaranteed by Harbor's binary-reward `pass_at_k` implementation) and for names carried in `SHARED_METRIC_BOUNDS`. Generic reward aggregators (`mean`, `min`, `max`, `sum`) and custom reward keys keep unknown bounds (counted in `source_metadata.additional_details.metrics_with_unknown_bounds`).
- **Uncertainty.** Analytic standard error and sample standard deviation are attached only to Harbor's explicit `mean` aggregate (from per-trial rewards, or `reward_stats` when converting aggregate-only `result.json`); all other metrics (`min`, `max`, `sum`, `median`, custom reward metrics) record `num_samples` only. `pass@k` records `num_samples` as the count of distinct eligible tasks when per-trial records are present, and omits `uncertainty` for aggregate-only logs rather than substituting `n_trials`.
- **Instance-level sidecar and ATIF trajectories.** When per-trial `TrialResult` records are present, the converter writes `{uuid}_samples.jsonl` with one row per valid `(trial, aggregate result)` pair. Trials with `<trial_dir>/agent/trajectory.json` (ATIF) are emitted as `interaction_type: "agentic"` (or `"multi_turn"` without tool calls) with full `messages` and `tool_calls`; trials without a trajectory file (or with an unreadable/malformed one, recorded in `metadata.trajectory_load_error`) are emitted as `single_turn`. Under the v0.3.0 `is_correct` rule, `is_correct: true` is emitted only for `pass@k` rows or when all observed trial rewards for that metric are in `{0.0, 1.0}` and neither the metric name nor the reward key is in the graded/continuous denylist; because Harbor logs do not declare whether a custom reward key is binary or graded, an unlisted graded reward whose observed values happen to be only `0` and `1` cannot be distinguished from a binary verdict from logs alone.

```bash
usage: every_eval_ever convert harbor [-h] --log_path LOG_PATH
                                      [--output_dir OUTPUT_DIR]
                                      [--model_id MODEL_ID]
                                      [--model_name MODEL_NAME]
                                      [--dataset_name DATASET_NAME]
                                      [--source_organization_name SOURCE_ORGANIZATION_NAME]
                                      [--evaluator_relationship {first_party,third_party,collaborative,other}]
                                      [--source_organization_url SOURCE_ORGANIZATION_URL]
                                      [--source_organization_logo_url SOURCE_ORGANIZATION_LOGO_URL]
                                      [--eval_library_name EVAL_LIBRARY_NAME]
                                      [--eval_library_version EVAL_LIBRARY_VERSION]
```

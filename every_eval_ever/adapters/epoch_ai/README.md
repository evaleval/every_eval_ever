# Epoch AI Benchmarking Hub adapter

Converts `benchmark_data.zip` from Epoch AI's Benchmarking Hub (the data behind the
Epoch Capabilities Index) into EEE aggregate records in the `epoch-ai-benchmarking`
collection.

```
uv run python -m every_eval_ever.adapters.epoch_ai.adapter --output-dir /tmp/epoch-ai/data/epoch-ai-benchmarking
uv run python -m every_eval_ever.adapters.epoch_ai.adapter --input benchmark_data.zip --output-dir ...
uv run python -m every_eval_ever validate '/tmp/epoch-ai/data/epoch-ai-benchmarking/*/*/*.json'
```

`--input` reads a local zip; otherwise `--url` (default `https://epoch.ai/data/benchmark_data.zip`)
is fetched. `--no-registry-resolve` skips organization resolution.

## What is converted
- `benchmark_metadata.csv` names, per benchmark, its CSV and headline score column and the
  scale (`1.0` = proportion, `0.01` = percent). One log per CSV row, on that column, on that
  scale (`metric_unit` and bounds follow it; nothing is rescaled).
- Other columns of the row go to `score_details.additional_details` verbatim; `Source`, `Source link`,
  `Notes`, `Log viewer` and `Logs` go to `source_metadata.additional_details` as `epoch_*`.
  The model columns (`Model version`, `Organization`, `Country`, `Release date`,
  `Training compute (FLOP)`, `Training compute notes`) go to `model_info.additional_details`
  as `epoch_*`, so every source column is kept somewhere and an excluded duplicate differs
  from the kept row in its Epoch row id only.
- Metric ids: the columns `Accuracy` and `Overall accuracy` map to `accuracy`, `EM` to
  `exact-match` and `Pass@1 score` to `pass-at-1` (the eval-card-registry canonical ids); every other column keeps a
  benchmark-namespaced `epoch-ai.<benchmark>.score`.
- `eval_library` is `inspect_ai` (version unknown) for Epoch's own runs, which Epoch states run
  on Inspect, and `unknown` for external scores.
- `*_external.csv` rows are scores Epoch compiled from elsewhere: `evaluator_relationship=other`.
  Other CSVs are Epoch's own runs: `third_party`. Both are `source_type=documentation`
  (aggregates only; Epoch's Inspect logs are linked, not re-hosted).
- Model id is `<org>/<model>` with a trailing reasoning-effort or thinking-budget
  suffix (`_high`, `_none`, `_16K`, ...) moved to `additional_details` and kept in
  `evaluation_id`. A version that carries a path (`openai/gpt-oss-120b_high`,
  `chutes/Qwen3-8B`, `accounts/fireworks/models/glm-4p6`) keeps only its last segment, records a
  serving provider as `inference_provider`, and is resolved through Epoch's own `model_group` to
  the group's plain spelling of the same model (`fireworks/kimi-k2p5` -> `kimi-k2.5`); the raw
  spelling stays in `epoch_model_version`. Collaborative models whose repository is not under
  the first listed organization use a reviewed override checked against the Hugging Face
  repository (`bigscience/bloom`, `bigcode/starcoder2-*`, `lmsys/vicuna-13b-v1.3`,
  `PRIME-RL/Eurus-2-7B-PRIME`); the full organization list is kept in `epoch_organizations`.
  The organization is resolved through the vendored eval-card-registry
  snapshot (open-weights models use the registry's HF namespace); unresolved names fall back to a
  slug and say so in `org_registry_strategy`. Deployment axes come from `model_metadata.csv`
  `accessibility`.
- `evaluation_id` = `epoch-ai/<benchmark>/<model version>/<Epoch row id or row hash>`; it carries
  nothing archive-wide, so an unchanged row keeps its id across snapshots.
- Archive-level facts (the zip's sha256 and snapshot date) are not written into the records:
  they would change every record's fingerprint whenever any byte of the archive changes, and
  the cron's raw capture already keeps the zip with its sha256. `retrieved_from` records the
  URL a `--url` run fetched.

- An Epoch-run CSV (not `*_external.csv`) that `benchmark_metadata.csv` lists by name (matched on
  letters and digits, e.g. `SWE-Bench verified` / `swe_bench_verified.csv`) but names no file or
  column for takes the column Epoch declares for its other Epoch-run CSVs with exactly the same
  columns, when those all agree (today `Best score (across scorers)`), on the entry's `scale`.
  Those records carry `epoch_score_column_declared: false` in `metric_config.additional_details`.
  On the 2026-11-28 zip this adds SWE-Bench verified (35 rows) and FrontierMath-Erdos (18).

## What is not
- ECI and EDI values are not converted.
- Rows with no `Model version`, or no organization anywhere in the archive, or a blank headline
  score, go to the failure report and make the command exit non-zero.
- CSVs that `benchmark_metadata.csv` gives no score column for are reported as exclusions, except
  the case below.

## Instance level (`--instance-level`, needs `uv sync --extra inspect`)
Epoch-run rows name their Inspect log in `Logs`. With `--instance-level` the adapter downloads
that URL (only that URL; nothing else is tried), converts the samples with the in-tree Inspect
instance-level converter, and attaches them as the record's `detailed_evaluation_results` (and,
for multi-turn or agentic logs, streams their ATIF traces to `<uuid>_traces.jsonl` as
`detailed_traces`).
A companion is attached when the log completed and its model is the row's model. Its samples
are scored by the first scorer that reports the record's headline score (exactly, or at the
published precision when that keeps three or more decimals), or by the log's first scorer when
none does. The companion's `additional_details` record `epoch_log_scorer`,
`epoch_log_score_matches_published` (`true`/`false`) and `epoch_log_scorer_metrics` (that
scorer's metrics in the log, as JSON), so a companion whose log does not reproduce the
published score is marked, not dropped. Otherwise the record is published without one and the
reason is an exclusion (`<evaluation_id>#inspect-log`) in the failure report; that never changes
the exit code. Logs over `--max-log-mb` (default 1024; 0 = no limit) are skipped. Each log's URL
and sha256 go to the raw-capture manifest as a pointer, not the bytes.

Two options spread the downloads over several runs; a record either option leaves out is an
exclusion, not a published record without its companion:
- `--skip-published REPO_ID` leaves out records whose companion is already in that datastore
  dataset with the same log URL and scores, without downloading the log.
- `--max-download-gb N` starts no new download once N GB have been downloaded; the first log
  of a run is always admitted, whatever its size. Records whose logs are left over are
  deferred. Logs are tried in an order shuffled by `--seed` (default: the UTC date), so a
  later run reaches them.

Most logs are not publicly downloadable: Epoch's production buckets answer 403, and
`logs.epoch.ai` sits behind a CAPTCHA. The daily cron passes `--instance-level --max-log-mb 0
--max-download-gb 10 --skip-published evaleval/EEE_datastore`, so it works through the
downloadable logs 10 GB at a time and afterwards fetches only new or changed ones.

## Licensing
Epoch's terms (https://epoch.ai/benchmarks/use-this-data#licensing): Epoch AI's own data is CC BY
4.0, and data "sourced from external projects ... retains its original licensing". Epoch-run
records carry `license: CC-BY-4.0`. External records carry no blanket licence: they have
`epoch_contribution_license: CC-BY-4.0` for Epoch's compilation and notes, a `license_note`
saying the score keeps the original source's licence, and the source in `epoch_source`. Epoch's
citation is on every record.

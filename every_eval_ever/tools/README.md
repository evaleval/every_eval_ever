# EEE -> HF Community Evals

Built and maintained by Harsha Nelaturu · EvalEval Coalition · June 2026.

Use `every_eval_ever/tools/hf_community_evals.py` to review one EEE datastore collection, generate
local HF Community Evals YAML previews, audit existing scores/open PRs, and
optionally open PRs after explicit approval.

## Quick Start

Use `uv run` for all commands.

```bash
uv run python -m every_eval_ever.tools.hf_community_evals MMLU-Pro \
  --datastore evaleval/EEE_datastore@main
```

This will cache the results for this particular collection and if you would like to force a fresh rebuild:

```bash
uv run python -m every_eval_ever.tools.hf_community_evals MMLU-Pro \
  --datastore evaleval/EEE_datastore@main \
  --force
```

The positional argument is a collection stem. It must resolve exactly to:

```text
https://huggingface.co/datasets/evaleval/EEE_datastore/flat/indexes/by_collection/<collection>.jsonl
```

## Outputs

For `MMLU-Pro`, outputs are written under:

```text
outputs/community_evals_converter_MMLU-Pro/
```

Important output files:

- `manifest.json`: converted candidate records plus skipped/error metadata.
- `review.json`: full review result, duplicate audit findings, audit errors,
  and PR readiness.
- `yamls/<owner>/<model>/.eval_results/<benchmark>.yaml`: local YAML previews.

`outputs/` is ignored by git. Use these files for inspection, not as merge
inputs.

## Review Behavior

The tool:

- downloads the collection JSONL and referenced aggregate objects from the HF
  datastore;
- validates object hashes and optional sizes;
- scans each aggregate record for supported HF benchmark datasets;
- writes YAML entries using the datastore object HF URL as `source.url`;
- keeps flat datastore provenance, including instance-level references when
  present;
- checks model repo existence on Hugging Face;
- audits every existing `.eval_results/*.yaml` file on model `main`;
- audits changed `.eval_results/*.yaml` files in open PR refs;
- compares by dataset/task content, not YAML filename.

Supported benchmarks in this workflow are:

- `mmlu_pro`
- `gpqa`
- `hle`
- `gsm8k`
- `ifbench`
- `lexam`

Results from the `hfopenllm_v2` collection are never proposed: the Open LLM
Leaderboard v2 is archived and unmaintained.

## Resume And Force

Default reruns reuse exact-match local outputs:

- matching completed `review.json`: skips collection downloads, model checks,
  and duplicate audit;
- matching pre-audit `manifest.json`: skips collection downloads and model
  checks, then resumes at duplicate audit.

The cache must match collection name, datastore input, and HF-check mode.
Invalid exact-match cache files are hard errors. Use `--force` when you want to
ignore the cache and rebuild from the datastore.

## TUI
The final report has:

- `Community Evals Converter`: summary counts.
- `Needs Attention`: capped triage table for blockers and exclusions.

`Needs Attention` uses:

- `Issue`: `audit_error`, `score_conflict`, `already_present`,
  `missing_hf_model`, or `skipped`.
- `Model`: model repo or aggregate model id.
- `Details`: reason or score comparison.
- `Action`: `exclude`, `block entry`, `block all`, or source line.
- `Where`: terminal hyperlink to the HF model PR/file or HF datastore blob URL.

Repeated same-score `already_present` findings are summarized as one count row.
Full details remain in `review.json`.

## PR Submission

The tool only opens PRs after both prompts succeed:

1. Type exactly:

   ```text
   OPEN PRS
   ```

2. Enter a non-empty commit message.

Only `status = ready` entries are submitted.

Excluded statuses:

- `already_present`: same score already exists.
- `score_conflict`: different score already exists.
- `missing_hf_model`: model repo does not resolve on HF.
- `audit_error`: candidate-scoped audit failure.

Candidate-scoped audit errors block only that candidate. Audit errors without a
manifest entry block all PR submission.

# Migrating stored 0.3.0 results to 0.4.0

`every_eval_ever/tools/migrate_v040.py` rewrites results stored at an older schema
version — `0.3.0` is the usual case — into the bundled schema version, in place. A
result is one aggregate file in the datastore layout
(`data/<collection>/<developer>/<model>/<uuid>.json`) with its optional
`<uuid>_samples.jsonl` companion; either may carry one compression suffix, which the
rewritten file keeps. Any aggregate or samples row whose `schema_version` is a version
number no newer than the bundled one is accepted (samples rows may spell it
`instance_level_eval_<x.y.z>`).

```bash
# Dry run (the default): report what would change, write nothing
uv run python -m every_eval_ever.tools.migrate_v040 'data/*/*/*/*.json'

# Dry run, also saving a JSON report of every result and failure
uv run python -m every_eval_ever.tools.migrate_v040 'data/*/*/*/*.json' --report report.json

# Replace the files
uv run python -m every_eval_ever.tools.migrate_v040 'data/*/*/*/*.json' --write
```

Arguments are aggregate files or quoted glob patterns; a directory is rejected. A glob
may also match companion files (`'data/*/*/*/*.json*'` picks up compressed aggregates
too) — they are migrated through their aggregate.

## What it changes

In each evaluation result of the aggregate:

| Before | 0.4.0 |
|---|---|
| `evaluation_timestamp` | `evaluation_results_timestamp` |
| `score_details.details` | merged into `score_details.additional_details`; where both state a key, the `additional_details` value is kept and the tool says so |
| `metric_config.llm_scoring` (object) | the JSON string `metric_config.additional_details['llm_scoring']` |
| `generation_config.generation_args.agentic_eval_config`, `.eval_plan`, `.eval_limits` (objects) | JSON strings under the same keys of `generation_config.additional_details`; an object with nothing set produces no entry |

In the companions:

- Legacy sibling `_samples.jsonl` companions are rewritten to
  `flat/objects/<u[:2]>/<u[2:4]>/<run_uuid>_items.jsonl.zst` (default zstd level 10),
  every row is stamped with `run_uuid`, `evaluation.is_correct` and `messages` are dropped,
  `detailed_evaluation_results.file_path` is updated to the flat path with
  `hash_algorithm: "sha256"` and recomputed stored-bytes `checksum` and `total_rows`,
  and the legacy sibling file is removed transactionally on commit.
- A missing `detailed_evaluation_results.item_score_type` is set: `binary` only when
  every row's score is 0 or 1 and every row's metric is one the library recognises as a
  binary item metric, otherwise `continuous`.
- The `messages` of every `multi_turn` or `agentic` samples row move to
  `flat/objects/<u[:2]>/<u[2:4]>/<run_uuid>_traces.jsonl.zst`, declared under `detailed_traces`.
  Each row holds `run_uuid` and an ATIF trajectory built from one rollout's `messages` with
  `helpers.traces.trace_from_messages`, with the aggregate's `model_info.name` as
  `agent.model_name`. A rollout is a `sample_id` together with the samples row's
  `metadata.epoch`; the first samples row of a rollout supplies the messages, and the
  epoch becomes the trace row's `rollout_id`. The samples rows gain no `rollout_id`: the
  converter that wrote them may have stored a score reduced across epochs, so they stay
  sample-level rows, keep `metadata.epoch`, and each joins every trace of its sample. The stored rows
  do not say which agent ran, so `agent.name` and `agent.version` are `unknown`; because
  it comes from stored messages, a derived trace has no timestamps or token metrics, the
  row has no `scores`, and it is marked `additional_details.derived_from`.
- `answer_attribution[].turn_idx` is replaced. On a row whose messages moved to a trace
  it becomes `step_id`, the trace step holding the message with that `turn_idx`, and a
  `source` of exactly `messages[<turn_idx>].content` becomes
  `trace.steps[<step_id>].message` (a `source` naming a tool message is left as stored,
  since its content is an observation of the step). On a row without messages a
  `turn_idx` of 0 is dropped.

A result is reported `FAILED`, and left as it was, rather than lose part of a
transcript: when rows of one rollout carry different `messages`, when a `multi_turn` or
`agentic` rollout has no messages, when a `turn_idx` names no message or several, when
it is not 0 on a row without messages, and when a row carries `messages` in a record
that is already at 0.4.0 or already has a traces file.

Nothing a record does not state is filled in, with one exception. Records stored
before 0.3.0 predate the deployment metadata 0.3.0 made required. For those, a missing
`model_info.additional_details.deployment_type` or `model_availability` (on the
evaluated model or on an `llm_scoring` judge) is written as `unknown` and noted in the
report. That records an unknown, not a guess, and an existing value is never
overwritten.

## Safety

- Nothing on disk changes without `--write`.
- Every rewritten result — aggregate and companions together — is validated with the
  datastore's semantic checks before any original is replaced. A result that cannot be
  migrated without guessing, or that does not validate, is reported `FAILED` with the
  validator's messages and its files as they were.
- A result that needs no change is reported `unchanged`. A record whose
  `schema_version` is missing, is not a version number, or is newer than the bundled
  version is a failure.
- Exit status: `0` when no result failed, `1` when any did, `2` on bad usage.

## Reading the output

One line per result, then a summary (abbreviated here):

```text
would migrate: data/judge-bench/demo-org/demo-model/8d4e2b90-….json: agentic_eval_config x1, eval_limits x1, eval_plan x1, evaluation_results_timestamp x1, llm_scoring x1, schema_version x1, score_details.additional_details x1
Summary (dry run, nothing written): 1 result(s): 1 would migrate, 0 unchanged, 0 failed; samples rows rewritten 0; traces 0; aggregate changes: …
```

The line also reports the samples rows rewritten, the `item_score_type`, the number of
traces derived, validator warnings, and any stored value that was dropped. When results failed, a `Failure reasons` list follows the summary: each
reason, how many results it affected, and one example path. Check all of it before
opening a datastore PR.

`--report PATH` writes the same account as JSON: the target schema version, whether
files were written, the totals by status, the failure tally, and per result its path,
status, change counts, notes, row and trace counts, and failure messages.

# Normalization repair (one-time)

`every_eval_ever/tools/repair_normalization/` rewrites datastore records that
adapters published before their normalization fixes: developer and org ids,
run settings glued onto model ids, sentinel values and invented bounds, metric
and benchmark ids, and duplicate copies. Each affected collection has a
`fix_record` in its adapter's `repair.py` (listed in `core.COLLECTION_REPAIRS`).

```bash
# Plan one collection from the Hub and write a report; commits nothing.
uv run python -m every_eval_ever.tools.repair_normalization --collection hle

# Plan against a local mirror of data/.
uv run python -m every_eval_ever.tools.repair_normalization \
  --collection bfcl --local-data /path/to/mirror/data

# Commit every collection's repair.
uv run python -m every_eval_ever.tools.repair_normalization --all --write
```

For every aggregate the plan is one of `unchanged`, `rewrite` (written under a
fresh UUID at its corrected path, sidecars moved, old files deleted in the same
commit), `delete` (unattributable, or a duplicate of an earlier record with the
same model id and content) or `failed` (left in place and listed in the
report: the fixer cannot correct it from the record alone, or the corrected
record does not pass the validator without warnings). The command exits 1
when any record failed.

Run it from GitHub with the `Normalization repair` workflow, once, after the
first scheduled ingestion that used the fixed adapters: the fresh records then
already sit at their corrected paths, and de-duplication keeps them over the
rewritten copies. Dispatch without `write` first and read the report.

---
name: eee-datastore-pr-review
description: >-
  Review and repair pull requests on the evaleval/EEE_datastore Hugging Face
  dataset. Use when given an EEE_datastore discussion or PR URL, asked to run
  or reproduce `/eee validate changed`, resolve EEE validator errors or
  warnings, research model deployment_type or model_availability, review
  submitted `_items.jsonl.zst` (legacy `_samples.jsonl`) or `_traces.jsonl.zst`
  (conversation and agent transcript) files across the three EEE datastores,
  migrate stored 0.3.0 records to 0.4.0, edit the changed datastore records,
  rerun the bot, or prepare canonical-registry follow-ups.
---

# Review and repair an EEE datastore PR

Produce the smallest source-backed change that makes the existing PR both
validator-clean and semantically correct. Treat a green validator as necessary,
not sufficient.

## Operating contract

- Treat the current checkout's schemas and `REGISTERED_CHECKS` as the local source
  of truth. Treat the newest bot result for the current PR head as the remote gate.
- Report what the source establishes. Never invent metadata, clamp a score into its
  declared bounds, or change a value merely to silence the validator.
- Make `unknown` a researched conclusion, not a default. Record which relevant
  surfaces were checked before retaining it.
- Distinguish absent record metadata from unavailable source evidence. A missing or
  null `model_info.additional_details` object means the record needs investigation;
  it does not establish either axis as `unknown`.
- Keep work on the supplied `refs/pr/<number>` ref. Do not open a replacement PR for
  another repair round.
- If asked only to review, prepare a patch and findings without uploading or
  commenting. If asked to fix, update the supplied PR, trigger its validator, and
  iterate on that same ref.
- Ask the operator before a policy decision: minting a new canonical id, changing a
  schema/validator rule, dropping non-trivial data, choosing an ambiguous metric or
  bound, or making another structural change. Do not hide such a choice in a data
  repair.

## Load the live EEE rules

Before editing, read these sibling references:

- `../eee-dataset-conversion/reference/datastore-gate.md`
- `../eee-dataset-conversion/reference/fields.md`
- `../eee-dataset-conversion/reference/datastore-submission.md`
- `../eee-dataset-conversion/reference/verification.md`

Read `reference/model-deployment.md` whenever either model deployment axis is
missing, stale, invalid, or suspicious. Read `reference/traces.md` whenever
the PR adds or changes a `_traces.jsonl` file, and
`../eee-dataset-conversion/reference/traces.md` for what such a row is. Read
`../eee-dataset-conversion/reference/registry.md` when an id is unresolved or a
registry update is requested. Load the full `eee-dataset-conversion` skill when the
repair also changes an adapter or regenerated output.

Re-read the allowed deployment values from
`every_eval_ever/validator/validation_core.py` and the live schema. Existing records
and old bot comments may use obsolete vocabularies.

## Workflow

### 1. Establish the exact PR state

1. Parse the dataset repo and discussion number from the supplied URL.
2. Fetch the discussion details, commit history, current head, base ref, file diff,
   conflicts, and every validator comment. Prefer Hugging Face's API or
   `huggingface_hub` over scraping rendered HTML.
3. Select only the newest completed bot run whose fingerprint or head matches the
   current PR. Older green runs describe older data or validator versions.
4. Check out `refs/pr/<number>` in a dedicated datastore worktree or temporary clone.
   Preserve the contributor's branch and unrelated changes.
5. Diff the PR head from its merge base with `main`. Inventory added, modified,
   renamed, and deleted paths. In v0.4.0+, one evaluation run is up to three files
   linked by `run_uuid`: `data/<collection>/<dev>/<model>/<uuid>.json` in
   `EEE_datastore`, plus optional `flat/objects/<aa>/<bb>/<uuid>_items.jsonl.zst`
   in `EEE_datastore_items` and `flat/objects/<aa>/<bb>/<uuid>_traces.jsonl.zst`
   in `EEE_datastore_traces` (legacy pre-0.4.0 `_samples.jsonl` may sit beside the
   aggregate or in `EEE_datastore_items`). Include every companion in the review.

Record the PR head commit and bot schema/compatibility version in the review notes.
If the bot and local schema differ, label their disagreement as version skew and
investigate it explicitly.

### 2. Reproduce the gate locally

Run the current EEE CLI against changed aggregate, items, and traces files using
`--repo-root` and the matching `--mode` (`staging` for local combined trees,
`companion` for standalone companion repos, or `aggregate-only` to verify remote
Hub companion metadata).

Use:

```text
uv run python -m every_eval_ever validate --repo-root <checkout> --mode staging
uv run python -m every_eval_ever.check_duplicate_entries <relevant files>
```

Capture the full output and exit status. Do not rely on Pydantic model construction
or `validate_file()` alone; those can omit semantic checks. If current `main` and the
deployed bot disagree, reproduce both versions when practical and fix toward the
current schema without silently degrading data for an old bot.

### 3. Triage before editing

Group findings by root cause rather than by file. For each group, record:

- affected paths and exact model/result identities;
- local and bot messages;
- whether the issue is mechanical, schema-semantic, or content-semantic;
- the source evidence needed for a correct fix;
- proposed change and confidence.

Inspect content even when the validator omits it. At minimum check suspicious zeroes,
score scale and bounds, metric identity, `source_data`, duplicate overall/subtask
aggregates, stable `evaluation_id`, model identity, answer leakage, and companion
pairing. An out-of-range score requires finding the source scale or source value; do
not cap, clamp, or round it into validity.

Inspect the raw JSON before constructing an `EvaluationLog`. The model layer may
auto-fill absent deployment keys with `unknown`, hiding whether the contributor
actually supplied `additional_details`, supplied only one axis, or supplied neither.

**Check which schema version the record claims.** On a record stamped `0.4.0` or
later the gate rejects the keys 0.4.0 removed (`score_details.details`, an object
`metric_config.llm_scoring`, a per-result `evaluation_timestamp`). It does not look for
them on a record stamped with an older `schema_version`, so new data arriving at an old
version should be regenerated rather than reviewed field by field. Records that are
already stored at an older version are rewritten with the migration tool, not by hand —
see "Migrating 0.3.0 records" below. Where things live now:

| Information | Where it belongs |
|---|---|
| Per-score extra details | `score_details.additional_details` |
| LLM judge configuration | `metric_config.additional_details['llm_scoring']` (a JSON string) |
| Per-result run time | `evaluation_results[].evaluation_results_timestamp` |
| Agent tools / plan / limits | `generation_config.additional_details` keys `agentic_eval_config`, `eval_plan`, `eval_limits` (JSON strings) |

Decode the JSON-string entries and read them: the gate checks only a judge's
deployment metadata inside them. For a
judge, confirm the model identity and that `input_prompt` is the source's real template
rather than a paraphrase. A samples file must come with
`detailed_evaluation_results.item_score_type`; confirm it matches how the source scores
items — the validator rejects `binary` over a score that is not 0 or 1, but accepts
`continuous` over a file of nothing but 0s and 1s.

**Read the samples rows of multi-call samples.** A samples row says what was graded
and holds no transcript. For `multi_turn` and `agentic` rows the validator settles the
shape and the join to the traces file; check by reading that `output`, where set, is
the final answer of the row's trace, and that each `answer_attribution[].step_id`
names a step containing the extracted value.

**Read the traces.** A `_traces.jsonl` file holds the transcript of one rollout — one
attempt at one sample — per row, for samples that took more than one model call and
whose transcript the source kept.
It is the most likely place in a PR for leaked secrets and mismatched data. The
validator checks its shape and its joins, not its content — apply
`reference/traces.md` to a sample of rows from every changed file.

#### Migrating 0.3.0 records

`every_eval_ever.tools.migrate_v040` rewrites results stored at an older schema version
(`0.3.0`, usually) to the bundled one in place. It takes aggregate files or quoted
globs in the datastore layout (not directories) and reports what it would change unless
`--write` is given; `--report` also saves that account as JSON:

```text
uv run python -m every_eval_ever.tools.migrate_v040 'data/*/*/*/*.json'
uv run python -m every_eval_ever.tools.migrate_v040 'data/*/*/*/*.json' --report report.json
uv run python -m every_eval_ever.tools.migrate_v040 'data/*/*/*/*.json' --write
```

For each result it renames the fields in the table above, stamps `run_uuid` on the
aggregate and companion rows, drops `evaluation.is_correct` from samples rows,
rewrites legacy sibling `_samples.jsonl` to `flat/objects/<aa>/<bb>/<uuid>_items.jsonl.zst`
with `hash_algorithm: "sha256"` and recomputed stored-bytes `checksum` and `total_rows`,
adds a missing `item_score_type`, and moves the `messages` of every `multi_turn` and
`agentic` samples row into `flat/objects/<aa>/<bb>/<uuid>_traces.jsonl.zst`, restating
each `answer_attribution[].turn_idx` as the `step_id` of the trace step that holds that
message. Every rewritten result is validated with the semantic checks before any file
is replaced; one that fails, or that could not be migrated without losing part of a
transcript, is reported `FAILED` with the reasons and left untouched, and the command
exits `1`. `every_eval_ever/tools/README.md` lists every change and every failure case.

Review a migration PR for what the tool had to decide, not for the renames:

- **`item_score_type`.** The tool writes `binary` only when every score is 0 or 1 *and*
  the result's metric name is one the library recognises as a binary item metric;
  anything else becomes `continuous`. Check the value against how the source scores
  items.
- **Derived traces.** They are built from stored messages, so they carry no
  timestamps, token metrics or per-rollout `scores`, give `unknown` as the agent's name
  and version, and are marked `additional_details.derived_from`. A rollout is a
  `sample_id` plus the samples row's `metadata.epoch`, which those samples rows gain
  as `rollout_id`; rows without that key collapse to one rollout per sample. Compare a
  few traces with the pre-migration `messages` (the base revision of the PR): same
  turns, in order, with each tool result on the step that made the call.
- **Restated attributions.** Where a row had `answer_attribution[].turn_idx`, open
  the trace step its `step_id` now names and confirm it holds `extracted_value`.
- **Nothing left behind.** No migrated samples row carries `messages` or `turn_idx`,
  and the samples file shrank by about the size of the new traces file.
- **`FAILED` results.** A result whose rollout rows held different `messages`, or
  whose `turn_idx` named no single message, is left as stored. Those need a human
  decision, not a hand edit that picks one transcript.
- **Notes in the tool's output.** A line mentioning a dropped `details` key or a
  checksum that did not match before migration names a stored value that was already
  inconsistent. Carry it into the review report.

### 4. Research ambiguous metadata

For deployment warnings, apply `reference/model-deployment.md` to each exact model
variant and evaluation run. Determine the two axes independently. Do not infer one
from the other, from the developer folder, or from a provider-wide rule.

Search all relevant primary surfaces before choosing `unknown`: record payload and
run config, generating adapter, pinned model card, evaluator methodology, paper and
appendix, source repository, and official API/release documentation. Use current web
research where facts may have changed, but pin the evidence revision or date relevant
to the submitted evaluation.

Batch models only after proving that they share the same evidence. Keep an evidence
table with raw model label, canonical model id, both decisions, source URL/revision,
and confidence.

### 5. Make the repair

- Edit only files implicated by a finding. Avoid mass reformatting unrelated data.
- Preserve UUID filenames and stable evaluation identities unless identity itself is
  the defect.
- When `model_info.additional_details` is absent or null, create the object only after
  researching both axes. When it already exists, merge the researched keys without
  discarding unrelated source metadata.
- Keep `additional_details` values as strings. Add concise evidence/provenance there
  when the source has no typed home and the decision would otherwise be opaque.
- If generated records are wrong, fix or prepare the generating adapter in the code
  repo as well; otherwise the next refresh will restore the defect. Keep adapter code
  out of the datastore PR and cross-link its separate PR.
- Review the resulting diff for accidental deletion, unrelated churn, and a mechanical
  replacement applied to semantically different models.

### 6. Verify the repaired head

Rerun the local validator and duplicate checker, then repeat the content spot-check.
Require every changed file and companion to pass. Review warnings even if the command
or bot says “Ready to Merge.”

Compare the final changed-path inventory with the initial inventory. Explain every
new path, deletion, identity change, or source-value change in the decision log.

### 7. Update and monitor the existing PR

When the task authorizes a fix, upload exact add/delete operations to the existing
`refs/pr/<number>` with `huggingface_hub.HfApi.create_commit`; set the current PR head
as `parent_commit` so concurrent updates fail instead of being overwritten. Never set
`create_pr=True` for a repair round.

After the commit lands:

1. Comment `/eee validate changed` on the same discussion with
   `HfApi.comment_discussion`.
2. Monitor until a completed run matches the new head/fingerprint.
3. Re-read every error and warning, repair locally, and repeat on the same ref.
4. Stop only when both the current local CLI and matching bot run are clean, or when a
   genuine policy/ambiguity/auth/conflict blocker needs the operator.

Do not post claims or comments on the contributor's behalf during a review-only task.

### 8. Handle registry work without inventing a registry

Resolve model, benchmark, metric, harness, and organization ids against the registry
when a resolver or registry checkout exists. Search existing canonicals and aliases
before proposing anything new.

If the registry repository and its contribution workflow are available:

1. Read its `AGENTS.md`, `CONTRIBUTING.md`, and registry skill.
2. Add an alias to an existing canonical when evidence supports it.
3. Ask the operator before deliberately creating a new canonical.
4. Validate in that repo and open a separate registry PR; cross-link it with the data
   and adapter PRs.

If the registry is unavailable or not yet implemented, do not invent its file format.
Emit a registry-candidate table in the review report with entity type, raw value,
candidate canonical, evidence, confidence, and whether the candidate is an alias or a
new entity. Leave the datastore value source-faithful and mark resolution status
explicitly.

## Completion report

Return:

- PR URL, starting head, final head, and matching bot run/version;
- files changed, grouped by root cause;
- local validation and duplicate-check results;
- content spot-checks performed, including which traces rows were read and
  what was searched for;
- deployment/availability evidence table, including researched `unknown` values;
- registry and adapter follow-ups with cross-links or candidate tables;
- decision log and any unresolved blocker.

Do not call a PR complete merely because all files parse or the bot prints “Ready to
Merge.”

---
name: eee-dataset-conversion
description: >-
  Convert an evaluation dataset or leaderboard into the Every Eval Ever (EEE)
  schema — aggregate `.json` logs (eval.schema.json), optional instance
  `_items.jsonl.zst` companions (instance_level_eval.schema.json) and
  `_traces.jsonl.zst` companions holding conversation and agent transcripts
  (trace.schema.json) across the three EEE datastores. Use
  when asked to write an EEE adapter, add a dataset/leaderboard to the EEE
  datastore, map benchmark results or agent traces into EEE, or debug why
  an EEE record won't validate.
license: MIT
metadata:
  version: 0.1.0
---

# Converting evaluation results into Every Eval Ever (EEE)

> **Rule you will keep relearning: all records must validate, but validating ≠
> correct.** Most real defects (answer leakage, double-counted aggregates,
> hardcoded scorers, non-idempotent ids) pass the schema and are still wrong.
> Always spot-check *content*, not just validity.

*Written against EEE `SCHEMA_VERSION` `0.4.0` (import it from
`every_eval_ever.helpers`; never hardcode). If that value has moved, re-verify the
field claims in `reference/` against the live schema — the schema always wins.
`tests/test_skill_conversion.py` pins this marker and re-validates this skill's
templates + frozen reference records, so a schema or validator change fails CI here
rather than in your PR. If that test is red, fix the skill, then regenerate the
frozen records.*

> **How this runs.** A person (the operator) runs you and can answer questions
> mid-run — you are **not fully autonomous**. When a choice *sets policy* (step 7's
> ask-list), ask the operator instead of deciding silently. Decide and log
> everything else. Finish with a PR that is ready to merge yet makes every
> non-obvious decision visible, so the maintainer who reviews it can comment and
> the skill/schema can improve. Two humans: the operator gates live; the PR informs
> the maintainer.

## When this skill applies
A source has model×benchmark scores (a leaderboard, a paper table, an HF results
dataset, a harness dump) and you must emit EEE records. Up to three artifacts,
linked by one lowercase UUID4 `run_uuid`:
- **Aggregate `data/<collection>/<dev>/<model>/<uuid>.json`** — one `EvaluationLog` per model (or per model×benchmark),
  holding the headline scores (`evaleval/EEE_datastore`). Always produced.
- **Instance `flat/objects/<u[:2]>/<u[2:4]>/<uuid>_items.jsonl.zst`** — one record per example × aggregate result:
  what was graded (`evaleval/EEE_datastore_items`, `gated: auto`). Only if you have per-item data and want it. Never a transcript.
- **Traces `flat/objects/<u[:2]>/<u[2:4]>/<uuid>_traces.jsonl.zst`** — one row per *rollout* (one attempt at one
  sample): what happened in that attempt, as its messages, tool calls and tool
  results (`evaleval/EEE_datastore_traces`, `gated: auto`). Write one for every sample that took more than one model call (a
  conversation, a game loop, an agent run) when the source kept its transcript.

More than one model call for a sample? Write a trace row for that attempt; never put a
transcript in the items row.

## The one rule: canonicalize, never invent
An adapter reshapes information the source already carries into the schema's form;
it never manufactures information the source lacks.
- **Canonicalization is expected** — coercing a boolean pass/fail to `1.0`/`0.0`,
  resolving a model string to its registry `canonical_id`, normalizing a metric
  name, deriving the output dir from the collection. Reshaping a value you hold is
  always fine, and the aggregate and instance-level paths must reshape the *same*
  value the *same* way, so a result and its per-sample rows agree.
- **Invention is not** — a score for an unscored sample, bounds for a metric whose
  range is unknown, a model identity the source never named. Record the gap as
  absent (a null result id, `bounds_status: unknown`, a dropped-row failure), never
  fill it in. This is the "fill" half of the coverage-vs-fill rule in
  `reference/fields.md` §sources.

## Workflow (do these in order)
1. Inspect the source first — you can't map fields you haven't seen. Establish:
   distinct models · benchmarks/subtasks · the metric and its range · is there
   per-item data · the harness · timestamps · provenance (paper + each
   benchmark's own dataset repo). These facts are usually spread across many
   surfaces and which lives where varies per dataset, so gather every *relevant*
   surface before recording a field as unknown** — see `reference/fields.md` §sources
   for the surface checklist, the coverage-vs-fill split, and which wins when they
   disagree. Filter hygiene junk (`.ipynb_checkpoints`, `*-checkpoint.json`) and
   segregate hand-curated baselines from harness runs.
2. **Decide the shape** — `source_type` is set by the artifact you hold, not who
   ran the compute: raw per-item outputs → `evaluation_run` (even if a third party ran
   them); only-aggregate reported numbers → `documentation` (a leaderboard scrape stays
   `documentation`). Then: aggregate-only vs +instances vs +traces; grain (one
   log per model = default, or per model×benchmark when a benchmark has its own
   sidecars). See `reference/fields.md` §shape.
3. **Copy a template / reference adapter** — `templates/aggregate_adapter.py`
   (always), `templates/instance_sidecar.py` for per-item data and
   `templates/trace_sidecar.py` for conversation and agent transcripts (runnable
   skeletons verified against the live validator). For a fuller real example,
   mirror `every_eval_ever/adapters/llm_stats` (aggregate/documentation),
   `.../hfopenllm_v2` (documentation, many models), `.../openeval` (aggregate +
   instance sidecars), or `.../bountybench` (aggregate + instances +
   traces). Adapters live at
   `every_eval_ever/adapters/<name>/adapter.py` and run as
   `uv run python -m every_eval_ever.adapters.<name>.adapter`; `__init__.py` just
   marks the package. Don't hand-roll the write path or the drop path — the repo
   owns both: publish through `save_evaluation_logs` (aggregate-only) or
   `converters.common.publication.publish_evaluation_logs` (with a samples or
   traces sidecar), and
   account for every rejected row via `SourceConversionResult` + `save_failure_report` +
   a non-zero exit. See `reference/datastore-gate.md` §publish.
4. **Fill fields carefully** — the field traps are the whole game. Load
   `reference/fields.md` (aggregate), `reference/instance-level.md` (samples) and
   `reference/traces.md` (traces).
5. **Canonicalize ids** — model + benchmark ids must resolve in the
   eval-card-registry (else they fragment the data). Default: resolve live against
   the hosted resolver and use `canonical_id` for the join-key fields, with an opt-out
   flag + never-fatal fallback to the raw id (marked unverified). **But never key
   `evaluation_id` on the resolved id** — that's a moving join key; the record identity
   rides the raw source id. See `reference/registry.md`.
6. **Verify** — `uv run python -m every_eval_ever validate --repo-root <out_root> --mode staging`
   (or pass explicit files/glob, **not** a bare dir), an offline unit test, ruff, a live smoke run, and a content spot-check.
   The validator's *semantic* checks (and 3-layer blocking secret scan) run only on the CLI, and only when the files sit at
   their canonical `data/<collection>/<dev>/<model>/` and `flat/objects/<aa>/<bb>/` paths. They are the merge gate, listed in
   `reference/datastore-gate.md`. See `reference/verification.md`.
7. **Ask, then log your decisions.** Two channels, don't confuse them:
   - **Ask the operator (live)** when a choice *sets policy*: creating a new
     canonical id · dropping a non-trivial share of the data · an ambiguous metric
     choice · bounding an unbounded metric · re-hosting large data · **the source
     won't fit without a structural change** (a schema field, an edit to a base
     adapter or a shared converter, relaxing a validator rule). Don't decide these
     silently — the person running you is there to answer. The structural one is not
     yours to fold into this PR: its design gets agreed before a PR exists, and
     carrying it here would hold the adapter behind that discussion.
   - **Log (in the PR)** every *non-obvious* choice — not just where it was hard. A
     confident wrong choice produces no "friction," so log decisions, not pain.
   Finish with a ready-to-merge PR carrying the decision log below. General gaps
   (would recur on other datasets) also become a separate `skill`-labeled PR or a
   `skill-gap` issue — you needn't know the fix; flagging where you guessed is enough.

### Decision log (paste into the PR description)
- **Decision / where** — the field or step (e.g. `source_data` for a DB dump).
- **Chose / instead of** — what you did and the alternative you rejected.
- **Confidence** — high / medium / low (low = please, maintainer, look here).
- **General?** — `yes` (→ `skill`/`skill-gap` PR/issue) or `no` (dataset-specific).
- **Coverage** (once per adapter) — "N source rows → M records, K dropped (reason)".
  **No silent caps** — if you filtered/sampled/capped anything, say so here.

## Load a reference only when you need it (progressive disclosure)
| Read this | When |
|---|---|
| `reference/fields.md` | Filling any aggregate field; "which of the 3 `source_*` / 3 `*_name` fields?" |
| `reference/instance-level.md` | Emitting `_items.jsonl.zst` (legacy `_samples.jsonl`): required fields (`run_uuid`), `interaction_type`, `output`, `rollout_id`, `sample_hash`, `answer_attribution`, the sidecar write-order |
| `reference/traces.md` | A sample took more than one model call: which samples get a trace, rollout vs sample, the row envelope, mapping a transcript onto ATIF steps, staging and publishing, media that cannot be stored |
| `reference/gotchas.md` | Something validates but looks wrong; `inf`, double-counting, CI optional-deps, big-parquet reads |
| `reference/registry.md` | Model/benchmark ids won't resolve; adding aliases |
| `reference/datastore-gate.md` | What the CLI/bot enforce beyond the schema: paths, UUID4 names, companion pairing, score bounds, deployment axes, publishing |
| `reference/datastore-submission.md` | Opening/updating the HF datastore PR: batching, the `/eee validate` bot, iterating without opening a new PR |
| `reference/verification.md` | Before opening a PR; the checklist |

## The three PRs a contribution usually is
1. **Adapter code** → this repo (`every_eval_ever/adapters/<name>/adapter.py` +
   `__init__.py`, a `README.md` (recommended), `tests/test_<name>_adapter.py`, + a row
   in `every_eval_ever/adapters/README.md`). **Code only — no generated records here.**
2. **Canonical ids** → the `eval-card-registry` repo (aliases / new canonicals) —
   see its own `CONTRIBUTING.md` and the `registry-entity-aliases` skill there.
3. **Generated data** → the `EEE_datastore` (+ gated `EEE_datastore_items` / `EEE_datastore_traces` when emitting companions) HF datasets — see
   `reference/datastore-submission.md` for leaves-first ordering, batching, and the review bot.
Cross-link them. Reviewers ask for the adapter whenever data arrives without it, so
open the code PR even when the conversion was a one-off script.

Schemas are the source of truth — when a reference and the schema disagree, the
schema wins; read `eval.schema.json` / `instance_level_eval.schema.json` /
`trace.schema.json` under `every_eval_ever/schemas/`.

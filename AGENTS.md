# AGENTS.md — every_eval_ever

Entry point for coding agents in this repo. (Open standard — see https://agents.md.)
Repo-local agent skills live under `.agents/skills/`.

This repo defines the **Every Eval Ever (EEE)** schema and hosts **adapters** that
convert external eval sources into it.

## Skills (agent-invoked, loaded on demand)
| Skill | Use when |
|---|---|
| [`eee-dataset-conversion`](.agents/skills/eee-dataset-conversion/SKILL.md) | Converting a dataset/leaderboard (scores, per-sample results, conversation and agent traces) into EEE; writing/fixing an adapter under `every_eval_ever/adapters/`; debugging why an EEE record won't validate |
| [`eee-datastore-pr-review`](.agents/skills/eee-datastore-pr-review/SKILL.md) | Reviewing or repairing an `EEE_datastore` Hugging Face PR, including its samples and traces files; reproducing `/eee validate changed`; researching validator warnings and model deployment metadata |

## Layout
- One evaluation run is up to three files linked by a lowercase UUID4 `run_uuid` across
  three HF datastores. Schemas live in `every_eval_ever/schemas/`; the
  `every_eval_ever/*_types.py` models are generated from them (workflow
  `Regenerate Pydantic types`) — never hand-edit those:
  - `data/<collection>/<dev>/<model>/<uuid>.json` (`evaleval/EEE_datastore`, `gated: false`) —
    `eval_types.py` + `eval.schema.json` — aggregate `EvaluationLog`.
  - `flat/objects/<u[:2]>/<u[2:4]>/<uuid>_items.jsonl.zst` (`evaleval/EEE_datastore_items`,
    `gated: auto`; legacy pre-0.4.0 files keep `_samples.jsonl`) —
    `instance_level_types.py` + `instance_level_eval.schema.json` —
    one `InstanceLevelEvaluationLog` per sample × result (what was graded; never a
    transcript).
  - `flat/objects/<u[:2]>/<u[2:4]>/<uuid>_traces.jsonl.zst` (`evaleval/EEE_datastore_traces`,
    `gated: auto`) — `trace_types.py` + `trace.schema.json` — one
    `TraceLog` per rollout (one attempt at one sample), for samples that took more than
    one model call when the source kept the transcript: an EEE envelope around an
    unmodified ATIF trajectory (Harbor's Agent Trajectory Interchange Format). Joined to
    items rows by `(run_uuid, evaluation_name, sample_id, rollout_id)`.
- `every_eval_ever/datastore.py` — public reader/resolver (`resolve_run`, `iter_items`,
  `iter_traces`) across all three datastores with friendly `GatedRepoError` guidance.
- `every_eval_ever/adapters/<name>/adapter.py` — one-off source adapters (run via `uv run python -m every_eval_ever.adapters.<name>.adapter`).
- `every_eval_ever/adapters/catalog.py` lists which adapters automation may run, their
  collections, argv, cadence and timeout. Every adapter package must be listed here
  or in `LEGACY_ADAPTERS`; `tests/test_adapter_catalog.py` enforces both, and
  checks each entry against the adapter's own `parse_args`. Not "registry": that
  name belongs to `eval-card-registry`.
- `every_eval_ever/cron/` is the daily ingestion run (`uv run python -m
  every_eval_ever.cron`): stage → validate (with `--mode staging` + 3-layer secret scan +
  env-secret guard) → fingerprint (post-validate) → stamp → snapshot raw →
  leaves-first three-repo commit (`EEE_datastore_items` & `EEE_datastore_traces` first,
  `EEE_datastore` last). Also provides `uv run python -m every_eval_ever.cron submit`
  for leaves-first maintainer/contributor uploads. See its `README.md`.
- `every_eval_ever/cron/flat_rebuild.py` refreshes `EEE_datastore`'s `flat/`
  view against the Hub after ingestion (workflow `Flat rebuild`): copies aggregates
  into `flat/objects/` and indexes companions across `EEE_datastore_items` /
  `EEE_datastore_traces` (via `instance_level_repo` / `traces_repo` columns) without
  copying companion bytes into `EEE_datastore`.
- `every_eval_ever/helpers/raw_capture.py` snapshots what an adapter fetched. Inert
  unless a sink is active, so a manual run behaves exactly as before.
- `every_eval_ever/helpers/traces.py` builds an ATIF trajectory from a source's chat
  messages (`trace_from_messages`; `steps_from_messages` also maps each message to its
  step) and stages a traces file under `flat/objects/` for the publisher (`stage_traces`).
- `every_eval_ever/tools/migrate_v040.py` rewrites results stored at an older schema
  version (usually 0.3.0) to 0.4.0 (`flat/objects/..._{items,traces}.jsonl.zst` + `run_uuid`)
  (`uv run python -m every_eval_ever.tools.migrate_v040 '<glob of aggregates>' [--write]`;
  a dry run without `--write`).
- `every_eval_ever/tools/reseed_cron_ledger.py` and `move_legacy_companions.py` handle
  v0.4.0 operational release tasks (cron ledger re-seeding and Operation B byte-for-byte
  legacy `_samples.jsonl` migration).
- `every_eval_ever/helpers/details.py` encodes the judge and agentic configuration that
  the schema carries as JSON strings in `additional_details` (`llm_scoring_details`,
  `agentic_eval_details`, `merge_details`).
- `every_eval_ever/converters/` — in-tree converters (`inspect`/`helm`/`lm_eval`/`harbor`, plus `alpaca_eval`; shared code in `common`), run via `uv run python -m every_eval_ever convert <inspect|helm|lm_eval|harbor> ...`. Cover one by adding a `ConverterCase` to `tests/converter_cases.py`; see "Testing a converter" in `converters/README.md`.
- `every_eval_ever/validator/` — the schema + 3-layer blocking secret scanner + **semantic**
  merge gate (path shape, UUID4 names, `run_uuid` & stored-bytes checksum verification,
  companion pairing, rollout identity, score bounds, deployment axes). `REGISTERED_CHECKS`
  is the list.
- Validate: `uv run python -m every_eval_ever validate --repo-root <dir> --mode staging`
  (or explicit files/glob; `--mode {staging,companion,aggregate-only}`; bare directories
  as positional args are rejected).

## Principles (tie-breakers, for when the conventions below don't decide)
- **Report, don't interpret.** The job is the most correct data in a unified form. Record
  what the source states; never infer or tidy a value to make a record look complete. An
  unknown is data; a guess is corruption. If the source is ambiguous, ask in the PR.
- **Prefer a check to an instruction.** If a test or a CI job can enforce a rule, add that
  instead of writing the rule down — and delete the prose it replaces.
- **Don't spend a contributor's attention on what a machine can verify.** No checklist
  item for something CI could check.

## Conventions (non-negotiable)
- **The schemas are the source of truth.** When a doc and a schema disagree, the schema wins.
- **Use uv everywhere in documentation.** Install with `uv add`/`uv sync` and run
  project commands with `uv run`; do not document bare `python`, `pip`, `pytest`, or
  `ruff` commands.
- **Validating ≠ correct.** Everything must pass `validate`, but spot-check *content*
  (no answer leakage, no double-counted aggregates, `metric_name` is a metric, stable `evaluation_id`).
- **Tests/lint**: add an offline, fixture-based `tests/test_<name>_adapter.py`, guard
  optional deps so the `core` CI matrix skips cleanly, and keep `uv run ruff check` green —
  see the skill's `reference/verification.md` and `reference/gotchas.md` for the exact mechanics.
- **Docstrings say what, not why-I-changed-it.** A docstring documents what the function
  does and what a caller must know. Rationale for a change, what it replaced, and notes
  aimed at a reviewer belong in the **PR description** — a maintainer reads that once,
  instead of reading it every time they open the file. Where a future editor really would
  break something, leave a one-line `#` comment at that line, not a paragraph in the
  docstring. If it needs a paragraph, it needs the PR.
- **Publish through the repo, not by hand**: `converters.common.publication.publish_evaluation_logs`
  writes records atomically; `SourceConversionResult` + `save_failure_report` + a non-zero
  exit account for every source row you could not convert.
- A dataset contribution is usually three PRs (adapter here · ids in `eval-card-registry`
  · data in `EEE_datastore`) — cross-link them. See the skill's "three PRs" section.
- **Get agreement before building something structural.** A scoped change — one adapter,
  one file, tests — can go straight to a PR. A design change, a cross-package change, a
  large refactor, or anything that changes what existing data comes out as needs its
  approach agreed *first*, in an issue or with a maintainer — opening the PR is not how you
  start that conversation, and a structural PR that arrives cold will sit.
  Full policy: `CONTRIBUTING.md` § "How your PR gets reviewed".

## Changing the schema, the validator, or the publisher
These change what a *contribution* must look like, so the contributor-facing guidance is
part of the change — not a follow-up.
- `tests/test_skill_conversion.py` is the tripwire: it re-validates the skill's templates
  and one frozen reference conversion through the real CLI (semantic checks on). Run it.
- When it fails, fix the **skill**, not the test: the rule lives in
  `.agents/skills/eee-dataset-conversion/reference/` (gate rules in `datastore-gate.md`,
  field semantics in `fields.md` / `instance-level.md` / `traces.md`), the emitting
  code in `templates/`. Then regenerate the frozen conversion with the command in the
  failure message.
- Don't restate the new rule anywhere else. The test is the enforcement; prose that
  duplicates it is what went stale last time.

## Human docs
`README.md` (understand & use), `CONTRIBUTING.md` (author & submit) and
`every_eval_ever/adapters/README.md` (adapter authors) are for people. Keep agent
instructions here and in `.agents/skills/`.

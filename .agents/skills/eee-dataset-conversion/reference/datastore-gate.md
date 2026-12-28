# The merge gate — what fails a record after the schema passes

*Scope: the checks that live in code, not in the JSON schema. `fields.md` says what a
field means; this file says what will reject it. Everything here is a hard error
unless marked warning.*

**Two gates run, and they can disagree.**
1. **Local**: `uv run python -m every_eval_ever validate --repo-root <root> --mode staging` (or explicit `<files>`) — runs the schema, the blocking 3-layer secret scan, plus the
   semantic checks (`validator/validation_core.py`, `REGISTERED_CHECKS`). The in-library
   `validate_file(path)` used by unit tests defaults to semantic checks off, so a
   green test does *not* mean the gate is green. Semantic checks also need aggregates at
   `data/<collection>/<dev>/<model>/` and v0.4.0+ companions at `flat/objects/<aa>/<bb>/`.
   `--mode` selects the context: `staging` (default, local aggregate + companions), `companion`
   (standalone companion validation for `EEE_datastore_items`/`EEE_datastore_traces`), or
   `aggregate-only` (checks remote Hub companion existence, non-empty size, and LFS SHA-256).
   The exit status is the machine verdict:
   `0` clean, `1` when any record has errors (errors win over warnings), `2` when the only
   findings are warnings.
2. **The datastore bot**: comment `/eee validate changed` on the HF PR. It runs its own
   deployed version, which may be pinned to an older compatibility version with older
   enum vocabularies. Treat a bot complaint that contradicts this file as a version skew,
   not as something to silently paper over — fix what it asks, and say so in the PR.

Re-derive this list from `REGISTERED_CHECKS`, `_DEPLOYMENT_TYPES`,
`_MODEL_AVAILABILITY_TYPES`, `_AGGREGATE_FILE_RE`/`_ITEMS_FILE_RE`/
`_TRACE_FILE_RE`, and `converters/common/publication.py` whenever it looks stale.

The validator picks the schema from the file name: `<uuid>.json` → aggregate
(`EvaluationLog`), `<uuid>_items.jsonl` (or legacy `<uuid>_samples.jsonl`) → one
`InstanceLevelEvaluationLog` per line, `<uuid>_traces.jsonl` → one `TraceLog` per line.

## §path — `check_path_structure`
- **Aggregates** (`data/`): exactly five parts: `data/<collection>/<developer>/<model>/<uuid>.json` (optionally compressed).
- **v0.4.0+ Companions** (`flat/objects/`): exactly five parts: `flat/objects/<u[:2]>/<u[2:4]>/<uuid>_{items,traces}.jsonl[.zst|.gz|...]`, where `<u[:2]>` and `<u[2:4]>` are the first four lowercase hex characters of `<uuid>`. Legacy pre-0.4.0 `_samples.jsonl` files still validate under `data/<collection>/<developer>/<model>/` or `flat/objects/<aa>/<bb>/`.
- **`<developer>` is `model_info.id`'s prefix**, not `model_info.developer` (read only
  when the id is flat) and not the registry's `org_id`. So prefix ≠ `developer` is normal
  — `Qwen/Qwen3-32B` under org `alibaba` — and the defect is one model reaching two
  prefixes. Enforced by `check_model_identity_path` via `datastore_path_components`.
- Filename must match `{UUID4}.json`, `{UUID4}_items.jsonl` (or legacy `{UUID4}_samples.jsonl`) or
  `{UUID4}_traces.jsonl` — a canonical lowercase v4 uuid — optionally followed by one
  compression suffix (`.gz`, `.zst`, `.bz2`, `.xz`, `.lz4`). An md5, a slug, or a
  hand-written name is rejected.
- `<collection>`, `<developer>`, `<model>` must be portable filesystem names: no
  `<>:"\|?*`, no control chars, no trailing `.`/space, no Windows reserved name
  (`CON`, `PRN`, `AUX`, `NUL`, `COM1-9`, `LPT1-9`), and none of them may be `data`.
- **Never build these components by string-joining source values** — a model id with `/`,
  `..`, or an absolute prefix escapes your output dir. Use
  `helpers.datastore_output_dir` / `datastore_repo_file_path` / `datastore_path_components`
  (they flatten `/` to `_` and reject unusable identities), `helpers.io.flat_object_path`
  for v0.4.0+ companion paths, `require_identity` for a value
  that must be known, `sanitize_filename` for free text, `require_uuid4` for the uuid.

## §companion — `check_companion_exists` / `check_instance_companion`
- For `0.4.0`+, `detailed_evaluation_results.file_path` = the full repo-relative path
  `flat/objects/<u[:2]>/<u[2:4]>/<run_uuid>_items.jsonl.zst` (or another supported suffix;
  build it with `helpers.io.flat_object_path`). The aggregate must carry matching lowercase
  UUIDv4 `run_uuid`, and `hash_algorithm: "sha256"` + `checksum` (SHA-256 of the exact
  stored bytes) are required and verified by `validate`.
- In `staging` mode, the declared companion must exist locally and match the declared
  stored-bytes SHA-256, and every `_items.jsonl*` must have a matching aggregate via
  `run_uuid`. In `companion` mode, standalone companion files validate without an aggregate
  and must carry one consistent `run_uuid` matching the filename stem. In `aggregate-only`
  mode, remote Hub metadata (`get_paths_info`) verifies existence, non-empty size, and
  LFS SHA-256 against `checksum`.
- Every item row's `run_uuid`, `evaluation_id`, and `model_id` must equal the aggregate's.
- Mixed-version pairing (`0.4.0` aggregate with `0.3.0` rows or vice versa) is rejected.
- `total_rows` must equal the real line count; ≥1 row; no blank rows.
- `item_score_type` is required on `detailed_evaluation_results`; under `binary`,
  every row's `evaluation.score` must be `0` or `1` (a null score is skipped).
- `evaluation.score: null` is accepted only with a non-empty `error`
  (`instance-level.md` §Scoring).
- A samples/items file with `multi_turn` or `agentic` rows, or any row declaring an
  integer `answer_attribution[].step_id` (even `single_turn`), requires the
  aggregate to declare `detailed_traces` (§traces has the join and step-citation
  rules).
- A row carrying `messages`, or an `answer_attribution[].turn_idx`, is rejected: the
  transcript belongs in the traces file and an attribution cites a trace `step_id`.
  Rows still stamped with an archived legacy version (`0.2.2`,
  `instance_level_eval_0.2.2`, `0.3.0`) are validated against their archived immutable
  schemas and need no trace; `every_eval_ever.tools.migrate_v040` rewrites them.

## §secrets — 3-layer blocking secret scan (`validator/secret_scan.py`)
- Every layer (aggregate JSON, items JSONL, traces JSONL) is scanned for high-precision
  secret patterns (OpenAI/Anthropic `sk-`, Slack `xox`, AWS `AKIA`/`ASIA`, HF `hf_`,
  GitHub `ghp_`/`github_pat_`, PEM private keys, JWT/high-entropy `Authorization: Bearer`).
- Secret scanning runs as a separate pass and is **never truncated** by `--max-errors`.
- Findings emit only masked `(loc, rule_name, short_hash)` diagnostics with no raw value
  (`input` is stripped even on Pydantic schema errors if a secret matched).
- Verified false positives can be allowlisted by 12-hex-char SHA-256 hash in
  `every_eval_ever/validator/secret_scan_allowlist.json`.

## §traces — `check_traces_companion_exists` / `check_traces_aggregate` / `check_rollout_identity`
What a traces row *is* → `traces.md`. Row contents are checked against
`trace.schema.json` and the generated `TraceLog`, which also enforces the
ATIF rules JSON Schema cannot express: sequential `step_id`s, agent-only fields, a
`source_call_id` that names a tool call of the same step, unique embedded
`trajectory_id`s, and an embedded `subagent_trajectory_ref.trajectory_id` that matches
an entry of the same trajectory's `subagent_trajectories`. Read the schema rather than
a copy of those rules here. Every document in `linked_traces` is checked the same way.
- Pairing mirrors §companion with `detailed_traces` in place of
  `detailed_evaluation_results`: the aggregate declares
  `flat/objects/<u[:2]>/<u[2:4]>/<run_uuid>_traces.jsonl.zst` (plus required
  `hash_algorithm: "sha256"` and stored-bytes `checksum`), and every trace row carries
  matching `run_uuid`, `evaluation_id`, and `model_id`.
- Every row's `evaluation_id` and `model_id` must equal the aggregate's;
  `detailed_traces.total_rows` must equal the real row count; ≥1 row; any non-null
  `scores[].evaluation_result_id` must match an `evaluation_results[].evaluation_result_id`
  on the aggregate.
- **Primary key and uniqueness (`check_rollout_identity`)**:
  `(evaluation_name, sample_id, rollout_id)` must be unique within the traces file.
  Within a traces file, a `(evaluation_name, sample_id)` must not mix `rollout_id: null`
  with non-null `rollout_id`s, and a `sample_id` must not mix omitted/null
  `evaluation_name` with explicit `evaluation_name`s.
- **A traces file needs no samples file.** When the aggregate declares both, the two
  are joined: every traces row must join at least one samples row. A `multi_turn` or
  `agentic` samples row needs no traces row (the source may not have kept its
  transcript), but when it names a `rollout_id` it can join only that rollout's trace.
  - **`evaluation_name` scoping**: a trace with an explicit `evaluation_name` joins
    only samples rows with that exact `evaluation_name`. A trace with
    `evaluation_name` omitted/null joins only when its `sample_id` appears under a
    single `evaluation_name` in the samples file; if a `sample_id` collides across
    multiple `evaluation_name`s in samples, traces for that `sample_id` must set
    `evaluation_name`.
  - **Asymmetric `rollout_id: null` join semantics**:
    - Samples row with explicit `rollout_id` → joins **only** a trace with that exact
      `rollout_id` (never `rollout_id: null`).
    - Samples row with `rollout_id: null` (single unlabelled attempt or reduced
      sample-level score) → joins any trace of that `(evaluation_name, sample_id)`
      (`rollout_id: null` or one or more explicit `rollout_id`s).
    - Trace row with explicit `rollout_id` → joins samples rows with that exact
      `rollout_id` or `rollout_id: null`.
    - Trace row with `rollout_id: null` → joins **only** samples rows with
      `rollout_id: null` (never samples rows with explicit `rollout_id`s).
- **`answer_attribution[].step_id` resolution**: any samples row (including
  `single_turn`) carrying an integer `step_id` requires `detailed_traces` on the
  aggregate, and every `(evaluation_name, sample_id, rollout_id, step_id)` citation
  must resolve to **exactly one** trace row with `1 <= step_id <= len(trace.steps)`.
  A samples row with `rollout_id: null` citing a `step_id` is rejected as ambiguous
  when the sample has more than one matching trace rollout; set `rollout_id` to
  disambiguate.
- *Warning* (`check_trace_media_paths`): an image/audio `path`, a
  `trajectory_path` or a `continued_trajectory_ref` that is a file path rather than a
  URL, in the trace or any `linked_traces` document. The datastore stores no files
  beside a traces file. Not flagged:
  - a reference that names a key of the row's `linked_traces`;
  - an inline `data:` URI.
- *Warning*: redaction placeholders in `sample_id`, as for samples (§sample_id).

## §score — `check_score_metadata` (registered as error)
- `score_details.score` must be a finite number.
- **The score must lie inside `[min_score, max_score]`** and `min_score <= max_score`.
  This is where the percent-vs-proportion mismatch surfaces: declaring `0.0–1.0` while
  the source reports `73.4` is now a hard failure, not a silent unit bug. Declare the
  bounds the *source's* numbers live in, and convert deliberately if you rescale.
- `score_type: continuous` requires both bounds; a supplied-but-unparseable bound is
  also an error. `±inf` is accepted (serialized as the JSON strings
  `"Infinity"`/`"-Infinity"`); `null` is "not provided", never "unbounded". Omitting
  `score_type` is how a metric whose range you cannot establish stays gate-clean — see
  `fields.md` §metric_config.
- **The join key is `metric_id` *plus* the bounds.** Scores are declared on the scale
  their source computed on, so two records sharing a `metric_id` are comparable only
  when their `[min_score, max_score]` agree. A consumer normalizes from the declared
  bounds; a producer does not rescale toward a guess.
- Uncertainty must be finite where present: `standard_deviation`,
  `standard_error.value`, `confidence_interval.{lower,upper,confidence_level}`.

## §deployment — `check_model_deployment`
- `model_info.additional_details.deployment_type` ∈ `self_deployed | externally_managed |
  unknown`; `model_availability` ∈ `open_weights | closed_weights | unknown`.
- The library **auto-fills both to `"unknown"`**, so the library validate can't tell you
  that you never set them — the CLI errors on a missing key or a non-enum value.
- Set the real values (a closed API model → `externally_managed` + `closed_weights`);
  shipping an unconsidered `"unknown"` is the single most common datastore warning.
- Older records and the deployed bot may use a different vocabulary
  (`api|local|unknown`, `closed_source|open_weights_deployment|other`). Read the enums
  from the installed validator, not from an existing record or an old bot message.

## §identity — `check_model_identity_path` (warning)
- Warns when `model_info` addresses one `data/<collection>/<developer>/<model>/`
  directory but the file sits in another. The datastore is queried by path, so a
  reader who looks the model up by its stated identity never finds a record filed
  under a different spelling — one model under two paths is two models to every
  consumer. The message names both directories and asks them to agree without
  dictating which side moves: the published datastore already mixes cased and
  lowercase spellings, so there is no convention to appeal to.
- Also warns when the identity names *no* directory at all — a blank id, a flat id
  with no `developer`, a `developer` of `unknown`, a name that is not a portable
  path component — reported with the reason `datastore_path_components` raised.
- Derives the expected directory from `datastore_path_components` itself, so it
  cannot drift from where the publisher actually files the record. Silent when the
  §path check already rejected the path, or when the disagreement is really a schema
  error (a non-string `id`, or a non-string `developer` on a flat id).
- **Warning, not error**, because already-published records span both spellings.
  Fix by filing under the directory your identity implies — build the path with
  `datastore_output_dir` / `datastore_repo_file_path` — rather than publishing the
  same model under two.

## §sample_id — `check_sample_id_redaction` (warning)
- Warns when a samples or traces file has `sample_id`s containing a scrubber placeholder
  (`<AWS-SECRET-KEY>`, `<REDACTED>`, `<EMAIL_ADDRESS>`). A secret or PII scrubber run over
  whole records also rewrites identifiers: a 40-character git SHA matches the usual
  AWS-secret pattern, so SWE-bench-style ids lose their commit hash and different tasks
  share one id. Scrub text fields only, or restore the source ids afterwards.

## §publish — `publish_evaluation_logs`
**Mind which root each entry point wants — they differ, and a mismatch is silent until
the path check rejects the depth:** `publish_evaluation_logs(base_output_dir=…)` takes the
**`data` dir** (and writes companions under its parent `repo_root / 'flat/objects/<aa>/<bb>/'`),
while `EvaluationLogOutput(base_dir=…)` (for `save_evaluation_logs`) and
`default_failure_report_path(…)` take **`data/<collection>`**, one level down.

Use the publisher instead of writing files yourself; it enforces, before creating anything:
- the log re-validates as an `EvaluationLog` (with `run_uuid == file_uuid` whenever companions are present);
- `evaluation_results[0].source_data` exists (it determines the collection
  directory — pass `collection_override` when the first result's `dataset_name` isn't
  the collection you want);
- two distinct collection/model identities may not route to the same directory;
- it refuses to overwrite an existing file (so re-running into a populated output dir
  fails loudly instead of minting a duplicate logical record under a fresh uuid);
- staged items and staged traces (under `staged_output_dir / flat/objects/<aa>/<bb>/`) are each re-read, re-checksummed, and
  re-parsed line by line (row count, no blank rows, `run_uuid`/`evaluation_id`/`model_id` equal
  to the aggregate's);
- compression is applied here, never by the adapter: `samples_compression` / `traces_compression`
  default to `'zst'` (zstd level 10) and `aggregate_compression` defaults to `'none'`, and the
  publisher rewrites each aggregate's `file_path` and stored-bytes SHA-256 `checksum` to match;
- strict JSON out (`allow_nan=False`);
- any failure rolls back every file and directory it created.

## §partial conversions
A source row you cannot represent must be accounted for, not dropped:
- keep every valid record, collect `SourceRecordFailure(source_ref, reason,
  source_record)` for each rejected row, and `SourceRecordExclusion` for rows that are
  intentionally not evaluations (a published random baseline);
- return a `SourceConversionResult`, write it with `save_failure_report(result,
  default_failure_report_path(output_dir))` → `adapter_reports/<collection>_failures.json`
  (outside `data/`, and never passed to the validator);
- `result.raise_if_incomplete()` → the command exits non-zero on failures so
  automation can tell a partial refresh from a complete one. Exclusions don't fail.
- The numbers in that report are what substantiates the PR's coverage line.

## §also
- `additional_details` (and every string-map: instance `metadata`, `tool_calls[].arguments`,
  `performance.additional_details`) is `dict[str, str]` — `json.dumps` anything else first.
  Pydantic types it `Any`, so `validate` may pass what the JSON schema rejects.
- LLM-judged metrics: the judge configuration is a JSON string under
  `metric_config.additional_details['llm_scoring']`. The gate decodes it only to hold each
  judge's `model_info` to §deployment; the rest is yours to get right (`fields.md`
  §llm_scoring).
- A record stamped `0.4.0` or later that still carries a key 0.4.0 removed
  (`score_details.details`, `metric_config.llm_scoring`, a per-result
  `evaluation_timestamp`) is rejected, and the message names where the value goes.
- `source_data.url` needs ≥1 entry (`min_length=1`); an empty list fails.
- Duplicates across a collection: `uv run python -m every_eval_ever.check_duplicate_entries
  <files>` before submitting a refresh.

### Optional peer runs

The aggregate `roster_errors` gate rejects duplicate agent IDs and wrongly filed `systems/<slug>` records. Companion comparisons resolve concrete score owners, nested citations, explicit send/receipt links and participant model IDs. Source precedence is never inferred from a worker's position in an array. See the [peer-run example](../../../../tests/data/peer_run/README.md).

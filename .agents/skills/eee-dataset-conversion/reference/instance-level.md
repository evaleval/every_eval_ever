# Instance level — the `_samples.jsonl` sidecar

*Scope: everything about the per-item instance record and its link to the aggregate.
A samples row says **what was graded** and never holds a transcript: the record of how a
multi-call attempt got there, one row per rollout, is a separate file → `traces.md`.*

## One model call, or more?
| Producing the result took… | `interaction_type` | Samples row | Traces row |
|---|---|---|---|
| one model call | `single_turn` | `output` (required) | none needed |
| several model calls, no tools | `multi_turn` | `rollout_id`; `output` if the source records a final answer | required |
| a tool-using agent | `agentic` | `rollout_id`; `output` if the source records a final answer | required |

More than one model call for a sample? Write a trace row for that attempt; never put a
transcript in the samples row.

## json vs jsonl
| | Aggregate `.json` | Instance `<uuid>_samples.jsonl` |
|---|---|---|
| Schema | `eval.schema.json` (`EvaluationLog`) | `instance_level_eval.schema.json` (`InstanceLevelEvaluationLog`) |
| Grain | one file per (model[, relationship]) | one JSON object per line, one per item |
| Link | — | aggregate's `detailed_evaluation_results`: `format`, `file_path`, `item_score_type`, `hash_algorithm`, `checksum`, `total_rows` |
| When | always | only if you have per-item data |

- Instances are a sidecar next to the aggregate, not a replacement.
- Gate them behind `--include-instances` — they're large.
- If the raw per-item data is already publicly hosted, consider **not** re-hosting
  (ship aggregates + a generator pointer / on-demand mode instead).

## The record is CLOSED (`extra='forbid'`)
Unknown top-level keys hard-fail. There is **no top-level `additional_details`** on
the instance record (the aggregate only offers `additional_details` on nested
sub-objects, never at top level either) — route instance extras into `metadata`.

**Required on every line:** `schema_version`, `evaluation_id`, `model_id`,
`evaluation_name`, `sample_id`, `interaction_type`, `input`, `answer_attribution`,
`evaluation`.

## Field traps

### Identity & linking
- `schema_version` — import `SCHEMA_VERSION` from `every_eval_ever.helpers` (the same
  value the aggregate uses); never hardcode a separate "instance version".
- `evaluation_id` — required FK, byte-identical to the aggregate log's
  `evaluation_id`. A mismatch orphans the sidecar.
- `model_id` — a flat, required HF `developer/model` string on the instance —
  NOT the nested `model_info.id`, though it must equal it.
- `evaluation_result_id` — optional but the schema's recommended join key to a
  specific aggregate `evaluation_results[].evaluation_result_id`. Set it on the
  aggregate result AND the matching instances — critical in the one-log-per-model
  layout, where `evaluation_id` alone can't say which result a line belongs to.
- `evaluation_name` — required on the instance too. Fan-out: a sample scored by
  K aggregate metrics produces K instance records (one per `evaluation_result_id`),
  never one record spanning many results. Each line still validates, so `validate`
  can't catch a violation. Roll-up vs leaf: when a sample feeds both an *overall*
  result and a *subtask* leaf, decide whether the overall also gets linked instances —
  the schema leans toward every result having some, so either attach instances to the
  overall too (≈doubles rows) or leave a comment that leaf-only is intentional.
- `sample_id` — required dataset id (e.g. `gsm8k_0001`); `sample_hash` is a
  *separate*, optional cross-model fallback — they coexist.
- `rollout_id` — optional string: the *source's own* name for the attempt this row
  records (an Inspect epoch, a Harbor trial name, a run timestamp). When set, it joins
  only the traces row with the same (`evaluation_name`, `sample_id`, `rollout_id`) —
  never a trace with `rollout_id: null`. Leave it null for a single unlabelled attempt
  (joining a trace with `rollout_id: null`), or for a row whose score is reduced across
  several rollouts (joining all traces of that sample; such a row cannot cite
  `answer_attribution[].step_id` when multiple trace rollouts exist).

### Content (input / output / answer_attribution)
- `input.raw` — the prompt only (user/system turns). *Worst bug: a source
  `conversation` that includes the assistant turn leaks the answer into `input.raw`
  and breaks cross-model hashing — filter to input roles.* `input.formatted`
  (optional) is the model-facing string (chat template / few-shot); for few-shot
  evals put the bare question in `raw`, the templated prompt in `formatted`.
- `output` — the final answer that was graded; `output.raw` is a list, and so is
  `input.reference`. Required for `single_turn`, where it is the model's full
  generation. On a `multi_turn`/`agentic` row set it only when the source records a
  final answer, and leave it null when the grade came from somewhere else (tests run
  in a sandbox, the end state of an environment). Never a transcript. If the source
  has multiple scorers, keep `output.raw`, `extraction_method`, and `extracted_value`
  pointing at the same one — don't take the scorer name from one place and the output
  text from another.
- `answer_attribution` — a REQUIRED list (`[]` when nothing was extracted) of closed
  objects, each needing `source`, `extracted_value`, `extraction_method` (the scorer
  you *actually ran*) and `is_terminal` (bool). Where the value came from:
  - the output → `source: "output.raw"`, no `step_id`;
  - one step of the rollout's trace → `step_id` = that step's ATIF `step_id` (≥1) and
    `source: "trace.steps[<step_id>].message"`. Requires `detailed_traces` on the
    aggregate (even on `single_turn` rows) and must resolve to **exactly one** trace
    row — set `rollout_id` whenever the sample has multiple trace rollouts.

  If the source didn't persist a parsed value, re-run the scorer's extractor and set
  `extraction_method` to what you ran — but keep `evaluation.score` from the
  *source* score.

### Hashing (`sample_hash`)
Optional cross-model/adapter join key — use exactly this recipe so hashes match
across adapters (`every_eval_ever/adapters/openeval` is the reference
implementation). Full `reference` list; `[]` when empty. Only meaningful once
`input.raw` is answer-free:
```python
sample_hash = hashlib.sha256(
    json.dumps({"raw": input.raw, "reference": input.reference},
               sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()
```

### Scoring (`evaluation`, `token_usage`)
- `evaluation` requires `score` (a number, or `null` only as below) and is closed: only `score`, `num_turns` and
  `tool_calls_count` are accepted, and there is no `is_correct`. (The validator still
  reads a boolean `is_correct` on rows whose own `schema_version` is `0.3.0`; don't emit
  it.) Scale bounds live in the parent aggregate's `metric_config`
  (`[min_score, max_score]`), and per-item binary vs. continuous semantics live in
  `detailed_evaluation_results.item_score_type` (`"binary"` or `"continuous"`), which
  the aggregate must declare whenever it declares a samples file.
  - Downstream IRT and binary-accuracy pipelines filter on
    `detailed_evaluation_results.item_score_type == "binary"` in the parent aggregate and read
    `evaluation.score` (`0.0`/`1.0`). (Do **not** filter on `metric_config.score_type`, which
    describes the aggregate score and is `"continuous"` for accuracy proportions.)
  - When a parent aggregate declares `detailed_evaluation_results.item_score_type == "binary"`,
    the companion validator requires every row's `evaluation.score` in the sidecar to be `0` or
    `1`. Set `"continuous"` for graded metrics or multi-epoch averaged item scores.
    `converters.common.metrics.infer_item_score_type(scores)` derives it from the scores
    you emitted.
  - Do not upload mixed benchmarks (combining heterogeneous tasks/metrics under one
    ambiguous result) as a single JSONL.
- **An attempt that produced no score** (the agent crashed or timed out before the
  verifier ran; Harbor writes `rewards: null` with `exception_info`): keep the row with
  `evaluation.score: null` and say why in `error` (the exception type and message).
  The gate rejects a null score without an `error`.
  - Don't drop the row, and don't write `0.0`: whether a crash counts as a failure is
    the benchmark's rule, and it belongs in the aggregate score.
  - Don't write `null` for a score the source simply didn't export. That sample gets no
    row.
  - `infer_item_score_type` skips null scores, and so does the binary check.
- `token_usage` — optional but all-or-nothing: if present, all three of
  `input_tokens`/`output_tokens`/`total_tokens` are required — with partial data,
  omit the whole object.

### interaction_type + multi_turn / agentic
- `interaction_type` = `single_turn|multi_turn|agentic` is a descriptive label: one
  model call · several model calls without tools · a tool-using agent. It describes
  the sample, not the run: the Inspect converter labels a sample an agent answered in
  one call, without a tool, `single_turn`.
- `single_turn` requires `output`. `multi_turn`/`agentic` rows need none.
- **There is no `messages` field.** A row carrying one is rejected with a pointer to
  the traces file, and so is an `answer_attribution[].turn_idx`.
- **Every `multi_turn`/`agentic` row needs its traces row** — the gate joins them on
  (`evaluation_name`, `sample_id`, `rollout_id`) and rejects a multi-call row without
  one (`datastore-gate.md` §traces). Build the trace from the source's own ATIF file, or
  from its chat messages with `helpers.traces.trace_from_messages`, and stage it under
  the same uuid before the one publish call (`traces.md`).
- Set `evaluation.num_turns` / `tool_calls_count` when the source lets you count them;
  they summarize the rollout whose steps are in the trace.

## Write-order — stage, then publish (do NOT hand-roll it)
The apparent chicken-and-egg (you need the uuid to name the sidecar, and the sidecar's
bytes to checksum it) is solved by minting the uuid yourself first and letting the
repo's publisher do the writing:
1. `file_uuid = str(uuid.uuid4())` — you own it; the publisher rejects anything that
   isn't a canonical UUIDv4.
2. Write the jsonl into a staging dir at
   `datastore_output_dir(staged_root, collection, model_id, developer)/<uuid>_samples.jsonl`,
   accumulating `hashlib.sha256()` over the exact bytes you write.
3. `log.detailed_evaluation_results = DetailedEvaluationResults(format=jsonl,
   file_path=datastore_repo_file_path(collection, model_id, developer,
   f"{file_uuid}_samples.jsonl"), item_score_type=..., hash_algorithm=sha256,
   checksum=..., total_rows=n)`.
4. `publish_evaluation_logs([log], base_output_dir, [file_uuid],
   staged_output_dir=staged_root, collection_override=collection)` — from
   `every_eval_ever.converters.common.publication`. It re-validates the log, re-reads
   and re-checksums the staged samples, re-parses every line, refuses to overwrite
   an existing file, refuses two identities that route to the same directory, and rolls
   back everything it created if any of that fails.

`file_path` is the full repository-relative path
`data/<collection>/<developer>/<model>/<uuid>_samples.jsonl` — **not** the basename.
Build it with `helpers.datastore_repo_file_path(...)`; a basename (or any other spelling)
is a hard error from both the publisher and `validate`'s companion check.

**The collection directory comes from `evaluation_results[0].source_data.dataset_name`**
unless you pass `collection_override`. Pass the override whenever the first result's
dataset name isn't the collection you want (see `fields.md` §collection).

What the gate then re-derives and compares (all hard errors — see
`reference/datastore-gate.md`): every sample's `evaluation_id` and `model_id` equal
the aggregate's · `total_rows` equals the real line count · at least one row · no blank
rows · `hash_algorithm=sha256` and the checksum matches the staged bytes (publisher) ·
aggregate and sidecar share one uuid and one directory · every `multi_turn`/`agentic`
row joins a traces row. See `templates/instance_sidecar.py`.

# Traces — the `_traces.jsonl` sidecar

*Scope: when producing a result took more than one model call, how to record what
happened as a traces file and link it to the aggregate. Samples rows →
`instance-level.md`; what the gate rejects → `datastore-gate.md` §traces.*

## Vocabulary
- **Rollout** — one attempt at one sample (task). Harbor calls its per-rollout record a
  *trial*; Inspect calls it an *epoch*.
- **Trace** — the full record of one rollout: the model's messages, its tool calls, and
  what each tool returned. Also called a *trajectory*; the payload format, ATIF, uses
  that word for the object.

## Does this sample get a trace?
| The source gives you, for one attempt at one sample… | Do |
|---|---|
| one model call: a prompt and a completion | No trace. The samples row's `input` and `output` are the whole record. |
| several model calls: a conversation, a game loop, an agent run with tools | One traces row for the attempt, and the same `rollout_id` on its samples row. |
| an ATIF file already (a Harbor trial's `agent/trajectory.json`) | One traces row holding that object unmodified. |
| a per-item score for a multi-call attempt, but no transcript | No samples row for it: a `multi_turn`/`agentic` samples row without a traces row is rejected. Publish the aggregate and say so in the PR. |

More than one model call for a sample? Write a trace row for that attempt; never put a
transcript in the samples row.

## Samples row vs traces row
| | `<uuid>_samples.jsonl` | `<uuid>_traces.jsonl` |
|---|---|---|
| Schema / type | `instance_level_eval.schema.json` / `InstanceLevelEvaluationLog` | `trace.schema.json` / `trace_types.TraceLog` |
| One row per | sample × aggregate result | rollout |
| Records | what was graded: input, final output, score | what happened: every step |
| Aggregate link | `detailed_evaluation_results` | `detailed_traces` |
| Emit when | you have per-item data | an attempt took more than one model call |

- The transcript lives **only** in the traces file. A samples row has no `messages`
  field; it keeps the final answer (`output`), the score, and `rollout_id`.
- The join is (`sample_id`, `rollout_id`). Every `multi_turn`/`agentic` samples row must
  join a traces row, and every traces row a samples row when the run has a samples
  file. A row that names no rollout joins on `sample_id` alone.
- Several rollouts of one sample share a `sample_id` and differ by `rollout_id`.
- A traces file needs no samples file: a source with transcripts and no per-item
  scores publishes aggregate + traces.
- **A trace holds what the source recorded.** Never synthesize steps from a final
  answer, and never pad a `single_turn` sample into a trace to make a run look uniform.

## The row: an EEE envelope around an ATIF trajectory
`trace` holds an **ATIF** object — Harbor's Agent Trajectory Interchange Format,
[spec v1.8](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md)
— carried unmodified; EEE renames and removes nothing inside it. Everything around it is
the EEE envelope, which joins the trace to its run and sample. The record is closed
at every level: an unknown key fails, so source extras go in the `extra` objects ATIF
provides (run-level metadata) or the envelope's `additional_details` (strings only).

| Envelope field | Traps |
|---|---|
| `schema_version` | The **EEE** version (`SCHEMA_VERSION`). `trace.schema_version` is the separate **ATIF** version (`ATIF-v1.8`) — don't swap them. |
| `evaluation_id`, `model_id` | Byte-identical to the aggregate's `evaluation_id` and `model_info.id`. |
| `sample_id` | The same id the samples row uses — half of the join. |
| `evaluation_name` | Optional. Set it when the log covers several evals; omit when the trace serves every `evaluation_name` of the run. |
| `rollout_id` | Optional string: the *source's own* name for the attempt (Inspect epoch, Harbor trial name, a run timestamp), equal to the samples row's `rollout_id`. Needed as soon as a sample has more than one row. Don't number rollouts yourself when the source names them. |
| `scores` | Optional list of `{evaluation_result_id, score}`: this rollout's own score under each aggregate result. See below. |
| `sample_hash` | Optional; same recipe as the samples file (`instance-level.md`). |

**`scores` is the source's per-rollout score, or absent.** The samples row holds the
per-sample score, which may already reduce several rollouts to one value (a mean, a
max). Per-rollout scores are what pass@k, pass^k and task-clustered uncertainty get
computed from, so a reduced score copied onto every rollout silently corrupts all three.
Set `scores` only when the source scored the rollout itself.

## Building the ATIF object
**The source already writes ATIF** (a Harbor trial's `agent/trajectory.json`): put that
object under `trace` as it is. Don't re-derive it from messages, and don't "upgrade"
its `schema_version`.

**The source has a chat transcript**: shape it as a list of messages — mappings or
objects with `role` and `content`, and optionally `reasoning_trace`, `tool_calls`
(each with `id`, `name`, `arguments`) and `tool_call_id` — and pass it to
`every_eval_ever.helpers.traces.trace_from_messages(messages, agent_name=…,
agent_version=…, model_name=…, tool_definitions=…, agent_extra=…, notes=…)`:

| Message | Becomes |
|---|---|
| `system` / `user` / `assistant` | a step with `source` `system` / `user` / `agent`, in order |
| assistant `tool_calls` | that agent step's `tool_calls` |
| assistant `reasoning_trace` | that agent step's `reasoning_content` |
| `tool` | an `observation` result on the agent step that issued the call (`source_call_id`); a system step of its own when it answers no recorded call |
| any other role | a system step, with the role kept in `extra` |

- `agent.name` / `agent.version` describe the **agent or scaffold** that ran, not the
  model (`agent.model_name`) and not the harness (`eval_library`). ATIF requires both;
  use `"unknown"` for one the source does not state — a plain conversation loop often
  names no scaffold at all.
- To cite a step from a samples row's `answer_attribution`, use
  `helpers.traces.steps_from_messages(messages)`: it returns the steps and, for each
  message in order, the `step_id` of the step that holds it (a tool message lands on
  the agent step that made the call).
- The helper emits no per-step `timestamp`, `metrics` (tokens, cost) or `final_metrics`.
  When the source records them, add them to the returned dict yourself — and only what
  the source states. `converters/inspect/trace_adapter.py` is the worked example,
  including a token count that had to be derived and how it kept the source's own counts.
- Say what is missing in `notes`: truncated tool output, dropped images, a transcript
  that covers only one phase. A reader cannot tell from the steps alone.

## Media: the datastore stores no files beside a traces file
ATIF references images and audio by location (`{type: image, source: {media_type,
path}}`), and the same goes for `trajectory_path` and `continued_trajectory_ref`. A URL
resolves for a reader; a file path does not, and draws a validator warning (warnings
block a merge). So either reference media the source already hosts by URL, or leave the
content out and record that you did — the Inspect converter lists what it dropped under
the step's `extra.omitted_content`. Never inline base64 into `message`.

## Stage, then publish
Same shape as the samples file — the uuid is minted once and the publisher writes
everything (`templates/trace_sidecar.py` is the runnable version):

```python
from every_eval_ever.helpers.traces import stage_traces

log.detailed_traces = stage_traces(
    rows,                        # dicts or TraceLog objects; each is validated
    staged_output_dir=staged_root, collection=collection,
    model_id=log.model_info.id, developer=developer, file_uuid=file_uuid)
publish_evaluation_logs([log], out_root, [file_uuid],
                        staged_output_dir=staged_root, collection_override=collection)
```

- `stage_traces` writes `<file_uuid>_traces.jsonl` where the publisher looks
  for it and returns the `DetailedTraces` block (path, checksum, row count). With
  no rows it returns `None` and leaves no file, so the assignment is safe unconditionally.
- With a samples file too, stage both under the **same** `file_uuid` and
  `staged_output_dir` before the one publish call.
- Traces are large. `publish_evaluation_logs(..., traces_compression="zst")`
  compresses the published file and rewrites the aggregate's path and checksum to match;
  stage plain JSONL and never compress by hand.

## Content checks the validator cannot make
- **Secrets and PII.** Tool outputs carry whatever the sandbox printed: environment
  dumps, API keys, tokens in URLs, file contents, usernames. Scrub text fields before
  publishing — and only text fields (a scrubber run over whole rows rewrites
  `sample_id`s; `datastore-gate.md` §sample_id).
- **The trace belongs to the sample it names.** Spot-check a few rows: the first
  user step is that sample's task, and the last agent step matches the samples row's
  graded output.
- **Nothing the agent never saw.** The transcript is what the model and tools exchanged.
  Gold answers, grader prompts and scorer explanations do not belong in `steps`.
- **One transcript, in one place.** Open a samples row and its traces row side by
  side: the samples row holds no conversation, its `rollout_id` is the trace's, its
  `output` (when set) is the final answer the trace ends on, and each
  `answer_attribution[].step_id` names a step that contains the extracted value.

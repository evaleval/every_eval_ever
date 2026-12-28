# Traces — the `_traces.jsonl.zst` companion

*Scope: when producing a result took more than one model call, how to record what
happened as a traces file (`flat/objects/<u[:2]>/<u[2:4]>/<run_uuid>_traces.jsonl.zst`
in `evaleval/EEE_datastore_traces`) and link it to the aggregate. Items rows →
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
| one model call: a prompt and a completion, in a run where every attempt is one call | No trace. The samples row's `input` and `output` are the whole record. |
| one model call, inside a multi-turn or agentic run that records a transcript per rollout (a direct answer, a refusal, an early failure) | One traces row for it too, so rollout-level metrics like `pass@k` see every attempt (see below). |
| several model calls: a conversation, a game loop, an agent run with tools | One traces row for the attempt, and the same `rollout_id` on its samples row. |
| an ATIF file already (a Harbor trial's `agent/trajectory.json`) | One traces row holding that object unmodified. |
| a per-item score for a multi-call attempt, but no transcript | The samples row on its own: the score is a measurement, the transcript is just not available. Say in `metadata` why (Harbor writes `trace_missing`). Never invent a trace to fill the gap. |

More than one model call for a sample? Write a trace row for that attempt; never put a
transcript in the samples row.

## Items row vs traces row
| | `flat/objects/<aa>/<bb>/<uuid>_items.jsonl.zst` | `flat/objects/<aa>/<bb>/<uuid>_traces.jsonl.zst` |
|---|---|---|
| Schema / type | `instance_level_eval.schema.json` / `InstanceLevelEvaluationLog` | `trace.schema.json` / `trace_types.TraceLog` |
| One row per | sample × aggregate result | rollout |
| Records | what was graded: input, final output, score | what happened: every step |
| Aggregate link | `run_uuid` + `detailed_evaluation_results` | `run_uuid` + `detailed_traces` |
| Emit when | you have per-item data | an attempt took more than one model call |

- The transcript lives **only** in the traces file. A samples row has no `messages`
  field; it keeps the final answer (`output`), the score, and `rollout_id`.
- The traces primary key is (`evaluation_name`, `sample_id`, `rollout_id`); a traces
  file cannot duplicate a key, mix null and non-null `rollout_id` for the same
  (`evaluation_name`, `sample_id`), or mix null and explicit `evaluation_name` for the
  same `sample_id`.
- When the run has a samples file, the join is scoped by `evaluation_name` and
  asymmetric on `rollout_id: null`: every traces row must join a samples row; a
  `multi_turn`/`agentic` samples row may have no trace. An explicit `rollout_id`
  on a samples row matches only that exact `rollout_id` on a trace (never
  `rollout_id: null`); a samples row with `rollout_id: null` (single unlabelled attempt
  or reduced score) matches any trace of its sample; a trace with `rollout_id: null`
  matches only a samples row with `rollout_id: null`. When `sample_id` appears under
  multiple `evaluation_name`s in samples, traces for it must set `evaluation_name`.
- Several rollouts of one sample share a `sample_id` and differ by `rollout_id`.
- A traces file needs no samples file: a source with transcripts and no per-item
  scores publishes aggregate + traces.
- **A trace holds what the source recorded.** Never synthesize steps from a final
  answer, and do not emit a traces file for a purely `single_turn` run. Inside a
  multi-turn or agentic run whose source recorded transcripts per rollout (such as
  Inspect or Harbor), keep recorded 1-turn / 0-tool-call rollouts in the traces file so
  rollout-level metrics like `pass@k` do not silently drop refusals, direct answers, or
  early failures.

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
| `run_uuid` | Required lowercase UUIDv4 equal to the aggregate's `run_uuid` and the traces filename stem. Cross-repo join key. |
| `evaluation_id`, `model_id` | Byte-identical to the aggregate's `evaluation_id` and `model_info.id`. `model_id` is the **evaluated** model — the root agent's. Other models in the rollout are named inside the trace (§Several models). |
| `sample_id` | The same id the samples row uses — half of the join. |
| `evaluation_name` | Optional when `sample_id` is unique across the run; required whenever a `sample_id` appears under multiple `evaluation_name` values in the samples file. When set, joins only samples rows with the same `evaluation_name`; do not mix null and explicit values for the same `sample_id`. |
| `rollout_id` | Optional string: the *source's own* name for the attempt (Inspect epoch, Harbor trial name, a run timestamp), equal to the samples row's `rollout_id`. Required when a sample has multiple rollouts or when samples rows carry explicit `rollout_id`s (a trace with `rollout_id: null` joins only samples rows with `rollout_id: null`). Do not mix null and non-null `rollout_id` for the same (`evaluation_name`, `sample_id`). Don't number rollouts yourself when the source names them. |
| `scores` | Optional list of `{evaluation_result_id, score}`: this rollout's own score under each aggregate result. See below. |
| `sample_hash` | Optional; same recipe as the samples file (`instance-level.md`). |
| `additional_details` | Strings only. Every producer sets `trace_source`, and `trace_omissions` when it knows the trace leaves something out. See §Provenance. |
| `linked_traces` | Optional map of path → ATIF document, for a rollout the source wrote as **several** ATIF files. See §One rollout, several ATIF files. |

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
| assistant `tool_calls` | that agent step's `tool_calls`. ATIF needs `arguments` to be an object: an object is kept, a JSON string holding an object is decoded, anything else (a freeform patch, plain text) is kept as `{"input": <text>}` with `extra.arguments_wrapped: true` on the tool call |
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

## Sub-agents

A sub-agent is an agent another agent (or the harness) started to do part of the
rollout. ATIF gives each sub-agent a complete trajectory of its own and links it from
the step that started it, through an observation result's `subagent_trajectory_ref`.
There are two forms; use the one that matches what the source wrote.

| The source… | Write | Reference it with |
|---|---|---|
| keeps the sub-agent's transcript with the parent's (Claude Code `agent-<id>.jsonl` sidechain files, Inspect agent spans) | the sub-agent's trajectory in the parent's `subagent_trajectories[]`, with a `trajectory_id` unique in that array | `{"trajectory_id": "<that id>"}` on the result of the step that started it |
| wrote the sub-agent as a separate ATIF file (Harbor's Terminus-2 context summarization) | the file, unmodified, in the row's `linked_traces` | the `trajectory_path` the source already wrote |

- **A reference must resolve.** An embedded `trajectory_id` must match an entry of the
  `subagent_trajectories` of the **same** trajectory that holds the reference — a nested
  sub-agent's own sub-agents sit in *its* array, not the root's. The types reject a
  reference that matches nothing.
- **Which step holds the reference:**
  - A tool call started it (Claude Code's `Agent`/`Task` tool, Inspect `as_tool` or
    `handoff`): put the reference on that call's observation result.
  - A harness or orchestrator started it, with no model call (a scripted fan-out, a
    workflow): add an `agent` step with `llm_call_count: 0` and no `metrics`, and put
    the references on its results. That is ATIF's marker for a deterministic dispatch.
  - Several sub-agents ran in parallel: one result per sub-agent, each with its own
    reference.
- **What the parent saw vs what the sub-agent did.** The parent's steps hold what the
  parent received, for example a one-line receipt or the sub-agent's final report.
  The sub-agent's trajectory holds its own steps. Don't merge them, and don't delete
  one because the other repeats it.
- **A background sub-agent** returns "launched" first and its result arrives later as
  a separate message. ATIF has no field linking the late result back to the call, so
  record the original tool-call id in that result's `extra`.
- **A sub-agent whose transcript the source does not have** (Claude Code launched it,
  but its file is missing): keep the parent's call and result. Don't add a reference
  that cannot resolve, and say so in `notes`.
- `helpers.traces.trace_from_messages` builds one trajectory. For a sub-agent, call it
  on the sub-agent's messages, set `trajectory_id`, and append the result to the
  parent's `subagent_trajectories`.
- A sub-agent that shares its parent's conversation (an Inspect `handoff`) starts with
  the parent's history. Keep those steps, and mark them `is_copied_context: true`, so
  a reader can tell them apart from the sub-agent's own work.
- Worked example: `converters/inspect/trace_adapter.py` (`build_trace`) splits every
  Inspect agent span into an embedded trajectory, covering tool-started, handoff,
  `run()`-started and nested agents.

## One rollout, several ATIF files

Some harnesses write one rollout as several ATIF files. Harbor's Terminus-2 writes
`agent/trajectory.json` plus `trajectory.summarization-<n>-{summary,questions,answers}.json`
each time it summarizes its context, and references them from the main file by
`trajectory_path`. Continuations are written the same way, through
`continued_trajectory_ref`.

- Put the main file under `trace`. Put every other ATIF file of the rollout in
  `linked_traces`, keyed by the path **exactly as the trace spells it** in
  `trajectory_path` or `continued_trajectory_ref`. Each value is the file, unmodified.
- A file of the rollout that no reference names (Harbor sometimes writes these) still
  goes in, keyed by its path relative to the main file.
- Don't write one traces row per file: a second row with the same
  (`evaluation_name`, `sample_id`, `rollout_id`) is rejected.
- Don't rewrite file references into embedded ones. The ATIF stays as the source
  wrote it.
- Check `schema_version` before treating a file as ATIF. Some agents write a native
  log, or an empty file, under a `trajectory*.json` name. Leave those out and count
  them in your conversion report.
- A reference that names neither a `linked_traces` key nor a URL draws the media-path
  warning (below). That includes an absolute path on the producer's machine.

## Several models in one rollout

`model_id` (and the aggregate's `model_info`) names one model: the evaluated one,
which is the root agent's. When others took part, name each where ATIF puts it:

| Who | Where its model goes |
|---|---|
| a sub-agent on another model (Claude Code main on Opus, sub-agents on Haiku) | the sub-agent trajectory's `agent.model_name` |
| a different model for some steps of one agent | that step's `model_name` |
| a grader or judge that ran inside the rollout | its steps' `model_name`, and say in `notes` that those steps are grading |

If no single model is "the evaluated one", the run is a multi-agent system: several
peers, a debate, a team on several models. Do not pick one model to file it under.
The proposed [peer profile](../../../../tests/data/peer_run/README.md) uses a system identity,
a participant roster, and explicit links (not delegation) for logged messages.

## Provenance: where a trace came from

A native ATIF file, a trace built from a harness's log, and one rebuilt from stored
messages are not equally complete, and a reader cannot tell them apart from the steps.
Say which in the row's `additional_details`, using
`helpers.traces.trace_provenance(source, omissions)`:

| Key | Value |
|---|---|
| `trace_source` | `native_atif` when the source wrote ATIF and the trace is that document (Harbor); `converted` when you built it from the source's own log (Inspect); `derived_from_messages` when it was rebuilt from a stored samples row's `messages` (the 0.4.0 migration) |
| `trace_omissions` | only when the trace is known to leave something out of what the source recorded, as one `; `-separated string. Examples: `2 image part(s) left out (inline data)`, `referenced trajectory file 'x.json' is not in the trial`. |

Absent `trace_omissions` means nothing is known to be missing, not that the trace is
proven complete. Fill it from what you dropped or could not carry, never from a guess.

## What has no home yet

Say so in `notes`, put what you can in `extra`, and mention it in the PR. Don't drop
it silently, and don't invent a structure for it.

- **Conversation branches.** An edit-and-resubmit fork (Claude Code `parentUuid`,
  Pi's message tree) has to be flattened into one order.
- **Unobserved peer reads and causal contribution.** Delivery cannot be inferred
  from a send or from a correct team answer. Record only evidence the source supplies.
- **Tool input that is not an object:** handled by the wrap above.

## Media: the datastore stores no files beside a traces file
ATIF references images and audio by location (`{type: image, source: {media_type,
path}}`), and the same goes for `trajectory_path` and `continued_trajectory_ref`.

- A URL resolves for a reader.
- A key of the row's `linked_traces` resolves (trajectory files only).
- An inline `data:` URI carries its own content, so it is not flagged. It does make
  rows very large: one Codex session reached 24 MB with nine screenshots.
- Any other path draws a validator warning, and warnings block a merge.

So reference media the source already hosts by URL, carry an inline `data:` URI only
when the source itself wrote it that way, or leave the content out and record that you
did. The Inspect converter lists what it dropped under the step's
`extra.omitted_content`. Never inline base64 into `message` text yourself.

## Stage, then publish
Same shape as the items file — the uuid is minted once (`log.run_uuid = file_uuid` and
every row carries `run_uuid=file_uuid`) and the publisher writes everything
(`templates/trace_sidecar.py` is the runnable version):

```python
from every_eval_ever.helpers.traces import stage_traces

log.run_uuid = file_uuid
log.detailed_traces = stage_traces(
    rows,                        # dicts or TraceLog objects (with run_uuid=file_uuid); each is validated
    staged_output_dir=staged_root, file_uuid=file_uuid)
publish_evaluation_logs([log], out_root, [file_uuid],
                        staged_output_dir=staged_root, collection_override=collection)
```

- `stage_traces` writes `flat/objects/<u[:2]>/<u[2:4]>/<file_uuid>_traces.jsonl` where
  the publisher looks for it and returns the `DetailedTraces` block (path, checksum, row count).
  With no rows it returns `None` and leaves no file, so the assignment is safe unconditionally.
- With an items file too, stage both under the **same** `file_uuid` and
  `staged_output_dir` before the one publish call.
- Traces are compressed with zstd by default (`traces_compression="zst"` on
  `publish_evaluation_logs`), and the publisher rewrites the aggregate's `file_path`
  and stored-bytes SHA-256 `checksum` to match; stage plain JSONL and never compress by hand.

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

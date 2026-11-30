# Trajectories — the `_trajectories.jsonl` sidecar

*Scope: when a source has agent transcripts, how to turn them into a trajectories file
and link it to the aggregate. Samples rows → `instance-level.md`; what the gate rejects
→ `datastore-gate.md` §trajectories.*

## Vocabulary
- **Rollout** — one attempt by the agent at one sample (task). Harbor calls its
  per-rollout record a *trial*; Inspect calls it an *epoch*.
- **Trace** = **trajectory** — the full record of one rollout: the model's messages, its
  tool calls, and what each tool returned.

## Samples row vs trajectories row
| | `<uuid>_samples.jsonl` | `<uuid>_trajectories.jsonl` |
|---|---|---|
| Schema / type | `instance_level_eval.schema.json` / `InstanceLevelEvaluationLog` | `trajectory.schema.json` / `trajectory_types.TrajectoryLog` |
| One row per | sample × aggregate result | rollout |
| Records | what was graded: input, final output, score | how the attempt got there: every step |
| Aggregate link | `detailed_evaluation_results` | `detailed_trajectories` |
| Emit when | you have per-item data | the source kept the agent's transcript |

- The two are independent: a run may have either, both, or neither. An agentic samples
  row still carries its `messages`; the trajectory does not replace them.
- Several rollouts of one sample share a `sample_id` and differ by `rollout_id`.
- **Emit a trajectory only for a rollout that has a transcript.** A sample that used no
  tool has nothing a samples row does not already hold — the Inspect converter and
  `adapters/bountybench` both skip those. Never synthesize steps from a final answer.

## The row: an EEE envelope around an ATIF trajectory
`trajectory` holds an **ATIF** object — Harbor's Agent Trajectory Interchange Format,
[spec v1.8](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md)
— carried unmodified; EEE renames and removes nothing inside it. Everything around it is
the EEE envelope, which joins the trajectory to its run and sample. The record is closed
at every level: an unknown key fails, so source extras go in the `extra` objects ATIF
provides (run-level metadata) or the envelope's `additional_details` (strings only).

| Envelope field | Traps |
|---|---|
| `schema_version` | The **EEE** version (`SCHEMA_VERSION`). `trajectory.schema_version` is the separate **ATIF** version (`ATIF-v1.8`) — don't swap them. |
| `evaluation_id`, `model_id` | Byte-identical to the aggregate's `evaluation_id` and `model_info.id`. |
| `sample_id` | The same id the samples row uses — it is the join. |
| `evaluation_name` | Optional. Set it when the log covers several evals; omit when the trajectory serves every `evaluation_name` of the run. |
| `rollout_id` | Optional string: the *source's own* name for the attempt (Inspect epoch, Harbor trial name, a run timestamp). Needed as soon as a sample has more than one row. Don't number rollouts yourself when the source names them. |
| `scores` | Optional list of `{evaluation_result_id, score}`: this rollout's own score under each aggregate result. See below. |
| `sample_hash` | Optional; same recipe as the samples file (`instance-level.md`). |

**`scores` is the source's per-rollout score, or absent.** The samples row holds the
per-sample score, which may already reduce several rollouts to one value (a mean, a
max). Per-rollout scores are what pass@k, pass^k and task-clustered uncertainty get
computed from, so a reduced score copied onto every rollout silently corrupts all three.
Set `scores` only when the source scored the rollout itself.

## Building the ATIF object
**The source already writes ATIF** (a Harbor trial's `trajectory.json`): put that object
under `trajectory` as it is. Don't re-derive it from messages, and don't "upgrade" its
`schema_version`.

**The source has OpenTelemetry traces**: the trace has to be converted to ATIF; it does
not go under `trajectory` as it is. This repository has no converter for that yet.

**The source has a chat transcript**: build instance-level `messages` once (you need
them for the agentic samples row anyway) and pass the same list to
`every_eval_ever.helpers.trajectories.trajectory_from_messages(messages, agent_name=…,
agent_version=…, model_name=…, tool_definitions=…, agent_extra=…, notes=…)`:

| Message | Becomes |
|---|---|
| `system` / `user` / `assistant` | a step with `source` `system` / `user` / `agent`, in order |
| assistant `tool_calls` | that agent step's `tool_calls` |
| assistant `reasoning_trace` | that agent step's `reasoning_content` |
| `tool` | an `observation` result on the agent step that issued the call (`source_call_id`); a system step of its own when it answers no recorded call |
| any other role | a system step, with the role kept in `extra` |

- `agent.name` / `agent.version` describe the **agent or scaffold** that ran, not the
  model (`agent.model_name`) and not the harness (`eval_library`). Use `"unknown"` for a
  version the source does not state.
- The helper emits no per-step `timestamp`, `metrics` (tokens, cost) or `final_metrics`.
  When the source records them, add them to the returned dict yourself — and only what
  the source states. `converters/inspect/trajectory_adapter.py` is the worked example,
  including a token count that had to be derived and how it kept the source's own counts.
- Say what is missing in `notes`: truncated tool output, dropped images, a transcript
  that covers only one phase. A reader cannot tell from the steps alone.

## Media: the datastore stores no files beside a trajectories file
ATIF references images and audio by location (`{type: image, source: {media_type,
path}}`), and the same goes for `trajectory_path` and `continued_trajectory_ref`. A URL
resolves for a reader; a file path does not, and draws a validator warning (warnings
block a merge). So either reference media the source already hosts by URL, or leave the
content out and record that you did — the Inspect converter lists what it dropped under
the step's `extra.omitted_content`. Never inline base64 into `message`.

## Stage, then publish
Same shape as the samples file — the uuid is minted once and the publisher writes
everything (`templates/trajectory_sidecar.py` is the runnable version):

```python
from every_eval_ever.helpers.trajectories import stage_trajectories

log.detailed_trajectories = stage_trajectories(
    rows,                        # dicts or TrajectoryLog objects; each is validated
    staged_output_dir=staged_root, collection=collection,
    model_id=log.model_info.id, developer=developer, file_uuid=file_uuid)
publish_evaluation_logs([log], out_root, [file_uuid],
                        staged_output_dir=staged_root, collection_override=collection)
```

- `stage_trajectories` writes `<file_uuid>_trajectories.jsonl` where the publisher looks
  for it and returns the `DetailedTrajectories` block (path, checksum, row count). With
  no rows it returns `None` and leaves no file, so the assignment is safe unconditionally.
- With a samples file too, stage both under the **same** `file_uuid` and
  `staged_output_dir` before the one publish call.
- Trajectories are large. `publish_evaluation_logs(..., trajectories_compression="zst")`
  compresses the published file and rewrites the aggregate's path and checksum to match;
  stage plain JSONL and never compress by hand.

## Content checks the validator cannot make
- **Secrets and PII.** Tool outputs carry whatever the sandbox printed: environment
  dumps, API keys, tokens in URLs, file contents, usernames. Scrub text fields before
  publishing — and only text fields (a scrubber run over whole rows rewrites
  `sample_id`s; `datastore-gate.md` §sample_id).
- **The trajectory belongs to the sample it names.** Spot-check a few rows: the first
  user step is that sample's task, and the last agent step matches the samples row's
  graded output.
- **Nothing the agent never saw.** The transcript is what the model and tools exchanged.
  Gold answers, grader prompts and scorer explanations do not belong in `steps`.
- **Same transcript on both sides.** When a samples row carries `messages`, the
  trajectory should come from that list, not from a second parse of the source.

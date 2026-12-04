# Reviewing a `_traces.jsonl` file

Use this reference when a PR adds or changes a traces file. A row is the *trace* of one
*rollout* — the full record of one attempt at one sample: the model's messages, its
tool calls and what each tool returned — as an ATIF trajectory inside an EEE envelope.
Every sample that took more than one model call has one; a plain multi-turn
conversation is a trace too. `../../eee-dataset-conversion/reference/traces.md`
describes the format and how an adapter produces it.

A traces file produced by `every_eval_ever.tools.migrate_v040` from the `messages` of
an older record's samples rows is marked by `additional_details.derived_from` on each
row. It carries no `scores`, timestamps or token metrics, its `agent.name` and
`agent.version` are `unknown`, and its `rollout_id` is the samples row's
`metadata.epoch`. The migrated samples rows name no `rollout_id`, because the stored
score may be one reduced across epochs; each joins every trace of its sample. Those
are what the stored record supports; do not ask for them to be filled in.

## What the validator already settled

A clean `validate` run establishes the row shape, the file's pairing with its
aggregate, and its joins: every traces row joins a samples row on (`sample_id`,
`rollout_id`) when the run has a samples file, a samples row that names a rollout
joins only that rollout's trace, and no samples row carries a transcript
(`../../eee-dataset-conversion/reference/datastore-gate.md` §traces). It also checks
that every embedded sub-agent reference resolves, that every `linked_traces` document
is valid ATIF, and that a null `evaluation.score` comes with an `error`. Do not
re-check those by hand. It reads no message, tool output or score for meaning, so everything
below is yours.

## Pull rows to read

Traces files are large and may be compressed; read them through the library
rather than with `cat`. This prints, for a sample of rows, the identity, the score, the
opening user message, and the closing agent message:

```text
uv run python - <<'PY' <path>_traces.jsonl[.zst]
import json, sys
from itertools import islice
from every_eval_ever.io import iter_eee_text_lines

for line in islice(iter_eee_text_lines(sys.argv[1]), 0, None, 25):  # every 25th row
    row = json.loads(line)
    steps = row["trace"]["steps"]
    first_user = next((s["message"] for s in steps if s["source"] == "user"), None)
    last_agent = next((s["message"] for s in reversed(steps) if s["source"] == "agent"), None)
    print(row["sample_id"], row.get("rollout_id"), row.get("scores"), len(steps))
    print("  task  :", str(first_user)[:200])
    print("  answer:", str(last_agent)[:200])
    print("  notes :", row["trace"].get("notes"))
PY
```

Read at least the first row, the longest row, and one failed and one successful
rollout in full. Sampling by position alone misses the long, tool-heavy rows where
problems concentrate.

## Checks

| Check | How | Finding when it fails |
|---|---|---|
| **The trace belongs to the sample it names** | Compare the opening user step with the samples row for the same `sample_id` and `rollout_id` (`input.raw`), and the closing agent step with that row's `output` where it has one. With no samples file, compare against the source dataset's task text. | A misjoined file: every row is individually valid and all of them are wrong. Blocker. |
| **Attributions point at the cited content** | For samples rows with `answer_attribution[].step_id`, open that `step_id` in the row's trace and confirm the step contains `extracted_value`. The validator checks that the step exists in the trace, not that it says so. | A shifted citation, typically off by the tool messages folded into observations. Have it recomputed from the transcript. |
| **Provenance is stated and true** | Each row's `additional_details.trace_source` should match how the PR's adapter produced it (`native_atif` only when the trace is the source's own ATIF file). Where the adapter dropped or could not carry something (inline images, a referenced file), `trace_omissions` should say so. | A converted trace labelled `native_atif`, or a silent omission. Ask for the label or the `trace_omissions` entry. |
| **Missing transcripts are the source's, not the adapter's** | A `multi_turn` or `agentic` samples row may have no trace. Check against the source that the transcript really is absent there (Harbor marks such rows `metadata.trace_missing`), not dropped by the adapter. | A transcript the source has but the PR left out. Ask for it. |
| **Every multi-call sample has its own transcript** | Where several samples share a trace's opening and closing steps, or a `multi_turn`/`agentic` sample's trace is a single prompt and answer, compare with the source. | Copied or synthesized traces. A trace holds what the source recorded; ask where the steps came from. |
| **Rollout count is the source's** | Count rows per `sample_id`; compare with the attempts/epochs/trials the source says it ran. `rollout_id` should be the source's own identifier, not a counter the adapter invented when the source has one. | Missing rollouts (only successes kept?) or duplicated ones. Ask what was dropped and why. |
| **`scores` are the source's per-rollout scores** | Compare each row's `scores[].score` with the samples row's `evaluation.score`. One rollout per sample: they should agree. Several: the sample score should be the source's stated reduction (mean, max, …) of the rollout scores. | The same value on every rollout of a sample whose sample score is a fraction means the reduced score was copied down. That is invented data: have `scores` removed or sourced. |
| **No secrets** | Search the decompressed file for credential shapes — `sk-`, `ghp_`, `hf_`, `AKIA`, `Bearer `, `-----BEGIN`, `password=`, `token=`, signed-URL query strings — and read the output of any step that ran `env`, `printenv`, `cat ~/.…`, `git config` or `docker inspect`. Tool outputs, tool-call `arguments` and system prompts are all in scope. | Blocker. Removing the text in a later commit does not remove it from the PR ref's earlier commits, so tell the operator before doing anything else. |
| **No personal data** | Look for real names, emails, usernames in home-directory paths, hostnames and IP addresses in tool output; and for third-party personal data in scraped web pages the agent visited. | Scrub or drop the affected text, and say so in the trace's `notes`. |
| **Scrubbing did not damage the data** | The validator warns on a redaction placeholder in `sample_id` only. Look for placeholders inside `tool_call_id`, `source_call_id`, `function_name`, and in tool-call `arguments` where they change what the call did (a git SHA, a file hash). | Re-scrub text fields only; restore the source ids. |
| **Nothing the agent never saw** | `steps` should hold what the model and its tools exchanged. Look for a reference answer, a grader or judge prompt, or a scorer explanation appearing as a step or appended to the last message. | Answer leakage into the transcript. Have it moved out of `steps`. |
| **Truncation and omissions are stated** | Look for outputs cut at a round length, a final step that stops mid-action, and image/audio/file content that is absent. Then check that `trace.notes` or the step's `extra` says so (the Inspect converter lists dropped content under `extra.omitted_content`). Compare the step count with the samples row's `evaluation.num_turns` / `tool_calls_count` when present. | An unexplained gap. Ask for a `notes` line; do not accept a silently shortened transcript. |
| **Media references resolve** | The validator warns on file paths. For URLs it does not: open a few, and check none carries an access token in its query string. | A dead or private link, or a leaked token (see *No secrets*). |
| **Sub-agents are linked, not merged or invented** | For a row with `subagent_trajectories` or `linked_traces`, open the step that starts each sub-agent and the sub-agent's own trajectory. The parent should hold what it received (often a short receipt); the sub-agent should hold its own work. Count the sub-agents against the source (Claude Code's `agent-*.jsonl` sidechain files; Harbor's `trajectory.*.json` files beside the main one). | Sub-agent steps pasted into the parent, sub-agents dropped, or a sub-agent trajectory the source never recorded. Have them restored from the source, or a `notes` line saying which transcript is missing. |
| **Every trajectory file of the rollout is carried** | For a Harbor source, list `agent/` in a few trials. Every ATIF file there should be the `trace` or a `linked_traces` value. A native log under a `trajectory*.json` name, or an empty file, is rightly left out. | A missing summarization or continuation segment: the rollout reads as shorter than it was. Ask for it in `linked_traces`, keyed by the path the trace names. |
| **Unscored attempts are recorded, not dropped or zeroed** | Compare the number of samples rows per result with the trials the source ran. Rows with `evaluation.score: null` should match the source's crashed or unverified attempts, and their `error` should be the source's exception, not a placeholder. | Missing rows (crashes silently dropped), or crashes written as `0.0`. Whether a crash counts as a failure belongs in the aggregate score, not in a per-sample value. |
| **Agent identity is the agent's** | `agent.name` / `agent.version` name the scaffold or agent framework, or are `unknown` where the source states none (a migrated record, a plain conversation loop); the root trajectory's `agent.model_name` matches the aggregate's `model_info`. Other models (a Haiku sub-agent, a judge inside the trial) are named in the sub-agent's `agent.model_name` or the step's `model_name`. | Model name in `agent.name`, an invented scaffold name, or a different evaluated model in the transcript than the record claims. Peers on several models with no evaluated "root" cannot be filed correctly yet (#377): flag it rather than accept one model's name for the whole team. |
| **Numbers in the transcript come from the source** | Per-step `metrics` and `final_metrics` (tokens, cost) and `timestamp`s should be traceable to the source log. If the adapter derived any, its README or the PR should say how. | Undocumented derived values. Ask; do not guess whether they are right. |
| **A native ATIF source is carried unmodified** | When the source already writes ATIF (for example Harbor), diff one `trace` object against the source's own file. | Renamed, dropped or "upgraded" fields. The object should be the source's. |

## Reporting

For each traces file, record how many rows it has, which rows were read in full,
what was searched for, and each finding with its `sample_id` / `rollout_id` /
`step_id`. A file that validates and was not read is not reviewed.

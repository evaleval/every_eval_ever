# Reviewing a `_trajectories.jsonl` file

Use this reference when a PR adds or changes a trajectories file. A row is the full
transcript of one *rollout* — one attempt by an agent at one sample — as an ATIF
trajectory inside an EEE envelope; `../../eee-dataset-conversion/reference/trajectories.md`
describes the format and how an adapter produces it.

A trajectories file produced by `every_eval_ever.tools.migrate_v040` from the samples
rows of an older record is marked by `additional_details.derived_from` on each row. It
carries no `scores`, timestamps or token metrics, its `agent.name` and `agent.version`
are `unknown`, and its `rollout_id` is the samples row's `metadata.epoch`.

## What the validator already settled

A clean `validate` run establishes the row shape, the file's pairing with its
aggregate, and its joins (`../../eee-dataset-conversion/reference/datastore-gate.md`
§trajectories). Do not re-check those by hand. It reads no message, tool output or
score for meaning, so everything below is yours.

## Pull rows to read

Trajectories files are large and may be compressed; read them through the library
rather than with `cat`. This prints, for a sample of rows, the identity, the score, the
opening user message, and the closing agent message:

```text
uv run python - <<'PY' <path>_trajectories.jsonl[.zst]
import json, sys
from itertools import islice
from every_eval_ever.io import iter_eee_text_lines

for line in islice(iter_eee_text_lines(sys.argv[1]), 0, None, 25):  # every 25th row
    row = json.loads(line)
    steps = row["trajectory"]["steps"]
    first_user = next((s["message"] for s in steps if s["source"] == "user"), None)
    last_agent = next((s["message"] for s in reversed(steps) if s["source"] == "agent"), None)
    print(row["sample_id"], row.get("rollout_id"), row.get("scores"), len(steps))
    print("  task  :", str(first_user)[:200])
    print("  answer:", str(last_agent)[:200])
    print("  notes :", row["trajectory"].get("notes"))
PY
```

Read at least the first row, the longest row, and one failed and one successful
rollout in full. Sampling by position alone misses the long, tool-heavy rows where
problems concentrate.

## Checks

| Check | How | Finding when it fails |
|---|---|---|
| **The trajectory belongs to the sample it names** | Compare the opening user step with the samples row for the same `sample_id` (`input.raw`, or its first user `messages` entry), and the closing agent step with that row's graded output. With no samples file, compare against the source dataset's task text. | A misjoined file: every row is individually valid and all of them are wrong. Blocker. |
| **Rollout count is the source's** | Count rows per `sample_id`; compare with the attempts/epochs/trials the source says it ran. `rollout_id` should be the source's own identifier, not a counter the adapter invented when the source has one. | Missing rollouts (only successes kept?) or duplicated ones. Ask what was dropped and why. |
| **`scores` are the source's per-rollout scores** | Compare each row's `scores[].score` with the samples row's `evaluation.score`. One rollout per sample: they should agree. Several: the sample score should be the source's stated reduction (mean, max, …) of the rollout scores. An `evaluation_result_id`, where set, must name a result in the aggregate. | The same value on every rollout of a sample whose sample score is a fraction means the reduced score was copied down. That is invented data: have `scores` removed or sourced. |
| **No secrets** | Search the decompressed file for credential shapes — `sk-`, `ghp_`, `hf_`, `AKIA`, `Bearer `, `-----BEGIN`, `password=`, `token=`, signed-URL query strings — and read the output of any step that ran `env`, `printenv`, `cat ~/.…`, `git config` or `docker inspect`. Tool outputs, tool-call `arguments` and system prompts are all in scope. | Blocker. Removing the text in a later commit does not remove it from the PR ref's earlier commits, so tell the operator before doing anything else. |
| **No personal data** | Look for real names, emails, usernames in home-directory paths, hostnames and IP addresses in tool output; and for third-party personal data in scraped web pages the agent visited. | Scrub or drop the affected text, and say so in the trajectory's `notes`. |
| **Scrubbing did not damage the data** | The validator warns on a redaction placeholder in `sample_id` only. Look for placeholders inside `tool_call_id`, `source_call_id`, `function_name`, and in tool-call `arguments` where they change what the call did (a git SHA, a file hash). | Re-scrub text fields only; restore the source ids. |
| **Nothing the agent never saw** | `steps` should hold what the model and its tools exchanged. Look for a reference answer, a grader or judge prompt, or a scorer explanation appearing as a step or appended to the last message. | Answer leakage into the transcript. Have it moved out of `steps`. |
| **Truncation and omissions are stated** | Look for outputs cut at a round length, a final step that stops mid-action, and image/audio/file content that is absent. Then check that `trajectory.notes` or the step's `extra` says so (the Inspect converter lists dropped content under `extra.omitted_content`). Compare the step count with the samples row's `evaluation.num_turns` / `tool_calls_count` when present. | An unexplained gap. Ask for a `notes` line; do not accept a silently shortened transcript. |
| **Media references resolve** | The validator warns on file paths. For URLs it does not: open a few, and check none carries an access token in its query string. | A dead or private link, or a leaked token (see *No secrets*). |
| **Agent identity is the agent's** | `agent.name` / `agent.version` name the scaffold or agent framework; `agent.model_name` and any step-level `model_name` are consistent with the aggregate's `model_info`. | Model name in `agent.name`, or a different model in the transcript than the record claims. |
| **Numbers in the transcript come from the source** | Per-step `metrics` and `final_metrics` (tokens, cost) and `timestamp`s should be traceable to the source log. If the adapter derived any, its README or the PR should say how. | Undocumented derived values. Ask; do not guess whether they are right. |
| **A native ATIF source is carried unmodified** | When the source already writes ATIF (for example Harbor), diff one `trajectory` object against the source's own file. | Renamed, dropped or "upgraded" fields. The object should be the source's. |

## Reporting

For each trajectories file, record how many rows it has, which rows were read in full,
what was searched for, and each finding with its `sample_id` / `rollout_id` /
`step_id`. A file that validates and was not read is not reviewed.

# Peer runs: proposed EEE profile (issue #377)

This is an additive proposal against the unmerged ATIF work in #374, not a new ATIF schema or an adopted leaderboard policy. Existing single-agent and parent/child records need no changes. Ordinary records without a roster are not retrospectively relabelled: a lossy source cannot be reconstructed.

### Who was evaluated?

`model_info.id` and both companion `model_id`s identify the **evaluated entity**. For a peer team, use a stable `systems/<slug>` identifier and its matching `data/<collection>/systems/<slug>/` path. Do not publish that team under the first worker's model. Change the system identity when the composition/protocol changes in a way that should not be compared as the same system. The registry authority and canonical slug policy remain maintainer decisions. Mixed-model *hierarchical* runs may retain their evaluated root identity.

An optional aggregate `participants` array declares distinct `agent_id`, `role`, and ordinary `model_info` (including the deployment and model-availability axes). `count` defaults to one. Use one entry per **addressable** individual, even when two agents run identical weights. Counts above one describe a cohort, not an agent that may claim an individual message or score. Where ATIF records a model name in a rostered run, use its exact declared model ID. A peer's local `agent.model_name` and `step.model_name` must agree with that peer, not merely name *some* registered model.

### Who earned a score?

An omitted or null `agent_id` in a rollout score or item evaluation means **team**. A present ID selects that individual; never sum team and agent rows or infer credit from message counts. In a scoped/peer rollout, `(evaluation_result_id, agent_id or team)` identifies a score once. Each vote or contributing answer may have its own answer-attribution entry: `trajectory_id` selects a unique carried ATIF trajectory, `step_id` selects its 1-based step, and optional `agent_id` names its owner. Without a trajectory ID, step citations still address the root. Explicit rollout and evaluation identifiers disambiguate multiple attempts and repeated sample IDs as in #374. An agent ID without a step can label an answer extracted from the recorded output. Do not invent step-level evidence that a source did not record.

For leaderboards, select only rows with `score.get("agent_id") is None` (trace scores) or `row["evaluation"].get("agent_id") is None` (items). Count physical items rows for `detailed_evaluation_results.total_rows`, **not** as a team accuracy denominator. The existing binary/continuous gate validates every row against the file’s declared score scale; it does not average those scores. Participant metrics on a different scale need a distinct metric and compatible companion scale. An items score may reduce multiple rollouts, so do not enforce equality with every individual rollout score.

### Messages and partial order

Peers sit immediately under a model-free **harness** for transport; that boundary is not a claim that one agent supervised the others. Its zero-LLM agent steps register each embedded participant once with an ordinary ATIF `subagent_trajectory_ref`. Each direct trajectory ID is its agent ID. The harness declares:

```json
{
  "eee_topology": {"kind":"peer","edges":[["red","blue"],["blue","red"]],"protocol":"cross-check","rounds":1},
  "eee_channels":["work"]
}
```

A producer's ATIF agent step stores one canonical send in `step.extra`:

```json
{"eee_message":{"id":"m1","from":"red","to":["blue"],"channel":"work","seq":1,"round":1}}
```

Expand broadcasts to named peers. Sequence numbers and rounds are positive; sequences are unique **within this rollout**, not across unrelated attempts. Sequence gaps are allowed. Cross-agent traversal order, file placement, and wall clock are not evidence of causality. An actual recorded receive/read may reference earlier sends using `step.extra.eee_message_refs: ["m1"]` on the recipient's trajectory. Messages read on a step must precede a send on that step (and any subsequent send by that participant). Independent deliveries may arrive out of send order. Preserve a source's round/index mapping in provenance. Omit receive references when a source records transmission only; a permitted edge or send never proves someone read or used it.

This borrows distributed-tracing's distinction between **containing spans** and **links between spans**, plus the useful property of Lamport clocks that a known cause precedes its effect. The converse does not follow: a sequence number gives a serialization, not proof of why the output changed. Even explicit receive metadata is evidence *in the producer's log*, not independent runtime attestation.

### Try the included fixture

`tests/data/peer_run/` is an original arithmetic example in the three-file layout. Red computes 7+5; blue receives and checks it; red receives the reply. The cited answer at blue step 3 cannot be a root citation: the harness has only two steps. See `tests/test_peer_runs.py` for the real aggregate/items/traces validation entry points and independently corrupted variants.

Three decisions remain for maintainers: the `systems/` namespace vs. a formal system identity; whether to land the compatibility target before an actual dataset submission; and whether to standardize these temporary `extra` keys. Existing ATIF `$defs` are unchanged. If ATIF later provides native peer messages, migrate the convention, not the original source evidence.

# CWE-bench v2

Converts the [CWE-bench v2 leaderboard](https://huggingface.co/spaces/collinear-ai/cwe-bench-leaderboard)
(Collinear AI, [paper](https://arxiv.org/abs/2610.17020),
[dataset](https://huggingface.co/datasets/collinear-ai/cwe-bench)) into `data/cwe-bench/`.

CWE-bench has coding agents fix one real weakness per task in real repositories: 100
tasks, 91 CWE types, 8 languages, 4 rollouts per task, a deterministic verifier. A score
belongs to a model and the agent harness it ran in (Claude Code, Codex, OpenCode,
Antigravity SDK), so there is one record per model and harness.

```bash
uv run python -m every_eval_ever.adapters.cwe_bench.adapter \
    --output-dir /tmp/cwe-bench-smoke/data/cwe-bench
```

Needs no extras and no credentials. `--input-json` and `--hf-entries-json` replay saved
copies of the two sources instead of fetching them.

## Source

The Space's `results.json` (Apache-2.0), read at the revision pinned in `SPACE_REVISION`:
pass@1, pass@4, average cost per rollout, the harness, and `dist` (how many of the 100
tasks were solved by 0 to 4 of the 4 rollouts). Each row's `dist` must reproduce both pass
rates, or the row is reported as a failure and no record is written for it.

`source_type` is `documentation`: only the board's aggregate numbers are held, and no
task, solution or per-task output from the gated dataset is read or re-hosted.

## Model ids

The board publishes display names only. The display name is kept in `model_info.name`;
`model_info.id` is the first of:

1. **The HF repo id**, when the dataset's HF leaderboard lists the same model on the same
   harness with the same pass@1 (within the board's rounding) and exactly one entry
   matches. `model_availability` is `open_weights`.
2. **The eval-card-registry canonical id** for the display name, from the committed
   `registry_snapshot.json` (an exact or normalized match on a `reviewed` canonical).
   `model_availability` follows the registry's `open_weights`. `additional_details` names
   the registry revision the id came from.
3. **`unattributed/<slug of the display name>`**, marked `model_id_verified: false`. The
   slug only keeps the datastore path free of spaces and parentheses; no id is invented or
   created in the registry. A name the registry has no canonical or alias for stays here
   until the registry learns it, and then a refresh moves it to the second case.

`evaluation_id` hashes the board's display name and harness only, so a new Space revision
or a registry change never gives the same pair a second id.

`--no-registry-resolve` skips the snapshot; the HF match still applies.

## Refreshing the snapshot

After a new Space revision (bump `SPACE_REVISION`), or after the registry gains a model:

```bash
# in the registry checkout (eval-entity-registry), build the local fixtures
uv run eval-entity-registry seed --local
# then, here, resolve every display name with the registry's own resolver
uv run --with ../eval-entity-registry/packages/eval-entity-resolver python -m every_eval_ever.adapters.cwe_bench.refresh_registry_snapshot --registry ../eval-entity-registry
```

`tests/test_cwe_bench_adapter.py` fails if the snapshot does not cover exactly the models in
the pinned payload.

## Not scheduled

The catalog lists this adapter as `runnable=False`: it reads one pinned revision, and some
display names are not yet in the registry. It also does not call `raw_capture` yet, which a
scheduled run would need.

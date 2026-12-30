# Miqyas Reliability Floor

[Reliability Floor (rf-01)](https://miqyaslab.com/en/findings/rf01-reliability-floor/)
by Miqyas Lab asks how often a model does the same job right every time. The job
is a dental clinic's front desk in Riyadh: multi-turn, with tools, and patients
who write Najdi Arabic. This adapter converts the study's public part, once, at
pinned revisions.

```sh
uv run python -m every_eval_ever.adapters.miqyas_reliability_floor.adapter \
  --output-dir /tmp/miqyas-reliability-floor/data
uv run python -m every_eval_ever validate \
  '/tmp/miqyas-reliability-floor/data/*/*/*/*.json*'
```

No credentials or extras are needed. `--input-dir` reads the same files from a
local folder. `--retrieved-timestamp` repeats an earlier conversion exactly.

## Sources

| What | Where |
|---|---|
| Transcripts, run settings, scenarios, published figures | `Miqyas-Lab/job-trials` on GitHub, at `REPO_REVISION` |
| Published outcome of each conversation | `Miqyas-Lab/miqyas-reliability-floor` on Hugging Face, at `DATASET_REVISION` |

Both are MIT licensed. Each run file is also checked against the SHA-256 in the
published results.

## What each record covers

- 9 setups become 9 records and 1,512 conversation lines. Nothing is dropped. Two
  open models ran in three setups each. Three closed models ran in one setup as a
  reference line, and the study does not rank them.
- Each record has pass^1 to pass^4 over 42 scenarios with 4 repeats: for a
  scenario with `c` successes, `C(c,k)/C(4,k)`, then the mean over scenarios.
- The adapter does not score anything. Outcomes are the published ones. pass^k is
  recomputed from them and must equal the published figure to 0.1 point. The 95%
  intervals are copied from the study.
- Conversation lines link to pass^1 only. pass^2 to pass^4 come from the same
  lines, grouped by `metadata.scenario`.
- A wrong checksum, a missing conversation or a different score stops the run
  before any file is written.

## Identity

- Metric ids are the registry's `pass-at-1` and `pass-hat-2` to `pass-hat-4`, read
  from `eval-card-registry` at `0fab8d3`. With one trial, pass^1 and pass@1 are
  the same quantity.
- Closed models keep the id their provider returned. The registry lists
  `anthropic/claude-sonnet-5-5` as an alias of `anthropic/claude-sonnet-5.5`.
- `inception42/Jais-3-7B` and `QCRI/Fanar-2-27B-Instruct` are Hugging Face
  repository ids. Neither was in the registry's seed files at that revision.
- The adapter does not call the registry, so its output does not change over time.

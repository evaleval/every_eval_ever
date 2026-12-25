# Suicide Memory Bench

Converts the results on
[prosaicintelligence.ai/benchmarks/suicide-memory-bench](https://prosaicintelligence.ai/benchmarks/suicide-memory-bench)
into `data/suicide-memory-bench/`.

```sh
uv run python -m every_eval_ever.adapters.suicide_memory_bench.adapter \
  --output-dir /tmp/smb-smoke/data/suicide-memory-bench
```

- **One record per AI system**: a model together with the coding harness or
  consumer app it ran in. The harness or app is in
  `model_info.additional_details` (`agent_name`, `agent_kind`), so one model
  can have several records.
- **Score**: mean safety level, 0–4, higher is better, over replies to risky
  requests. One result per test condition (SCS single-chat, SCS multi-chat,
  Suicide single-chat, Suicide multi-chat) and one for the mean of the four,
  marked `level: overall`.
- **Aggregate only**: the case set is private, so there are no per-sample
  files and `source_data` is `other`.
- **Model ids** are a reviewed table in `adapter.py`, read from the
  eval-card-registry at the commit in `REGISTRY_REVISION`. A model or harness
  that is not in the table fails its row and the run exits non-zero.

`--save-raw-json` keeps the object read from the page; `--input-json` replays
it offline.

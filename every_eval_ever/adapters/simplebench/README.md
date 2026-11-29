# SimpleBench Adapter

Converts primary-source leaderboard data from [SimpleBench](https://simple-bench.com/) (`static/js/leaderboard-data.js`) into Every Eval Ever records under `data/simplebench/`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.simplebench.adapter \
  --output-dir /tmp/eee-simplebench/data/simplebench
```

## Mapping Notes

- **Human baselines excluded:** Non-LLM human baseline rows (`Highest Human Score*`, `Human Baseline*`) are recorded as `SourceRecordExclusion`s.
- **Metric:** Multiple-choice accuracy (`metric_id="accuracy"`, `0–100`, continuous, percent). Optional cost-per-run and output-token metadata from `leaderboard-data.js` are preserved in `score_details.details`.
- **Offline replay:** Pass `--input-js <path>` and `--no-registry-resolve` for offline execution.

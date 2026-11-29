# CursorBench Adapter

Converts primary-source leaderboard data from [CursorBench](https://cursor.com/cursorbench) (Anysphere / Cursor) into Every Eval Ever records under `data/cursorbench/`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.cursorbench.adapter \
  --output-dir /tmp/eee-cursorbench/data/cursorbench
```

## Mapping Notes

- **Version hygiene:** The benchmark version (`CursorBench X.Y`, currently `4.1`) is read directly from the page and encoded in `evaluation_name` (`cursorbench-4.1`), `evaluation_id`, and `source_data`, so future CursorBench versions never conflate.
- **Effort tiers:** Each `(model, effort)` run produces its own `EvaluationLog` with a stable `evaluation_id` (`cursorbench/<version>/<model_key>/<effort>/<hash16>`), preserving `avg_cost_usd_per_task`, `avg_output_tokens_per_task`, and `avg_steps_per_task` in `score_details.details`.
- **Snapshot replay:** Supports `--save-snapshot` and `--snapshot-json` for offline reproducibility.

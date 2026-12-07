# BigCodeBench Adapter

Converts primary-source leaderboard data from [`bigcode-bench/bigcode-bench.github.io`](https://github.com/bigcode-bench/bigcode-bench.github.io) (`results.json` for Full and `results-hard.json` for Hard at a pinned commit SHA) into Every Eval Ever records under `data/bigcodebench/`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.bigcodebench.adapter \
  --output-dir /tmp/eee-bigcodebench/data/bigcodebench
```

## Mapping Notes

- **Split & protocol separation:** Full (1,140 tasks, `bigcode/bigcodebench`) and Hard (148 tasks, `bigcode/bigcodebench-hard`), as well as `complete` vs `instruct` protocols, are kept strictly separated via `evaluation_name` (`bigcodebench.complete`, `bigcodebench.instruct`, `bigcodebench-hard.complete`, `bigcodebench-hard.instruct`), all sharing canonical `metric_id="pass-at-1"` (`0–100`, continuous, percent).
- **Missing protocols:** Base models without `instruct` scores emit only their `complete` scores (never imputed).
- **Model provenance:** Models linking to Hugging Face repositories use their HF repo id (`open_weights`) and resolve against `eval-entity-registry` (`mode="exact"`). Supports `--emit-source-version`.

# Claw-Eval Adapter

Converts pinned-commit leaderboard JS data bundles from [`claw-eval/claw-eval.github.io`](https://github.com/claw-eval/claw-eval.github.io) (default release `20260509`, arXiv:2604.06132) into Every Eval Ever records under `data/claw-eval/`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.claw_eval.adapter \
  --output-dir /tmp/eee-claw-eval/data/claw-eval
```

## Mapping Notes

- **Suites kept separate:** Text tasks (199 general + multi-turn tasks) emit under `evaluation_name="claw-eval"`, and multimodal tasks (101 tasks) emit under `evaluation_name="claw-eval-multimodal"`, both referencing the verified Hugging Face dataset `claw-eval/Claw-Eval`.
- **Metrics:** Emits `claw_eval.avg_score` (0–1, with `standard_deviation`), `claw_eval.pass_rate` (Pass@1, 0–100), `claw_eval.pass_at_3` (0–100), `claw_eval.pass_all_3` (Pass^3, 0–100), `claw_eval.completion` (0–1), `claw_eval.robustness` (0–1), and `claw_eval.safety` (0–1).
- **Offline replay:** Pass `--input-js <path>` and `--no-registry-resolve` for offline execution. Supports `--emit-source-version`.

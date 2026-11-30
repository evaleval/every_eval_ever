# Arena-Hard-Auto Adapter

Converts primary-source v0.1 (`leaderboard/arena_hard_leaderboard_20240731.csv`) and v2.0 (`README.md` Hard Prompt & Creative Writing tables) leaderboards from [`lmarena/arena-hard-auto`](https://github.com/lmarena/arena-hard-auto) at a pinned commit SHA into Every Eval Ever records under `data/arena-hard-auto/`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.arena_hard_auto.adapter \
  --output-dir /tmp/eee-arena-hard-auto/data/arena-hard-auto
```

## Mapping Notes

- **Judge & version separation:** Four distinct `evaluation_name`s keep judge configurations and prompt sets strictly separate: `arena-hard-v0.1` (GPT-4-1106 judge), `arena-hard-v2.hard_prompt.gemini-2.5`, `arena-hard-v2.hard_prompt.gpt-4.1`, and `arena-hard-v2.creative_writing.ensemble` (GPT-4.1 + Gemini 2.5 Pro).
- **LLM Judge metadata:** Every result carries full `JudgeConfig`s and the verbatim `prompt_template` read from `config/arena-hard-v0.1.yaml` / `config/arena-hard-v2.0.yaml`.
- **Bootstrap CIs:** 95% confidence intervals are preserved when complete; upstream truncated CI strings (e.g. `(-0.9 / +0.` on `s1.1-32B` in the Creative Writing table) keep `confidence_interval=None` with raw text preserved in `score_details.details.source_ci_text`. Supports `--emit-source-version`.

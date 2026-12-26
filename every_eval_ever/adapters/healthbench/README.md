# HealthBench Adapter

Converts official **HealthBench** benchmark results from OpenAI's pinned arXiv paper HTML ([arXiv:2505.08775v1](https://arxiv.org/abs/2505.08775v1)) and the verbatim rubric grader prompt from [`openai/simple-evals`](https://github.com/openai/simple-evals) (`652c89d0ca9d`) into Every Eval Ever (EEE) aggregate records under `data/healthbench/`.

## Source Coverage
- **Table 6 (Meta-Eval)**: Grader-vs-physician Macro F1 (`macro-f1`, `[0, 1]`) for 5 grader models (`GPT-4.1`, `o4-mini`, `o3`, `GPT-4.1 mini`, `GPT-4.1 nano`).
- **Table 7 (Overall)**: 16-run HealthBench overall rubric score (`healthbench-score`, `[0, 1]`, `n=5,000` conversations) for 5 models (`o3`, `GPT-4.1`, `o1`, `GPT-4o (Aug 2024)`, `GPT-3.5 Turbo`), with across-run `min`/`max`/`std` preserved in `score_details.details`.
- **Table 8 (Consensus)**: HealthBench Consensus overall (`n=3,671` examples) + all 37 `(theme, category, criterion)` rows covering the 34 physician-validated consensus criteria (`healthbench.consensus_score`, `[0, 1]`) for 9 models (`GPT-4.1`, `Grok 3`, `o3`, `Gemini 2.5 Pro (Mar 2025)`, `o1`, `GPT-4o (Aug 2024)`, `Claude 3.7 Sonnet (extended thinking)`, `Llama 4 Maverick`, `GPT-3.5 Turbo`). Table 5 (single-model per-theme meta-eval breakdown) is intentionally not converted.
- **Judge metadata (`llm_scoring`)**: All rubric-graded results (Tables 7 and 8) include `GPT-4.1` (`openai/gpt-4.1-2025-04-14`) `JudgeConfig` and the `GRADER_TEMPLATE` parsed from `healthbench_eval.py` (with leading/trailing whitespace trimmed via `.strip()`).
- **`evaluator_relationship`**: `first_party` for OpenAI models and `third_party` for Grok 3, Gemini 2.5 Pro, Claude 3.7 Sonnet, and Llama 4 Maverick.
- **Aggregate-only (`documentation`)**: The paper and `openai/healthbench` release prompts/rubrics without model completions, so no `_samples.jsonl` sidecars are emitted.

## Usage

```bash
uv run python -m every_eval_ever.adapters.healthbench.adapter \
  --output-dir /tmp/eee-healthbench/data/healthbench
```

## Notes
- Registered in `every_eval_ever/adapters/catalog.py` with `runnable=False` (static paper tables).

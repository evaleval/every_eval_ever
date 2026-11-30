# LiveCodeBench Adapter

Converts primary-source LiveCodeBench v5 (`build/v5.json`, 880 problems) and v6 (`build/performances_generation.json`, 1,055 problems) code-generation results from [`LiveCodeBench/livecodebench.github.io`](https://github.com/LiveCodeBench/livecodebench.github.io) at a pinned commit SHA into Every Eval Ever records under `data/livecodebench/`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.livecodebench.adapter \
  --output-dir /tmp/eee-livecodebench/data/livecodebench
```

## Mapping Notes

- **Version & difficulty separation:** Releases `v5` (`livecodebench-v5`) and `v6` (`livecodebench-v6`) and difficulty splits (`.easy`, `.medium`, `.hard`) are kept strictly separated via `evaluation_name`, sharing canonical `metric_id="pass-at-1"` (`0–100`) and verified HF dataset `livecodebench/code_generation_lite`.
- **Exact aggregation:** Overall and per-difficulty scores are computed as the unweighted mean of per-problem `pass@1`, matching `src/leaderboardLib.tsx`.
- **Deployment metadata:** Populates `inference_platform` and `deployment_type="externally_managed"` when upstream `model_style` explicitly identifies an API provider (`OpenAIChat`, `Claude3`, `Gemini`, `DeepSeekAPI`, `TogetherAI`, `MistralWeb`, `Grok`, etc.).
- **Source version probe:** Supports `--emit-source-version`.

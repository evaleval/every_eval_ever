# ToolSandbox Adapter

Converts official **ToolSandbox** evaluation results from the pinned Apple ML Research arXiv paper HTML ([arXiv:2408.04682v2](https://arxiv.org/abs/2408.04682v2)) into Every Eval Ever (EEE) aggregate records under `data/toolsandbox/`.

## Source Coverage
- **Table 5**: Average Milestone Similarity Score (`[0, 100]`) across **13 models** and **16 slices** (`overall`, 7 scenario categories `STC`/`MTC`/`SUT`/`MUT`/`SD`/`C`/`II`, and 8 tool augmentations `0 DT`/`3 DT`/`10 DT`/`AT`/`TNS`/`TDS`/`ADS`/`ATS`).
- **Table 11**: Average Turn Count (`[0, Infinity)`, `lower_is_better=true`) across the same **13 models** and **16 slices**.
- **Table 9**: ReAct prompting comparison for **4 models** (`GPT-4o-2024-05-13`, `Claude-3-Opus-20240229`, `GPT-4-0125-Preview`, `Claude-3-Sonnet-20240229`), emitted as separate logs with `/react` in `evaluation_id` so the prompting scaffold variant stays distinct without fragmenting `model_info.id`.
- **Aggregate-only (`documentation`)**: Neither `apple/ToolSandbox` nor the paper releases public raw model trajectories, so no `_samples.jsonl` sidecars are emitted.

## Usage

```bash
uv run python -m every_eval_ever.adapters.toolsandbox.adapter \
  --output-dir /tmp/eee-toolsandbox/data/toolsandbox
```

## Notes
- Registered in `every_eval_ever/adapters/catalog.py` with `runnable=False` (static paper tables).

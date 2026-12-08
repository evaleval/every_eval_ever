# AgentBoard Adapter

Converts official **AgentBoard** evaluation results from the pinned arXiv paper HTML ([arXiv:2401.13178v2](https://arxiv.org/abs/2401.13178v2), HKUST NLP) into Every Eval Ever (EEE) aggregate records under `data/agentboard/`.

## Source Coverage
- **Table 3**: Progress Rate (%) and Success Rate (%) across **19 models** × **9 environments** (`alfworld`, `scienceworld`, `babyai`, `jericho`, `pddl`, `webshop`, `webarena`, `tool_query`, `tool_operation`) + macro `overall` average.
- **Table 4**: Grounding Accuracy (%) across **17 models** × **9 environments** + `overall` average (`xLAM-70b` and `AgentLM-70b` are not reported in Table 4 and are left absent).
- **Table 12 & Table 14**: Ground exact model checkpoints/HF IDs and environment counts (`n=1,012` total environments).
- **Aggregate-only (`documentation`)**: The paper and official GitHub Pages repository do not release raw agent text trajectories, so no `_samples.jsonl` sidecars are emitted.

## Usage

```bash
uv run python -m every_eval_ever.adapters.agentboard.adapter \
  --output-dir /tmp/eee-agentboard/data/agentboard
```

Offline replay from a saved copy of the paper HTML:

```bash
uv run python -m every_eval_ever.adapters.agentboard.adapter \
  --input-html /path/to/2401.13178v2.html \
  --no-registry-resolve \
  --output-dir /tmp/eee-agentboard/data/agentboard
```

## Notes
- Unresolved model IDs fall back to the Table 12 / HF model ID with `model_registry_verified: "false"` recorded in `model_info.additional_details`.
- Registered in `every_eval_ever/adapters/catalog.py` with `runnable=False` (static paper tables).

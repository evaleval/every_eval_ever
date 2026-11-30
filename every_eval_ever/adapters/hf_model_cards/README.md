# Hugging Face Model Cards Adapter

Converts evaluation tables from pinned-commit primary Hugging Face model cards (`README.md`) into Every Eval Ever records under `data/hf-model-cards/`.

## Supported Pinned Model Cards

- `deepseek-v4-pro`: [`deepseek-ai/DeepSeek-V4-Pro@b5968e9190ef`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/README.md) (Base Model, Frontier Models, and Modes Comparison tables)
- `glm-5.1`: [`zai-org/GLM-5.1@26e1bd6e011f`](https://huggingface.co/zai-org/GLM-5.1/blob/26e1bd6e011feb778d25ae34b09b07074139d92d/README.md) (Benchmark table)

## Usage

```bash
uv run python -m every_eval_ever.adapters.hf_model_cards.adapter \
  --output-dir /tmp/eee-hf-model-cards/data/hf-model-cards
```

## Mapping Notes

- **First-party vs third-party provenance:** Models published by the card's own organization receive `evaluator_relationship="first_party"`; comparator baselines in the same table receive `evaluator_relationship="third_party"`.
- **Exact metric bounds:** Percentage metrics (`EM`, `F1`, `Pass@1`, `Accuracy`, `Resolved`) declare `[0, 100]`; rating metrics (`Codeforces Rating`, `GDPval-AA Elo`) declare unbounded `[-inf, +inf]`; `Vending Bench 2` USD net worth declares `[0, +inf]`.
- **No duplicate counting:** In `DeepSeek-V4-Pro`, `V4-Pro Max` appears in both the Frontier and Modes Comparison tables with identical numbers; it is emitted once from the Frontier table.
- **Benchmark provenance:** Emits `SourceDataHf` pointing to the verified Hugging Face benchmark dataset repo when known, falling back to `SourceDataUrl` with a `provenance_note` pointing to the pinned model card only for benchmarks without a verified HF dataset repo. Supports `--emit-source-version`.

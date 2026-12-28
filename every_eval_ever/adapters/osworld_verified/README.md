# OSWorld-Verified Leaderboard Adapter

Converts the official **OSWorld-Verified** leaderboard ([NeurIPS 2024, arXiv:2404.07972](https://arxiv.org/abs/2404.07972), [os-world.github.io](https://os-world.github.io/), XLang Lab, HKU) into the Every Eval Ever schema.

## Source

- Official leaderboard workbook: `OS-World/OS-World.github.io/main/static/data/osworld_verified_results.xlsx`
- Verified trajectories dataset: <https://huggingface.co/datasets/xlangai/ubuntu_osworld_verified_trajs>
- Zero extra dependencies: reads `.xlsx` directly using stdlib `zipfile` and `xml.etree.ElementTree`, recording raw workbook bytes via `raw_capture`.

## Mapping

Matches the live website's `aggregateByModelAndSteps` grouping:

- Placeholder/in-progress rows (`🚧`, `-`, empty/non-numeric `Success rate`) are reported as exclusions in the provenance report.
- Valid rows are grouped by `(Model, Max steps)`, emitting one `EvaluationLog` per configuration under `data/osworld-verified/<developer>/<model>/<uuid>.json`.
- Emitted metrics (all on the source `0–100` percent scale):
  - `osworld-verified.overall.success_rate` — Mean overall task success rate across runs in the `(Model, Max steps)` group, with analytic standard error when `runs_count > 1` and exact task `num_samples` parsed from `Success/Total`.
  - `osworld-verified.app.<domain>.success_rate` — Mean per-application success rates across up to 10 OSWorld domains (`chrome`, `gimp`, `libreoffice_calc`, `libreoffice_impress`, `libreoffice_writer`, `multi_apps`, `os`, `thunderbird`, `vlc`, `vs_code`), skipping any malformed non-fraction cells cleanly.
- Evaluation protocol fields (`max_steps`, `approach_type`, `additional_a11y_tree_used`, `additional_coding_action_used`, `multiple_rollout`, `is_foundation_e2e_gui`) are preserved in `generation_config.additional_details`.

## Usage

```bash
# Live smoke run
uv run python -m every_eval_ever.adapters.osworld_verified.adapter \
  --output-dir /tmp/osworld-verified-smoke/data/osworld-verified

# Freshness check
uv run python -m every_eval_ever.adapters.osworld_verified.adapter --emit-source-version

# Offline replay
uv run python -m every_eval_ever.adapters.osworld_verified.adapter \
  --input-file tests/data/osworld_verified/snapshot.json \
  --output-dir /tmp/osworld-verified-offline/data/osworld-verified
```

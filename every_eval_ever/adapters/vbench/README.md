# VBench

Converts the text-to-video table of the [VBench Leaderboard](https://huggingface.co/spaces/Vchitect/VBench_Leaderboard) ([arXiv:2311.17982](https://arxiv.org/abs/2311.17982)) into `data/vbench/`.

The leaderboard is a Gradio Space. Its CSV files are private, but the public `/config` document of the app carries the table the page shows, and the adapter reads the "VBench 1.0" tab from there.

## Records

One `EvaluationLog` per leaderboard row, with 19 results:

| `evaluation_name` | Results | Bounds (percent) |
| --- | --- | --- |
| `vbench.<dimension>` | 11 dimensions that are shares, clamped similarities or scaled pixel differences | 0 to 100 |
| `vbench.appearance_style`, `vbench.temporal_style`, `vbench.overall_consistency` | Cosine similarities that the metric code does not clamp | -100 to 100 |
| `vbench.aesthetic_quality`, `vbench.imaging_quality` | Scaled outputs of regression models | not declared |
| `vbench.total_score`, `vbench.quality_score`, `vbench.semantic_score` | Composite scores | not declared |

Composite scores are computed from the dimensions after a normalization with fixed minimum and maximum values. A dimension can lie outside those values, so the composites have no strict range. `score_details.details.aggregation_level` separates `composite` from `dimension` results, so they are not counted twice.

"Selected Score" is skipped: it depends on the columns a visitor ticks, and equals the total score by default.

## Who sampled and who evaluated

The VBench team computes every score in this table, but some model developers generated the videos themselves. `source_metadata.additional_details` keeps `videos_sampled_by`, `sampled_videos_url` and the leaderboard's `certification`. The relationship is `first_party` for models from the VBench authors' own GitHub organization and `third_party` otherwise.

## Identity

- The leaderboard has no developer column. The adapter takes the publisher from the row's own links: a Hugging Face model repository, then a GitHub owner, a GitHub Pages owner, and last the domain of the product website. `developer_evidence` records which one it was. STIV links only to a paper page, so its developer comes from its label, "STIV (Apple)".
- `model_info.id` is the linked Hugging Face repository if there is one, and `<developer>/<label slug>` otherwise.
- A sampling setting in the label, such as `(SAT prompt-optimized)`, goes to `generation_config` and not into the model id. `evaluation_id` keeps the full label and the leaderboard date, so the settings stay separate records.

## Out of scope

The Space also shows VBench 2.0, VBench-I2V, VBench-Long, a video quality table and a trustworthiness table. They use other dimensions or repeat rows of this table.

## Usage

```bash
uv run python -m every_eval_ever.adapters.vbench.adapter
uv run python -m every_eval_ever.adapters.vbench.adapter \
    --input-json tests/data/vbench/table.json
```

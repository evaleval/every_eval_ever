# Video-MME

Converts the official [Video-MME Leaderboard](https://video-mme.github.io/home_page.html) (`Video-MME/video-mme.github.io/main/home_page.html`, [CVPR 2025 arXiv:2405.21075](https://arxiv.org/abs/2405.21075)) into `data/video-mme/`.

## Records

One `EvaluationLog` per model entry in the `id="results"` table of `home_page.html`. Non-model reference baselines (if present, e.g. `Human`, `Random`) are excluded via `SourceConversionResult.exclusions`.

The adapter verifies the exact two-row grouped table header before positional extraction and emits all reported scores on the source's exact `0-100` percent scale (`metric_id="accuracy"`, `metric_unit="percent"`):

| `evaluation_name` | `source_data` | Scope & Details |
| --- | --- | --- |
| `video-mme.overall.wo_subs` | `lmms-lab/Video-MME` (`test`) | Overall accuracy without subtitles (`n=2700`, `aggregation_level="overall"`) |
| `video-mme.overall.w_subs` | `lmms-lab/Video-MME` (`test`) | Overall accuracy with subtitles (`n=2700`, `aggregation_level="overall"`) |
| `video-mme.short.wo_subs` | `lmms-lab/Video-MME` (`test`) | Short-video (<2 min) accuracy without subtitles (`n=900`, `aggregation_level="duration:short"`) |
| `video-mme.short.w_subs` | `lmms-lab/Video-MME` (`test`) | Short-video (<2 min) accuracy with subtitles (`n=900`, `aggregation_level="duration:short"`) |
| `video-mme.medium.wo_subs` | `lmms-lab/Video-MME` (`test`) | Medium-video (4-15 min) accuracy without subtitles (`n=900`, `aggregation_level="duration:medium"`) |
| `video-mme.medium.w_subs` | `lmms-lab/Video-MME` (`test`) | Medium-video (4-15 min) accuracy with subtitles (`n=900`, `aggregation_level="duration:medium"`) |
| `video-mme.long.wo_subs` | `lmms-lab/Video-MME` (`test`) | Long-video (30-60 min) accuracy without subtitles (`n=900`, `aggregation_level="duration:long"`) |
| `video-mme.long.w_subs` | `lmms-lab/Video-MME` (`test`) | Long-video (30-60 min) accuracy with subtitles (`n=900`, `aggregation_level="duration:long"`) |

Unreported cells (`-`, `–`, `N/A`) are omitted rather than zero-filled. Frame-sampling protocols and superscript footnotes (`1*`..`7*`) are preserved in `additional_details`.

## Identity & Deployment Axes

- `evaluation_id` is `video-mme/<developer>/<model>`.
- Single-organization labels resolve against the vendored `eval-card-registry` snapshot (e.g. `Shanghai AI Lab` -> `internlm`, `Google` -> `google`); multi-organization collaborations (e.g. `THU & ByteDance`) are preserved as portable slugs without fabricating a single developer.
- Rows whose `LLM Params` column uses `-` or `–` (marked `- indicates closed-source models` in the leaderboard legend) set `deployment_type="externally_managed"` and `model_availability="closed_weights"`; all other rows stay `unknown`.
- `--emit-source-version` hashes the canonical sorted model rows independently of row ordering.

## Usage

```bash
uv run python -m every_eval_ever.adapters.video_mme.adapter
uv run python -m every_eval_ever.adapters.video_mme.adapter --emit-source-version
uv run python -m every_eval_ever.adapters.video_mme.adapter \
    --input-html tests/data/video_mme/snapshot.html
```

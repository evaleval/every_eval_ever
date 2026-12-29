# ScreenSpot-Pro

Converts the [ScreenSpot-Pro](https://gui-agent.github.io/grounding-leaderboard) official GUI grounding leaderboard ([paper](https://likaixin2000.github.io/papers/ScreenSpot_Pro.pdf), [`likaixin/ScreenSpot-Pro`](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro)) into `data/screenspot-pro/`.

ScreenSpot-Pro evaluates GUI grounding accuracy on professional high-resolution desktop applications across 6 domain groups (`CAD`, `Creative`, `Dev`, `OS`, `Office`, `Scientific`) and 26 applications, broken down by `avg`, `text`, and `icon` targets.

## Records

One `EvaluationLog` per leaderboard entry in `results/screenspot_pro.json`. Every score is preserved on the upstream `[0.0, 1.0]` proportion scale (`metric_unit="proportion"`, `score_type="continuous"`).

| `evaluation_name` | `metric_id` | Aggregation Level |
| --- | --- | --- |
| `screenspot-pro.overall.{avg,text,icon}.accuracy` | `screenspot_pro.accuracy` | `overall` |
| `screenspot-pro.group.<group>.{avg,text,icon}.accuracy` | `screenspot_pro.accuracy` | `group:<group>` (`cad`, `creative`, `dev`, `office`, `os`, `scientific`) |
| `screenspot-pro.app.<app>.{avg,text,icon}.accuracy` | `screenspot_pro.accuracy` | `application:<app>` (26 applications; omit with `--no-applications`) |

## Identity & Deployment Axes

- Single-model entries linking directly to a Hugging Face model repository (`https://huggingface.co/<owner>/<repo>`) preserve that exact `<owner>/<repo>` as `model_info.id` with `model_availability="open_weights"`, `deployment_type="unknown"`, and `model_id_verified="true"`. Inference variants sharing one HF repo (e.g. `Holo2-4B` vs `Holo2-4B (Agentic)`) share `model_info.id` and directory while receiving distinct `evaluation_id`s keyed on the entry name.
- Known closed API families (`openai`, `anthropic`, `google`) are marked `deployment_type="externally_managed"` / `model_availability="closed_weights"`.
- Entries without an unambiguous single-developer link or multi-model cascades are filed under `unattributed/<slug>` with `model_id_verified="false"` rather than guessing a developer.

## Usage

```bash
uv run python -m every_eval_ever.adapters.screenspot_pro.adapter
uv run python -m every_eval_ever.adapters.screenspot_pro.adapter --no-applications
uv run python -m every_eval_ever.adapters.screenspot_pro.adapter \
    --input-json tests/data/screenspot_pro/snapshot.json
```

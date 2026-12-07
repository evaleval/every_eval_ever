# MathArena Adapter

Converts primary-source leaderboard tables from [MathArena](https://matharena.ai/) (ETH Zurich SRI Lab & INSAIT) together with pinned competition and model configuration metadata from [`eth-sri/matharena`](https://github.com/eth-sri/matharena) into Every Eval Ever records under `data/matharena/`.

## Usage

```bash
uv run python -m every_eval_ever.adapters.matharena.adapter \
  --output-dir /tmp/eee-matharena/data/matharena
```

To save and replay an offline snapshot:

```bash
uv run python -m every_eval_ever.adapters.matharena.adapter \
  --save-snapshot /tmp/matharena_snapshot.json \
  --output-dir /tmp/eee-matharena/data/matharena

uv run python -m every_eval_ever.adapters.matharena.adapter \
  --snapshot-json /tmp/matharena_snapshot.json \
  --no-registry-resolve \
  --output-dir /tmp/eee-matharena-replay/data/matharena
```

## Mapping Notes

- **Grain:** One aggregate `EvaluationLog` per MathArena model-config slug (`/models/<slug>`), containing all individual competition results for that configuration. Reasoning-effort and scaffold variants stay distinct via `evaluation_id` (`matharena/<slug>/<hash16>`), while sharing canonical model ids when resolved.
- **Composite tables excluded:** `overall--*` tables are recorded as `SourceRecordExclusion`s rather than emitted as results, because every constituent competition is already ingested individually.
- **IRT-imputed rows excluded:** Rows whose score cell carries MathArena's *"Includes estimated scores for questions we did not run"* note are recorded as `SourceRecordExclusion`s so every emitted `accuracy` score reflects 100% observed problems.
- **Metrics:** Standard competitions emit `accuracy` (`0–100`, continuous, with 95% normal-approximation `confidence_interval` when published). `leanlean--oct26` emits `matharena.leanlean_compression_score` (`0–100`, continuous, higher is better).
- **Provenance:** Competition `source_data` points to the verified `MathArena/*` Hugging Face dataset repo from `configs/competitions/*.yaml` (or the pinned GitHub data tree for `leanlean--oct26`).
- **Cron readiness:** Supports `--emit-source-version` for no-op change detection and omits volatile leaderboard rank columns so `normalized_hash` stays stable across rerankings.
- **Resolution:** Model ids are resolved live against `evaleval-entity-registry.hf.space` in `mode="exact"` (never creating drafts), with `--no-registry-resolve` opt-out and non-fatal fallback to `<org-prefix>/<endpoint-or-slug>`.

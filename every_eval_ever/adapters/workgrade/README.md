# Workgrade Wave 1

[Workgrade Benchmarks](https://workgrade.org/) by Utlyze tests whether a model
can finish an office task as records and instructions change. This adapter
reads the [Wave 1 report](https://github.com/WorkgradeAI/workgrade-benchmarks/blob/2bd8e2b196812554242cfd52793500ab1ec66e32/REPORT.md)
through its published JSON catalog. It converts a fixed release on demand.

```sh
uv run python -m every_eval_ever.adapters.workgrade.adapter \
  --save-raw-json /tmp/workgrade-wave1/catalog.json \
  --output-dir /tmp/workgrade-wave1/data
uv run python -m every_eval_ever validate '/tmp/workgrade-wave1/data/workgrade/*/*/*.json'
```

For offline use, replace `--save-raw-json` with `--input-json` and use a fresh
output folder. Both paths check the SHA-256 in the
[public receipt](https://github.com/WorkgradeAI/workgrade-benchmarks/blob/2bd8e2b196812554242cfd52793500ab1ec66e32/results/receipt-latest.json).
The upstream release includes its own signature verifier. The converter checks
the pinned bytes, and makes no inference about execution from a signature.

## What each log covers

- The report uses three core scenarios each from construction, hospitality,
  finance and operations. The [development dataset](https://huggingface.co/datasets/Cryptojim/workgrade)
  contains 72 cases. Only 12 contributed to the report.
- Each log preserves four suite scores and their equal-weight mean in points
  out of 100. A score of 90 does not imply a 90% job success rate.
- The 16 catalog rows have two possible tool conditions. Four untested rows
  account for eight gaps. Gemini 4 Carbon has no result with tools. The other
  23 setups have all four scores, giving 92 source numbers. The conversion
  report names all nine exclusions. Partial measurements fail conversion.
- The source records verification dates. Those dates serve as run-time proxies.
  Each record ID includes the source release, raw model name, tool condition
  and reasoning tier. Gemini 4 Neon ran at different tiers in the two conditions.
  A difference between these two scores cannot be attributed to tools alone.
- The catalog names the judges but omits the exact judge prompt. Their names
  stay in metric details. The catalog is aggregate documentation. No individual
  outputs, invented prompts or per-job uncertainty estimates are included.

## Identity and reuse

`registry_snapshot.json` pins the model matches from the
[entity registry](https://github.com/evaleval/eval-entity-registry/tree/55bcaddd1c45826f18d3aae377c66af5b43a6f11).
The snapshot contains ten exact matches and one normalized match for Qwen3.8 27B.
Each was checked against a reviewed model. The other Qwen entry used modified
local weights. The converter preserves its source label under a source-local
namespace marked unverified. It makes no claim that Workgrade trained that
model. Hosting remains unknown unless the catalog reports a local run.

Workgrade Benchmarks (workgrade.org), © 2026 Utlyze and Workgrade Contributors.
Public catalog and cases under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This conversion groups the catalog by setup and computes the four-suite means.

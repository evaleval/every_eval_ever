# MemoryAgentBench

Convert [arXiv v4 Table 3](https://arxiv.org/html/2507.05257v4#S4.T3) to six
aggregate records under `data/memoryagentbench/`. Each record contains the
single-hop and multi-hop FactConsolidation results for one long-context baseline.
The adapter excludes the unqualified GPT-4o-mini reference row only after
checking that both FactConsolidation scores match the 128K row. A missing,
repeated or conflicting reference stops publication.
It reads only the long-context group and the two FactConsolidation columns.

Run a manual conversion and validate the generated records.

```sh
uv run python -m every_eval_ever.adapters.memoryagentbench.adapter \
  --output-dir /tmp/eee-memoryagentbench/data/memoryagentbench
uv run python -m every_eval_ever validate \
  '/tmp/eee-memoryagentbench/data/memoryagentbench/*/*/*.json'
```

To run offline, pass `--input-html /path/to/2507.05257v4.html` with a saved copy of
the pinned arXiv HTML. When EEE raw capture is active, the shared HTTP helper
saves the original response for replay. Use a fresh output directory because record
filenames use new UUIDs. An unexpected table layout, model row, or invalid score
stops the batch and writes source accounting under `adapter_reports/`. Keep
custom `--failure-report` paths outside the `data/` tree and separate from the input.

Table 3 percentages are converted to 0–1 proportions for the registry's
`accuracy` metric. Each result retains the original percentage and column name.
The metric name is `Accuracy`. The `scorer` parameter records substring exact
match (SubEM), as described in
[Appendix B.4.2](https://arxiv.org/html/2507.05257v4#A2.SS4.SSS2).

The source context-window labels are retained for all six models. The authors'
reproduction configuration names the Claude snapshot `claude-3-7-sonnet-20250219`.
The other models use the canonical IDs for their published model names or API
aliases. The table does not identify which provider revisions served those five
rows or give the evaluation timestamps.

The two benchmark IDs match the proposals in
[eval-entity-registry#141](https://github.com/evaleval/eval-entity-registry/pull/141).
The adapter is intended for a one-time manual conversion. Datastore submission
depends on those benchmark IDs being accepted by the registry.

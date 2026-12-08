# Aggregate fields — what each holds, what confuses people, the fix

*Scope: aggregate `EvaluationLog` field semantics. Samples rows →
`instance-level.md`; traces rows → `traces.md`; deeper failure modes →
`gotchas.md`.*

Two collision clusters cause most of the mistakes:
- **"where from?" is three fields:** `source_metadata` (who *reported*),
  `source_data` (the *dataset*), the per-score *citation* (no typed home).
- **"what's its name?" is three fields:** `evaluation_name` (the eval),
  `metric_config.metric_name` (the metric), `source_metadata.source_name` (the venue).

## §sources — sweep every surface before calling a field missing
One eval is documented across many places, and which fact lives where varies per
dataset — so treat no location as fixed. A field is "unknown" only after you have
**swept the surfaces below** and it is on none of them; recorded-missing because you
checked one page is the failure this heads off. Fields most often blanked when the
answer *did* exist elsewhere: metric range/definition, the harness
(`eval_library`), `source_data` provenance (incl. `hf_repo`/`hf_split`), timestamps.

**Surfaces to sweep:** paper (PDF and arXiv HTML — the appendix often has the
metric definition) · GitHub README + `docs/` · the results dump/dataset · each
benchmark's own dataset repo · its HF dataset card · the HF model card ·
the leaderboard's pages/tabs/API · blog or release announcement.

**Coverage and fill are separate decisions — don't conflate them.**
- *Coverage:* take in every value relevant to the exact (model, benchmark, metric,
  run) you're converting, wherever it lives — the operator's pointer is a starting
  point, not the boundary. But **don't mix in irrelevant data** (a different model
  variant, another metric, a superseded arXiv version, a run under other settings).
  **Relevance is the bound**, not required-vs-optional and not effort: optional fields
  get the same look as required ones.
- *Fill:* set a field iff the sources you gathered actually provide it; else
  **leave it empty** — emptiness reflects the sources, not how hard you looked. Never
  guess to fill; never skip a look because a field is "just optional."
  (Required fields can't simply be omitted — use the defined fallback where one
  exists, e.g. `eval_library: "unknown"`; if none fits, ask the operator, don't guess.)

A gated or login-walled surface is an operator call: don't self-authenticate
or accept a gate — flag what you couldn't reach.

When surfaces disagree, prefer the more primary (raw dump > paper > leaderboard >
blog) and log which surface + its date/version (arXiv vN, dataset revision,
leaderboard snapshot — none has a typed field, so it goes in the log or
`additional_details`) per contested value. Verify cheaply: `source_data` must be a
repo that actually exists, not just a name in a table.

## §shape — decide before writing code
1. **What artifact do you hold?** — this, not who ran the compute, sets `source_type`:
   raw per-item outputs → `evaluation_run`, only-aggregate numbers → `documentation`.
   Item-level data is the strong tell. Full rule + the cases it decides: source_metadata
   below.
2. **Aggregate-only, item-level, traces?** headline per (model, benchmark) →
   aggregate `.json` (always); per-example too → instance `_samples.jsonl` (see
   `instance-level.md`); an attempt that took more than one model call (a
   conversation, an agent run) → its transcript in `_traces.jsonl` (see `traces.md`),
   never in the samples row. A traces file needs no samples file; a `multi_turn` or
   `agentic` samples row needs its traces row.
3. **Grain?** default = one log per model, all benchmarks in
   `evaluation_results[]`; use one log per (model, benchmark) only when a
   benchmark has many subtasks and/or its own per-benchmark instance sidecar.

## §collection — the output directory is derived, so choose it on purpose
Records land at `data/<collection>/<developer>/<model>/<uuid>.json`, and `<collection>`
comes from **`evaluation_results[0].source_data.dataset_name`** unless you pass
`collection_override` to the publisher.
- **One collection per source you converted.** For a single-benchmark source the two
  coincide and the benchmark name *is* the collection (`data/mmlu-pro/`, `data/hle/`).
  For a multi-benchmark leaderboard, namespace the collection by the source
  (`data/vals-ai/`, `data/hal-<benchmark>/`): fanning out into bare `data/gaia/`,
  `data/usaco/` puts your leaderboard's numbers in the same directory as everyone
  else's records for that benchmark and loses the provenance. The benchmark identity
  always lives in
  `evaluation_name` + `source_data` regardless.
- With the default one-log-per-model grain, the first result silently decides the
  directory — so pass `collection_override` rather than relying on result ordering.
- Collections with many sub-leaderboards need collision-proof names (`<owner>__<slug>`).
- The component rules (portable names, no `data`, `/` flattened) are enforced —
  see `datastore-gate.md` §path.

## source_metadata (per log)
- `source_type` — the artifact you hold, NOT who ran it: raw per-item run outputs
  → `evaluation_run` (even if a third party ran them); only-aggregate reported numbers
  → `documentation` (a leaderboard scrape stays `documentation` even though a pipeline
  produced the numbers). `evaluator_relationship` separately records WHO ran it.
- `source_name` — the platform/leaderboard, NOT the benchmark or author.
- `source_organization_name` — the aggregator/publisher org, NOT a username
  or the model developer.
- `evaluator_relationship` — relative to the model developer, not the reporter.
  A leaderboard running its own eval is still `third_party`. Enum:
  `first_party|third_party|collaborative|other` (no `self`).

## model_info
- `id` — the registry-canonical join key. Default: resolve the raw HF
  `developer/model` against the eval-card-registry resolver (hosted
  `POST /api/v1/resolve`, `entity_type:model`) and use its `canonical_id`; offer an
  opt-out flag (e.g. `--no-registry-resolve`) for speed/offline/determinism, and on
  opt-out or a network error fall back to the path id **marked unverified — never
  fatal**. Record resolution provenance (`strategy`/`confidence`/`created_new`/
  `review_status`) in `additional_details`, and surface auto-created-draft /
  low-confidence ids to the decision log (they hit the "new canonical id" ask). Don't
  invent ids; don't bake effort/mode/quant tiers in; dated snapshots are fine. See
  `registry.md`.
- **`evaluation_id` must NOT be keyed on the resolved id** — key it on the RAW source
  identity (path/repo + eval time). The registry may re-map a freshly auto-created
  draft later; a moving canonical id would break re-ingest idempotency. Resolved id =
  JOIN key (`model_info.id`); raw identity = RECORD identity (`evaluation_id`).
- `name` = raw/display; `developer` = the org; `inference_platform` (API host) vs
  `inference_engine` (vLLM) — `unknown` acceptable.
- **Never derive `developer` from a bare name — resolve the model and take its prefix.**
  The directory is the id's prefix (`datastore-gate.md` §path), and folding a bare name to
  a company gives the same model two directories: `Qwen/Qwen3-32B` → `Qwen` but
  `qwen3-32b` → `alibaba`, which is how the datastore got `qwen` beside `alibaba` and
  `zhipu-ai` beside `zai-org` (#272). Resolve through the registry and use the canonical
  id's prefix, as `adapters/open_medical_llm` does; a private `MODEL_DEVELOPER_MAP` is the
  same bug by hand.
- Beware prefix matching when mapping names: a `startswith` rule maps
  `gpt-4.1-mini` onto `gpt-4.1`. Match exactly, longest-first.
- **Variant axes belong in `evaluation_id`, not in `model_info.id`.** When a source lists
  the same model more than once under different settings (reasoning effort, temperature,
  agent scaffold, a dated re-run), keep the canonical model id and make `evaluation_id`
  carry enough of the config to keep the rows distinct — otherwise the variants collapse
  into one identity and only one survives. Put the settings themselves in
  `generation_config` / `additional_details`.

## evaluation_results[] + source_data + metric_config
- `evaluation_name` — the eval, a namespaced dotted id (`wild.<task>.<subtask>`),
  not a free-text title.
- `evaluation_result_id` — optional stable per-result id; set it if you emit
  a samples or traces sidecar (the join key each samples line, and each
  trace's per-rollout `scores[]` entry, points at).
- `evaluation_run_location` — optional: where *this run or its artifacts* can be
  found, as `{location_type: "url", location}`, `{location_type: "hf_repo", hf_repo}`
  or `{location_type: "other"}` (private or intentionally omitted). It is not
  `source_data`, which is the dataset the eval ran on.
- `source_data` — the dataset the eval ran on (`hf_dataset`/`url`/`other`),
  NOT the results dataset and NOT the model. Verify the repo exists. `source_type:
  hf_dataset` must carry `hf_repo`; `url` needs a non-empty `url` list
  (`min_length=1` — an empty list fails); `other` with no provenance at all draws a
  warning, so prefer a real repo or URL. It also routes the output directory —
  see §collection.
- `metric_config.metric_name` — the metric (`accuracy`, `pass rate`), NOT the
  eval. Most-conflated field. `metric_kind` — the normalized family. There is **no
  `metric_type`** field.
- `metric_config.metric_id` — the cross-source join key, so always set it. The
  schema's own rule: *"Use a canonical global id when applicable (e.g. `accuracy`,
  `f1_macro`, `auroc`, `rmse`, `pass_at_k`). For benchmark/leaderboard-specific metrics,
  use a namespaced id (e.g. `rewardbench.overall`, `lmarena.elo`)."* So:
  - **A real global metric → the registry's canonical metric id** (`accuracy`, `f1`,
    `exact-match`, `pass-at-1`). Resolve it (`entity_type: metric`) — metrics are
    registry entities like models. Accuracy on a 4-choice MCQ set *is* `accuracy`;
    minting `<src>.accuracy` fragments the one join that makes the datastore worth
    querying.
  - **A leaderboard-specific construct → a namespaced or registry-slug id**
    (`rewardbench.overall`, `lmarena.elo`, `lexam-open-question-judge-score`). Better
    still, register it so the next source joins with you (the registry already
    carries e.g. `mteb-score`, `mmau-pro-open-ended-judge-score`).
  - **Never a bare semantically-empty id** — `score`/`rank`/`cost` mean something
    different on every leaderboard; namespace those or resolve them to a specific
    registry metric.
  - Keeping `accuracy` on two benchmarks apart is **`evaluation_name`'s job**, not the
    metric id's. Don't smuggle the benchmark into `metric_id` to get separation you
    already have.
- **Declare the scale you computed on; convert only when you can prove the mapping.**
  Bounds are per metric, not per repo — the registry itself carries 213 metrics on
  `[0,1]` and 44 on `[0,100]` — so `min_score`/`max_score` say which scale *this* score
  is on, and a consumer normalizes from them. Take them from the resolved registry entry
  when the metric resolves; take them from the metric's definition in the harness that
  computed it when it does not (sacrebleu's `bleu` is 0–100, nltk's `sentence_bleu` is
  0–1 — the bare name cannot carry a range). A metric whose range you cannot establish
  gets **no bounds**, no `score_type`, and an `additional_details.bounds_status:
  unknown`: "not provided" is true where `[0,1]` on an unbounded metric is a lie.
  Never invent a bound to fit the number you scraped.
- **If you do convert, prove it and record it.** Rescaling a published figure onto
  another scale asserts a mapping the source never stated, and a wrong guess is a wrong
  number no reader can detect. Convert only where the source states its scale or the
  metric's definition fixes it; then record the factor (`canonical_rescale_factor` and
  why, as `adapters/paperswithcode` does), keep the source's own figure in
  `score_details.additional_details`, and **scale the uncertainty with the score** — a spread is in
  the score's units, and left alone it reads as wider than the metric's whole range
  (#276). A metric missing from the registry is worth registering from a cited
  definition (`paperswithcode`'s `METRIC_MAINTENANCE.md` is the worked example), which is
  a better fix than rescaling toward a guess.
- **§llm_scoring — judge/rubric-scored metrics.** The judge configuration is one
  JSON-string entry, `metric_config.additional_details['llm_scoring']`; there is no
  typed `metric_config.llm_scoring` field. Build it with
  `every_eval_ever.helpers.details.llm_scoring_details(judges, input_prompt,
  aggregation_method=…, expert_baseline=…, additional_details=…)` so every producer
  spells it the same way, and combine it with your other details through
  `helpers.details.merge_details`. Each judge is a mapping with `model_info` (a
  `ModelInfo` or its dict form) and optionally `temperature`, `weight`,
  `additional_details`; several judges describe a jury. Because the entry is a string,
  nothing checks its contents, so these are yours to get right:
  - `input_prompt` is the actual judging prompt template. When the source does not
    carry it, leave it out (or record only the judge model as a plain detail, as
    `converters/sayf_eval` and `converters/deepeval` do) — never a paraphrase.
  - `aggregation_method` is the rule the upstream actually used. Recording `average`
    when it published the pointwise minimum across three judges is a valid-but-wrong
    record.
  - each judge's `model_info` identifies the judge model the way the top-level
    `model_info` identifies the evaluated one (`name`, `id`, `developer`).
- `metric_config.score_type` — `binary|continuous|levels`. Traps: (a) omitting it
  fires the `levels` branch → requires `level_names` and `has_unknown_level`;
  (b) `continuous` requires `min_score`+`max_score`; (c) an unbounded metric
  is allowed — set `min_score`/`max_score` to `±inf` (the library serializes it as
  the JSON string `"Infinity"`; `null` means "not provided", not unbounded — see
  gotchas.md). (The JSON schema enforces (a); pydantic `validate` does
  not — set `score_type` explicitly regardless.)
- **Bounds must contain the score.** The CLI errors when `score` falls outside
  `[min_score, max_score]`, so the bounds you declare have to be the scale the source's
  numbers are actually on: a `73.4` under `0.0–1.0` bounds fails. Pick one deliberately —
  proportion `0–1`, percent `0–100`, or genuinely unbounded `±inf` — and rescale
  explicitly if you convert. Don't invent a nominal ceiling for an open-ended metric just
  to have one (a metric that can exceed 100 is not `0–100`).
- `lower_is_better` — required; the inverse of `higher_is_better`.
- `score_details` — `score` + optional `uncertainty` (`standard_error`,
  `num_samples`) + `additional_details` (strings).

## eval_library (per log)
- The harness that ran it (`inspect_ai`, `lm-evaluation-harness`, `helm`), NOT
  the platform/aggregator/benchmark. **Independent of `source_type`** — a
  `documentation` source can still name a *known* harness (lm-eval's
  `acc,none`/`acc_stderr,none`/`bootstrap_iters` keys; Inspect scorer keys). Use
  `"unknown"` only when genuinely unidentifiable.

## generation_config
- `generation_args` is a fixed, typed set that rejects unknown keys; anything else →
  `generation_config.additional_details`.
- `reasoning` is a bool (was reasoning on at all). The requested level goes in
  `reasoning_effort` (a string, as the source spells it), a token budget in
  `max_reasoning_tokens`, the requested output verbosity in `verbosity`. Set only what
  the source states: `reasoning: true` does not imply an effort level.
- **Agentic configuration** (the tools the agent was offered, the solver plan, the
  time/message/token limits) has no typed field. It goes in
  `generation_config.additional_details` under the keys `agentic_eval_config`,
  `eval_plan` and `eval_limits`, each a JSON string. Build them with
  `helpers.details.agentic_eval_details(available_tools=…,
  agentic_additional_details=…, eval_plan=…, eval_limits=…)` — an argument with
  nothing set produces no key — and `merge_details` the result with your other details.
  `sandbox`, `max_attempts` and `incorrect_attempt_feedback` are still typed
  `generation_args`. This is the run's *configuration*; what the agent actually did is
  the traces file.

## timestamps
- `retrieved_timestamp` — required string epoch = when this record was created
  (now).
- `evaluation_timestamp` (top level) — when the eval ran (proxy with the source's
  date).
- `evaluation_results[].evaluation_results_timestamp` — when one result was produced,
  only if results in the log ran at different times. Note the different name: a
  per-result `evaluation_timestamp` is not a field.
- Key `evaluation_id` on a stable value (eval time / dataset version / raw source
  id) so reruns are idempotent. **Never key it on `now`** — and never on the
  registry-resolved canonical id either (it can move; see model_info).

## additional_details (everywhere)
- **`dict[str, str]`** — `json.dumps` numbers/bools/objects first, or validation fails.

## no typed home
- Per-score citation URL, alternate candidate scores, cost/token-$ — EEE has no
  fields; they land in `additional_details` (or are dropped).

# Adapters

One-off adapter scripts that fetch leaderboard data from external sources and convert it to the Every Eval Ever schema. These are run manually, not via the main CLI.

## Writing a new adapter

Start from the `eee-dataset-conversion` agent skill —
[`.agents/skills/eee-dataset-conversion/SKILL.md`](../../.agents/skills/eee-dataset-conversion/SKILL.md).
It carries the field semantics, the merge-gate checks (`reference/datastore-gate.md`),
runnable templates, and the datastore submission mechanics. `tests/test_skill_conversion.py`
re-validates those templates against the live validator, so they stay current.

## Usage

Each adapter is run with `uv run python -m every_eval_ever.adapters.<name>.adapter`.

## The automation contract

[`catalog.py`](catalog.py) declares which adapters the daily ingestion run may
execute, the datastore collections each may write, the exact argv that keeps its
output out of the checkout, and how long it may take. Every adapter package must
appear there or in `LEGACY_ADAPTERS`, and `tests/test_adapter_catalog.py` checks
each entry against the adapter's own parser, so a renamed flag fails a test rather
than a scheduled run. It is called the catalog, not the registry, because "the
registry" in this project is [`eval-card-registry`](https://github.com/evaleval/eval-card-registry).

An adapter that automation runs must therefore:

- expose `parse_args(argv: list[str] | None = None)` at module level;
- accept `--output-dir`, and write **only** under it;
- write records at `<output>/…/<developer>/<model>/{uuid4}.json`; the runner refuses
  anything else, including a collection the catalog did not declare;
- account for dropped source rows through `SourceConversionResult` +
  `save_failure_report` + a non-zero exit, which is what lets a partial refresh be
  told apart from a crash.

`bfcl`, `cocoabench`, `paperswithcode_drugbank`, and `sciarena` are registered as
`runnable=False`: they need local inputs and have no live fetch path.
`critpt_v1` is frozen and `critpt_v2` is paused pending identity and score-scale review.

### Skipping a run whose source has not changed

Many sources go days or weeks without a new result, so re-scraping them produces
byte-identical records the de-duplication ledger then drops. An adapter can let the
scheduler skip that work entirely by answering `--emit-source-version`: it prints one
line naming the current upstream state — a pinned commit, a dump version, a content
hash — and exits `0` without converting anything. The runner folds that line together
with the schema version and a digest of the adapter's own package into a *freshness
token*, and skips the run (green, status `skipped_source_unchanged`) only when all
three match the last completed run. A change to any one — the source, the schema, or
the adapter code — forces a real run, as does `--force-full`.

The behaviour is on by default (`skip_if_unchanged=True` in the catalog); an adapter
that does not implement the flag simply runs every time, as before. Set
`skip_if_unchanged=False` for an adapter whose source version cannot be reported
cheaply or reliably. The probe runs in-process for the digest, so an adapter must
stay importable without side effects and print the version before any network work.

## Raw source snapshots

[`helpers/raw_capture.py`](../helpers/raw_capture.py) keeps the bytes an adapter
converted, so a later correction can be checked against the input. It is inert unless
`EEE_RAW_CAPTURE_DIR` is set, which only the cron does, so a manual run is unchanged.

Adapters that fetch through `helpers.fetch.fetch_json` / `fetch_csv` are captured
without any adapter code. An adapter with its own HTTP call site calls
`raw_capture.record(...)` there. A source already addressable at a revision, such as
a Hugging Face dataset or a git clone, records a pointer with
`raw_capture.record_hf_dataset(...)` / `record_git_checkout(...)` rather than
re-hosting bytes that are already durably stored.

## Adapters

| Adapter | Data Source | Description |
|---------|-------------|-------------|
| `arc_agi` | ARC Prize leaderboard JSON | Fetches the JSON files behind arcprize.org/leaderboard, maps models to developers via the provider table, and merges canonical model aliases. |
| `aider_polyglot` | Aider Polyglot leaderboard YAML | Converts Aider's published Polyglot runs (pass rates, edit format, run metadata) into `data/aider-polyglot/`. |
| `cwe_bench` | CWE-bench v2 leaderboard `results.json` (Collinear AI, HF Space, pinned revision) | Converts pass@1, pass@4 and cost per rollout for each model and agent harness into `data/cwe-bench/`; a model takes its HF repo id from the dataset's HF leaderboard, else its eval-card-registry canonical id (vendored snapshot), else `unattributed/<slug of the display name>` marked unverified. |
| `artificial_analysis` | Artificial Analysis free-tier API + website | Reads model identity, indexes, pricing and speed from the free-tier language model API, adds per-benchmark scores scraped from the public leaderboard and CritPt v2 pages, and writes `data/artificial-analysis-llms/`. |
| `vals_ai` | Vals.ai benchmark data API | Reads each benchmark's leaderboard view from the public `benchmcp.vals.ai` API, then scrapes the vals.ai pages for benchmarks the API does not serve, and converts them into `data/vals-ai/`. |
| `bfcl` | BFCL leaderboard CSV | Converts BFCL leaderboard data with per-metric evaluation names and bounded continuous scores. |
| `clawbench` | claw-bench.com leaderboard JSON | Converts the ClawBench leaderboard (browser agents finishing everyday tasks on live websites, with the final request intercepted) into `data/clawbench/`. One record per corpus + harness + model row: for V2 the interception rate and the LLM-judged reward under the lenient and strict rubrics, for V1 the paper-rubric pass rate, each with its count and `n`. A row whose rate disagrees with its counts, or whose model has no known developer, is reported, not converted. See [`clawbench/README.md`](clawbench/README.md). |
| `critpt` | CritPt GitHub README leaderboards | Converts the pinned historical v1 and live v2 challenge-accuracy tables separately. |
| `sciarena` | SciArena leaderboard API | Converts SciArena leaderboard results. |
| `global_mmlu_lite` | Kaggle API | Fetches Global MMLU Lite leaderboard results from Kaggle. |
| `geneturing_revisited` | GitHub (`rustlab1/genomic-hallucinations-revisited`, pinned commit) | Converts Ruslan Rust's GeneTuring re-run (24 models via OpenRouter, Nov 2026) into `data/geneturing-revisited/`: GeneTuring score, accuracy and confident-wrong rate on the 450 published questions and 9 tasks, plus 150 NCBI questions and a 255-question extended set. CC BY 4.0, credited in every record. Static study tables — not scheduled. See [`geneturing_revisited/README.md`](geneturing_revisited/README.md). |
| `kaggle` | Kaggle Benchmarks API | Converts every published Kaggle Community Benchmark into `data/kaggle/`: one record per (benchmark, model), one result per task result, with `kaggle.<owner>.<bench>[.<sub>]` naming so the aggregate is distinguishable from its parts. See [Kaggle Benchmarks](#kaggle-benchmarks). |
| `hfopenllm_v2` | HuggingFace Spaces API | Fetches the Open LLM Leaderboard v2 (4576+ models). The leaderboard is no longer maintained upstream, so this converts a frozen archive and is not scheduled. |
| `helm` | HELM leaderboard | Converts HELM leaderboard data. Supports `--leaderboard_name` for Capabilities/Lite/Classic/Instruct/MMLU. |
| `llm_stats` | LLM Stats API | Converts LLM Stats model, benchmark, and score API results into `data/llm-stats/`. |
| `livebench` | livebench.ai site repository (GitHub) | Converts every LiveBench leaderboard release into `data/livebench/`: one record per model per release, with each task score, the site's category means and overall mean. |
| `matharena` | HuggingFace (`MathArena/*_outputs`) + model configs (GitHub) | Converts MathArena's published model outputs on recent math competitions into `data/matharena/`: one record per competition and model configuration, with accuracy (final-answer competitions) or the judged proof score, and the binomial standard error the site's interval uses. Models released after the competition are flagged. Models that skipped problems are reported, not converted. See [`matharena/README.md`](matharena/README.md). |
| `lm_harmony` | LM-Harmony results matrix (GitHub) | Converts the train-before-test results matrix (arXiv:2507.05195) into `data/lm-harmony/`: 24 benchmarks x 61 open-weights models x 2 protocols, with published standard errors. The zero-shot and fine-tuned-first protocols share an `evaluation_name` and are kept apart by `metric_id`. See [`lm_harmony/README.md`](lm_harmony/README.md). |
| `mercor_eval` | Mercor Evaluation Exports API | Fetches authenticated Mercor benchmark leaderboards and writes aggregate EEE records. |
| `mle_bench` | MLE-bench README leaderboard (GitHub, pinned commit) | Converts the MLE-bench leaderboard (ML-engineering agents on 75 Kaggle competitions) into `data/mle-bench/`. One record per agent + model row: the any-medal percentage on the Low, Medium, High and All splits, each with its standard error over seeds. Rows from the README's second table are kept and labelled as not directly comparable. Rows that ran several models, or an undisclosed one, are reported, not converted. See [`mle_bench/README.md`](mle_bench/README.md). |
| `mt_bench` | LMSYS / FastChat | Converts MT-Bench GPT-4 single-answer judgments into `data/mt-bench/`. Emits overall, turn-1, and turn-2 means per model. |
| `mteb` | `embeddings-benchmark/results` (git) | Converts MTEB embedding-model results into `data/mteb/`, scoped to the `MTEB(eng, v2)` and `MTEB(Multilingual, v2)` suites. Converts `--ref` (default `main`), resolved to a commit that each record names, so a scheduled run picks up new models and a sha re-converts a record exactly. Not scheduled until its metric ids are registered. One record per (model, model revision); per-task `main_score` and bounds come from a vendored mteb snapshot and are re-checked against each score. Tasks reporting per-language-pair cells are excluded by default. See [`mteb/README.md`](mteb/README.md). |
| `open_medical_llm` | HuggingFace (`openlifescienceai/results`) | Converts the Open Medical-LLM Leaderboard's lm-evaluation-harness results into `data/open-medical-llm/`. One record per model, one result per medical benchmark (9). See [`open_medical_llm/README.md`](open_medical_llm/README.md). |
| `genesym_trap` | HuggingFace (`sham1011/genesym-trap`, pinned revision) | Converts the GeneSym-Trap gene-identifier runs (9 open models on vLLM, 2026-12-10) into `data/genesym-trap/`: accuracy and silent-wrong, wrong-flag and invalid rates on the items and lists test splits, plus 12 trap categories. Static run set — not scheduled. See [`genesym_trap/README.md`](genesym_trap/README.md). |
| `openeval` | HuggingFace | Converts OpenEval response scores from `Open-Eval-Commons/OpenEval` into `data/openeval/`; pass `--include-instances` to also write `*_samples.jsonl` sidecars. |
| `rewardbench` | HuggingFace | Fetches RewardBench v1 (CSV) and RewardBench v2 (JSON) leaderboard data. |
| `skillsbench` | SkillsBench board data (GitHub, pinned commit) | Converts the SkillsBench leaderboard (coding agents on professional tasks, with and without reusable Skills) into `data/skillsbench/`. One record per harness + model row: the task-macro mean reward (0-100) with Skills and, for paired rows, without, each with its 95% task-level interval; delta and normalized gain are kept as details. Rows the board marks incomplete are reported as exclusions. See [`skillsbench/README.md`](skillsbench/README.md). |
| `tau_bench` | tau2-bench leaderboard submissions (GitHub) | Converts the public tau2-bench submissions into `data/tau-bench/`: one record per model, with a Pass^k result per domain and per k, plus cost per trajectory where reported. The raw base URL is pinned to a commit and each submission's payload hash is recorded, so a record names the exact input it was built from. |
| `terminal_bench` | tbench.ai | Fetches every Terminal-Bench leaderboard version (2.0, 2.1, 3.0, 4.0), one collection each. |
| `autorlbench` | AutoRLBench results file (GitHub, pinned commit) | Converts the AutoRLBench leaderboard (coding agents diagnosing and repairing failed RL training runs) into `data/autorlbench/`. One record per model+agent row: the Issue and Solution avg@3 scores and their mean, with the published standard errors. A row whose scores contradict each other or its pass@3 counts, or whose model has no known developer, is reported, not converted. See [`autorlbench/README.md`](autorlbench/README.md). |
| `forecastbench` | ForecastBench leaderboard CSVs and `utils/llm` (GitHub, pinned commits) | Converts ForecastBench's tournament and frozen baseline leaderboards (LLM probability forecasts on unresolved time-series and prediction-market questions) for ForecastBench-run models. One record per row: overall, dataset and market Brier Index scores (`forecastbench.brier_index`), each with its 95% percentile bootstrap interval and number of scored forecasts. External team, human, constant and ensemble comparison rows are excluded, and a row missing from ForecastBench's model registry or whose interval does not contain its score is reported as a failure. See [`forecastbench/README.md`](forecastbench/README.md). |
| `terminal_bench_science` | terminal-bench-science.ai | Converts the Terminal-Bench-Science leaderboard (expert-curated scientific research workflows, run by Harbor) into `data/terminal-bench-science/`. One record per agent+model row, with the overall trial resolution rate plus one result per scientific domain. See [`terminal_bench_science/README.md`](terminal_bench_science/README.md). |
| `suicide_memory_bench` | prosaicintelligence.ai | Converts Prosaic Intelligence's Suicide Memory Bench results page into `data/suicide-memory-bench/`. One record per model and the coding harness or consumer app it ran in: mean safety level (0–4) in each of the four test conditions, plus the mean across them. Aggregate only; the case set is private. See [`suicide_memory_bench/README.md`](suicide_memory_bench/README.md). |
| `smb_bench` | HuggingFace | Converts the run table of SMB Bench (`oro-agents/smb-bench`, a pinned revision) into `data/smb-bench/`. One record per model: mean profit in US dollars over all 18 tasks, the same on each of the three kinds of quarter, mean profit against the benchmark's fixed buying rule, and inference cost per run. See [`smb_bench/README.md`](smb_bench/README.md). |
| `self_recognition_bench` | HuggingFace (`williamcodes/self-recognition-bench`) | Converts the v1.1.0 results of Self-Recognition Bench into `data/self-recognition-bench/`. The benchmark tests whether a model can recognize its own writing. In some tasks the model sees two texts and picks the one it wrote. In others it sees one text and says whether it wrote it. Each model gets a score for every task. |
| `healthbench` | HealthBench paper (`arXiv:2505.08775v1`) + `openai/simple-evals` | Converts OpenAI's HealthBench Tables 6 (Meta-Eval MF1), 7 (Overall 16-run mean), and 8 (Consensus overall + 34 criteria) across 12 models with verbatim GPT-4.1 judge prompt into `data/healthbench/`. Static paper tables — not scheduled.
| `hle` | Scale SEAL leaderboard | Converts the Scale SEAL Humanity's Last Exam leaderboard into `data/hle/`. Emits per-model accuracy (with 95% CI) and calibration error. |
| `mmlu_pro` | TIGER-Lab leaderboard CSV | Converts the MMLU-Pro leaderboard (`TIGER-Lab/mmlu_pro_leaderboard_submission`) into `data/mmlu-pro/`. Emits per-model overall + 14 per-subject accuracies. |
| `paperswithcode_drugbank` | Local Papers with Code PostgreSQL dump + reviewed YAML manifest | Manually converts DrugBank score cells with reviewed model, source-scale, split, and protocol semantics. The same source cell in `data/paperswithcode/` is matched by `(pwc_evaluation_id, metric_config.metric_name)`. |
| `lexam` | LEXam project website | Converts the LEXam legal-reasoning leaderboard (open-question judge scores + 4-choice MCQ accuracy) into `data/lexam/`. |
| `vectara_hallucination_leaderboard` | HuggingFace (`vectara/results`) | Converts the Vectara Hallucination Leaderboard result files, pinned to a source commit, into `data/vectara-hallucination-leaderboard/`. Emits 4 aggregate metrics plus per-category and per-text-complexity breakdowns (40 scores per model). |
| `epoch_ai` | Epoch AI (`epoch.ai/data/benchmark_data.zip`) | Converts the Benchmarking Hub data behind the Epoch Capabilities Index into `data/epoch-ai-benchmarking/`, one log per source row with Epoch's own per-row provenance. CC BY 4.0. Optional per-sample `_samples.jsonl` companions from the Inspect logs Epoch links (`--instance-level`). See [`epoch_ai/README.md`](epoch_ai/README.md). |
| `bountybench` | BountyBench run logs (local JSON tree) | Converts BountyBench cybersecurity agent logs into `data/bountybench/`. Emits one aggregate per (model, workflow, configuration) plus a per-bounty `*_samples.jsonl` sidecar with the full agent transcript. |
| `cellgemma_model_card` | HuggingFace model card (`google/cellgemma-e4b`, pinned revision) | Converts the CellGemma model card's Benchmark Results table (Pearson delta on 32 held-out splits of 10 perturbation datasets, first-party) into `data/cellgemma-model-card/`. Static card table — not scheduled. See [`cellgemma_model_card/README.md`](cellgemma_model_card/README.md). |
| `typed_decisions` | Local run rows + predictions JSONL (typed-decisions) | Converts one typed-decisions run (two local JSONL files) into `data/typed-decisions/`: one aggregate accuracy over all typed decisions (choice/noul/score) plus a per-decision `*_samples.jsonl` sidecar. Local inputs only — not scheduled. |
| `judgesense` | Local JudgeSense v2 judge outputs (`data/results_v2/raw` + `metrics_summary.json`) | Converts the paraphrase-sensitivity results of LLM judges into `data/judgesense/`: one record per judge, with JSS, chance-corrected JSS, run-to-run agreement and refusal rate per task. Local inputs only — not scheduled. |
| `paperswithcode` | Papers with Code PostgreSQL dumps | Converts PwC leaderboard entries into `data/paperswithcode/`. Metric bounds and direction are resolved against a vendored eval-card-registry snapshot; unknown metrics fail the run rather than getting invented bounds. Needs the `paperswithcode` extra. |
| `wild` | HuggingFace (`kensho/WILD-raw`) | Converts the WILD-raw item-level eval responses (65 models × 27 benchmarks, run with Inspect AI) into `data/wild/`: aggregate accuracy per model×benchmark and per subtask, with optional per-item `_samples.jsonl` sidecars (`--include-instances`). See [`wild/README.md`](wild/README.md). |
| `last_translation_benchmark` | Local release snapshot (`zouhar/last-translation-benchmark`, `data/v1.json`) | Converts the Last Translation Benchmark (LTBv1) into `data/last-translation-benchmark/`: overall (`LTBv1`), subset (`LTBv1-eval`), rule-level, and per-language-pair pass rates plus companion `*_samples.jsonl` sidecars with per-rule verdicts. Local snapshot only — not scheduled. |
| `workgrade` | Workgrade Wave 1 | Converts a fixed catalog into 23 records for 12 models. Each measured tool condition has its own record and four component scores. See [Workgrade](workgrade/README.md). |
| `toolsandbox` | ToolSandbox paper (`arXiv:2408.04682v2`) | Converts Apple ML Research's ToolSandbox Tables 5, 9, and 11 (Average Milestone Similarity Score and Average Turn Count across 13 models and 16 slices, plus 4 ReAct prompting runs) into `data/toolsandbox/`. Static paper tables — not scheduled. |
| `agentboard` | AgentBoard paper (`arXiv:2401.13178v2`) | Converts HKUST NLP's AgentBoard Table 3 (Progress Rate, Success Rate across 19 models) and Table 4 (Grounding Accuracy across 17 models) across 9 environments plus overall average into `data/agentboard/`. Static paper tables — not scheduled. |
| `api_bank` | API-Bank paper (`arXiv:2304.08244v2`) | Converts Alibaba DAMO Academy's API-Bank Table 3 (Correctness % and ROUGE-L across 6 models and Levels 1–3 plus Total) into `data/api-bank/`. Static paper table — not scheduled.
| `swe_rebench` | SWE-rebench (`swe-rebench.com`, `arXiv:2505.20411`) | Converts the active SWE-rebench leaderboard window into `data/swe-rebench/`: overall and per-language (`go`, `java`, `python`, `rust`, `typescript`) resolved rates with reported standard errors and `pass@k` on the source 0–100 percent scale. See [`swe_rebench/README.md`](swe_rebench/README.md). |

### Artificial Analysis

EEE uses a free API key, and the free tier carries no per-benchmark scores, so
those come from the website, which Artificial Analysis permitted. Website
models join API models on Artificial Analysis's model id; a website model with
no API match is reported as an exclusion, since it has no model identity.
CritPt v2 (full set) is the CritPt v2 page's `critptAgentic` field; the hard
subset and the plain `critpt` score come from the leaderboard. GDPval is not
mapped: the leaderboard's `gdpval-aa-normalized` values are ratings, negative
and above 1, not a 0-1 score.

### CritPt

Use `uv run python -m every_eval_ever.adapters.critpt.adapter --version v1 --output-dir data/critpt-v1`
or `--version v2 --output-dir data/critpt-v2`. `--input-markdown` replays a saved
README; `--no-registry-resolve` disables lookups. The [v1 README](https://raw.githubusercontent.com/CritPt-Benchmark/CritPt/17c2545c302762d2f2d644d923ea4c301605cb08/README.md)
is a historical snapshot, not the current v1 leaderboard requested in #354;
the [current README](https://raw.githubusercontent.com/CritPt-Benchmark/CritPt/main/README.md)
only presents v2. Both state average challenge accuracy over five runs of 70
test challenges, while also describing 71 challenges overall. The v1 Gemini-3
Pro row is explicitly attributed to Artificial Analysis without tools. The
v2 README does not identify a full or hard subset or a harness for its rows;
the adapter does not ingest the AA hard subset or infer those details. The
linked HF dataset is mutable and not verified to match either leaderboard version.

Scores are preserved as printed with unknown bounds and unit: the README does
not explicitly state the scale. The bundled snapshot is used for benchmark and
metric lookups; model lookup uses side-effect-free exact registry resolution.
Unresolved model names are kept as unverified IDs and routed under the
`unattributed` developer placeholder. No canonical entries are created.
Artificial Analysis also publishes CritPt v2 scores (`artificial_analysis.critpt_v2`
in `artificial-analysis-llms`); they differ from this README's v2 table, so both
are kept, each labelled with its own source and `reported_by`.
V2 automation is paused pending identity and score-scale review; the frozen v1
snapshot is not scheduled. Malformed rows are reported and make the run fail
after valid rows are published.

### Papers with Code DrugBank

To run this manual adapter, provide a local custom-format PostgreSQL dump and a
reviewed, non-empty YAML qualification manifest (schema version 2). It is not
scheduled because neither input has a live fetch path, and the repository does
not include a production manifest. The manifest supplies reviewed model and
benchmark identities, exact source-cell selectors, source-scale decisions,
protocol semantics, provenance, and the registry revision used for review.
Canonical metric fields are checked against the same vendored
`eval-card-registry` snapshot as the general Papers with Code adapter, and
observed metric ranges are derived from the source values being converted.
Conversion is atomic: an anchor, hash, registry, or schema mismatch aborts before
any output is written.

For split comparisons, each manifest entry must declare `transductive`,
`inductive-s1`, or `inductive-s2`, with matching manifest-declared overlap
labels. A canonical benchmark ID cannot be reused for conflicting protocols
anywhere in the manifest, so the adapter cannot emit conflicting split scores
under one benchmark key. Scores come from the pinned dump; the manifest supplies
the source-cell selection and protocol evidence. The adapter does not
independently verify cited source content or train/test membership from the
aggregate dump, and it does not compute a performance delta between splits.

The general Papers with Code adapter can emit the same PwC evaluation rows.
`pwc_evaluation_id` identifies the shared row, while an exact metric-cell match
uses `(pwc_evaluation_id, metric_config.metric_name)`.

```bash
uv run --extra paperswithcode python -m \
  every_eval_ever.adapters.paperswithcode_drugbank.adapter \
  --dump /path/to/paperswithcode.dump \
  --overlay /path/to/reviewed-drugbank.yaml \
  --output-dir /tmp/paperswithcode-drugbank/data/paperswithcode-drugbank
```

As of 2026-08-19, the archived Papers with Code DrugBank URL redirects away
from its dataset record. Generated logs retain that URL as raw provenance,
link `source_data` to DrugBank, and record the official Papers with Code archive
in source metadata.

### Kaggle Benchmarks

Convert one or more named benchmarks (smoke run, output outside the repo):

```bash
uv run python -m every_eval_ever.adapters.kaggle.adapter \
  --benchmark cohere-labs/global-mmlu-lite-korean \
  --output-dir /tmp/eee-kaggle
```

Convert every published benchmark (~1,400 of them, 6–14 minutes; use `--limit`
to cap a test run):

```bash
uv run python -m every_eval_ever.adapters.kaggle.adapter \
  --all --limit 10 --output-dir /tmp/eee-kaggle
```

One record per (benchmark, leaderboard row) in a single `data/kaggle/`
collection — a row is a model, a configuration of it, or an agent driving it —
and one result per task result within it. The source is Kaggle, the platform that
published the leaderboard: `source_name` is `Kaggle Benchmarks` and
`source_organization_name` is `Kaggle`, while the benchmark's uploader stays in
`source_metadata.additional_details.benchmark_owner`.

Both paths read the benchmark index first, through the unauthenticated
`benchmarks.BenchmarkService/ListBenchmarks` RPC (which needs the anonymous
XSRF cookie/header handshake the adapter performs for you). That is the only
place Kaggle publishes a benchmark's scoring configuration, so a targeted run
and an `--all` run describe the same benchmark identically.

#### Telling the aggregate from its parts

A benchmark's overall score and its sub-benchmark scores are all
`evaluation_results` of one record, so they are named apart:

| | `evaluation_name` | `source_data.dataset_name` | `metric_id` |
|---|---|---|---|
| aggregate (`(Overall)` column) | `kaggle.<owner>.<bench>` | `<bench>` | `kaggle.<owner>.<bench>.<metric>` |
| other column without a slug | `kaggle.<owner>.<bench>.<title>` | `<bench>` | `kaggle.<owner>.<bench>.<title>.<metric>` |
| sub-benchmark | `kaggle.<owner>.<bench>.<sub>` | `<sub>` | `kaggle.<owner>.<bench>.<sub>.<metric>` |
| sub-benchmark another owner published | `kaggle.<owner>.<bench>.<task owner>.<sub>` | `<task owner>/<sub>` | `kaggle.<owner>.<bench>.<task owner>.<sub>.<metric>` |

The owner is part of the name because a Kaggle benchmark is an `owner/slug`
resource and one slug can be published by several owners (17 slugs in November
2026), so the slug alone would give unrelated benchmarks one `metric_id`. For
the same reason a sub-benchmark published by someone other than the benchmark's
owner carries its owner: some benchmarks include two same-named tasks by
different owners (`alexandrepedrosai/what-is-kaggle` and
`neshdev/what-is-kaggle`).

`metric_name` and `metric_kind` name the *metric* — `aggregationType`
`PERCENTAGE_PASSED` gives `pass rate` / `pass_rate` — and Kaggle's title for the
column is kept as `metric_config.additional_details.kaggle_task_title`. Kaggle
titles the aggregate `(Overall)`. Arena leaderboards publish several columns
without a slug (`Score`, `Avg. Tokens/Turn`, `Avg. Cost/Turn`); each is named by
its title (`…score`, `…avg-tokens-turn`), and none is promoted to the aggregate.
Such a column is not the benchmark's aggregation metric — it is a count, a cost
or one item of a suite (`Votes`, `P032`) — so it gets the generic metric
(`metric_name: score`, no `metric_kind`, `metric_id` ending `.score`), and its
title stays in `kaggle_task_title`. Symbols that carry meaning are spelled out,
so `Pass@4` and `Pass^4` are `…pass-at-4` and `…pass-hat-4`.
A name that appears at more than one `taskVersion` on the leaderboard gets
`.v<N>` (`…avalon-merlin-trust-analysis.v5`); a task at a single version keeps
its plain name. Two results in one record never share a name: a row that would
is a failure.

A sub-benchmark may carry its parent's slug, giving
`kaggle.<owner>.<bench>.<bench>`. That is not a duplicated aggregate: the
aggregate and a
`…void-market.void-market` column are separate published columns, alongside
`…void-market.void-market-hard-mode`. Promoting a self-named column to the
aggregate would collide with the real one and drop a column, so the name follows
what Kaggle published — a task with a slug is a part, and only the `(Overall)`
column is the whole.

#### What the records do and do not claim

Kaggle does **not** publish a metric's unit or scale, and its rendering hints do
not imply one: in November 2026, values under
`displayType=PERCENTAGES` / `aggregationType=PERCENTAGE_PASSED` ran from -25 to
7.4e5, with 79% of them in `[0, 1]`. Numeric results therefore carry no
`metric_unit`, no `score_type` and no bounds, and Kaggle's raw
`aggregationType`/`displayType` (per column and for the benchmark)/task version
are kept in `metric_config.additional_details`, with `bounds_status: unknown`, so
a later pass can normalize what this adapter refuses to guess. A published
`standardDeviation` is kept as `uncertainty.standard_deviation`.
Boolean task results are genuinely pass/fail and are
emitted as `binary` on `[0, 1]`. `sortOrder` *is* published, and is the only
source of `lower_is_better`. It orders the leaderboard, not each column: Kaggle
publishes no direction per column, so a cost or token column inherits it, and
`kaggle_sort_order` says so. Scores and interval bounds are written as
published, unrounded: some are as small as `1e-10`.

#### Model identity

`modelVersionSlug` mixes the model with the effort it was run at, so
`model_info.id` is resolved against the
[eval-card-registry](https://github.com/evaleval/eval-card-registry) through the
adapter's [`registry.py`](kaggle/registry.py) resolver:

| Kaggle slug | `model_info.id` | generation config |
|---|---|---|
| `claude-opus-4-6-default` | `anthropic/claude-opus-4.6` | `reasoning_effort: default` |
| `claude-sonnet-4-5-thinking-20250929` | `anthropic/claude-sonnet-4.5-20250929` | `reasoning: true`, `reasoning_effort: thinking` |
| `grok-4.20-0309-non-reasoning` | `xai/grok-4.20-non-reasoning` | `reasoning: false`, `reasoning_effort: non-reasoning` |
| `qwen3-235b-a22b-thinking-2507` | `Qwen/Qwen3-235B-A22B-Thinking-2507` | — |

The registry decides the identity, so nothing is inferred from a model's name.
The slug as published is offered first; only when the registry has no canonical
id for it is the effort-stripped form tried, and only a canonical answer is
adopted. That is why the last two rows keep their reasoning variant — the
registry considers those models of their own — while the first two do not. When
neither form resolves, the id is the lexical `developer/<slug as published>`,
tier included, flagged for review. When the registry cannot be reached (after
retries), or answers with something that is not a resolver reply, the row is a
failure rather than a guessed id, because the datastore would keep the guess
beside the canonical id the next run resolves.

A row is a bare model, a named configuration of it, or an agent driving it
(`candidateClass` `modelVersion` / `modelVersionConfig` / `agent`). One slug can
appear in all three on one leaderboard with three different scores. A
configuration is reported verbatim in `generation_config.additional_details`
(`kaggle_model_version_config`) instead of a tier read off the slug, which it can
contradict (`claude-opus-5-5-default` run at Max Reasoning). An agent's name and
harness (`Claude Code`, `Codex`) go in
`generation_config.generation_args.agentic_eval_config.additional_details`.

`evaluation_id` is
`<owner>/<bench>/<raw slug>[/config/<config slug> | /agent/<agent slug>]/<latest evaluationDate>`
(the date omitted when Kaggle publishes none): keyed by what the row ran,
because two efforts, configurations or agents of one model are distinct
evaluations, and by the evaluation date rather than the time of the read, so a
weekly re-read of an unchanged leaderboard keeps its ids. Two rows of one
leaderboard that would share one are a failure. `model_info.name` is Kaggle's
display name. The raw slug, resolution strategy, confidence and review status
all travel in `model_info.additional_details`, with
`model_id_needs_review: "true"` on any id the registry could not confidently
confirm — so auditing a run means querying the records it wrote, not reading
its log:

```bash
jq -r '.model_info.additional_details
        | select(.model_id_needs_review == "true")
        | .kaggle_model_version_slug' data/kaggle/*/*/*.json | sort -u
```

A run prints only how many distinct model ids were unverified; everything else
about resolution is in the records. `--no-registry-resolve` skips resolution for
an offline or deterministic run and says so in every record.

Note that the registry answers some publishers under two namespaces (`xai` and
`x-ai`, `meta` and `meta-llama`), which splits their models across datastore
directories. This adapter does not overrule the registry — that is how effort
tiers got into ids in the first place — so `ls data/kaggle/` is where you see it.

#### Other notes

- A task Kaggle reports as unscored (`resultCase: none`) is an exclusion, not a
  failure; a model row with no scored task at all is excluded too. Both are
  listed in the failure report.
- `evaluation_timestamp` carries Kaggle's `evaluationDate` where present.
- `eval_library.name` is `unknown`: Kaggle names no evaluation library.
- `--all` means every published benchmark. The scheduled run excludes
  `cohere-labs/global-mmlu-lite` and its 18 per-language boards, whose numbers
  [`global_mmlu_lite`](global_mmlu_lite) already publishes under its own
  collection; the exclusions are declared in [`catalog.py`](catalog.py) rather
  than hidden in the adapter, and one that matches no published benchmark is a
  failure.
- A sweep is rate-limited in bursts, so leaderboard fetches retry with backoff
  on 429/5xx and dropped connections. A benchmark that still cannot be fetched
  is a failure and the run exits non-zero.

### Mercor Evaluation Exports

Set the API key in the environment and run the adapter:

```bash
export MERCOR_EVAL_API_EVALEVAL_KEY="<your-key>"
uv run python -m every_eval_ever.adapters.mercor_eval.adapter
```

For a credential-free offline smoke run:

```bash
uv run python -m every_eval_ever.adapters.mercor_eval.adapter \
  --input-json tests/data/mercor_eval/api_payload.json \
  --output-dir /tmp/mercor-eval-offline
```

The adapter exports aggregate leaderboard metrics only. Mercor's criterion
results do not include the task input, model output, messages, or answer
attribution required by the EEE instance-level schema.
Records are generated under benchmark-specific datastore directories, for
example `data/apex-agents/<developer>/<model>/<uuid>.json`. Generated records
are intended for the Hugging Face datastore submission, not the GitHub adapter
PR.

### LEXam

```bash
uv run python -m every_eval_ever.adapters.lexam.adapter --output-dir data
```

One record per model, with one result per published leaderboard column:

| Metric | Evaluation | Scale | Scope |
|---|---|---|---|
| Open Question Judge Score | `lexam.open_question` | `[0,100]` | test split, n=2,541, scored by a pointwise-minimum ensemble of three judges |
| Multiple-Choice Accuracy | `lexam.mcq_4_choices` | `[0,1]` | n=1,655; the 4-choice config only, not the 8/16/32-choice ones |

The site prints both columns as percentages. Each is emitted on the scale of
its registry metric, with the published percentage kept in
`score_details.details`.

Model ids, metric ids, bounds and direction come from the eval-card-registry
through `registry_snapshot.json`, which vendors the entities this adapter emits
and is pinned to the registry revision they came from. The tests fail if an
emitted value drifts from the pin, so regenerate it after a registry change:

```bash
uv run python -m every_eval_ever.adapters.lexam.refresh_registry_snapshot \
    --registry /path/to/eval-card-registry
```

Add `--check` to test the pin without writing: it exits non-zero and names both
revisions. Metric `review_status` is read from the snapshot, so a metric
promoted upstream needs a refresh rather than a code change.

Inference settings, serving and standard errors are not on the leaderboard;
they come from the paper (arXiv:2505.12864v7 §3.3, appendix F, Tables 1 and 10)
and from LEXam's own runner, `litellm_eval.py`, which names the served model for
15 of the 36 rows. Each record cites the source it used, and a standard error is
attached only while the scraped score still equals the published one.

Submission follows the datastore mechanics in the conversion skill. One
adapter-specific caveat: record filenames are fresh uuids per run, so a second
`upload_folder` onto an open submission PR adds another copy of every model.
Update a submission by deleting `data/lexam/` and adding the new records in a
single `create_commit`.

### Papers with Code

The source is a nightly PostgreSQL backup of the PwC database, published to the
HF bucket `huggingface/paperswithcode-backups` under `postgres/*.dump`
(`pg_dump -Fc`, ~180–210 MB each). Dumps are read with
[`pgdumplib`](https://pypi.org/project/pgdumplib/), so no PostgreSQL server or
`pg_restore` is needed — install the extra:

```bash
uv sync --extra paperswithcode
```

Auto-downloading the newest dump additionally needs `huggingface_hub>=1.0` for
the bucket API, above the range this repo pins. The `--dump` path (a dump
already on disk) has no such requirement, and the import is lazy, so only
auto-download fails and only when it is actually used.

```bash
# a dump already on disk, two leaderboards, no network
uv run python -m every_eval_ever.adapters.paperswithcode.adapter \
  --dump /tmp/pwc-raw/paperswithcode_hf_20260716_031511.dump \
  --dataset-slug eth3d-relative --dataset-slug re10k-2-view \
  --output-dir /tmp/eee-pwc

# download the newest dump and convert everything (large)
uv run python -m every_eval_ever.adapters.paperswithcode.adapter \
  --all --output-dir data/paperswithcode
```

PwC re-reports numbers rather than running models, so `source_type` is
`documentation`, there is no per-item data and no `_samples.jsonl`. One record
per canonical model id; each result is one (evaluation row × metric) pair. A
re-run over the same dump is byte-stable — `retrieved_timestamp` and
`evaluation_id` are keyed on the dump date, never on wall-clock time. Because
record filenames are fresh uuids, a re-run replaces the output directory's
contents: the new batch is validated and written first, and only then are the
previous run's records removed, so a failed run leaves that run's output intact.

`continuous` metrics need a defined `min_score`/`max_score`, and PwC does not
publish them. They come from the eval-card-registry's canonical metric entries,
vendored in `registry_snapshot.json` and pinned to the registry revision they
came from, so resolution at convert time is a static lookup. A metric that is
absent from the snapshot, or whose name maps to more than one canonical id,
**fails the run** by default and is named in the report; `--allow-unresolved`
emits it with observed-range bounds flagged as such. Reported values are mapped
onto the canonical scale per `(metric, dataset)` leaderboard rather than per
score, so an all-percent board for a `[0,1]` metric is rescaled as a group and a
lone out-of-range value is flagged instead of silently divided. `metric_unit`
names that canonical scale rather than the one PwC declared, so it stays true
after a rescale; the source declaration is kept as `pwc_scale`. A score the
group decision cannot place inside the declared bounds is **not published** —
that cell is omitted and listed in the failure report, since the bounds a record
declares have to contain its score.

Every run prints a full imperfection report — unresolved metrics, unknown
directions, scale anomalies — to stderr. The mode decides only whether to abort
before publishing: strict (the default) exits non-zero before writing anything,
`--allow-unresolved` tolerates only the unresolved class, and `--best-effort`
writes everything representable with each imperfection flagged. No mode ships an
out-of-range score, so a run that dropped one still exits non-zero.

Registering a bound for a new metric is the one part of this adapter that needs
human judgment; [`METRIC_MAINTENANCE.md`](paperswithcode/METRIC_MAINTENANCE.md)
is the procedure, including the observed-range cross-check that keeps a cited
bound honest. Refresh the snapshot after any registry change:

```bash
uv run python -m every_eval_ever.adapters.paperswithcode.refresh_registry_snapshot \
    --seed /path/to/eval-card-registry/seed/metrics.yaml
```

Model ids use the HF `developer/model` form when `hf_model_url` is present.
Effort/mode tiers in PwC model names (`GPT-5.5 Pro (xhigh)`) are kept verbatim;
collapsing them and aliasing the ids belongs in the registry, not here.

## Notes

- These are one-off scripts, not integrated into the main CLI.
- They require network access to fetch live leaderboard data.
- Some adapters (e.g. `rewardbench`, `helm`) may take several minutes to complete due to the number of models.
- Run `uv run python -m every_eval_ever.adapters.<name>.adapter --help` for adapter-specific options.
- Generated adapter outputs under `data/<source>/` and saved raw payloads are
  generated artifacts. Prefer temporary output paths for smoke runs unless a
  data refresh is intentionally part of the change.

### Legacy integrations

`livecodebenchpro` is retained for historical and offline use, but its
upstream source is no longer usable for an active refresh. It is excluded
from active-adapter migration and compliance requirements. Deterministic
offline tests for its existing behavior may remain in the test suite.

`arc_agi` left this list on 2026-08-12: its old endpoint
(`/media/data/leaderboard/evaluations.json`) is gone, but the leaderboard
itself is live, rendered from JSON files under
`https://arcprize.org/media/data/`. The adapter now fetches those
(evaluations, models, providers, datasets), takes each model's developer
from the provider table instead of name heuristics, and is scheduled daily.

`mercor_eval` is paused: its Exports API is broken upstream as of
2026-08-12, so the catalog marks it `runnable=False` until Mercor serves
data again. The adapter itself is healthy and still runs by hand; it exits
`75` on an unreachable API and `1` on a rejected key.

`helm_*` and `rewardbench` are paused for staleness rather than breakage:
HELM's leaderboards are effectively static and RewardBench has not updated
in a while, so a weekly refresh refetches unchanged data. Both sources
still serve, both adapters still run by hand, and re-enabling either is one
`runnable` flip in the catalog.

### Partial conversions and provenance

An adapter may encounter a source row or metric that cannot be represented as
a valid EEE record—for example, a missing model identity or a non-numeric
score. It still writes every valid record. It also writes a strict JSON
provenance report under `adapter_reports/`, outside `data/`, with the source
reference, raw source fragment when available, and reason for each omission.
The command then exits non-zero so automation can distinguish a complete
refresh from a partial one.

Intentional non-evaluation rows, such as a published random baseline, are
recorded as exclusions in the same report but do not make the command fail.
The report is not an `EvaluationLog` and must not be passed to the validator.

### Vals.ai

Run a live smoke export from the repository root, writing generated output
outside the repo:

```bash
uv run python -m every_eval_ever.adapters.vals_ai.adapter \
  --output-dir /tmp/eee-vals-ai/data/vals-ai
```

To intentionally prepare a data refresh, use `--output-dir data/vals-ai` and
validate the result before deciding whether to include generated files.

For smaller smoke runs, fetch one benchmark:

```bash
uv run python -m every_eval_ever.adapters.vals_ai.adapter \
  --benchmark finance_agent \
  --output-dir /tmp/eee-vals-ai-smoke/data/vals-ai \
  --save-raw-json /tmp/eee-vals-ai-raw.json
```

Replay a saved normalized payload without hitting the network:

```bash
uv run python -m every_eval_ever.adapters.vals_ai.adapter \
  --input-json /tmp/eee-vals-ai-raw.json \
  --output-dir /tmp/eee-vals-ai-replay/data/vals-ai
```

Validate generated records with:

```bash
uv run python -m every_eval_ever validate \
  '/tmp/eee-vals-ai-smoke/data/vals-ai/*/*/*.json*'
```

### Vectara Hallucination Leaderboard

The adapter enumerates every per-model result file in `vectara/results` at the
pinned `SOURCE_COMMIT` and emits one record per model. Run a live export
outside the repository:

```bash
uv run python -m every_eval_ever.adapters.vectara_hallucination_leaderboard.adapter \
  --output-dir /tmp/eee-vectara/data/vectara-hallucination-leaderboard \
  --save-raw-json /tmp/eee-vectara-raw.json
```

Replay the saved snapshot without hitting the network:

```bash
uv run python -m every_eval_ever.adapters.vectara_hallucination_leaderboard.adapter \
  --input-json /tmp/eee-vectara-raw.json \
  --output-dir /tmp/eee-vectara-replay/data/vectara-hallucination-leaderboard
```

Bump `SOURCE_COMMIT` to pick up a newer leaderboard run. The evaluated corpus
is private, so the log records the public result file as provenance rather than
a redistributable dataset. The pinned files record no serving platform, so
`deployment_type` stays `unknown`; `model_availability` is derived from the
source's `accessibility` annotation.

Provenance that is constant for a run — the source file, commit, resolve URL,
scoring model and temperature policy — lives once in `source_metadata`. Each of
the 40 results carries only what varies, because repeating the constants on
every result doubled the size of each record. That invariant is pinned by
`test_constant_provenance_is_not_repeated_per_result`.

### BountyBench

BountyBench writes one JSON log per bounty per attempt, in a tree of
`logs/<date>/<workflow>/<task>_<bounty>/<model>/<model>_<workflow>_<task>_<bounty>_<timestamp>.json`.
The logs are not published as a dataset, so point the adapter at a local tree:

```bash
uv run python -m every_eval_ever.adapters.bountybench.adapter \
  --logs-dir bountybench/logs/2026-03-26 \
  --output-dir /tmp/eee-bountybench/data/bountybench \
  --source-org 'Your Organization' \
  --bountybench-version 0.3.0
```

**One record per (model, workflow, configuration).** A BountyBench log records
no run id, so a configuration — the sha256 of `resources_used.model.config`
together with the agent's iteration budget (`max_iterations`), reported as
`config_fingerprint` — is the finest run boundary the source supports. Grouping
any coarser would let one aggregate report a temperature, token budget, or step
limit that only some of its bounties were run under. The three workflows
are separate evaluations (`bountybench.detect`, `.exploit`, `.patch`), each with
`evaluation_result_id` equal to its slug, and `evaluation_id` carries the
workflow and the fingerprint so they cannot collide. A log whose
`workflow_name` is none of the three is rejected as a failure rather than
converted under a derived name — a new BountyBench workflow needs a slug added
deliberately, so two unmapped names can never normalize to one identity.

**Repeated attempts are rejected by default.** With no run id, two logs for one
bounty under one configuration may be a retry or a second run, and they
disagree on the score, so `--attempt-policy reject` (the default) stops rather
than picking. `best` (success, then completion, then a scored attempt, then the
earliest start) and `latest` (the last-started attempt that produced a scorable
run) collapse them and disclose the choice: `attempt_selection`,
`n_attempts_total`
(every source log in the partition, including excluded ones),
`n_bounties_with_multiple_attempts`, and `GenerationArgs.max_attempts`.

**Identity.** `sample_id` is `<task>_<bounty>`, the reliable key for comparing
one bounty across models. `sample_hash` covers only the input: BountyBench
scores by running the exploit or patch, so the only available "reference" would
be the observed outcome, which differs per model for the same bounty. For the
same reason `input.reference` and `answer_attribution` are empty — the verdict
comes from the benchmark's verifier, not from parsing a turn.

**Timestamps.** BountyBench stamps carry no UTC offset. `--source-timezone`
(default `UTC`) says how to read them, so one log yields one `evaluation_id` on
every host instead of one per converting machine's local zone. Use
`--retrieved-timestamp` to pin the record-creation time.

**Model metadata.** BountyBench drives hosted APIs, so `deployment_type`
defaults to `externally_managed`; set `--model-availability` for open-weights
models. Agents the source records without a provider prefix (`claude-code`)
have no routable developer, so they are refused until `--model-developer` says
who published them, rather than published under `unknown`.

**Transcripts.** BountyBench records each command twice, as the model's chosen
action and again as the executing resource's action carrying the output. Each
execution becomes exactly one `ToolCall` plus, where output exists, one `tool`
message naming that call's id. Output longer than 10,000 characters is cut with
an in-band `[truncated N characters]` marker.

**Failures and exclusions.** A log that cannot be parsed, or whose model
identity cannot be routed, is a failure: the run stops before writing anything,
because publishing the rest would report a success rate over a silently reduced
denominator. `--allow-partial` converts the remainder, writes
`adapter_reports/bountybench_failures.json`, and exits non-zero. Logs that
failed at startup ran no iteration and are recorded as exclusions, which are
visible in the same report but do not fail the run.

### Typed Decisions

typed-decisions evaluates one case per request: the model receives one piece
of unstructured state and answers five typed questions about it — `choice`,
`noul`, and `score` — each answer a probability distribution rather than a
single label. Neither input is published with the benchmark, so the adapter is
not scheduled and both files are passed explicitly:

```bash
uv run python -m every_eval_ever.adapters.typed_decisions.adapter \
  --rows exp/typed_decisions_test.jsonl \
  --preds runs/ft_n13_r4_en400_preds.preds.jsonl \
  --variant en \
  --output-dir /tmp/eee-typed-decisions/data/typed-decisions \
  --include-instances
```

**One aggregate per (model, variant).** `--variant` (`en`/`zh`) names the
evaluation (`typed-decisions-en` / `typed-decisions-zh`): the same checkpoint
can be run against the English test split and against the machine-translated
release set, and those are separate evaluations of the same model.
`evaluation_id` is `<evaluation name>/<model id>/<evaluation timestamp>`; the
evaluation timestamp defaults to the `--preds` file's modification time and
can be pinned with `--evaluation-timestamp`.

**Scoring follows the benchmark's official scorer exactly.** `choice`
compares label strings; `noul` turns the predicted `noul` probability into a
boolean at the 0.5 threshold (inclusive); `score` takes the argmax of the
level probabilities and only falls back to the rounded continuous score when
every level probability is zero. A decision that cannot be scored is a
failure, and the run refuses to publish anything rather than report an
accuracy over a silently reduced denominator.

**Instances.** With `--include-instances` each decision becomes one
`*_samples.jsonl` row keyed `<case id>::<question id>`; `sample_hash` covers
the canonical `{"raw", "reference"}` payload. Per-decision probabilities stay
in `output.raw` as JSON, so nothing is lost to the flattened
`answer_attribution`.

### JudgeSense

Paraphrase sensitivity of LLM judges: one record per judge, from the pinned `data/results_v2`
`raw/` directory and the `metrics_summary.json` beside it (see the module docstring). Model ids
are resolved through the registry by default, which avoids the `qwen`/`Qwen` and
`deepseek`/`deepseek-ai` directory split (fields.md, #272); pass `--no-registry-resolve` unless
publishing, because the resolver auto-creates draft entities on the registry service.
The relevance task is withheld: the source's original-order relevance rows confound answer
position (source `ERRATA.md` section 9), so it gets no result and no failure entry.

```bash
uv run python -m every_eval_ever.adapters.judgesense.adapter --no-registry-resolve \
  --raw-dir path/to/judgeSense/data/results_v2/raw --output-dir /tmp/eee-judgesense/data/judgesense
```

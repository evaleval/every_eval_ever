# Every Eval Ever

> [EvalEval Coalition](https://evalevalai.com) — "We are a researcher community developing scientifically grounded research outputs and robust deployment infrastructure for broader impact evaluations."

📄 **[Paper (arXiv:2606.14516)](https://arxiv.org/abs/2606.14516)**

**Every Eval Ever** is a shared schema and crowdsourced eval database. It defines a standardized metadata format for storing AI evaluation results — from leaderboard scrapes and research papers to local evaluation runs — so that results from different frameworks can be compared, reproduced, and reused. The three components that make it work:

- 📋 **A metadata schema** ([`eval.schema.json`](every_eval_ever/schemas/eval.schema.json)) that defines the information needed for meaningful comparison of evaluation results, including [instance-level data](every_eval_ever/schemas/instance_level_eval.schema.json) and [traces](every_eval_ever/schemas/trace.schema.json) of multi-turn and agent runs
- 🔧 **Validation** that checks data against the schema before it enters the repository
- 🔌 **Converters** for [Inspect AI](every_eval_ever/converters/inspect/), [HELM](every_eval_ever/converters/helm/), [lm-eval-harness](every_eval_ever/converters/lm_eval/), [DeepEval](every_eval_ever/converters/deepeval/), and [RAGAS](every_eval_ever/converters/ragas/), so you can transform your existing evaluation logs into the standard format

Add the package to your project:

```bash
uv add every-eval-ever
```

Optional converter dependencies:

```bash
uv add 'every-eval-ever[inspect]'
uv add 'every-eval-ever[helm]'
uv add 'every-eval-ever[all]'
```

> [!NOTE]
> **`helm` extra + nltk's import guard.** The `helm` extra pulls in `nltk`, and
> nltk ≥ 3.10.1 ships an import guard (`nltk/inisec.py`, a CWE-427 mitigation)
> that blocks nltk-initiated imports of any module whose file resolves *under the
> current working directory*. With the common in-project virtualenv layout
> (`uv`'s `.venv/`, or any venv inside the repo), site-packages sits under the
> CWD, so the guard trips on nltk's own dependencies and importing the HELM
> converter fails. The extra currently caps `nltk<3.10.1`, so this does not bite
> by default. If you move to a newer nltk, keep the environment **outside** the
> checkout — the same thing CI does via `UV_PROJECT_ENVIRONMENT` — e.g.
> `UV_PROJECT_ENVIRONMENT=/tmp/eee-venv uv sync --extra helm`, or create your
> venv outside the repository. Upstream tracker:
> [nltk#3730](https://github.com/nltk/nltk/issues/3730).

### Terminology

| Term | Our Definition | Example |
|---|---|---|
| **Single Benchmark** | Standardized eval using one dataset to test a single capability, producing one score | MMLU — ~15k multiple-choice QA across 57 subjects |
| **Composite Benchmark** | A collection of simple benchmarks aggregated into one overall score, testing multiple capabilities at once | BIG-Bench bundles >200 tasks with a single aggregate score |
| **Metric** | Any numerical or categorical value used to score performance on a benchmark (accuracy, F1, precision, recall, …) | A model scores 92% accuracy on MMLU |

## 🚀 Contributing

Contributing data, writing an adapter, or changing the schema? **[CONTRIBUTING.md](CONTRIBUTING.md)** is the guide: how your PR gets reviewed, how to submit data to the datastore, the naming conventions, and the conventions for filling in each field.

The rest of this README is for *reading* EEE — what the schema says, how to validate a record, and what the converters do.

## 📦 One Evaluation Run, Up to Three Files (Across Three Datastores)

An evaluation run is stored as one aggregate file and up to two optional companions, linked across three Hugging Face datasets by a shared lowercase UUIDv4 `run_uuid`:

| File | Datastore | Schema | One row / record per | Holds |
|---|---|---|---|---|
| `data/{collection}/{dev}/{model}/{uuid}.json` | [`evaleval/EEE_datastore`](https://huggingface.co/datasets/evaleval/EEE_datastore) (`gated: false`) | [`eval.schema.json`](every_eval_ever/schemas/eval.schema.json) | run | The headline scores and everything needed to interpret them |
| `flat/objects/{u[:2]}/{u[2:4]}/{uuid}_items.jsonl.zst` *(optional)* | [`evaleval/EEE_datastore_items`](https://huggingface.co/datasets/evaleval/EEE_datastore_items) (`gated: auto`) | [`instance_level_eval.schema.json`](every_eval_ever/schemas/instance_level_eval.schema.json) | sample × aggregate result | What was graded: the input, the final output, the score |
| `flat/objects/{u[:2]}/{u[2:4]}/{uuid}_traces.jsonl.zst` *(optional)* | [`evaleval/EEE_datastore_traces`](https://huggingface.co/datasets/evaleval/EEE_datastore_traces) (`gated: auto`) | [`trace.schema.json`](every_eval_ever/schemas/trace.schema.json) | rollout | What happened in one attempt at one sample: every message, tool call and tool result, as an ATIF trajectory |

The aggregate points at its companions through `detailed_evaluation_results` (items) and `detailed_traces` (traces), with required `hash_algorithm: "sha256"` and stored-bytes `checksum`. A items/samples row never holds a transcript: whenever producing a result took more than one model call, the transcript is that attempt's row in the traces file. A run may have an items file without traces (every sample is one model call), traces without an items file, both, or neither. Companions default to zstd compression (`.jsonl.zst`), while aggregates default to plain `.json` (any supported compression suffix `.gz`, `.zst`, `.bz2`, `.xz`, `.lz4` is readable). Legacy pre-0.4.0 `_samples.jsonl` companions remain readable through `every_eval_ever.datastore` (`resolve_run`, `iter_items`, `iter_traces`).

### What changed in 0.4.0

- **Three-datastore split + `run_uuid`:** Aggregates live in open `evaleval/EEE_datastore` (`data/.../<uuid>.json`), while new per-item companions (`flat/objects/<aa>/<bb>/<uuid>_items.jsonl.zst`) and traces (`flat/objects/<aa>/<bb>/<uuid>_traces.jsonl.zst`) live in auto-gated `evaleval/EEE_datastore_items` and `evaleval/EEE_datastore_traces`, linked by a required lowercase UUIDv4 `run_uuid` on every row and on aggregates that declare companions.
- **New: a traces file** (`{uuid}_traces.jsonl.zst`, [`trace.schema.json`](every_eval_ever/schemas/trace.schema.json)) holding one trace per rollout in ATIF, Harbor's [Agent Trajectory Interchange Format](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md), carried unmodified in an EEE envelope and declared by the new aggregate field `detailed_traces`. See [Agentic Evaluations](#-agentic-evaluations).
- **Transcripts live only in the traces file.** The items row's `messages` is removed: a `multi_turn` or `agentic` row keeps the final `output` (optional for those rows) and joins its trace by the new optional `rollout_id`. `answer_attribution[].turn_idx` is removed; an attribution that cites a trace step carries `step_id`.
- **Blocking 3-layer secret scan + checksum enforcement:** `validate` scans aggregates, items, and traces for high-precision credentials (masked diagnostics, never truncated by `--max-errors`), enforces stored-bytes SHA-256 checksums, and adds `--repo-root` and `--mode {staging,companion,aggregate-only}`.
- `score_details.details` is now `score_details.additional_details`.
- `evaluation_results[].evaluation_timestamp` is now `evaluation_results[].evaluation_results_timestamp`. The top-level `evaluation_timestamp` is unchanged.
- `metric_config.llm_scoring` is removed. An LLM judge's configuration is a JSON string under `metric_config.additional_details["llm_scoring"]`.
- `generation_args.agentic_eval_config`, `.eval_plan` and `.eval_limits` are removed. They are JSON strings under the same three keys of `generation_config.additional_details`.
- New optional `generation_args.reasoning_effort`, `.verbosity` and `.max_reasoning_tokens`, and a new optional `evaluation_results[].evaluation_run_location`.
- `detailed_evaluation_results.item_score_type` (`binary` or `continuous`), `hash_algorithm: "sha256"`, and `checksum` are required whenever an items file is declared, and the per-row `evaluation.is_correct` is removed.
- An items row's `evaluation.score` may be `null` for an attempt that produced no score (it crashed before grading), and then `error` must say why.

[`every_eval_ever.helpers.details`](every_eval_ever/helpers/details.py) builds the JSON-string entries (`llm_scoring_details`, `agentic_eval_details`), so every producer spells them the same way.

Records already stored at an older schema version are rewritten in place by a migration tool, which reports what it would change unless `--write` is given; see [Migrating 0.3.0 records to 0.4.0](CONTRIBUTING.md#migrating-030-records-to-040):

```bash
uv run python -m every_eval_ever.tools.migrate_v040 'data/*/*/*/*.json'
```

## 🧩 Instance-Level Data

For evaluations that include per-sample results, the individual results are stored in a companion `flat/objects/<u[:2]>/<u[2:4]>/<uuid>_items.jsonl.zst` file (published to `evaleval/EEE_datastore_items`, linked by `run_uuid`). The aggregate JSON file refers to its JSONL via the `detailed_evaluation_results` field. The instance-level schema ([`instance_level_eval.schema.json`](every_eval_ever/schemas/instance_level_eval.schema.json)) supports three interaction types:

- **`single_turn`**: one model call — standard QA, MCQ, classification. `output` is required.
- **`multi_turn`**: several model calls without tools — a conversation, a game loop.
- **`agentic`**: a tool-using agent, with function calls and sandbox execution.

A samples row records what was graded, never the transcript. For `multi_turn` and `agentic` rows the transcript is the row of the [traces file](#-agentic-evaluations) with the same `sample_id` and `rollout_id`, and `output` is the final answer when the source records one (null when the grade came from the end state of an environment, for example). More than one model call for a sample? Write a trace row for that attempt; never put a transcript in the samples row.

Each instance captures: `input` (raw question + reference answer), `output` (the final answer that was graded), `answer_attribution` (how the answer was extracted, from `output` or from the trace step named by `step_id`), `evaluation` (`score`, whose binary vs. continuous per-item semantics live in the parent aggregate's `detailed_evaluation_results.item_score_type` — `"binary"` for strictly `{0, 1}` IRT-ready item scores, `"continuous"` for graded or multi-epoch averaged item scores — and whose scale bounds live in `metric_config`), and optional `token_usage` and `performance` metrics. Instance-level JSONL files are produced automatically by the [eval converters](every_eval_ever/converters/README.md).

Example `single_turn` instance:

```json
{
  "schema_version": "0.4.0",
  "run_uuid": "f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40",
  "evaluation_id": "math_eval/meta-llama/Llama-2-7b-chat/1706000000",
  "model_id": "meta-llama/Llama-2-7b-chat",
  "evaluation_name": "math_eval",
  "sample_id": "4",
  "interaction_type": "single_turn",
  "input": { "raw": "If 2^10 = 4^x, what is the value of x?", "reference": ["5"] },
  "output": { "raw": ["Rewrite 4 as 2^2, so 4^x = 2^(2x). Since 2^10 = 2^(2x), x = 5."] },
  "answer_attribution": [
    { "source": "output.raw", "extracted_value": "5", "extraction_method": "match", "is_terminal": true }
  ],
  "evaluation": { "score": 1.0 }
}
```

## 🤖 Agentic Evaluations

Agentic evaluations (e.g., SWE-Bench, GAIA) are recorded at three levels.

**Configuration, in the aggregate.** The sandbox is a typed field of `generation_config.generation_args`. The tools the agent was offered, the solver plan and the run limits are JSON strings in `generation_config.additional_details`, under the keys `agentic_eval_config`, `eval_plan` and `eval_limits`:

```json
"generation_config": {
  "generation_args": {
    "sandbox": {"type": "docker", "config": "compose.yaml"}
  },
  "additional_details": {
    "agentic_eval_config": "{\"available_tools\": [{\"description\": \"Execute shell commands\", \"name\": \"bash\"}, {\"description\": \"Edit files in the repository\", \"name\": \"edit_file\"}]}",
    "eval_limits": "{\"message_limit\": 30, \"token_limit\": 100000}"
  }
}
```

That `additional_details` object is what this call returns:

```python
from every_eval_ever.helpers.details import agentic_eval_details

agentic_eval_details(
    available_tools=[
        {"name": "bash", "description": "Execute shell commands"},
        {"name": "edit_file", "description": "Edit files in the repository"},
    ],
    eval_limits={"message_limit": 30, "token_limit": 100000},
)
```

**The graded result, in the samples file.** An agentic sample's row uses `interaction_type: "agentic"` and carries the input, the score, the final `output` when the source records one, and the `rollout_id` that joins it to its trace. It holds no transcript. The samples row for the rollout traced below:

```json
{
  "schema_version": "0.4.0",
  "run_uuid": "f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40",
  "evaluation_id": "file_tasks/example-org_example-model/1706000000",
  "model_id": "example-org/example-model",
  "evaluation_name": "file_tasks",
  "evaluation_result_id": "file_tasks.accuracy",
  "sample_id": "task_17",
  "rollout_id": "2",
  "interaction_type": "agentic",
  "input": { "raw": "How many lines does data.csv have?", "reference": ["42"] },
  "output": { "raw": ["42"] },
  "answer_attribution": [
    { "step_id": 3, "source": "trace.steps[3].message", "extracted_value": "42", "extraction_method": "match", "is_terminal": true }
  ],
  "evaluation": { "score": 1.0, "tool_calls_count": 1 }
}
```

**What happened, in the traces file.** Some vocabulary first: a *rollout* is one attempt at one sample (Inspect calls it an *epoch*, Harbor a *trial*), and a *trace* is the full record of one rollout — the model's messages, its tool calls, and what each tool returned. It is also called a trajectory. `{uuid}_traces.jsonl` holds one trace per row, for every sample that took more than one model call; a multi-turn conversation without tools is a trace too. Several rollouts of one sample share a `sample_id` and differ by `rollout_id`.

Each row is a small Every Eval Ever envelope around a trace in **ATIF**, the [Agent Trajectory Interchange Format](https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md) defined by the [Harbor](https://github.com/harbor-framework/harbor) project (spec v1.8). The ATIF object is carried unmodified under `trace`; EEE adds only the envelope that joins it to the run and the sample. One row, pretty-printed here (in the file it is a single line):

```json
{
  "schema_version": "0.4.0",
  "run_uuid": "f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40",
  "evaluation_id": "file_tasks/example-org_example-model/1706000000",
  "model_id": "example-org/example-model",
  "evaluation_name": "file_tasks",
  "sample_id": "task_17",
  "rollout_id": "2",
  "scores": [{ "evaluation_result_id": "file_tasks.accuracy", "score": 1.0 }],
  "trace": {
    "schema_version": "ATIF-v1.8",
    "agent": { "name": "example-agent", "version": "1.2.0", "model_name": "example-model" },
    "steps": [
      { "step_id": 1, "source": "user", "message": "How many lines does data.csv have?" },
      {
        "step_id": 2,
        "source": "agent",
        "message": "I'll count them.",
        "tool_calls": [
          { "tool_call_id": "call_1", "function_name": "bash", "arguments": { "cmd": "wc -l data.csv" } }
        ],
        "observation": { "results": [{ "source_call_id": "call_1", "content": "42 data.csv" }] }
      },
      { "step_id": 3, "source": "agent", "message": "42" }
    ]
  }
}
```

| Envelope field | Meaning |
|---|---|
| `schema_version` | The Every Eval Ever version. The ATIF version is the separate `trace.schema_version`. |
| `evaluation_id`, `model_id` | Must equal the aggregate's `evaluation_id` and `model_info.id`. `model_id` is the evaluated model, the root agent's; other models in the rollout are named inside the trace. |
| `sample_id` | The sample that was attempted. With `rollout_id`, it joins the row to its samples row. |
| `evaluation_name` *(optional)* | The eval the trace belongs to, when a run covers several. |
| `rollout_id` *(optional)* | The source's own identifier for this attempt, equal to the samples row's `rollout_id`. Needed when a sample was attempted more than once. |
| `scores` *(optional)* | This rollout's own score under each aggregate result, when the source scores rollouts individually — what pass@k, pass^k and task-clustered uncertainty are computed from. |
| `additional_details` *(optional)* | Strings only. `trace_source` says where the trace came from (`native_atif`, `converted`, `derived_from_messages`), and `trace_omissions` names anything it is known to leave out. |
| `linked_traces` *(optional)* | The rollout's other ATIF files, when the source wrote it as several (Harbor's context-summarization files), keyed by the path the trace references them by. |
| `sample_hash` *(optional)* | As in the samples file. |

For mixed-model runs and peer teams, see the [participant roster, scoped scores, and peer-message profile](tests/data/peer_run/README.md), with a complete two-model example.

Inside `trace`, a step is a system prompt, a user message, or one agent turn together with its tool calls and the observations they returned; steps may also carry timestamps, reasoning, and token and cost metrics. [`trace.schema.json`](every_eval_ever/schemas/trace.schema.json) is the full specification.

**Sub-agents.** A sub-agent's trajectory is either embedded in its parent's `subagent_trajectories` or carried in `linked_traces`, matching how the source stored it. In both cases the step that started it holds a reference, and every reference must resolve. A sub-agent on a different model names that model in its own `agent.model_name`. A peer run uses a model-free harness and explicit communication links rather than implying worker supervision (proposal [#377](https://github.com/evaleval/every_eval_ever/issues/377)).

Images and audio in a trace are referenced by location, and the datastore stores no media files beside a traces file. A reference has to be a URL, or an inline `data:` URI the source wrote, to resolve for a reader; the validator warns about one that is a file path.

The [conversion skill's traces reference](.agents/skills/eee-dataset-conversion/reference/traces.md) covers sub-agents, multi-file rollouts, several models in one rollout, and what has no home yet, with the rules the validator applies.

The [Inspect AI converter](every_eval_ever/converters/README.md#inspect-traces) writes all three files; converting the [GAIA test fixture](tests/data/inspect/) (docker sandbox, browser and shell tools) is a quick way to see real ones. To write a traces file from your own adapter, see [`every_eval_ever.helpers.traces`](every_eval_ever/helpers/traces.py) and the [conversion skill's traces reference](.agents/skills/eee-dataset-conversion/reference/traces.md).

## ✅ Data Validation

Validation rejects invalid JSON, applies the generated schema models, and runs the same repository checks used by the PR bot. An aggregate JSON and its samples and traces JSONL files are also checked against each other. Requires [uv](https://docs.astral.sh/uv/).

### Validate files with the package CLI

```sh
# Validate a whole staging tree (auto-discovers data/ and flat/objects/)
uv run python -m every_eval_ever validate --repo-root /path/to/staging --mode staging

# Single aggregate file
uv run python -m every_eval_ever validate data/benchmark/dev/model/uuid.json

# Standalone companion file (e.g. inside EEE_datastore_items or EEE_datastore_traces)
uv run python -m every_eval_ever validate --mode companion flat/objects/55/0e/uuid_items.jsonl.zst

# Aggregate-only mode (verifies remote companion existence + LFS SHA-256 on Hugging Face)
uv run python -m every_eval_ever validate --mode aggregate-only data/benchmark/dev/model/uuid.json

# A fixed-depth glob (quote it so the CLI expands it consistently)
uv run python -m every_eval_ever validate 'data/*/*/*/*.json*'
```

Run the command from the repository root (or pass `--repo-root <dir>`). File type is determined by file name: `<uuid>.json` validates against `EvaluationLog`, `<uuid>_items.jsonl` (or legacy `<uuid>_samples.jsonl`) validates each line against `InstanceLevelEvaluationLog`, and `<uuid>_traces.jsonl` validates each line against `TraceLog`, each optionally followed by one compression suffix. Bare directory positional arguments are rejected; use `--repo-root` or a fixed-depth glob instead.

In v0.4.0+, companions live at `flat/objects/<u[:2]>/<u[2:4]>/<run_uuid>_{items,traces}.jsonl.zst` and link to their aggregate via `run_uuid` plus required `hash_algorithm: "sha256"` and stored-bytes `checksum`. Validation also runs a non-truncated 3-layer blocking secret scan across aggregates, items, and traces (emitting masked hashes only). A traces file does not require an items file; when both exist they are joined on `(run_uuid, evaluation_name, sample_id, rollout_id)`. Legacy pre-0.4.0 records (`0.2.2`, `0.3.0`) remain validated against their archived schemas.

Local validation checks only the files present in the local checkout and their expected siblings. The PR bot remains responsible for checking every changed datastore path against the complete PR branch.

Collision checks cover the files selected in one validation or publication
operation and files already present at their destination. Validation does not
walk the entire datastore looking for historical route or case-only
collisions; repository-wide checks belong in the PR bot or a separate audit.

For local smoke output outside the checkout, retain the same layout under a
`data/` directory and pass an explicit glob, for example
`'/tmp/run/data/benchmark/*/*/*.json*'`. The CLI maps that absolute path back
to the canonical datastore path before applying the same checks.

#### Output formats

```sh
# Rich terminal output (default)
uv run python -m every_eval_ever validate 'data/*/*/*/*.json*'

# Machine-readable JSON
uv run python -m every_eval_ever validate --format json 'data/*/*/*/*.json*'

# GitHub Actions annotations
uv run python -m every_eval_ever validate --format github 'data/*/*/*/*.json*'
```

#### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--repo-root PATH` | *(auto)* | Datastore root directory (auto-discovers `data/` and `flat/objects/` when no paths are given) |
| `--mode {staging,companion,aggregate-only}` | `staging` | Validation mode: local staging tree, standalone companion repo, or aggregate-only with remote Hub metadata checks |
| `--items-repo-id REPO` | `evaleval/EEE_datastore_items` | Items dataset repo ID for `--mode aggregate-only` |
| `--traces-repo-id REPO` | `evaleval/EEE_datastore_traces` | Traces dataset repo ID for `--mode aggregate-only` |
| `--format {rich,json,github}` | `rich` | Output format |
| `--max-errors N` | `50` | Maximum schema errors reported per JSONL file (secret findings are never truncated) |

Rich output distinguishes clean `PASS`, non-fatal `WARN`, and blocking `FAIL`
results. Its summary reports clean-pass, warning-only, and failure counts.
Clean runs exit `0`, runs containing an error exit `1`, and warning-only runs
exit `2`. Warnings do not make a record schema-invalid, but they block merge
until fixed.

### Validate local folders with the standalone script

Use the standalone script when generated files are not yet arranged as a
datastore checkout. It accepts files, glob patterns, and directories at any
depth without accessing a pull request or changing the package CLI:

```sh
# Grouped human-readable terminal report
uv run python scripts/local_validate.py /path/to/output

# Stream structured diagnostics to stdout
uv run python scripts/local_validate.py --format json /path/to/output

# Show grouped terminal output and save every individual finding
uv run python scripts/local_validate.py \
  --json-log local-validation.json /path/to/output
```

Directories are searched recursively for every `.json` and `.jsonl` file.
Hidden descendants and directory symlinks are not traversed. Every matching
file is validated; unrelated JSON is reported as invalid rather than silently
skipped.

The script uses the current bundled schemas and registered semantic checks.
Datastore placement and naming problems are warnings locally, so a record may
be valid but **not merge-ready**. Aggregate/sample content and relationship
problems remain errors. A clean run exits `0`, a run containing an error exits
`1`, and a warning-only run exits `2`. Fix every warning before submitting the
files for merge. Checks that require PR history or repository-wide remote state
remain the responsibility of the validator bot.

Terminal output starts with pass, warning-only, and failure counts, then groups
identical errors and warnings by type, location, and message. It shows each
group's occurrence and affected-file counts instead of printing one panel per
file. Use `--json-log PATH` to retain every individual finding while keeping
the grouped terminal view.

JSON output includes the schema version and fingerprint, a summary, and one
report per file with its status, field or line location, message, offending
input when available, errors, and warnings. Operational directory and log
notices are written to stderr so stdout remains parseable JSON.

## 🗂️ Data Structure

Evaluation data is hosted across three Hugging Face datasets:

```
evaleval/EEE_datastore (open, gated: false)
└── data/
    └── {benchmark_name}/
        └── {developer_name}/
            └── {model_name}/
                └── {uuid}.json                     # aggregate results

evaleval/EEE_datastore_items (gated: auto)
└── flat/objects/{u[:2]}/{u[2:4]}/
    └── {uuid}_items.jsonl.zst                      # instance-level results (optional)

evaleval/EEE_datastore_traces (gated: auto)
└── flat/objects/{u[:2]}/{u[2:4]}/
    └── {uuid}_traces.jsonl.zst                     # traces of multi-turn and agent runs (optional)
```

Example evaluations included in the schema v0.2 release:

| Evaluation | Data |
|---|---|
| Global MMLU Lite | [`data/global-mmlu-lite/`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/data/global-mmlu-lite) |
| HELM Capabilities v1.15 | [`data/helm_capabilities/`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/data/helm_capabilities) |
| HELM Classic | [`data/helm_classic/`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/data/helm_classic) |
| HELM Instruct | [`data/helm_instruct/`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/data/helm_instruct) |
| HELM Lite | [`data/helm_lite/`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/data/helm_lite) |
| HELM MMLU | [`data/helm_mmlu/`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/data/helm_mmlu) |
| HF Open LLM Leaderboard v2 | [`data/hfopenllm_v2/`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/data/hfopenllm_v2) |
| LiveCodeBench Pro | [`data/livecodebenchpro/`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/data/livecodebenchpro) |
| RewardBench | [`data/reward-bench/`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/data/reward-bench) |

Schemas: [`eval.schema.json`](every_eval_ever/schemas/eval.schema.json) (aggregate) · [`instance_level_eval.schema.json`](every_eval_ever/schemas/instance_level_eval.schema.json) (per-sample JSONL) · [`trace.schema.json`](every_eval_ever/schemas/trace.schema.json) (per-rollout JSONL)

Each evaluation has its own directory under [`data/`](https://huggingface.co/datasets/evaleval/EEE_datastore/tree/main/data) on the Hugging Face datastore. Within each evaluation, models are organized by developer and model name. Instance-level data and traces are stored in optional `{uuid}_samples.jsonl` and `{uuid}_traces.jsonl` files alongside aggregate `{uuid}.json` results.

## 📋 The Schema in Practice

For a detailed walk-through, see the [blogpost](https://evalevalai.com/infrastructure/2026/02/17/everyevalever-launch/).

Each result file captures not just scores but the context needed to interpret and reuse them. Here's how it works, piece by piece:

**Where did the evaluation come from?** Source metadata tracks who ran it, where the data was published, and the relationship to the model developer:

```json
"source_metadata": {
  "source_name": "Live Code Bench Pro",
  "source_type": "documentation",
  "source_organization_name": "LiveCodeBench",
  "evaluator_relationship": "third_party"
}
```

**Generation settings matter.** Changing temperature or the number of samples alone can shift scores by several points — yet they're routinely absent from leaderboards. We capture them explicitly:

```json
"generation_config": {
  "generation_args": {
    "temperature": 0.2,
    "top_p": 0.95,
    "max_tokens": 2048
  }
}
```

**The score itself.** A score of 0.31 on a coding benchmark (pass@1) means higher is better. The same 0.31 on RealToxicityPrompts means lower is better. The schema standardizes this interpretation:

```json
"evaluation_results": [{
  "evaluation_name": "code_generation",
  "metric_config": {
    "evaluation_description": "pass@1 on code generation tasks",
    "lower_is_better": false,
    "score_type": "continuous",
    "min_score": 0,
    "max_score": 1
  },
  "score_details": {
    "score": 0.31
  }
}]
```

The schema also supports **level-based metrics** (e.g. Low/Medium/High) and **uncertainty** reporting (confidence intervals, standard errors). See [`eval.schema.json`](every_eval_ever/schemas/eval.schema.json) for the full specification.

## 🔧 Auto-generation of Pydantic Classes for Schema

The Pydantic classes in `every_eval_ever/eval_types.py`, `instance_level_types.py` and `trace_types.py` are generated from the three schemas under [`every_eval_ever/schemas/`](every_eval_ever/schemas/) and are never edited by hand. After changing a schema, regenerate all three from the repository root:

```bash
scripts/regenerate_types.sh
```

The script generates one module per schema with a pinned code generator, then runs `every_eval_ever.post_codegen`, which appends the validators the generator cannot derive from JSON Schema, and formats the result. CI fails when a schema and its generated types disagree.

Changing the schema or the validator also changes what a contributor has to produce, so
`tests/test_skill_conversion.py` re-validates the contributor-facing
[`eee-dataset-conversion` skill](.agents/skills/eee-dataset-conversion/SKILL.md) — its
templates and one frozen reference conversion — against the live validator. If it goes
red, the guidance is what needs updating; the failure message says which file and gives
the regeneration command. Don't skip it: it is the check that keeps the docs from
quietly telling the next contributor something untrue.

## 🔌 Eval Converters

We have prepared converters to make adapting to our schema as easy as possible. At the moment, we support converting local evaluation harness logs from `Inspect AI`, `HELM`, `lm-evaluation-harness`, `DeepEval`, `Harbor` and `RAGAS` into our unified schema. Each converter produces aggregate JSON and optionally instance-level JSONL output; the Inspect AI and Harbor converters also produce traces.

| Framework | Command | Instance-Level JSONL | Traces JSONL |
|---|---|---|---|
| [Inspect AI](every_eval_ever/converters/inspect/) | `every_eval_ever convert inspect --log_path <path>` | Yes, if samples in log | One row per sample that took more than one model call or used a tool |
| [HELM](every_eval_ever/converters/helm/) | `every_eval_ever convert helm --log_path <path>` | Always | No |
| [lm-evaluation-harness](every_eval_ever/converters/lm_eval/) | `every_eval_ever convert lm_eval --log_path <path> --include_samples` | With `--include_samples` | No |
| [DeepEval](every_eval_ever/converters/deepeval/) | `every_eval_ever convert deepeval --log_path <path> --model_id <developer/model>` | Always | No |
| [Harbor](every_eval_ever/converters/harbor/) | `every_eval_ever convert harbor --log_path <job or trial dir>` | One row per trial and reward, for trials with an ATIF trajectory | One row per trial: `agent/trajectory.json` as written, its other ATIF files in `linked_traces` |
| [RAGAS](every_eval_ever/converters/ragas/) | `every_eval_ever convert ragas --log_path <path> --model_id <developer/model>` | Never | No |

Every converter accepts `--compress {none,gz,zst,bz2,xz,lz4}` to override all outputs, with `--compress-aggregate` (default `none`), `--compress-items` / `--compress-samples` (default `zst`), and `--compress-traces` (default `zst`) to override per file kind. (`every_eval_ever transcode --to <codec> <paths>` applies only to legacy pre-0.4.0 local records; v0.4.0+ companions are write-once and compressed at publication time.)

For full CLI usage and required input files, see the [Eval Converters README](every_eval_ever/converters/README.md).

## 🏆 ACL 2026 Shared Task

We are running a [Shared Task](https://evalevalai.com/events/shared-task-every-eval-ever/) at **ACL 2026 in San Diego** (July 7, 2026). The task invites participants to contribute to a unifying database of eval results:

- **Track 1: Public Eval Data Parsing** — Parse leaderboards (Chatbot Arena, Open LLM Leaderboard, AlpacaEval, etc.) and academic papers into [our schema](every_eval_ever/schemas/eval.schema.json) and contribute to a unifying database of eval results!
- **Track 2: Proprietary Evaluation Data** — Convert proprietary evaluation datasets into [our schema](every_eval_ever/schemas/eval.schema.json) and contribute to a unifying database of eval results!

| Milestone | Date |
|---|---|
| Submission deadline | May 1, 2026 |
| Results announced | June 1, 2026 |
| Workshop at ACL 2026 | July 7, 2026 |

Qualifying contributors will be invited as co-authors on the shared task paper.

## 📎 Citation

If Every Eval Ever informs your research, please cite the paper:

```bibtex
@misc{batzner2026evaleverunifyingschema,
      title={Every Eval Ever: A Unifying Schema and Community Repository for AI Evaluation Results}, 
      author={Jan Batzner and Sree Harsha Nelaturu and Damian Stachura and Anastassia Kornilova and Jon Crall and Tommaso Cerruti and Yanan Long and Yifan Mai and Sanchit Ahuja and Asaf Yehudai and Marek Šuppa and John P. Lalor and Oluwagbemike Olowe and Jatin Ganhotra and Brian H. Hu and Eliya Habba and Andrew M. Bean and Chang Liu and Sander Land and Steven Dillmann and Aniketh Garikaparthi and Elron Bandel and Saki Imai and James Edgell and Wm. Matthew Kennedy and Jenny Chim and Patrick Meusling and Asteria Kaeberlein and Venkata Ramachandra Karthik Chundi and Manasi Patwardhan and Martin Ku and Austin Meek and Leon Knauer and Brian Wingenroth and Srishti Yadav and Usman Gohar and Felix Friedrich and Michelle Lin and Jennifer Mickel and Arman Cohan and Stella Biderman and Irene Solaiman and Zeerak Talat and Anka Reuel and Mubashara Akhtar and Gjergji Kasneci and Avijit Ghosh and Leshem Choshen},
      year={2026},
      eprint={2606.14516},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2606.14516}, 
}
```

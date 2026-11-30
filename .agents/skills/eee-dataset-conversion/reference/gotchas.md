# Gotchas that cost real time (with fixes)

*Scope: failure modes and mechanisms. What each field means → `fields.md` /
`instance-level.md` / `trajectories.md`.*

- **A pre-0.4.0 field name can vanish without an error.** Most aggregate models
  ignore unknown keyword arguments, so `ScoreDetails(details=…)`,
  `MetricConfig(llm_scoring=…)` and `EvaluationResult(evaluation_timestamp=…)`
  construct and publish — with that data silently gone, so `validate` has nothing left
  to object to. (`GenerationArgs` and the instance `Evaluation` reject unknown keys, so
  `agentic_eval_config=` and `is_correct=` fail loudly.) Inside this repo
  `tests/test_contribution_contract.py` fails on such a call; an adapter that builds
  raw dicts instead keeps the old key in its output, which `validate` rejects. The
  current homes are `score_details.additional_details`,
  `metric_config.additional_details['llm_scoring']`, `evaluation_results_timestamp`,
  and `generation_config.additional_details` (`fields.md`).

- **`±inf` bounds only round-trip through the library's writer.** Save an unbounded
  `continuous` metric through `save_evaluation_log`/`model_dump_json`; hand-rolling
  `json.dumps(..., allow_nan=True)` writes a bare `Infinity` token that the strict read
  path rejects. The rule for when `±inf` is right at all: `datastore-gate.md` §score.
- **Model deployment axes — the library hides your omission.** It auto-fills both to
  `"unknown"`, so a green *library* validate says nothing about whether you set them;
  the CLI errors. Enums and the vocabulary-skew warning: `datastore-gate.md` §deployment.
- **Aggregate vs parts double-counting** — emitting an overall *and* subtasks lets a
  consumer double-count. Mark the level; when a benchmark has ≤1 subtask emit only
  the overall.
- **micro vs macro** — emit the overall (micro, item-pooled) and every subtask
  with its `n` → both derivable downstream.
- **`additional_details` non-strings** → validation fail. Applies to instance
  string-maps too (`metadata`, `tool_calls[].arguments`, `performance.additional_details`)
  and to a trajectories row's `additional_details` — but not to ATIF's own `extra`
  objects or a tool call's `arguments`, which take any JSON.
  Trap: `validate` is pydantic (`dict[str, Any]`), so it will **not** flag non-strings
  that break the JSON schema.
- **Don't chase instance `metrics.num_turns`** — the schema's multi_turn `allOf`
  references a `metrics` property that doesn't exist; `num_turns` lives under
  `evaluation`. A top-level `metrics` object just trips `extra='forbid'`.
- **The percent-vs-proportion bug is caught — but only by the CLI.** A unit test calling
  `validate_file(path)` runs with semantic checks off, so it will happily pass a `73.4`
  under `0.0–1.0` bounds that the CLI rejects. Validate at the final path with the CLI
  (rule: `datastore-gate.md` §score).
- **A "successful" run that silently dropped rows.** Warn-and-continue turns a partial
  conversion into a green exit, and a lost row can quietly shrink an aggregate's
  denominator (1 success + 1 unparseable log → "1/1 = 100%"). Collect
  `SourceRecordFailure`s, write the report, exit non-zero — `datastore-gate.md`
  §partial conversions. Same class: a metric whose bounds you don't know, a model whose
  identity you can't resolve. Preserve the valid rows, record the rest, fail the command.
- **Re-running into a populated output dir.** `save_evaluation_log` mints a fresh uuid
  every call, so a second run adds a *second* logical record for the same evaluation
  instead of replacing it. `publish_evaluation_logs` refuses to overwrite (loud failure —
  good); if you write by hand, clear the target dir first and run
  `uv run python -m every_eval_ever.check_duplicate_entries <files>` before submitting.
- **Naive timestamps take the converter host's timezone.** A source datetime with no
  offset run through `.timestamp()` shifts by whatever TZ the machine has, so the same
  input converts differently on two machines — and `evaluation_id` moves with it. Attach
  the source's real offset (or UTC) explicitly.
- **Non-idempotent `evaluation_id`** — keying on `now`/`retrieved_timestamp` changes
  every run. Key on a stable value; for an unparseable timestamp, derive a stable
  token from the source path, never `now`. For a remote source (HF/API), pin the
  dataset commit SHA / revision into the id so reruns match even if a live lookup
  hiccups — and warn rather than silently falling back to `now`. Reuse the *same*
  pinned revision across multiple passes (aggregate + instances) so they can't drift.
- **Reading big parquet/JSON over HTTP** — `datasets-server` may be empty; `duckdb`
  httpfs chokes on large string columns; **pyarrow `read_row_group(..., columns=[...])`**
  via `HfFileSystem` streams. Project only the small columns for aggregation.
- **CI optional deps** — a `core` test matrix installs no extras; if your adapter needs
  `pyarrow`/`inspect_ai`/etc., guard the test with `pytest.importorskip("pyarrow")` so
  `core` skips instead of failing collection. (An adapter using only stdlib +
  the core package needs no guard.) `importorskip` only covers CI — also declare the
  optional dep (a `<name>` extra) and note `--all-extras` in the adapter's README, so a
  *fresh local run* fails with a clear signal, not a cryptic top-level `ImportError`.
  **After adding/declaring any dependency, regenerate the lockfile (`uv lock`) and
  commit it** — the `locked` CI matrix installs from `uv.lock` frozen (`uv sync
  --locked`) and fails the moment it drifts from `pyproject.toml`, even though the
  `loose` jobs (which re-resolve) pass. A green `loose` + red `locked` almost always
  means a stale lockfile.
  Declaring a new extra also means adding it to the **aggregate `all` extra**, or
  `every-eval-ever[all]` silently lacks your dependency.
- **Optional source fields that aren't dicts.** `(payload.get("methodology") or {}).get(...)`
  still raises when `methodology` is a string or a list. Guard with
  `isinstance(x, dict)` — malformed upstream rows are normal, not exceptional.
- **Smoke runs write into the repo.** Default your `--output-dir` to a temp path
  (`/tmp/<src>-smoke/data/<collection>`), not `data/<collection>` in the checkout:
  generated records belong in the HF datastore PR, and a refresh of `data/` in the code
  repo should be a deliberate, separate act. Give the adapter `--save-raw-json` /
  `--input-json` so a fetched payload can be replayed offline — that's also what makes the
  fixture-based test possible without mocking HTTP.
- **Import order after an `importorskip` block** — CI's `ruff` row selects E/F/I, so put
  `# noqa: E402` on an import that has to follow the skip guard.
- **Stale helpers** — `helpers.make_evaluation_log`/`make_evaluation_result` miss the
  now-required `eval_library`/per-result `source_data`; build the models by hand.
- **A trajectory with one giant step.** Dumping a whole transcript into one `message`
  validates. The value of the file is the step structure — one step per turn, tool
  calls and their results attached to the step that made them — which
  `trajectory_from_messages` produces from role-tagged messages (`trajectories.md`).
- **Trajectories files are large and the smoke run hides it.** A slice of ten rollouts
  is small; the full run may not be. Publish with `trajectories_compression=` rather
  than truncating transcripts to fit, and if you do truncate, say so in the
  trajectory's `notes`.

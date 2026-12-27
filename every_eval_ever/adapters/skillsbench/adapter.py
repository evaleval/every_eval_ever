"""Convert the SkillsBench leaderboard to the EvalEval schema.

Data source:
- SkillsBench: https://www.skillsbench.ai, https://github.com/benchflow-ai/skillsbench
- The board's data: ``website/src/data/leaderboard-data.ts`` in that
  repository, read at the commit that last changed it.

SkillsBench measures how much reusable "Skills" (instructions, scripts and
resources packaged for an agent) help a coding agent on realistic
professional tasks. Every row is one agent harness + model, run on the same
task roster with and without Skills. A score is the task-macro mean of
per-task mean rewards, times 100, with a 95% task-level confidence interval
(1.96 * stdev of the per-task means / sqrt(tasks)).

Each row becomes one ``EvaluationLog`` with a result for each condition the
row publishes: with Skills always, without Skills when the row has a paired
ablation. The published delta and normalized gain are kept as details of the
with-Skills result rather than as results of their own, since both are
computed from the two scores already recorded. A row the board marks
incomplete is reported as an exclusion.

The file is TypeScript. Its data is a plain array of object literals, which
``js_literal_to_json`` turns into JSON without evaluating any code.

Usage:
    uv run python -m every_eval_ever.adapters.skillsbench.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from every_eval_ever.eval_types import (
    ConfidenceInterval,
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    GenerationArgs,
    GenerationConfig,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataUrl,
    SourceMetadata,
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    fetch_json,
    raw_capture,
    require_finite_number,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod

REPO = 'benchflow-ai/skillsbench'
REPO_URL = f'https://github.com/{REPO}'
DATA_PATH = 'website/src/data/leaderboard-data.ts'
SITE_URL = 'https://www.skillsbench.ai'
COMMITS_API = f'https://api.github.com/repos/{REPO}/commits'
RAW_BASE = f'https://raw.githubusercontent.com/{REPO}'
HF_RESULTS_URL = (
    'https://huggingface.co/datasets/benchflow/skillsbench-leaderboard'
)

#: One collection for this source (fields.md §collection).
COLLECTION = 'skillsbench'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'

#: 95% normal-approximation multiplier the board states for its intervals.
CI_Z = 1.96

#: Whether an organization published weights for the model lines on this
#: board, keyed by the board's own ``family``. The source states neither
#: deployment axis; only families whose frontier lines are API-only are
#: listed, anything else is ``unknown``.
MODEL_AVAILABILITY_BY_FAMILY = {
    'anthropic': 'closed_weights',
    'google': 'closed_weights',
    'openai': 'closed_weights',
    'xai': 'closed_weights',
}

_ARRAY_START = re.compile(
    r'export const leaderboardData\s*:\s*LeaderboardEntry\[\]\s*=\s*\['
)
_DATASET_FIELDS = ('name', 'version', 'gitTag', 'releaseUrl', 'recomputedDate')


def slugify(value: str) -> str:
    """Lowercase a display name into an id component, keeping dots."""
    return sanitize_filename(value.strip().lower().replace(' ', '-'))


def _details(values: dict[str, Any]) -> dict[str, str]:
    """Stringify a detail map; EEE string-maps reject non-strings."""
    return {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in values.items()
        if value is not None
    }


def js_literal_to_json(text: str) -> str:
    """Quote the bare keys of a JS object/array literal, leaving strings intact.

    Handles exactly what the board file uses: double-quoted strings, numbers,
    ``null``/``true``/``false``, nested objects and arrays, and trailing
    commas. Anything else (a function call, a template string) is left as is
    and fails in ``json.loads``.
    """
    out: list[str] = []
    i = 0
    expect_key = False
    while i < len(text):
        char = text[i]
        if char == '"':
            end = i + 1
            while text[end] != '"':
                end += 2 if text[end] == '\\' else 1
            out.append(text[i : end + 1])
            i = end + 1
            continue
        if char in '{,':
            expect_key = char == '{' or _inside_object(out)
            out.append(char)
            i += 1
            continue
        if expect_key and (char.isalpha() or char == '_'):
            match = re.match(r'[A-Za-z_][A-Za-z0-9_]*', text[i:])
            assert match is not None
            key = match.group(0)
            rest = text[i + len(key) :].lstrip()
            if rest.startswith(':'):
                out.append(f'"{key}"')
                i += len(key)
                expect_key = False
                continue
        if not char.isspace():
            expect_key = False
        out.append(char)
        i += 1
    joined = ''.join(out)
    # Trailing commas are legal in JS and not in JSON.
    return re.sub(r',(\s*[}\]])', r'\1', joined)


def _inside_object(out: list[str]) -> bool:
    """Whether the innermost open bracket so far is an object brace."""
    depth = 0
    for token in reversed(out):
        if token.startswith('"'):
            continue
        for char in reversed(token):
            if char in '}]':
                depth += 1
            elif char in '{[':
                if depth == 0:
                    return char == '{'
                depth -= 1
    return False


def parse_board(source: str) -> dict[str, Any]:
    """Extract the dataset header fields and the entry array from the file."""
    start = _ARRAY_START.search(source)
    if start is None:
        raise ValueError('leaderboardData array not found')
    depth = 0
    for index in range(start.end() - 1, len(source)):
        if source[index] == '[':
            depth += 1
        elif source[index] == ']':
            depth -= 1
            if depth == 0:
                array_text = source[start.end() - 1 : index + 1]
                break
    else:
        raise ValueError('leaderboardData array is not closed')
    entries = json.loads(js_literal_to_json(array_text))
    if not isinstance(entries, list):
        raise ValueError('leaderboardData is not an array')

    dataset: dict[str, Any] = {}
    header = source[: start.start()]
    for field in _DATASET_FIELDS:
        found = re.search(rf'\b{field}:\s*"([^"]*)"', header)
        if found:
            dataset[field] = found.group(1)
    task_count = re.search(r'\btaskCount:\s*(\d+)', header)
    if task_count:
        dataset['taskCount'] = int(task_count.group(1))
    for field in ('version', 'taskCount', 'recomputedDate'):
        if field not in dataset:
            raise ValueError(f'leaderboardDataset.{field} not found')
    return {'dataset': dataset, 'entries': entries}


def resolve_commit(ref: str) -> str:
    """Resolve a branch, tag or sha to the commit that last touched the data."""
    payload = fetch_json(
        f'{COMMITS_API}?sha={ref}&path={DATA_PATH}&per_page=1',
        headers={'Accept': 'application/vnd.github+json'},
    )
    if not isinstance(payload, list) or not payload:
        raise ValueError(f'no commit touches {DATA_PATH} at ref {ref!r}')
    return require_identity(payload[0].get('sha'), 'commit sha')


def fetch_source(commit: str) -> str:
    """Fetch the TypeScript file at a pinned commit."""
    url = f'{RAW_BASE}/{commit}/{DATA_PATH}'
    with urllib.request.urlopen(url, timeout=60) as response:
        body = response.read()
    raw_capture.record(url=url, content=body, content_type='text/plain')
    return body.decode('utf-8')


def source_version(board: dict[str, Any]) -> str:
    """A token that changes exactly when the published board changes."""
    digest = hashlib.sha256(
        json.dumps(board, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    dataset = board['dataset']
    return f'{dataset["version"]}:{dataset["recomputedDate"]}:{digest[:16]}'


def _percent(value: Any, field_name: str) -> float:
    score = require_finite_number(value, field_name)
    if not 0.0 <= score <= 100.0:
        raise ValueError(
            f'{field_name} must be between 0 and 100, got {value!r}'
        )
    return score


def _count(value: Any, field_name: str) -> int:
    number = require_finite_number(value, field_name)
    if number < 0 or not number.is_integer():
        raise ValueError(
            f'{field_name} must be a non-negative integer, got {value!r}'
        )
    return int(number)


def _metric_config() -> MetricConfig:
    """The board's one score, on its own 0-100 scale.

    Namespaced: a task-macro mean of per-task mean rewards over SkillsBench's
    roster is not a plain accuracy and does not join other benchmarks.
    """
    return MetricConfig(
        evaluation_description=(
            'Task-macro mean of per-task mean rewards (x100) over the task '
            'roster, several trials per task'
        ),
        metric_id='skillsbench.mean_task_reward',
        metric_name='mean task reward',
        metric_kind='mean_reward',
        metric_unit='percent',
        lower_is_better=False,
        score_type=ScoreType.continuous,
        min_score=0.0,
        max_score=100.0,
    )


def _score_details(
    score: float,
    ci_half_width: Any,
    tasks: int,
    extra: dict[str, Any],
    field_prefix: str,
) -> ScoreDetails:
    half = require_finite_number(ci_half_width, f'{field_prefix} CI')
    if half < 0:
        raise ValueError(f'{field_prefix} CI must be non-negative')
    return ScoreDetails(
        score=score,
        uncertainty=Uncertainty(
            confidence_interval=ConfidenceInterval(
                lower=score - half,
                upper=score + half,
                confidence_level=0.95,
                method='task-level normal approximation',
            ),
            # The board states its interval as 1.96 * stdev / sqrt(tasks),
            # so the standard error is the half-width over 1.96.
            standard_error=StandardError(value=half / CI_Z, method='analytic'),
            num_samples=tasks,
        ),
        details=_details(extra),
    )


def convert_entry(
    entry: dict[str, Any],
    dataset: dict[str, Any],
    commit: str,
    retrieved_timestamp: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one board row into a log plus its datastore path parts."""
    model_name = require_identity(entry.get('model'), 'model')
    harness = require_identity(entry.get('harness'), 'harness')
    family = require_identity(entry.get('family'), 'family')
    version = dataset['version']
    tasks = _count(entry.get('tasks'), 'tasks')
    trials_per_task = _count(entry.get('trialsPerTask'), 'trialsPerTask')
    recomputed = dataset['recomputedDate']

    developer = registry.org(family)
    developer_slug = slugify(developer.canonical_id or family)
    model_slug = slugify(model_name)
    evaluation_id = '/'.join(
        (
            f'{COLLECTION}-{version}',
            f'{slugify(harness)}__{model_slug}',
            f'{recomputed}@{commit[:12]}',
        )
    )
    source_data = SourceDataUrl(
        dataset_name=f'{COLLECTION}-{version}',
        source_type='url',
        url=[dataset.get('releaseUrl') or REPO_URL],
        additional_details=_details(
            {
                'git_tag': dataset.get('gitTag'),
                'tasks': tasks,
                'trials_per_task': trials_per_task,
                'results': entry.get('sourceUrl') or HF_RESULTS_URL,
            }
        ),
    )
    generation_config = GenerationConfig(
        generation_args=GenerationArgs(),
        additional_details=_details(
            {
                'agent_harness': harness,
                'agent_timeout': entry.get('timeout'),
            }
        ),
    )

    results = [
        EvaluationResult(
            evaluation_result_id=f'{evaluation_id}#with_skills',
            evaluation_name=f'{COLLECTION}-{version}.with_skills',
            source_data=source_data,
            evaluation_timestamp=recomputed,
            metric_config=_metric_config(),
            score_details=_score_details(
                _percent(entry.get('withSkills'), 'withSkills'),
                entry.get('withSkillsCi'),
                tasks,
                {
                    'condition': 'with_skills',
                    'usable_trials': entry.get('withTrials'),
                    'completion_percent': entry.get('withCompletion'),
                    'delta_vs_no_skills': entry.get('delta'),
                    'normalized_gain': entry.get('normalizedGain'),
                    'note': entry.get('note'),
                },
                'withSkills',
            ),
            generation_config=generation_config,
        )
    ]
    if entry.get('noSkills') is not None:
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{evaluation_id}#no_skills',
                evaluation_name=f'{COLLECTION}-{version}.no_skills',
                source_data=source_data,
                evaluation_timestamp=recomputed,
                metric_config=_metric_config(),
                score_details=_score_details(
                    _percent(entry.get('noSkills'), 'noSkills'),
                    entry.get('noSkillsCi'),
                    tasks,
                    {
                        'condition': 'no_skills',
                        'usable_trials': entry.get('noTrials'),
                        'completion_percent': entry.get('noCompletion'),
                    },
                    'noSkills',
                ),
                generation_config=generation_config,
            )
        )

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        retrieved_timestamp=retrieved_timestamp,
        evaluation_timestamp=recomputed,
        source_metadata=SourceMetadata(
            source_name=f'SkillsBench {version} leaderboard',
            source_type='documentation',
            source_organization_name='SkillsBench (BenchFlow)',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': f'{SITE_URL}/leaderboard',
                    'data_file': f'{RAW_BASE}/{commit}/{DATA_PATH}',
                    'data_commit': commit,
                    'dataset_version': version,
                    'recomputed_date': recomputed,
                    'comparison': entry.get('comparison') or 'paired',
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='benchflow',
            version='unknown',
            additional_details=_details(
                registry.harness('benchflow').provenance('harness')
            ),
        ),
        model_info=ModelInfo(
            name=model_name,
            id=f'{developer_slug}/{model_slug}',
            developer=developer.canonical_id or family,
            additional_details=_details(
                {
                    'deployment_type': 'externally_managed',
                    'model_availability': MODEL_AVAILABILITY_BY_FAMILY.get(
                        family, 'unknown'
                    ),
                    'model_id_verified': 'false',
                    'model_id_source': 'leaderboard_labels',
                    'agent_name': harness,
                    'family': family,
                    **developer.provenance('developer'),
                }
            ),
        ),
        evaluation_results=results,
    )
    return log, developer_slug, model_slug


def convert_board(
    board: dict[str, Any],
    output_dir: Path,
    commit: str,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every board row; account for the rest."""
    timestamp = retrieved_timestamp or str(time.time())
    registry = registry if registry is not None else registry_mod.Registry()
    dataset = board['dataset']
    entries = board['entries']

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    for index, entry in enumerate(entries, start=1):
        source_ref = f'leaderboard row {index}'
        if not isinstance(entry, dict):
            failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason='leaderboard row is not an object',
                )
            )
            continue
        if entry.get('complete') is False:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=source_ref,
                    reason='the board marks this run incomplete',
                    source_record=entry,
                )
            )
            continue
        try:
            log, developer_slug, model_slug = convert_entry(
                entry, dataset, commit, timestamp, registry
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=EvaluationLog.model_validate(log.model_dump()),
                    base_dir=output_dir,
                    developer=developer_slug,
                    model_name=model_slug,
                )
            )
        except Exception as error:
            failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason=str(error),
                    source_record=entry,
                )
            )
    if not outputs and not failures and not exclusions:
        failures.append(
            SourceRecordFailure(
                source_ref='SkillsBench leaderboard',
                reason='converted 0 source records',
            )
        )
    return SourceConversionResult(
        source_name=f'SkillsBench {dataset["version"]} leaderboard',
        total_records=len(entries),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the SkillsBench leaderboard.',
    )
    parser.add_argument(
        '--ref',
        default='main',
        help=(
            'Branch, tag or commit of the SkillsBench repository to read '
            '(default: main), resolved to the commit that last changed the '
            'board data.'
        ),
    )
    parser.add_argument(
        '--input-ts',
        type=Path,
        help='Replay a saved leaderboard-data.ts instead of fetching.',
    )
    parser.add_argument(
        '--commit',
        help='The commit the --input-ts file was read at; required with it.',
    )
    parser.add_argument(
        '--save-raw',
        type=Path,
        help='Save the fetched TypeScript file outside --output-dir.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(OUTPUT_DIR),
        help=f'Collection directory (default: {OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--failure-report',
        type=Path,
        help=(
            'Write rejected source rows and reasons here. Defaults beside '
            '--output-dir when any row fails.'
        ),
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Skip eval-card-registry lookups and keep the source spellings.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry for values the snapshot lacks.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help=(
            'Print a token for the current board and exit, so the scheduler '
            'can skip a run whose source has not changed.'
        ),
    )
    args = parser.parse_args(argv)
    if args.input_ts is not None and not args.commit:
        parser.error('--input-ts needs --commit')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input_ts is not None:
        commit = args.commit
        source = args.input_ts.read_text(encoding='utf-8')
    else:
        commit = resolve_commit(args.ref)
        source = fetch_source(commit)
    board = parse_board(source)
    if args.emit_source_version:
        print(source_version(board))
        return 0
    if args.save_raw is not None:
        if args.save_raw.resolve().is_relative_to(args.output_dir.resolve()):
            raise SystemExit('--save-raw must point outside --output-dir')
        if args.input_ts is None:
            args.save_raw.parent.mkdir(parents=True, exist_ok=True)
            args.save_raw.write_text(source, encoding='utf-8')

    registry = registry_mod.Registry(
        enabled=not args.no_registry_resolve,
        live=args.registry_live,
    )
    result = convert_board(board, args.output_dir, commit, registry=registry)
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f'Generated {len(paths)} files in {args.output_dir}/')
    for exclusion in result.exclusions:
        print(f'Excluded {exclusion.source_ref}: {exclusion.reason}')
    if result.failures or result.exclusions:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Failure report: {report_path}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

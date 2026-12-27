"""Convert the AutoRLBench leaderboard to the EvalEval schema.

Data source:
- AutoRLBench: https://github.com/Thinking-Space/AutoRLBench
- Results behind its leaderboard page: ``page/latest-results.json`` in that
  repository, read at a pinned commit.

AutoRLBench asks a coding agent (a model driven by an agent harness such as
Codex or Claude Code) to diagnose or repair failed reinforcement-learning
training runs. Each task is a frozen workspace with a real defect. The
leaderboard publishes, for every model+agent pair, two tiers:

- **Issue**: write a diagnosis, scored ``strict_pass`` against the task's
  hidden ground truth (every required defect named, no false positives);
- **Solution**: repair the run, scored by the task's grader;

plus an overall score, the mean of the two tiers.

Since 2026-12-24 a tier score is avg@3: the mean over up to three evaluation
rounds per task, then over tasks. The published ``*_pass`` counts are pass@3,
the tasks passed in at least one round, so they no longer divide into the
score. Results files from before that date used passes / tasks and are not
accepted.

Each leaderboard row becomes one ``EvaluationLog`` carrying three results:
issue, solution and overall. Each result names its aggregation level, so a
consumer can take the overall or the parts without double-counting them. The
published scores are proportions, kept on that scale, with the published
standard errors. A row whose overall is not the mean of its tiers, or whose
score and pass@3 count contradict each other, is reported as a failure rather
than converted.

Usage:
    uv run python -m every_eval_ever.adapters.autorlbench.adapter
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

from every_eval_ever.eval_types import (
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
    SourceRecordFailure,
    default_failure_report_path,
    fetch_json,
    get_developer,
    require_finite_number,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod

REPO = 'Thinking-Space/AutoRLBench'
REPO_URL = f'https://github.com/{REPO}'
RESULTS_PATH = 'page/latest-results.json'
LEADERBOARD_URL = f'{REPO_URL}/blob/main/{RESULTS_PATH}'
COMMITS_API = f'https://api.github.com/repos/{REPO}/commits'
RAW_BASE = f'https://raw.githubusercontent.com/{REPO}'

#: One collection for this source (fields.md §collection).
COLLECTION = 'autorlbench'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'

#: The published overall must equal the mean of the two tiers to this
#: tolerance.
SCORE_TOLERANCE = 1e-6

#: Whether an organization published weights for the model lines on this
#: leaderboard, keyed by the developer namespace ``get_developer`` returns.
#: The source states neither deployment axis. Only organizations whose
#: frontier lines are API-only are listed; anything else yields ``unknown``
#: rather than a guess about a model the source does not describe.
MODEL_AVAILABILITY_BY_DEVELOPER = {
    'anthropic': 'closed_weights',
    'google': 'closed_weights',
    'openai': 'closed_weights',
    'xai': 'closed_weights',
}

#: The three published tiers: (key in the row, result suffix, metric id,
#: pass-count key, task-count key, description).
TIERS = (
    (
        'issue',
        'issue',
        'autorlbench.issue_strict_pass_rate',
        'issue_pass',
        'issue_tasks',
        'Issue avg@3: the share of evaluation rounds whose diagnosis passes '
        'strict_pass (every required defect of the hidden ground truth '
        'named, with no false positives), averaged per task over up to '
        'three rounds, then over tasks',
    ),
    (
        'solution',
        'solution',
        'autorlbench.solution_pass_rate',
        'solution_pass',
        'solution_tasks',
        'Solution avg@3: the share of evaluation rounds whose repair passes '
        "the task's grader, averaged per task over up to three rounds, then "
        'over tasks',
    ),
)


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


def resolve_commit(ref: str) -> str:
    """Resolve a branch, tag or sha to the commit that last touched the results."""
    headers = {'Accept': 'application/vnd.github+json'}
    # Unauthenticated API calls share a 60/hour limit per runner IP.
    token = os.environ.get('GITHUB_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token}'
    payload = fetch_json(
        f'{COMMITS_API}?sha={ref}&path={RESULTS_PATH}&per_page=1',
        headers=headers,
    )
    if not isinstance(payload, list) or not payload:
        raise ValueError(f'no commit touches {RESULTS_PATH} at ref {ref!r}')
    return require_identity(payload[0].get('sha'), 'commit sha')


def fetch_payload(commit: str) -> dict[str, Any]:
    """Fetch the results file at a pinned commit (raw-captured by fetch_json)."""
    payload = fetch_json(f'{RAW_BASE}/{commit}/{RESULTS_PATH}')
    if not isinstance(payload, dict):
        raise ValueError(
            f'{RESULTS_PATH} returned {type(payload).__name__}, '
            'expected an object'
        )
    return payload


def load_payload(path: Path) -> dict[str, Any]:
    """Load a saved results file for offline replay."""
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError('--input-json must contain a results object')
    return payload


def save_payload(payload: dict[str, Any], path: Path | None) -> None:
    """Persist the exact fetched source outside the validated data tree."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8'
    )


def is_subpath(path: Path, parent: Path) -> bool:
    """Return whether a raw artifact would be placed inside output data."""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _metadata(payload: dict[str, Any]) -> dict[str, Any]:
    metadata = payload.get('metadata')
    if not isinstance(metadata, dict):
        raise ValueError('results file has no metadata object')
    return metadata


def source_version(payload: dict[str, Any]) -> str:
    """A token that changes exactly when the published results change.

    The results file carries the digest of the inputs it was built from
    (``source_sha256``) and its evaluation protocol, so no digest of our own
    is needed.
    """
    metadata = _metadata(payload)
    return ':'.join(
        (
            str(metadata.get('protocol') or 'unknown'),
            str(metadata.get('date') or 'unknown'),
            str(metadata.get('source_sha256') or 'unknown'),
        )
    )


def _count(value: Any, field_name: str) -> int:
    """Read a non-negative whole count without truncating fractional values."""
    number = require_finite_number(value, field_name)
    if number < 0 or not number.is_integer():
        raise ValueError(
            f'{field_name} must be a non-negative integer, got {value!r}'
        )
    return int(number)


def _proportion(value: Any, field_name: str) -> float:
    score = require_finite_number(value, field_name)
    if not 0.0 <= score <= 1.0:
        raise ValueError(
            f'{field_name} must be a proportion between 0 and 1, got {value!r}'
        )
    return score


def _tier_score(
    row: dict[str, Any], score_key: str, passes: int, tasks: int
) -> float:
    """A tier's avg@3, after checking it against its pass@3 count.

    The per-round results are not published, so the score cannot be rebuilt
    from the row. What must hold is that a task passed in some round exactly
    when the average is above zero.
    """
    if tasks == 0 or passes > tasks:
        raise ValueError(
            f'{score_key}: {passes} passes out of {tasks} tasks is not a rate'
        )
    score = _proportion(row.get(score_key), score_key)
    if (score > 0) != (passes > 0):
        raise ValueError(
            f'{score_key} is {score!r} but {passes} tasks passed in at '
            'least one round'
        )
    return score


def _overall_score(row: dict[str, Any], tier_scores: list[float]) -> float:
    """The published overall, after checking it is the mean of the tiers."""
    score = _proportion(row.get('overall'), 'overall')
    mean = sum(tier_scores) / len(tier_scores)
    if not math.isclose(score, mean, abs_tol=SCORE_TOLERANCE):
        raise ValueError(
            f'overall is {score!r} but the mean of its tiers is {mean!r}'
        )
    return score


def _uncertainty(
    row: dict[str, Any], score_key: str, method: str
) -> Uncertainty | None:
    """The published standard error, or None where the source has none.

    Some rows carry 0.0 next to a score between 0 and 1. A zero error would
    need every task to have the same average, so that 0.0 is read as a
    placeholder and left out.
    """
    key = f'{score_key}_se'
    value = require_finite_number(row.get(key), key)
    if value < 0:
        raise ValueError(f'{key} must not be negative, got {value!r}')
    if value == 0 and 0 < row[score_key] < 1:
        return None
    return Uncertainty(standard_error=StandardError(value=value, method=method))


def _metric_config(metric_id: str, description: str) -> MetricConfig:
    """A mean pass rate on AutoRLBench's own tasks, on the source's 0-1 scale.

    Namespaced rather than a global ``pass_rate`` id: each tier is scored by
    its own rule (strict_pass against a hidden ground truth, or a task
    grader), so joining it to another benchmark's pass rate would merge
    different quantities.
    """
    return MetricConfig(
        evaluation_description=description,
        metric_id=metric_id,
        metric_name=metric_id.split('.', 1)[1].replace('_', ' '),
        metric_kind='pass_rate',
        metric_unit='proportion',
        lower_is_better=False,
        score_type=ScoreType.continuous,
        min_score=0.0,
        max_score=1.0,
    )


def _results(
    row: dict[str, Any],
    evaluation_id: str,
    evaluation_timestamp: str,
    source_data: SourceDataUrl,
    generation_config: GenerationConfig,
) -> list[EvaluationResult]:
    """Issue, Solution, then the overall mean of the two tiers."""
    results: list[EvaluationResult] = []
    tier_scores: list[float] = []
    for score_key, suffix, metric_id, pass_key, task_key, text in TIERS:
        passes = _count(row.get(pass_key), pass_key)
        tasks = _count(row.get(task_key), task_key)
        score = _tier_score(row, score_key, passes, tasks)
        tier_scores.append(score)
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{evaluation_id}#{suffix}',
                evaluation_name=f'autorlbench.{suffix}',
                source_data=source_data,
                evaluation_timestamp=evaluation_timestamp,
                metric_config=_metric_config(metric_id, text),
                score_details=ScoreDetails(
                    score=score,
                    uncertainty=_uncertainty(
                        row, score_key, 'standard error of the mean over tasks'
                    ),
                    details=_details(
                        {
                            'aggregation_level': f'tier:{suffix}',
                            'tasks_passed_in_any_round': passes,
                            'tier_tasks': tasks,
                        }
                    ),
                ),
                generation_config=generation_config,
            )
        )
    results.append(
        EvaluationResult(
            evaluation_result_id=f'{evaluation_id}#overall',
            evaluation_name='autorlbench.overall',
            source_data=source_data,
            evaluation_timestamp=evaluation_timestamp,
            metric_config=_metric_config(
                'autorlbench.overall_tier_mean',
                'Mean of the Issue avg@3 and the Solution avg@3',
            ),
            score_details=ScoreDetails(
                score=_overall_score(row, tier_scores),
                uncertainty=_uncertainty(
                    row,
                    'overall',
                    'the two tier standard errors combined in quadrature',
                ),
                details=_details(
                    {
                        'aggregation_level': 'overall',
                        'rank': row.get('rank'),
                    }
                ),
            ),
            generation_config=generation_config,
        )
    )
    return results


def convert_row(
    row: dict[str, Any],
    metadata: dict[str, Any],
    commit: str,
    retrieved_timestamp: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one leaderboard row into a log plus its datastore path parts."""
    model_name = require_identity(row.get('model'), 'model')
    agent = require_identity(row.get('agent'), 'agent')
    protocol = require_identity(metadata.get('protocol'), 'protocol')
    evaluation_timestamp = require_identity(metadata.get('date'), 'date')

    # The source names models by display name only. The developer is the
    # publishing namespace of the model family, resolved against the
    # registry where it can be; the model id stays unverified.
    family = get_developer(model_name.lower())
    developer = registry.org(family)
    developer_slug = slugify(developer.canonical_id or family)
    model_slug = slugify(model_name)

    # Keyed on the source's own identity, never on `now`: the protocol and
    # the commit the results were read at, plus the agent, since the same
    # model can appear under several harnesses.
    evaluation_id = '/'.join(
        (
            COLLECTION,
            f'{slugify(agent)}__{model_slug}',
            f'{slugify(protocol)}@{commit[:12]}',
        )
    )

    source_data = SourceDataUrl(
        dataset_name=COLLECTION,
        source_type='url',
        url=[REPO_URL],
        additional_details=_details(
            {
                'results_file': f'{RAW_BASE}/{commit}/{RESULTS_PATH}',
                'results_commit': commit,
                'issue_tasks': metadata.get('issue_tasks'),
                'solution_tasks': metadata.get('solution_tasks'),
            }
        ),
    )
    generation_config = GenerationConfig(
        generation_args=GenerationArgs(),
        additional_details=_details({'agent_name': agent}),
    )

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        retrieved_timestamp=retrieved_timestamp,
        evaluation_timestamp=evaluation_timestamp,
        source_metadata=SourceMetadata(
            source_name='AutoRLBench leaderboard',
            source_type='documentation',
            source_organization_name='AutoRLBench (Thinking-Space)',
            source_organization_url=REPO_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': LEADERBOARD_URL,
                    'results_commit': commit,
                    'protocol': protocol,
                    'score_metric': metadata.get('score_metric'),
                    'judge_model': metadata.get('judge_model'),
                    'source_sha256': metadata.get('source_sha256'),
                    'evaluator_sha256': metadata.get('evaluator_sha256'),
                    'scoring': metadata.get('scoring'),
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='autorlbench',
            version=protocol,
            additional_details=_details(
                registry.harness('autorlbench').provenance('harness')
            ),
        ),
        model_info=ModelInfo(
            name=model_name,
            id=f'{developer_slug}/{model_slug}',
            developer=developer.canonical_id or family,
            additional_details=_details(
                {
                    'deployment_type': 'externally_managed',
                    'model_availability': MODEL_AVAILABILITY_BY_DEVELOPER.get(
                        family, 'unknown'
                    ),
                    'model_id_verified': 'false',
                    'model_id_source': 'leaderboard_labels',
                    'agent_name': agent,
                    **developer.provenance('developer'),
                }
            ),
        ),
        evaluation_results=_results(
            row,
            evaluation_id,
            evaluation_timestamp,
            source_data,
            generation_config,
        ),
    )
    return log, developer_slug, model_slug


def convert_payload(
    payload: dict[str, Any],
    output_dir: Path,
    commit: str,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every leaderboard row; account for the rest."""
    timestamp = retrieved_timestamp or str(time.time())
    registry = registry if registry is not None else registry_mod.Registry()
    metadata = _metadata(payload)
    rows = payload.get('leaderboard')
    if not isinstance(rows, list):
        raise ValueError('results file has no leaderboard array')

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    for index, row in enumerate(rows, start=1):
        source_ref = f'leaderboard row {index}'
        if not isinstance(row, dict):
            failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason='leaderboard row is not an object',
                )
            )
            continue
        try:
            log, developer_slug, model_slug = convert_row(
                row, metadata, commit, timestamp, registry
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
                    source_record=row,
                )
            )
    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='AutoRLBench leaderboard',
                reason='converted 0 source records',
            )
        )
    return SourceConversionResult(
        source_name='AutoRLBench leaderboard',
        total_records=len(rows),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the AutoRLBench leaderboard.',
    )
    parser.add_argument(
        '--ref',
        default='main',
        help=(
            'Branch, tag or commit of the AutoRLBench repository to read '
            '(default: main). It is resolved to the commit that last '
            'changed the results file, which every record names.'
        ),
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved results file instead of fetching.',
    )
    parser.add_argument(
        '--commit',
        help=(
            'The commit the --input-json file was read at; required with '
            '--input-json.'
        ),
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the fetched results file outside --output-dir.',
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
            'Print a token for the current results and exit, so the '
            'scheduler can skip a run whose source has not changed.'
        ),
    )
    args = parser.parse_args(argv)
    if args.input_json is not None and not args.commit:
        parser.error('--input-json needs --commit')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input_json is not None:
        commit = args.commit
        payload = load_payload(args.input_json)
    else:
        commit = resolve_commit(args.ref)
        payload = fetch_payload(commit)
    if args.emit_source_version:
        print(source_version(payload))
        return 0
    if args.save_raw_json is not None and is_subpath(
        args.save_raw_json, args.output_dir
    ):
        raise SystemExit(
            '--save-raw-json must point outside --output-dir so the '
            'validator cannot mistake source JSON for evaluation data'
        )
    if args.input_json is None:
        save_payload(payload, args.save_raw_json)

    registry = registry_mod.Registry(
        enabled=not args.no_registry_resolve,
        live=args.registry_live,
    )
    result = convert_payload(
        payload, args.output_dir, commit, registry=registry
    )
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f'Generated {len(paths)} files in {args.output_dir}/')
    if result.failures:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Failure report: {report_path}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

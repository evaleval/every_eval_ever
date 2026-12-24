"""Convert the ForecastBench leaderboards to the EvalEval schema.

Data sources, each read at the commit that last changed it:
- Leaderboard CSVs: https://github.com/forecastingresearch/forecastbench-datasets
  (``leaderboards/csv/``, CC BY-SA 4.0)
- Model names, providers and call options: ``utils/llm`` in
  https://github.com/forecastingresearch/utils

Only the LLM runs ForecastBench made itself are converted, one
``EvaluationLog`` per leaderboard row, with the overall, dataset-question and
market-question Brier Index and their bootstrap confidence intervals.

Usage:
    uv run python -m every_eval_ever.adapters.forecastbench.adapter
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import time
from collections import Counter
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
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod
from every_eval_ever.helpers.fetch import fetch_text
from every_eval_ever.helpers.io import SourceRecordExclusion

DATA_REPO = 'forecastingresearch/forecastbench-datasets'
REGISTRY_REPO = 'forecastingresearch/utils'
CODE_URL = 'https://github.com/forecastingresearch/forecastbench'
SITE_URL = 'https://www.forecastbench.org'
BOARDS = ('tournament', 'baseline')
REGISTRY_FILES = ('model_runs', 'model_registry')

COLLECTION = 'forecastbench'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'

#: The team name on rows ForecastBench ran itself, and the model organization
#: on its human, constant and ensemble comparison rows.
BENCHMARK = 'ForecastBench'

#: ``N_REPLICATES`` in ForecastBench's ``src/leaderboard/main.py``.
BOOTSTRAP_REPLICATES = 1999

#: Prompt variants ForecastBench appends to a model-run slug. Longest first,
#: because some end in others.
PROMPT_VARIANTS = (
    'scratchpad-with-news-with-freeze-values',
    'scratchpad-with-freeze-values',
    'superforecaster-with-news-1',
    'superforecaster-with-news-2',
    'superforecaster-with-news-3',
    'scratchpad-with-second-news',
    'scratchpad-with-news',
    'scratchpad',
)

#: What a slug with no suffix means. It differs by board: the tournament board
#: shows the prompt that includes the crowd forecast under the plain slug.
PLAIN_SLUG_VARIANT = {
    'tournament': 'zero-shot-with-freeze-values',
    'baseline': 'zero-shot',
}

#: Publishing namespace for organizations whose model names
#: ``get_developer`` does not recognize.
NAMESPACE_BY_ORGANIZATION = {
    'Meta': 'meta',
    'MiniMax': 'minimax',
    'Mistral AI': 'mistralai',
    'Qwen': 'Qwen',
}

#: Providers that serve only their own closed models, and one that serves only
#: open-weight models. Any other provider is recorded as ``unknown``.
AVAILABILITY_BY_PROVIDER = {
    'anthropic': 'closed_weights',
    'google': 'closed_weights',
    'openai': 'closed_weights',
    'together': 'open_weights',
    'xai': 'closed_weights',
}

#: (column, count column, result suffix, adjusted Brier column, description)
QUESTION_SETS = (
    ('Overall', 'N', 'overall', 'Brier Overall', 'all questions, weighting '
     'dataset and market questions equally'),
    ('Dataset', 'N dataset', 'dataset', 'Brier Dataset',
     'questions generated from time-series datasets'),
    ('Market', 'N market', 'market', 'Brier Market',
     'questions taken from prediction markets'),
)  # fmt: skip


def _details(values: dict[str, Any]) -> dict[str, str]:
    """Stringify a detail map; EEE string-maps reject non-strings."""
    return {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in values.items()
        if value is not None
    }


def _latest_commit(repo: str, path: str) -> dict[str, str]:
    """Return the sha and date of the commit that last changed a file."""
    headers = {'Accept': 'application/vnd.github+json'}
    # Unauthenticated API calls share a 60/hour limit per runner IP.
    token = os.environ.get('GITHUB_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token}'
    payload = fetch_json(
        f'https://api.github.com/repos/{repo}/commits?path={path}&per_page=1',
        headers=headers,
    )
    if not isinstance(payload, list) or not payload:
        raise ValueError(f'no commit touches {path} in {repo}')
    return {
        'commit': require_identity(payload[0].get('sha'), 'commit sha'),
        'date': require_identity(
            payload[0]['commit']['committer']['date'], 'commit date'
        ),
    }


def _board_path(board: str) -> str:
    return f'leaderboards/csv/leaderboard_{board}.csv'


def fetch_versions(boards: list[str]) -> dict[str, dict[str, str]]:
    """Resolve the commit each source file is read at."""
    versions = {
        board: _latest_commit(DATA_REPO, _board_path(board)) for board in boards
    }
    versions['registry'] = _latest_commit(REGISTRY_REPO, 'utils/llm')
    return versions


def fetch_payload(boards: list[str]) -> dict[str, Any]:
    """Fetch the leaderboards and the model registry at pinned commits."""
    versions = fetch_versions(boards)
    raw = 'https://raw.githubusercontent.com'
    registry = versions['registry']
    return {
        'boards': {
            board: {
                **versions[board],
                'csv': fetch_text(
                    f'{raw}/{DATA_REPO}/{versions[board]["commit"]}/'
                    f'{_board_path(board)}'
                ),
            }
            for board in boards
        },
        'registry': {
            **registry,
            **{
                name: fetch_text(
                    f'{raw}/{REGISTRY_REPO}/{registry["commit"]}/'
                    f'utils/llm/{name}.py'
                )
                for name in REGISTRY_FILES
            },
        },
    }


def _declarations(source: str, key: str) -> list[dict[str, Any]]:
    """Read keyword arguments of every ``*_model*(key=...)`` call as literals.

    The registry is Python source. It is parsed, never executed; arguments
    that are not literals are left out.
    """
    found = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        values: dict[str, Any] = {'_function': node.func.id}
        for keyword in node.keywords:
            try:
                values[keyword.arg or ''] = ast.literal_eval(keyword.value)
            except ValueError:
                continue
        if isinstance(values.get(key), str):
            found.append(values)
    return found


def parse_registry(registry: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Map each model-run slug to its model, provider and call options."""
    models = {
        model['model_key']: model
        for model in _declarations(registry['model_registry'], 'model_key')
    }
    runs = {}
    for run in _declarations(registry['model_runs'], 'slug'):
        model = models.get(run.get('model_key', ''))
        if model is None or not isinstance(run.get('options', {}), dict):
            continue
        runs[run['slug']] = {
            'model_run_key': run.get('model_run_key'),
            'model_key': run['model_key'],
            'provider': model['_function'].removesuffix('_model'),
            'provider_model_id': model.get(
                'provider_model_id', run['model_key']
            ),
            'options': run.get('options', {}),
        }
    if not runs:
        raise ValueError('found no model runs in the ForecastBench registry')
    return runs


def resolve_model(
    name: str, board: str, runs: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], str]:
    """Split a displayed name into its registered run and prompt variant."""
    if name in runs:
        return runs[name], PLAIN_SLUG_VARIANT[board]
    for variant in PROMPT_VARIANTS:
        slug = name.removesuffix(f'-{variant}')
        if slug != name and slug in runs:
            return runs[slug], variant
    raise ValueError(f'{name!r} is not in the ForecastBench model registry')


def _reasoning(options: dict[str, Any]) -> bool | None:
    """Whether the call options turn reasoning on or off; None if silent."""
    effort = (
        (options.get('reasoning') or {}).get('effort')
        or options.get('reasoning_effort')
        or (options.get('output_config') or {}).get('effort')
    )
    if effort:
        return effort != 'none'
    if options.get('thinking'):
        return options['thinking'].get('type') != 'disabled'
    return None


def _generation_config(run: dict[str, Any], variant: str) -> GenerationConfig:
    options = run['options']
    return GenerationConfig(
        generation_args=GenerationArgs(
            temperature=options.get('temperature'),
            top_p=options.get('top_p'),
            top_k=options.get('top_k'),
            max_tokens=options.get('max_tokens')
            or options.get('max_output_tokens')
            or options.get('max_completion_tokens'),
            reasoning=_reasoning(options),
        ),
        additional_details=_details(
            {
                'prompt_variant': variant,
                'market_prompt_includes_crowd_forecast': (
                    'freeze-values' in variant
                ),
                'prompt_includes_news': 'news' in variant,
                'provider_options': options,
            }
        ),
    )


def _interval(value: str, score: float, field: str) -> ConfidenceInterval:
    """Parse ``[lower, upper]`` and check that it brackets the score."""
    try:
        lower, upper = json.loads(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{field}: unreadable interval {value!r}') from error
    lower = require_finite_number(lower, field)
    upper = require_finite_number(upper, field)
    if not lower <= score <= upper:
        raise ValueError(f'{field}: {value} does not contain {score}')
    return ConfidenceInterval(
        lower=lower,
        upper=upper,
        confidence_level=0.95,
        method=(
            'percentile bootstrap, resampling question-horizon pairs within '
            'each forecasting round and question source'
        ),
    )


def _results(
    row: dict[str, str],
    board: str,
    evaluation_id: str,
    source_data: SourceDataUrl,
    generation_config: GenerationConfig,
) -> list[EvaluationResult]:
    results = []
    for column, count, suffix, brier, questions in QUESTION_SETS:
        score = require_finite_number(row.get(column), column)
        details = {
            'aggregation_level': suffix,
            'difficulty_adjusted_brier_score': row.get(brier),
        }
        if suffix == 'overall':
            details |= {
                'rank': row.get('Rank'),
                'peer_score': row.get('Peer'),
                'brier_skill_score': row.get('BSS'),
                'p_value_superforecasters_better': row.get(
                    'p-val Supers > Forecaster?'
                ),
                'p_value_better_than_public': row.get(
                    'p-val Forecaster > Public?'
                ),
            }
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{evaluation_id}#{suffix}',
                evaluation_name=f'forecastbench.{board}.{suffix}',
                source_data=source_data,
                metric_config=MetricConfig(
                    evaluation_description=(
                        f'Brier Index on {questions}: '
                        '(1 - sqrt(difficulty-adjusted Brier score)) * 100. '
                        '100 is perfect, 50 is always answering 50%, 0 is '
                        'maximally wrong'
                    ),
                    metric_id='forecastbench.brier_index',
                    metric_name='Brier Index',
                    metric_kind='brier_index',
                    metric_unit='percent',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=0.0,
                    max_score=100.0,
                ),
                score_details=ScoreDetails(
                    score=score,
                    uncertainty=Uncertainty(
                        confidence_interval=_interval(
                            row.get(f'{column} 95% CI', ''),
                            score,
                            f'{column} 95% CI',
                        ),
                        num_samples=int(row[count]),
                        num_bootstrap_samples=BOOTSTRAP_REPLICATES,
                    ),
                    details=_details(details),
                ),
                generation_config=generation_config,
            )
        )
    return results


def convert_row(
    row: dict[str, str],
    board: str,
    source: dict[str, str],
    registry_commit: str,
    runs: dict[str, dict[str, Any]],
    retrieved_timestamp: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one leaderboard row into a log plus its datastore path parts."""
    name = require_identity(row.get('Model'), 'Model')
    organization = require_identity(
        row.get('Model Organization'), 'Model Organization'
    )
    run, variant = resolve_model(name, board, runs)
    model_key = run['model_key']
    developer = get_developer(model_key)
    if developer == 'unknown':
        developer = NAMESPACE_BY_ORGANIZATION.get(organization, '')
    require_identity(developer, f'developer namespace of {organization}')
    resolution = registry.org(developer)
    developer = resolution.canonical_id or developer

    commit = source['commit']
    # The displayed name carries the run settings and the prompt variant, so
    # it separates rows that share one model.
    evaluation_id = f'{COLLECTION}/{board}__{name}/{commit[:12]}'
    csv_url = (
        f'https://github.com/{DATA_REPO}/blob/{commit}/{_board_path(board)}'
    )
    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        retrieved_timestamp=retrieved_timestamp,
        evaluation_timestamp=source['date'],
        source_metadata=SourceMetadata(
            source_name=f'ForecastBench {board} leaderboard',
            source_type='documentation',
            source_organization_name='Forecasting Research Institute',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_file': csv_url,
                    'leaderboard_commit': commit,
                    'model_registry_commit': registry_commit,
                    'license': 'CC-BY-SA-4.0',
                    'paper': 'https://arxiv.org/abs/2409.19839',
                }
            ),
        ),
        eval_library=EvalLibrary(
            name=COLLECTION,
            version='unknown',
            additional_details={'url': CODE_URL},
        ),
        model_info=ModelInfo(
            name=name,
            id=f'{developer}/{model_key}',
            developer=developer,
            inference_platform=run['provider'],
            additional_details=_details(
                {
                    'deployment_type': 'externally_managed',
                    'model_availability': AVAILABILITY_BY_PROVIDER.get(
                        run['provider'], 'unknown'
                    ),
                    'model_id_source': 'forecastbench_model_registry',
                    'model_organization': organization,
                    'provider_model_id': run['provider_model_id'],
                    'model_run_key': run['model_run_key'],
                    **resolution.provenance('developer'),
                }
            ),
        ),
        evaluation_results=_results(
            row,
            board,
            evaluation_id,
            SourceDataUrl(
                dataset_name=COLLECTION,
                source_type='url',
                url=[f'https://github.com/{DATA_REPO}'],
            ),
            _generation_config(run, variant),
        ),
    )
    return log, developer, model_key


def _exclusion_reason(row: dict[str, str]) -> str | None:
    """Why a row is outside this adapter's scope, or None if it is inside."""
    if row.get('Team') != BENCHMARK:
        return 'external team submission; not run by ForecastBench'
    if row.get('Model Organization') == BENCHMARK:
        return 'human, constant or ensemble comparison row; not one model'
    return None


def convert_payload(
    payload: dict[str, Any],
    output_dir: Path,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every in-scope row of every board; account for the rest."""
    timestamp = retrieved_timestamp or str(time.time())
    registry = registry if registry is not None else registry_mod.Registry()
    runs = parse_registry(payload['registry'])
    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    total = 0
    for board, source in payload['boards'].items():
        rows = list(csv.DictReader(io.StringIO(source['csv'])))
        if not rows:
            raise ValueError(f'the {board} leaderboard has no rows')
        total += len(rows)
        for index, row in enumerate(rows, start=1):
            source_ref = f'{board} row {index}'
            reason = _exclusion_reason(row)
            if reason is not None:
                exclusions.append(
                    SourceRecordExclusion(
                        source_ref=source_ref,
                        reason=reason,
                        source_record=row,
                    )
                )
                continue
            try:
                log, developer, model_name = convert_row(
                    row,
                    board,
                    source,
                    payload['registry']['commit'],
                    runs,
                    timestamp,
                    registry,
                )
                outputs.append(
                    EvaluationLogOutput(
                        eval_log=EvaluationLog.model_validate(log.model_dump()),
                        base_dir=output_dir,
                        developer=developer,
                        model_name=model_name,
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
    return SourceConversionResult(
        source_name='ForecastBench leaderboards',
        total_records=total,
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the ForecastBench leaderboards.',
    )
    parser.add_argument(
        '--board',
        choices=(*BOARDS, 'all'),
        default='all',
        help='Leaderboard to convert (default: all).',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a payload saved with --save-raw-json.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the fetched payload; must be outside --output-dir.',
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
        help='Where to write the report of rejected and excluded rows.',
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
        help='Print the source commits and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    boards = list(BOARDS) if args.board == 'all' else [args.board]
    if args.emit_source_version:
        versions = fetch_versions(boards)
        print(':'.join(version['commit'] for version in versions.values()))
        return 0
    if args.save_raw_json and args.save_raw_json.resolve().is_relative_to(
        args.output_dir.resolve()
    ):
        raise SystemExit('--save-raw-json must point outside --output-dir')
    if args.input_json is not None:
        payload = json.loads(args.input_json.read_text(encoding='utf-8'))
    else:
        payload = fetch_payload(boards)
    if args.save_raw_json is not None:
        args.save_raw_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_raw_json.write_text(json.dumps(payload), encoding='utf-8')

    registry = registry_mod.Registry(
        enabled=not args.no_registry_resolve,
        live=args.registry_live,
    )
    result = convert_payload(payload, args.output_dir, registry=registry)
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.total_records} source rows: {len(paths)} records in '
        f'{args.output_dir}/, {len(result.exclusions)} excluded, '
        f'{len(result.failures)} failed'
    )
    for reason, count in Counter(e.reason for e in result.exclusions).items():
        print(f'  excluded {count}: {reason}')
    if result.failures or result.exclusions:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Report: {report}')
    result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

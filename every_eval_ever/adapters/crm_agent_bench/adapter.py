"""Convert the CRM-Agent-Bench leaderboard to the EvalEval schema.

Data source:
- CRM-Agent-Bench: https://crm-agent-bench.github.io (Salesforce),
  https://github.com/salesforce-misc/crm-agent-bench, arXiv:2610.32004
- The board's data: ``data/results.json`` in the site repository, read at the
  commit that last changed it. It is the file the hosted page fetches;
  ``data/results.js`` is the same object bundled for offline viewing.

Every system is one model in the benchmark's reference agent, run on 555
multi-turn CRM tasks in nine domains. A task succeeds only when every check its
contract declares holds (strict success). The suite was run three times: round
1 is the paper's official leaderboard, rounds 2 and 3 are additional runs.

Usage:
    uv run python -m every_eval_ever.adapters.crm_agent_bench.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from datetime import date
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
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordFailure,
    default_failure_report_path,
    fetch_json,
    require_finite_number,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.eval_card_registry import Registry

SITE_REPO = 'crm-agent-bench/crm-agent-bench.github.io'
SITE_URL = 'https://crm-agent-bench.github.io'
DATA_PATH = 'data/results.json'
COMMITS_API = f'https://api.github.com/repos/{SITE_REPO}/commits'
RAW_BASE = f'https://raw.githubusercontent.com/{SITE_REPO}'

COLLECTION = 'crm-agent-bench'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
ROUNDS = (1, 2, 3)

#: Who publishes each model line, by the board's ``logoKey``, from the site's
#: own ``assets/model-logos/SOURCES.md``.
ORG_BY_LOGO = {
    'claude': 'anthropic',
    'gemini': 'google',
    'inkling': 'thinkingmachines',
    'muse': 'meta',
    'nemotron': 'nvidia',
    'openai': 'openai',
}

#: ``<org>/<board id>`` spellings that are reviewed eval-card-registry ids, by
#: exact match (``POST /api/v1/resolve``, ``mode=exact``). The registry's
#: looser match of ``nemotron-3-super-120b`` to a ``-BF16`` repository is left
#: out: the board states no precision.
REGISTRY_CHECKED = '2026-12-29'
REGISTRY_MODEL_IDS = {
    'anthropic/claude-haiku-4.5',
    'anthropic/claude-opus-5',
    'anthropic/claude-sonnet-4.6',
    'anthropic/claude-sonnet-5',
    'google/gemini-3.1-pro',
    'google/gemini-3.8-flash',
    'meta/muse-glimmer-30b',
    'openai/gpt-4.1-nano',
    'openai/gpt-5.4-nano',
    'openai/gpt-5.5',
    'openai/gpt-5.6-luna',
    'openai/gpt-5.6-sol',
    'openai/gpt-5.6-terra',
}

STRICT_SUCCESS = (
    'share of tasks with an eligible verdict on which every check the task '
    'declares holds; tasks without a verdict are excluded'
)
#: Round 1 usage of the tested agent, without the simulated user and the judge:
#: source key -> (metric id, metric name, kind, unit).
USAGE_METRICS = {
    'costUsd': (
        'total-cost',
        'estimated suite cost at list prices',
        'cost',
        'usd',
    ),
    'latencySeconds': (
        'crm_agent_bench.mean_llm_seconds_per_task',
        'mean LLM time per task',
        'latency',
        'seconds',
    ),
    'tokens': (
        'crm_agent_bench.mean_tokens_per_task',
        'mean tokens per task',
        'token_usage',
        'tokens',
    ),
    'toolCalls': (
        'crm_agent_bench.mean_tool_calls_per_task',
        'mean tool calls per task',
        'tool_usage',
        'calls',
    ),
}


def _details(values: dict[str, Any]) -> dict[str, str]:
    """Stringify a detail map; EEE string-maps reject non-strings."""
    return {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in values.items()
        if value is not None
    }


def _number(value: Any, field: str, upper: float = math.inf) -> float:
    """A finite JSON number from 0 to *upper*; numeric strings are rejected."""
    if isinstance(value, str):
        raise ValueError(f'{field} must be a number, got {value!r}')
    number = require_finite_number(value, field)
    if not 0 <= number <= upper:
        raise ValueError(f'{field} must be in [0, {upper}], got {value!r}')
    return number


def _checked(published: Any, expected: float, field: str) -> float:
    """The published figure, after checking that the round rates give it."""
    number = _number(published, field)
    if not math.isclose(number, expected, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f'{field} is {number} but its rounds give {expected}')
    return number


def _by_round(rows: list[dict[str, Any]], key: str) -> list[Any]:
    """The value of *key* for rounds 1, 2 and 3, whatever their file order."""
    values = {row['round']: row[key] for row in rows}
    if len(rows) != len(ROUNDS) or set(values) != set(ROUNDS):
        raise ValueError(f'expected {key} for rounds 1, 2 and 3 once each')
    return [values[number] for number in ROUNDS]


def check_board(payload: Any) -> dict[str, int]:
    """Check the file's header and return the scheduled tasks per domain."""
    if not isinstance(payload, dict) or payload.get('schemaVersion') != 2:
        raise ValueError(f'{DATA_PATH} is not an object with schemaVersion 2')
    date.fromisoformat(payload['updatedAt'])
    benchmark, models = payload['benchmark'], payload['models']
    domains = {row['id']: row['tasks'] for row in benchmark['domains']}
    if sum(domains.values()) != benchmark['tasks']:
        raise ValueError('the domains do not add up to the benchmark tasks')
    if not models or len(models) != benchmark['systems']:
        raise ValueError(
            f'{len(models)} models listed, {benchmark["systems"]!r} announced'
        )
    if len({row['id'] for row in models}) != len(models):
        raise ValueError('a model id is listed twice')
    return domains


def model_info(row: dict[str, Any]) -> ModelInfo:
    """The board's own model id under the organization the site credits."""
    if row['logoKey'] not in ORG_BY_LOGO:
        raise ValueError(f'no known developer for logoKey {row["logoKey"]!r}')
    developer = Registry().org(ORG_BY_LOGO[row['logoKey']])
    source_id = require_identity(row['id'], 'id')
    model_id = f'{developer.raw_value}/{sanitize_filename(source_id)}'
    verified = model_id in REGISTRY_MODEL_IDS
    if row['family'] == 'Open weight':
        availability = 'open_weights'
    else:
        availability = 'closed_weights' if verified else 'unknown'
    # The site calls an unpriced run self-hosted; closed weights are only
    # reachable through an API. A priced open-weight run could be either.
    if row['firstRound']['costUsd'] is None:
        deployment = 'self_deployed'
    elif availability == 'closed_weights':
        deployment = 'externally_managed'
    else:
        deployment = 'unknown'
    return ModelInfo(
        name=require_identity(row['name'], 'name'),
        id=model_id,
        developer=developer.canonical_id or developer.raw_value,
        additional_details=_details(
            {
                'deployment_type': deployment,
                'model_availability': availability,
                'model_id_verified': verified,
                'model_id_source': f'eval-card-registry, {REGISTRY_CHECKED}'
                if verified
                else 'leaderboard id',
                **developer.provenance('developer'),
            }
        ),
    )


def _metric(
    metric_id: str, name: str, kind: str, unit: str, **fields: Any
) -> MetricConfig:
    """A metric on the source's own scale, a 0-1 proportion by default."""
    defaults = {'max_score': 1.0, 'lower_is_better': False}
    return MetricConfig(
        metric_id=metric_id,
        metric_name=name,
        metric_kind=kind,
        metric_unit=unit,
        score_type=ScoreType.continuous,
        min_score=0.0,
        **{**defaults, **fields},
    )


def _success(description: str) -> MetricConfig:
    return _metric(
        'task-success-rate',
        'strict success rate',
        'success_rate',
        'proportion',
        evaluation_description=f'{description}: {STRICT_SUCCESS}',
        additional_details={
            'grading': 'programmatic checks; response criteria (402 of the '
            '555 tasks in the paper) are judged by gpt-5-mini'
        },
    )


def convert_model(
    row: dict[str, Any],
    payload: dict[str, Any],
    commit: str,
    retrieved_timestamp: str,
) -> EvaluationLog:
    """Convert one leaderboard row into a log."""
    updated = payload['updatedAt']
    evaluation_id = f'{COLLECTION}/{row["id"]}/{updated}@{commit[:12]}'
    source_data = SourceDataUrl(
        dataset_name=COLLECTION,
        source_type='url',
        url=['https://github.com/salesforce-misc/crm-agent-bench'],
        additional_details=_details(
            {'scheduled_tasks': payload['benchmark']['tasks']}
        ),
    )
    generation_config = GenerationConfig(
        generation_args=GenerationArgs(),
        additional_details={
            'agent': 'CRM-Agent-Bench graph-routed reference agent',
            'nominal_protocol': 'temperature 0 where supported, low reasoning '
            'effort, 16384-token budget, 30 turns, 1200 s per task, user '
            'simulated by gpt-5-mini (arXiv:2610.32004 Table 3)',
        },
    )
    results: list[EvaluationResult] = []

    def add(
        name: str,
        metric: MetricConfig,
        score: float,
        details: dict[str, Any] | None = None,
        uncertainty: Uncertainty | None = None,
        suffix: str = '',
    ) -> None:
        details = {'aggregation_level': 'overall', **(details or {})}
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{evaluation_id}#{name}{suffix}',
                evaluation_name=f'{COLLECTION}.{name}',
                source_data=source_data,
                evaluation_timestamp=updated,
                metric_config=metric,
                score_details=ScoreDetails(
                    score=score,
                    uncertainty=uncertainty,
                    details=_details(details),
                ),
                generation_config=generation_config,
            )
        )

    rates = [
        _number(r, 'round rate', 1) for r in _by_round(row['rounds'], 'rate')
    ]
    for number, rate in zip(ROUNDS, rates):
        status = 'official leaderboard run' if number == 1 else 'additional run'
        add(
            f'round_{number}',
            _success(f'Round {number} ({status})'),
            rate,
            {'round_status': status},
        )
    sd = _checked(
        row['sampleSdPp'], 100 * statistics.stdev(rates), 'sampleSdPp'
    )
    add(
        'three_round_mean',
        _success('Mean of the three round rates, not the official figure'),
        _checked(row['meanRate'], statistics.fmean(rates), 'meanRate'),
        {
            'sample_sd_percentage_points': sd,
            'uncertainty_basis': 'sample SD of the three round rates; the '
            'three samples are runs of the same tasks, not tasks',
        },
        Uncertainty(standard_deviation=sd / 100, num_samples=len(ROUNDS)),
    )
    add(
        'all_three_rounds',
        _metric(
            'pass-hat-3',
            'Pass^3',
            'pass_rate',
            'proportion',
            evaluation_description='Share of tasks that succeed in all three '
            'rounds, among tasks with a verdict in every round',
            metric_parameters={'k': len(ROUNDS)},
        ),
        _number(row['pass3']['rate'], 'pass3', 1),
    )
    domains, means = check_board(payload), row['meanDomainRates']
    by_round = _by_round(row['roundDomainRates'], 'rates')
    if any(set(rates) != set(domains) for rates in (means, *by_round)):
        raise ValueError('domain rates do not cover the benchmark domains')
    for domain, tasks in domains.items():
        rates = [_number(r[domain], f'{domain} rate', 1) for r in by_round]
        add(
            f'three_round_mean.{domain}',
            _success(f'Mean of the three {domain} round rates'),
            _checked(means[domain], statistics.fmean(rates), f'{domain} mean'),
            {
                'aggregation_level': f'domain:{domain}',
                'domain_scheduled_tasks': tasks,
                'round_rates': rates,
            },
        )
    usage = row['firstRound']
    for key, metric in USAGE_METRICS.items():
        if key == 'costUsd' and usage[key] is None:
            continue
        add(
            'round_1',
            _metric(
                *metric,
                evaluation_description=f'Round 1 {metric[1]}, agent only',
                max_score=math.inf,
                lower_is_better=True,
            ),
            _number(usage[key], key),
            suffix=f'.{key}',
        )

    return EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        retrieved_timestamp=retrieved_timestamp,
        evaluation_timestamp=updated,
        source_metadata=SourceMetadata(
            source_name='CRM-Agent-Bench leaderboard',
            source_type='documentation',
            source_organization_name='Salesforce',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': f'{SITE_URL}/#results',
                    'data_file': f'{RAW_BASE}/{commit}/{DATA_PATH}',
                    'data_license': 'none stated by the site repository',
                    'paper_url': 'https://arxiv.org/abs/2610.32004',
                    'suite_cost': 'not published: unmetered self-hosted run'
                    if usage['costUsd'] is None
                    else None,
                }
            ),
        ),
        eval_library=EvalLibrary(name=COLLECTION, version='unknown'),
        model_info=model_info(row),
        evaluation_results=results,
    )


def convert_board(
    payload: dict[str, Any],
    output_dir: Path,
    commit: str,
    retrieved_timestamp: str | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every row; a row that contradicts itself is a failure."""
    check_board(payload)
    timestamp = retrieved_timestamp or str(time.time())
    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    for row in payload['models']:
        try:
            log = convert_model(row, payload, commit, timestamp)
            developer, model = log.model_info.id.split('/', 1)
            outputs.append(
                EvaluationLogOutput(
                    eval_log=EvaluationLog.model_validate(log.model_dump()),
                    base_dir=output_dir,
                    developer=developer,
                    model_name=model,
                )
            )
        except Exception as error:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'model {row["id"]}',
                    reason=f'{type(error).__name__}: {error}',
                    source_record=row,
                )
            )
    return SourceConversionResult(
        source_name='CRM-Agent-Bench leaderboard',
        total_records=len(payload['models']),
        records=outputs,
        failures=failures,
    )


def resolve_commit(ref: str) -> str:
    """Resolve a branch, tag or sha to the commit that last touched the data."""
    headers = {'Accept': 'application/vnd.github+json'}
    # Unauthenticated API calls share a 60/hour limit per runner IP.
    if token := os.environ.get('GITHUB_TOKEN'):
        headers['Authorization'] = f'Bearer {token}'
    commits = fetch_json(
        f'{COMMITS_API}?sha={ref}&path={DATA_PATH}&per_page=1', headers=headers
    )
    if not isinstance(commits, list) or not commits:
        raise ValueError(f'no commit touches {DATA_PATH} at ref {ref!r}')
    return require_identity(commits[0].get('sha'), 'commit sha')


def source_version(payload: dict[str, Any]) -> str:
    """A token that changes exactly when the published data changes."""
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    digest = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return f'{payload["updatedAt"]}:{digest[:16]}'


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the CRM-Agent-Bench leaderboard.',
    )
    parser.add_argument(
        '--ref',
        default='main',
        help='Branch, tag or commit of the site repository (default: main).',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved results.json instead of fetching.',
    )
    parser.add_argument(
        '--commit',
        help='The commit the --input-json file was read at; required with it.',
    )
    parser.add_argument('--output-dir', type=Path, default=Path(OUTPUT_DIR))
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a token for the current data and exit.',
    )
    args = parser.parse_args(argv)
    if args.input_json is not None and not args.commit:
        parser.error('--input-json needs --commit')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input_json is not None:
        commit = args.commit
        payload = json.loads(args.input_json.read_text(encoding='utf-8'))
    else:
        commit = resolve_commit(args.ref)
        payload = fetch_json(f'{RAW_BASE}/{commit}/{DATA_PATH}')
    check_board(payload)
    if args.emit_source_version:
        print(source_version(payload))
        return 0
    result = convert_board(payload, args.output_dir, commit)
    paths = save_evaluation_logs(result.records)
    print(f'Generated {len(paths)} files in {args.output_dir}/')
    if result.failures:
        report = default_failure_report_path(args.output_dir)
        print(f'Failure report: {save_failure_report(result, report)}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

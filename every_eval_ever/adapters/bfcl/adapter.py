#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import time
from dataclasses import dataclass
from pathlib import Path

from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordFailure,
    default_failure_report_path,
    require_finite_number,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.developer import developer_for
from every_eval_ever.helpers.io import datastore_path_components

SOURCE_CSV_URL = 'https://gorilla.cs.berkeley.edu/data_overall.csv'
SOURCE_LEADERBOARD_URL = 'https://gorilla.cs.berkeley.edu/leaderboard.html'

BENCHMARK_ID = 'bfcl'
COLLECTION = 'bfcl'

_HF_LINK = re.compile(
    r'^https?://huggingface\.co/(?P<namespace>[^/\s?#]+)'
    r'(?:/(?P<name>[^/\s?#]+?))?/?(?:[?#].*)?$'
)


@dataclass(frozen=True)
class MetricSpec:
    evaluation_name: str
    column: str
    metric_id: str
    metric_name: str
    metric_kind: str
    metric_unit: str
    lower_is_better: bool
    min_score: float
    max_score: float = float('inf')


METRIC_SPECS = [
    MetricSpec(
        evaluation_name='bfcl.overall.rank',
        column='Rank',
        metric_id='bfcl.overall.rank',
        metric_name='Overall rank',
        metric_kind='rank',
        metric_unit='position',
        lower_is_better=True,
        min_score=1.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.overall.overall_accuracy',
        column='Overall Acc',
        metric_id='bfcl.overall.overall_accuracy',
        metric_name='Overall accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.overall.total_cost_usd',
        column='Total Cost ($)',
        metric_id='bfcl.overall.total_cost_usd',
        metric_name='Total cost',
        metric_kind='cost',
        metric_unit='usd',
        lower_is_better=True,
        min_score=0.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.overall.latency_mean_s',
        column='Latency Mean (s)',
        metric_id='bfcl.overall.latency_mean_s',
        metric_name='Latency mean',
        metric_kind='latency',
        metric_unit='seconds',
        lower_is_better=True,
        min_score=0.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.overall.latency_std_s',
        column='Latency Standard Deviation (s)',
        metric_id='bfcl.overall.latency_std_s',
        metric_name='Latency standard deviation',
        metric_kind='latency',
        metric_unit='seconds',
        lower_is_better=True,
        min_score=0.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.overall.latency_p95_s',
        column='Latency 95th Percentile (s)',
        metric_id='bfcl.overall.latency_p95_s',
        metric_name='Latency 95th percentile',
        metric_kind='latency',
        metric_unit='seconds',
        lower_is_better=True,
        min_score=0.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.non_live.ast_accuracy',
        column='Non-Live AST Acc',
        metric_id='bfcl.non_live.ast_accuracy',
        metric_name='Non-live AST accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.non_live.simple_ast_accuracy',
        column='Non-Live Simple AST',
        metric_id='bfcl.non_live.simple_ast_accuracy',
        metric_name='Non-live simple AST accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.non_live.multiple_ast_accuracy',
        column='Non-Live Multiple AST',
        metric_id='bfcl.non_live.multiple_ast_accuracy',
        metric_name='Non-live multiple AST accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.non_live.parallel_ast_accuracy',
        column='Non-Live Parallel AST',
        metric_id='bfcl.non_live.parallel_ast_accuracy',
        metric_name='Non-live parallel AST accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.non_live.parallel_multiple_ast_accuracy',
        column='Non-Live Parallel Multiple AST',
        metric_id='bfcl.non_live.parallel_multiple_ast_accuracy',
        metric_name='Non-live parallel multiple AST accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.live.live_accuracy',
        column='Live Acc',
        metric_id='bfcl.live.live_accuracy',
        metric_name='Live accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.live.live_simple_ast_accuracy',
        column='Live Simple AST',
        metric_id='bfcl.live.live_simple_ast_accuracy',
        metric_name='Live simple AST accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.live.live_multiple_ast_accuracy',
        column='Live Multiple AST',
        metric_id='bfcl.live.live_multiple_ast_accuracy',
        metric_name='Live multiple AST accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.live.live_parallel_ast_accuracy',
        column='Live Parallel AST',
        metric_id='bfcl.live.live_parallel_ast_accuracy',
        metric_name='Live parallel AST accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.live.live_parallel_multiple_ast_accuracy',
        column='Live Parallel Multiple AST',
        metric_id='bfcl.live.live_parallel_multiple_ast_accuracy',
        metric_name='Live parallel multiple AST accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.multi_turn.accuracy',
        column='Multi Turn Acc',
        metric_id='bfcl.multi_turn.accuracy',
        metric_name='Multi-turn accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.multi_turn.base_accuracy',
        column='Multi Turn Base',
        metric_id='bfcl.multi_turn.base_accuracy',
        metric_name='Multi-turn base accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.multi_turn.miss_function_accuracy',
        column='Multi Turn Miss Func',
        metric_id='bfcl.multi_turn.miss_function_accuracy',
        metric_name='Multi-turn missing function accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.multi_turn.miss_parameter_accuracy',
        column='Multi Turn Miss Param',
        metric_id='bfcl.multi_turn.miss_parameter_accuracy',
        metric_name='Multi-turn missing parameter accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.multi_turn.long_context_accuracy',
        column='Multi Turn Long Context',
        metric_id='bfcl.multi_turn.long_context_accuracy',
        metric_name='Multi-turn long-context accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.web_search.accuracy',
        column='Web Search Acc',
        metric_id='bfcl.web_search.accuracy',
        metric_name='Web-search accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.web_search.base_accuracy',
        column='Web Search Base',
        metric_id='bfcl.web_search.base_accuracy',
        metric_name='Web-search base accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.web_search.no_snippet_accuracy',
        column='Web Search No Snippet',
        metric_id='bfcl.web_search.no_snippet_accuracy',
        metric_name='Web-search no-snippet accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.memory.accuracy',
        column='Memory Acc',
        metric_id='bfcl.memory.accuracy',
        metric_name='Memory accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.memory.kv_accuracy',
        column='Memory KV',
        metric_id='bfcl.memory.kv_accuracy',
        metric_name='Memory KV accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.memory.vector_accuracy',
        column='Memory Vector',
        metric_id='bfcl.memory.vector_accuracy',
        metric_name='Memory vector accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.memory.recursive_summarization_accuracy',
        column='Memory Recursive Summarization',
        metric_id='bfcl.memory.recursive_summarization_accuracy',
        metric_name='Memory recursive summarization accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.relevance.relevance_detection_accuracy',
        column='Relevance Detection',
        metric_id='bfcl.relevance.relevance_detection_accuracy',
        metric_name='Relevance detection accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.relevance.irrelevance_detection_accuracy',
        column='Irrelevance Detection',
        metric_id='bfcl.relevance.irrelevance_detection_accuracy',
        metric_name='Irrelevance detection accuracy',
        metric_kind='accuracy',
        metric_unit='percentage',
        lower_is_better=False,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.format_sensitivity.max_delta',
        column='Format Sensitivity Max Delta',
        metric_id='bfcl.format_sensitivity.max_delta',
        metric_name='Format sensitivity max delta',
        metric_kind='difference',
        metric_unit='percentage_points',
        lower_is_better=True,
        min_score=0.0,
        max_score=100.0,
    ),
    MetricSpec(
        evaluation_name='bfcl.format_sensitivity.stddev',
        column='Format Sensitivity Standard Deviation',
        metric_id='bfcl.format_sensitivity.stddev',
        metric_name='Format sensitivity standard deviation',
        metric_kind='difference',
        metric_unit='percentage_points',
        lower_is_better=True,
        min_score=0.0,
        max_score=100.0,
    ),
]


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r'[^a-z0-9]+', '-', text)
    text = re.sub(r'-+', '-', text).strip('-')
    return text


def model_slug(name: str) -> str:
    """Lowercased path-safe slug of a model name, keeping version dots."""
    text = re.sub(r'[^a-z0-9.]+', '-', name.strip().lower())
    return re.sub(r'-+', '-', text).strip('-.')


def parse_mode(raw_model: str) -> str | None:
    m = re.search(r'\(([^)]+)\)\s*$', raw_model)
    return m.group(1) if m else None


def strip_mode(raw_model: str) -> str:
    """The model cell without its trailing ``(FC)`` / ``(Prompt)`` mode."""
    return re.sub(r'\s*\([^)]+\)\s*$', '', raw_model).strip()


def hf_link_parts(link: str | None) -> tuple[str | None, str | None]:
    """``(namespace, repo name)`` of a HuggingFace URL; the name is None for an org page."""
    if not isinstance(link, str):
        return None, None
    m = _HF_LINK.match(link.strip())
    if not m:
        return None, None
    return m.group('namespace'), m.group('name')


def model_identity(
    raw_model: str, organization: str, model_link: str | None
) -> tuple[str, str]:
    """Return ``(model_info.id, model_info.developer)`` for one BFCL row.

    The FC/Prompt mode is a run setting, so it is not part of the id. The id is
    the HuggingFace repo the row's Model Link points to; otherwise a slug of the
    model cell under the HuggingFace namespace the link names, else under the
    canonical org.
    """
    developer = developer_for(organization)
    if not developer:
        raise ValueError(f'BFCL row has no organization: {raw_model!r}')
    namespace, name = hf_link_parts(model_link)
    if namespace and name:
        return f'{namespace}/{name}', developer
    slug = model_slug(strip_mode(raw_model))
    if not slug:
        raise ValueError(f'BFCL model cell names no model: {raw_model!r}')
    return f'{namespace or developer}/{slug}', developer


def parse_value(raw: str) -> float | None:
    raw = raw.strip()
    if raw == '' or raw.upper() == 'N/A':
        return None
    if raw.endswith('%'):
        raw = raw[:-1]
    raw = raw.replace(',', '')
    return require_finite_number(raw, 'BFCL metric value')


def load_rows(path: Path) -> list[dict]:
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def make_source_data() -> dict:
    return {
        'source_type': 'url',
        'dataset_name': 'BFCL leaderboard CSV',
        'url': [SOURCE_CSV_URL],
    }


def make_result(row: dict, spec: MetricSpec) -> dict | None:
    value = parse_value(row[spec.column])
    if value is None:
        return None

    return {
        'evaluation_result_id': f'{spec.evaluation_name}::{spec.metric_id.split(".")[-1]}',
        'evaluation_name': BENCHMARK_ID,
        'source_data': make_source_data(),
        'metric_config': {
            'metric_id': spec.metric_id,
            'metric_name': spec.metric_name,
            'metric_kind': spec.metric_kind,
            'metric_unit': spec.metric_unit,
            'lower_is_better': spec.lower_is_better,
            'score_type': 'continuous',
            'min_score': spec.min_score,
            'max_score': spec.max_score,
            'additional_details': {
                'raw_metric_field': spec.column,
                'raw_evaluation_name': spec.evaluation_name,
            },
        },
        'score_details': {
            'score': value,
        },
    }


def make_results(row: dict) -> list[dict]:
    results = []
    for spec in METRIC_SPECS:
        result = make_result(row, spec)
        if result is not None:
            results.append(result)
    return results


def make_log(row: dict, retrieved_timestamp: str) -> tuple[dict, str, str]:
    raw_model = row['Model']
    org = row['Organization']
    model_id, developer = model_identity(raw_model, org, row.get('Model Link'))
    _, developer_dir, model_dir = datastore_path_components(
        COLLECTION, model_id, developer
    )

    additional_details = {
        'raw_model_name': raw_model,
        'organization': org,
        'license': row.get('License', ''),
        'deployment_type': 'unknown',
        'model_availability': 'unknown',
    }
    mode = parse_mode(raw_model)
    if mode is not None:
        additional_details['mode'] = mode
    if row.get('Model Link'):
        additional_details['model_link'] = row['Model Link']

    log = {
        'schema_version': SCHEMA_VERSION,
        'evaluation_id': f'bfcl/{developer}/{slugify(raw_model)}/{retrieved_timestamp}',
        'retrieved_timestamp': retrieved_timestamp,
        'source_metadata': {
            'source_name': 'BFCL leaderboard CSV',
            'source_type': 'documentation',
            'source_organization_name': 'UC Berkeley Gorilla',
            'source_organization_url': SOURCE_LEADERBOARD_URL,
            'evaluator_relationship': 'third_party',
            'additional_details': {
                'csv_url': SOURCE_CSV_URL,
                'leaderboard_url': SOURCE_LEADERBOARD_URL,
                'leaderboard_version': 'BFCL V4',
            },
        },
        'eval_library': {
            'name': 'BFCL',
            'version': 'v4',
        },
        'model_info': {
            'name': raw_model,
            'id': model_id,
            'developer': developer,
            'additional_details': additional_details,
        },
        'evaluation_results': make_results(row),
    }

    return log, developer_dir, model_dir


def convert_rows(
    rows: list[dict],
    out_root: Path,
    retrieved_timestamp: str,
) -> SourceConversionResult[EvaluationLogOutput]:
    outputs = []
    failures = []
    for index, row in enumerate(rows, start=2):
        try:
            raw_log, developer, model = make_log(row, retrieved_timestamp)
            log = EvaluationLog.model_validate(raw_log)
            if not log.evaluation_results:
                raise ValueError('model has no usable BFCL metrics')
            outputs.append(
                EvaluationLogOutput(
                    eval_log=log,
                    base_dir=out_root / 'bfcl',
                    developer=developer,
                    model_name=model,
                )
            )
        except Exception as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'BFCL CSV row {index}',
                    reason=str(exc),
                    source_record=row,
                )
            )
    return SourceConversionResult(
        source_name='BFCL leaderboard CSV',
        total_records=len(rows),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-csv', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Exact BFCL Model cell to export. If omitted, export all rows.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    rows = load_rows(args.input_csv)
    retrieved_timestamp = str(time.time())

    if args.model is not None:
        matches = [row for row in rows if row['Model'] == args.model]
        if not matches:
            raise SystemExit(
                f'Model {args.model!r} not found in {args.input_csv}'
            )
        rows = matches

    result = convert_rows(rows, args.output_dir, retrieved_timestamp)
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f'Exported {len(paths)} model(s).')
    if result.failures:
        report_path = save_failure_report(
            result,
            args.failure_report
            or default_failure_report_path(args.output_dir / 'bfcl'),
        )
        print(f'Failure report: {report_path}')
        result.raise_if_incomplete()


if __name__ == '__main__':
    main()

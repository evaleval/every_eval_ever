#!/usr/bin/env python3
"""Convert LLM Stats API data into Every Eval Ever aggregate records.

Data source:
- LLM Stats API: https://llm-stats.com/developer

Usage:
    LLM_STATS_API_KEY=... uv run python -m every_eval_ever.adapters.llm_stats.adapter

The adapter consumes a combined offline payload with top-level ``models``,
``benchmarks``, and ``scores`` keys when ``--input-json`` is supplied.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataUrl,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    FetchError,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    fetch_json,
    get_developer,
    raw_capture,
    require_finite_number,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.developer import developer_for
from every_eval_ever.helpers.io import (
    require_identity,
)
from every_eval_ever.helpers.run_settings import split_run_settings

DEFAULT_BASE_URL = 'https://api.llm-stats.com'
ATTRIBUTION_URL = 'https://llm-stats.com/'
DEVELOPER_PAGE_URL = 'https://llm-stats.com/developer'
DEFAULT_OUTPUT_DIR = 'data/llm-stats'
AA_OMNISCIENCE_BENCHMARK_ID = 'aa-omniscience-index'
AA_OMNISCIENCE_MIN_SCORE = -100.0
AA_OMNISCIENCE_MAX_SCORE = 100.0
VENDING_BENCH_2_BENCHMARK_ID = 'vending-bench-2'
VENDING_BENCH_2_SCALE_URL = 'https://andonlabs.com/evals/vending-bench-2'
#: Benchmarks whose score is a Codeforces Elo-style rating: unbounded.
ELO_BENCHMARK_IDS = frozenset({'codeforces', 'cfeval'})
COMMUNITY_LEADERBOARD_EXCLUSION_REASON = (
    'community dataset leaderboard requires the separate '
    '/v1/dataset-leaderboards API and is not supported by this adapter yet'
)

RELATIONSHIP_VALUES = {item.value for item in EvaluatorRelationship}

MODEL_ID_KEYS = (
    'id',
    'slug',
    'model_id',
    'modelId',
    'llm_id',
    'llmId',
    'name',
)
BENCHMARK_ID_KEYS = (
    'id',
    'slug',
    'benchmark_id',
    'benchmarkId',
    'dataset_id',
    'datasetId',
    'name',
)
SCORE_VALUE_KEYS = (
    'score',
    'value',
    'raw_score',
    'rawScore',
    'normalized_score',
    'normalizedScore',
)
PROVENANCE_KEYS = (
    'evaluator_relationship',
    'relationship',
    'provenance',
    'provenance_label',
    'source_type',
    'source_kind',
    'verification',
    'verification_level',
    'verification_tier',
    'submitted_by',
)
URL_KEYS = (
    'citation_url',
    'citationUrl',
    'self_reported_source',
    'selfReportedSource',
    'source_url',
    'sourceUrl',
    'source_urls',
    'sourceUrls',
    'sources',
    'url',
    'paper_url',
    'paperUrl',
    'model_card_url',
    'modelCardUrl',
    'system_card_url',
    'systemCardUrl',
    'reference_url',
    'referenceUrl',
)
SOURCE_ORGANIZATION_KEYS = (
    'source_organization',
    'sourceOrganization',
    'source_organization_name',
    'sourceOrganizationName',
    'source_org',
    'sourceOrg',
    'evaluator',
    'evaluator_name',
    'evaluatorName',
)
MODEL_DETAIL_KEYS = (
    'id',
    'slug',
    'name',
    'model_id',
    'modelId',
    'model_name',
    'modelName',
    'display_name',
    'displayName',
    'organization_id',
    'organizationId',
    'organization_name',
    'organizationName',
    'organization_slug',
    'organizationSlug',
    'context_window',
    'contextWindow',
    'context_length',
    'contextLength',
    'max_context',
    'maxContext',
    'max_input_tokens',
    'maxInputTokens',
    'max_output_tokens',
    'maxOutputTokens',
    'modalities',
    'input_modalities',
    'inputModalities',
    'output_modalities',
    'outputModalities',
    'pricing',
    'price',
    'input_price',
    'inputPrice',
    'output_price',
    'outputPrice',
    'input_cost_per_million',
    'inputCostPerMillion',
    'output_cost_per_million',
    'outputCostPerMillion',
    'release_date',
    'releaseDate',
    'announcement_date',
    'announcementDate',
    'license',
    'status',
    'multimodal',
    'param_count',
    'paramCount',
    'is_open_source',
    'isOpenSource',
)
BENCHMARK_DETAIL_KEYS = (
    'id',
    'slug',
    'name',
    'display_name',
    'displayName',
    'category',
    'categories',
    'modality',
    'language',
    'status',
    'verified',
    'self_reported',
    'selfReported',
    'model_count',
    'modelCount',
    'last_updated',
    'lastUpdated',
)


@dataclass(frozen=True)
class LogBundle:
    log: EvaluationLog
    developer: str
    model: str


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Convert LLM Stats API data to Every Eval Ever format.'
    )
    parser.add_argument(
        '--api-key',
        help='LLM Stats API key. Defaults to LLM_STATS_API_KEY.',
    )
    parser.add_argument(
        '--base-url',
        default=DEFAULT_BASE_URL,
        help=f'LLM Stats API base URL (default: {DEFAULT_BASE_URL}).',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help=(
            'Use a combined JSON payload with models, benchmarks, and scores '
            'instead of fetching live data.'
        ),
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help=(
            'Save the raw payload used for conversion. If the path ends in '
            '.json, a combined JSON file is written; otherwise a directory of '
            'endpoint payloads is created.'
        ),
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help=f'Output directory (default: {DEFAULT_OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--failure-report',
        type=Path,
        help=(
            'Write rejected source rows and reasons here. Defaults beside '
            '--output-dir when any row fails.'
        ),
    )
    return parser.parse_args(argv)


def stringify(value: Any) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if value is None:
        return 'null'
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(',', ':'))
    return str(value)


def stringify_details(details: dict[str, Any]) -> dict[str, str]:
    return {
        key: stringify(value)
        for key, value in details.items()
        if value is not None
    }


def normalize_slug(value: Any, fallback: str = 'unknown') -> str:
    raw = str(value if value not in (None, '') else fallback).strip().lower()
    raw = sanitize_filename(raw)
    raw = raw.replace('&', 'and')
    raw = re.sub(r'[\s_]+', '-', raw)
    raw = re.sub(r'[^a-z0-9.\-]+', '-', raw)
    raw = re.sub(r'-{2,}', '-', raw).strip('-')
    return raw or 'unknown'


def is_subpath(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def nested_get(row: dict[str, Any], dotted_key: str) -> Any:
    current: Any = row
    for part in dotted_key.split('.'):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def first_present(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = nested_get(row, key) if '.' in key else row.get(key)
        if value not in (None, ''):
            return value
    return None


def parse_float(value: Any) -> float | None:
    if value in (None, ''):
        return None
    if isinstance(value, str):
        value = value.strip().removesuffix('%').replace(',', '')
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return require_finite_number(number, 'LLM Stats numeric value')


def extract_collection(payload: Any, name: str) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if not isinstance(payload, dict):
        raise ValueError(f'Expected {name!r} payload to be a list or object.')

    for key in (name, 'data', 'items', 'results'):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        if isinstance(value, dict):
            nested = value.get(name)
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]
            if value and all(isinstance(item, dict) for item in value.values()):
                return list(value.values())

    if payload and all(isinstance(item, dict) for item in payload.values()):
        return list(payload.values())

    raise ValueError(f'Could not find a list of {name!r} records.')


def load_payload(input_json: Path) -> dict[str, Any]:
    payload = json.loads(input_json.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError('--input-json must contain a JSON object.')
    return payload


def endpoint_headers(api_key: str) -> dict[str, str]:
    return {
        'Authorization': f'Bearer {api_key}',
        'x-api-key': api_key,
    }


def api_url(base_url: str, path: str) -> str:
    return f'{base_url.rstrip("/")}/{path.lstrip("/")}'


def fetch_payload(api_key: str, base_url: str) -> dict[str, Any]:
    headers = endpoint_headers(api_key)
    models = fetch_json(api_url(base_url, '/v1/models'), headers=headers)
    benchmarks = fetch_json(
        api_url(base_url, '/leaderboard/benchmarks'),
        headers=headers,
    )

    source_failures: list[SourceRecordFailure] = []
    source_exclusions: list[SourceRecordExclusion] = []
    try:
        scores = fetch_json(api_url(base_url, '/v1/scores'), headers=headers)
        source_record_count = len(extract_collection(scores, 'scores'))
    except FetchError:
        benchmark_rows = extract_collection(benchmarks, 'benchmarks')
        standard_benchmarks, source_exclusions = partition_community_benchmarks(
            benchmark_rows
        )
        source_record_count = len(benchmark_rows)
        scores, source_failures = fetch_benchmark_score_payloads(
            standard_benchmarks,
            base_url,
            headers,
        )
        enrichment_result = enrich_scores_with_model_page_sources_result(scores)
        scores = enrichment_result.records
        source_failures.extend(enrichment_result.failures)

    return {
        'models': models,
        'benchmarks': benchmarks,
        'scores': scores,
        'source_failures': [
            failure.model_dump() for failure in source_failures
        ],
        'source_exclusions': [
            exclusion.model_dump() for exclusion in source_exclusions
        ],
        'source_record_count': source_record_count,
    }


def partition_community_benchmarks(
    benchmarks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[SourceRecordExclusion]]:
    """Separate dataset leaderboards from standard benchmark summaries."""
    standard: list[dict[str, Any]] = []
    exclusions: list[SourceRecordExclusion] = []
    for index, benchmark in enumerate(benchmarks):
        is_community = first_present(benchmark, ('is_community', 'isCommunity'))
        if is_community is True or (
            isinstance(is_community, str)
            and is_community.strip().lower() == 'true'
        ):
            raw_id = first_present(benchmark, BENCHMARK_ID_KEYS)
            source_ref = (
                f'community benchmark {raw_id!r}'
                if raw_id not in (None, '')
                else f'community benchmark row {index}'
            )
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=source_ref,
                    reason=COMMUNITY_LEADERBOARD_EXCLUSION_REASON,
                    source_record=benchmark,
                )
            )
        else:
            standard.append(benchmark)
    return standard, exclusions


def fetch_benchmark_score_payloads(
    benchmarks: list[dict[str, Any]],
    base_url: str,
    headers: dict[str, str],
) -> tuple[list[dict[str, Any]], list[SourceRecordFailure]]:
    scores: list[dict[str, Any]] = []
    failures: list[SourceRecordFailure] = []

    for index, benchmark in enumerate(benchmarks):
        benchmark_id = benchmark_source_id(benchmark)
        if benchmark_id == 'unknown':
            failures.append(
                SourceRecordFailure(
                    source_ref=f'benchmark row {index}',
                    reason='missing benchmark identity',
                    source_record=benchmark,
                )
            )
            continue

        detail_url = api_url(
            base_url,
            f'/leaderboard/benchmarks/{benchmark_id}',
        )
        try:
            detail = fetch_json(
                detail_url,
                headers=headers,
            )
        except FetchError as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=detail_url,
                    reason=str(exc),
                    source_record=benchmark,
                )
            )
            continue

        detail_result = scores_from_benchmark_detail_result(detail, benchmark)
        scores.extend(detail_result.records)
        failures.extend(detail_result.failures)

    return scores, failures


def fetch_text(url: str) -> str:
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        raise FetchError(f'Failed to fetch {url}: {exc}') from exc
    raw_capture.record(
        url=response.url,
        content=response.content,
        content_type=response.headers.get('Content-Type'),
    )
    return response.text


def llm_stats_model_page_url(model_id: str) -> str:
    return f'https://llm-stats.com/models/{normalize_slug(model_id)}'


def extract_model_page_score_sources(
    page_html: str,
) -> dict[str, dict[str, Any]]:
    text = html.unescape(page_html).replace('\\"', '"')
    matches = re.finditer(
        r'"benchmark_id":"(?P<benchmark_id>[^"]+)".*?'
        r'"self_reported":(?P<self_reported>true|false|null).*?'
        r'"self_reported_source":(?P<self_reported_source>null|"[^"]*")',
        text,
        flags=re.DOTALL,
    )

    sources: dict[str, dict[str, Any]] = {}
    for match in matches:
        benchmark_id = match.group('benchmark_id')
        source_token = match.group('self_reported_source')
        source_url = None
        if source_token != 'null':
            try:
                source_url = json.loads(source_token)
            except json.JSONDecodeError:
                source_url = source_token.strip('"')

        self_reported_raw = match.group('self_reported')
        self_reported = None
        if self_reported_raw == 'true':
            self_reported = True
        elif self_reported_raw == 'false':
            self_reported = False

        source_organization = source_organization_from_url(source_url)
        sources[benchmark_id] = stringify_details(
            {
                'self_reported': self_reported,
                'self_reported_source': source_url,
                'source_url': source_url,
                'source_organization': source_organization,
                'source_organization_inferred_from_url': bool(
                    source_organization
                ),
                'source_domain': source_domain_from_url(source_url),
            }
        )

        # Preserve booleans as booleans for relationship inference.
        if self_reported is not None:
            sources[benchmark_id]['self_reported'] = self_reported

    return sources


def enrich_scores_with_model_page_sources(
    scores_payload: Any,
) -> list[dict[str, Any]]:
    result = enrich_scores_with_model_page_sources_result(scores_payload)
    result.raise_if_incomplete()
    return result.records


def enrich_scores_with_model_page_sources_result(
    scores_payload: Any,
) -> SourceConversionResult[dict[str, Any]]:
    """Enrich scores while retaining failed provenance-page lookups."""
    scores = extract_collection(scores_payload, 'scores')
    sources_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    failures: list[SourceRecordFailure] = []
    scores_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for score in scores:
        model_id = score_model_ref(score)
        if model_id:
            scores_by_model[model_id].append(score)

    for score in scores:
        model_id = score_model_ref(score)
        if not model_id or model_id in sources_by_model:
            continue

        try:
            page_html = fetch_text(llm_stats_model_page_url(model_id))
        except FetchError as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=llm_stats_model_page_url(model_id),
                    reason=str(exc),
                    source_record=scores_by_model[model_id],
                )
            )
            sources_by_model[model_id] = {}
            continue

        sources_by_model[model_id] = extract_model_page_score_sources(page_html)

    enriched = []
    for score in scores:
        score_copy = dict(score)
        model_id = score_model_ref(score_copy)
        benchmark_id = score_benchmark_ref(score_copy)
        page_source = sources_by_model.get(model_id or '', {}).get(
            benchmark_id or ''
        )
        if page_source:
            for key, value in page_source.items():
                if key not in score_copy or score_copy[key] in (None, ''):
                    score_copy[key] = value
        enriched.append(score_copy)

    return SourceConversionResult(
        source_name='LLM Stats model provenance pages',
        total_records=len(sources_by_model),
        records=enriched,
        failures=failures,
    )


def scores_from_benchmark_detail(
    detail: dict[str, Any],
    benchmark_summary: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    result = scores_from_benchmark_detail_result(detail, benchmark_summary)
    result.raise_if_incomplete()
    return result.records


def scores_from_benchmark_detail_result(
    detail: dict[str, Any],
    benchmark_summary: dict[str, Any] | None = None,
) -> SourceConversionResult[dict[str, Any]]:
    """Normalize fallback scores while retaining malformed source entries."""
    summary = benchmark_summary or {}
    benchmark = {
        **summary,
        'benchmark_id': detail.get('benchmark_id')
        or detail.get('id')
        or summary.get('benchmark_id'),
        'name': detail.get('name')
        or detail.get('benchmark_name')
        or summary.get('name'),
        'description': detail.get('description')
        or detail.get('benchmark_description')
        or summary.get('description'),
        'categories': detail.get('categories') or summary.get('categories'),
        'modality': detail.get('modality') or summary.get('modality'),
        'max_score': detail.get('max_score') or summary.get('max_score'),
        'verified': detail.get('verified') or summary.get('verified'),
        'paper_link': detail.get('paper_link') or summary.get('paper_link'),
        'implementation_link': detail.get('implementation_link')
        or summary.get('implementation_link'),
    }

    entries = detail.get('entries')
    if not isinstance(entries, list):
        entries = detail.get('models')
    if not isinstance(entries, list):
        return SourceConversionResult(
            source_name='LLM Stats benchmark detail entries',
            total_records=1,
            records=[],
            failures=[
                SourceRecordFailure(
                    source_ref=(
                        f'benchmark {benchmark_source_id(benchmark)!r}'
                    ),
                    reason='benchmark detail has no entries/models list',
                    source_record=detail,
                )
            ],
        )

    scores: list[dict[str, Any]] = []
    failures: list[SourceRecordFailure] = []
    benchmark_id = benchmark_source_id(benchmark)
    for index, entry in enumerate(entries):
        source_ref = f'benchmark {benchmark_id!r} score row {index}'
        if not isinstance(entry, dict):
            failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason='score entry must be an object',
                    source_record=entry,
                )
            )
            continue
        score_value = first_present(
            entry, ('score', 'benchmark_score', 'normalized_score')
        )
        if score_value in (None, ''):
            failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason='score entry is missing a score value',
                    source_record=entry,
                )
            )
            continue

        score = dict(entry)
        score['benchmark'] = benchmark
        score['model_id'] = entry.get('model_id')
        score['model_name'] = entry.get('model_name')
        score['score'] = score_value
        score.setdefault(
            'id',
            f'{benchmark_source_id(benchmark)}::{entry.get("model_id") or "unknown"}',
        )
        if entry.get('self_reported_source'):
            score['source_url'] = entry['self_reported_source']
        scores.append(score)

    return SourceConversionResult(
        source_name=f'LLM Stats benchmark {benchmark_id!r} score entries',
        total_records=len(entries),
        records=scores,
        failures=failures,
    )


def maybe_save_raw_json(payload: dict[str, Any], path: Path | None) -> None:
    if path is None:
        return

    if path.suffix.lower() == '.json':
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                payload,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding='utf-8',
        )
        return

    path.mkdir(parents=True, exist_ok=True)
    for endpoint in ('models', 'benchmarks', 'scores'):
        endpoint_path = path / f'{endpoint}.json'
        endpoint_path.write_text(
            json.dumps(
                payload.get(endpoint),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding='utf-8',
        )
    (path / 'combined.json').write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding='utf-8',
    )


def validate_payload(
    payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    return (
        extract_collection(payload.get('models'), 'models'),
        extract_collection(payload.get('benchmarks'), 'benchmarks'),
        extract_collection(payload.get('scores'), 'scores'),
    )


def candidate_ids(row: dict[str, Any], keys: tuple[str, ...]) -> set[str]:
    ids: set[str] = set()
    for key in keys:
        value = first_present(row, (key,))
        if isinstance(value, dict):
            nested = first_present(value, ('id', 'slug', 'name'))
            if nested not in (None, ''):
                ids.add(str(nested))
        elif value not in (None, ''):
            ids.add(str(value))
    return ids


def build_index(
    rows: list[dict[str, Any]],
    keys: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        for candidate in candidate_ids(row, keys):
            index[candidate] = row
    return index


def score_model_ref(score: dict[str, Any]) -> str | None:
    model = score.get('model')
    if isinstance(model, dict):
        value = first_present(model, MODEL_ID_KEYS)
        return str(value) if value not in (None, '') else None
    value = first_present(
        score,
        ('model_id', 'modelId', 'model_slug', 'modelSlug', 'llm_id', 'llmId'),
    )
    if value not in (None, ''):
        return str(value)
    return str(model) if isinstance(model, str) and model else None


def score_benchmark_ref(score: dict[str, Any]) -> str | None:
    benchmark = score.get('benchmark')
    if isinstance(benchmark, dict):
        value = first_present(benchmark, BENCHMARK_ID_KEYS)
        return str(value) if value not in (None, '') else None
    value = first_present(
        score,
        (
            'benchmark_id',
            'benchmarkId',
            'benchmark_slug',
            'benchmarkSlug',
            'dataset_id',
            'datasetId',
        ),
    )
    if value not in (None, ''):
        return str(value)
    return str(benchmark) if isinstance(benchmark, str) and benchmark else None


def resolve_model(
    score: dict[str, Any],
    model_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    embedded = score.get('model')
    if isinstance(embedded, dict):
        return embedded

    ref = score_model_ref(score)
    if ref and ref in model_index:
        return model_index[ref]

    fallback_name = first_present(
        score, ('model_name', 'modelName', 'model_display_name')
    )
    identity = ref or fallback_name
    identity = require_identity(
        str(identity) if identity is not None else None,
        'LLM Stats model identity',
    )

    fallback = {
        'id': identity,
        'model_id': identity,
        'name': str(fallback_name or ref),
        'model_name': str(fallback_name or ref),
    }
    for key in (
        'organization_id',
        'organizationId',
        'organization_name',
        'organizationName',
        'organization_slug',
        'organizationSlug',
        'context_window',
        'contextWindow',
        'input_cost_per_million',
        'inputCostPerMillion',
        'output_cost_per_million',
        'outputCostPerMillion',
        'release_date',
        'releaseDate',
        'announcement_date',
        'announcementDate',
        'multimodal',
        'param_count',
        'paramCount',
        'is_open_source',
        'isOpenSource',
    ):
        value = first_present(score, (key,))
        if value not in (None, ''):
            fallback[key] = value
    return fallback


def resolve_benchmark(
    score: dict[str, Any],
    benchmark_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    embedded = score.get('benchmark')
    if isinstance(embedded, dict):
        return embedded

    ref = score_benchmark_ref(score)
    if ref and ref in benchmark_index:
        return benchmark_index[ref]

    fallback_name = first_present(
        score, ('benchmark_name', 'benchmarkName', 'dataset_name')
    )
    identity = ref or fallback_name
    identity = require_identity(
        str(identity) if identity is not None else None,
        'LLM Stats benchmark identity',
    )
    return {
        'id': identity,
        'name': str(fallback_name or ref),
    }


def provider_value(model: dict[str, Any]) -> tuple[str | None, str | None]:
    provider = first_present(
        model,
        (
            'provider',
            'developer',
            'organization',
            'creator',
            'model_creator',
            'modelCreator',
        ),
    )
    if isinstance(provider, dict):
        slug = first_present(provider, ('slug', 'id', 'name'))
        name = first_present(provider, ('name', 'slug', 'id'))
        return (
            str(slug) if slug not in (None, '') else None,
            str(name) if name not in (None, '') else None,
        )
    if provider not in (None, ''):
        text = str(provider)
        return text, text

    slug = first_present(
        model,
        (
            'provider_slug',
            'providerSlug',
            'developer_slug',
            'developerSlug',
            'organization_id',
            'organizationId',
            'organization_slug',
            'organizationSlug',
        ),
    )
    name = first_present(
        model,
        (
            'provider_name',
            'providerName',
            'developer_name',
            'developerName',
            'organization_name',
            'organizationName',
        ),
    )
    return (
        str(slug) if slug not in (None, '') else None,
        str(name) if name not in (None, '') else None,
    )


def model_source_id(model: dict[str, Any]) -> str:
    value = first_present(model, MODEL_ID_KEYS)
    return require_identity(
        str(value) if value not in (None, '') else None,
        'LLM Stats model id',
    )


def benchmark_source_id(benchmark: dict[str, Any]) -> str:
    value = first_present(benchmark, BENCHMARK_ID_KEYS)
    return require_identity(
        str(value) if value not in (None, '') else None,
        'LLM Stats benchmark id',
    )


def model_display_name(model: dict[str, Any]) -> str:
    value = first_present(
        model,
        (
            'name',
            'model_name',
            'modelName',
            'display_name',
            'displayName',
            'id',
            'slug',
        ),
    )
    return require_identity(
        str(value) if value not in (None, '') else None,
        'LLM Stats model name',
    )


def benchmark_display_name(benchmark: dict[str, Any]) -> str:
    value = first_present(
        benchmark, ('name', 'display_name', 'displayName', 'id', 'slug')
    )
    return require_identity(
        str(value) if value not in (None, '') else None,
        'LLM Stats benchmark name',
    )


def split_model_id(value: str) -> tuple[str | None, str | None]:
    if '/' not in value:
        return None, value
    developer, model = value.split('/', 1)
    return developer or None, model or None


def stated_reasoning_effort(
    model_slug: str, display_name: str | None
) -> tuple[str, str | None]:
    """Return ``(slug without effort tier, tier)`` when the display name states the tier.

    Only a trailing effort tier (``-high``, ``-max``) that ``split_run_settings``
    recognises is peeled, and only when the same tier is a word of
    *display_name* (``GPT OSS 120B High``, ``DeepSeek-V4-Pro-Max``). Otherwise
    the slug comes back unchanged with ``None``.
    """
    base, settings = split_run_settings(model_slug)
    tier = settings.get('reasoning_effort')
    if set(settings) != {'reasoning_effort'} or not display_name:
        return model_slug, None
    if tier not in re.split(r'[\s_\-]+', display_name.strip().lower()):
        return model_slug, None
    return base, tier


def model_developer(raw_developer: str) -> str:
    """``model_info.developer``: the registry org for an LLM Stats provider slug."""
    developer = developer_for(raw_developer)
    if not developer or developer == 'unknown':
        raise ValueError(
            f'LLM Stats model has no attributable developer: {raw_developer!r}'
        )
    return developer


def normalize_model_info(
    model: dict[str, Any],
) -> tuple[ModelInfo, str, str, str]:
    """Return the model info, its id prefix and model part, and the raw record key.

    The raw key (``<provider slug>_<source slug>``) identifies the source row
    and keys ``evaluation_id``; it does not move when the developer or the id
    is canonicalised.
    """
    raw_id = model_source_id(model)
    raw_developer_from_id, raw_model_from_id = split_model_id(raw_id)
    provider_slug, provider_name = provider_value(model)

    name = model_display_name(model)
    developer_hint = (
        provider_slug or raw_developer_from_id or get_developer(name)
    )
    raw_developer = normalize_slug(
        require_identity(developer_hint, 'LLM Stats model developer'),
        name,
    )
    developer = model_developer(raw_developer)

    raw_slug = first_present(model, ('slug', 'model_slug', 'modelSlug'))
    model_hint = raw_slug or raw_model_from_id or raw_id or name
    raw_model_slug = normalize_slug(model_hint, name)
    display_name = first_present(
        model,
        ('display_name', 'displayName', 'name', 'model_name', 'modelName'),
    )
    model_slug, effort = stated_reasoning_effort(
        raw_model_slug, str(display_name) if display_name else None
    )

    additional_details = make_model_details(model)
    additional_details.update(
        stringify_details(
            {
                'raw_model_id': raw_id,
                'raw_model_name': name,
                'raw_provider_slug': provider_slug,
                'raw_provider_name': provider_name,
                'reasoning_effort': effort,
            }
        )
    )

    return (
        ModelInfo(
            name=name,
            id=f'{developer}/{model_slug}',
            developer=developer,
            additional_details=additional_details,
        ),
        developer,
        model_slug,
        f'{raw_developer}_{raw_model_slug}',
    )


def make_model_details(model: dict[str, Any]) -> dict[str, str]:
    details: dict[str, Any] = {}
    for key in MODEL_DETAIL_KEYS:
        value = first_present(model, (key,))
        if value not in (None, ''):
            details[f'raw_{normalize_slug(key, key).replace("-", "_")}'] = value

    provider = first_present(
        model,
        (
            'provider',
            'developer',
            'organization',
            'creator',
            'model_creator',
            'modelCreator',
        ),
    )
    if isinstance(provider, dict):
        details['raw_provider_json'] = provider

    return stringify_details(details)


def source_domain_from_url(url: Any) -> str | None:
    urls = extract_urls(url)
    if not urls:
        return None
    parsed = urlparse(urls[0])
    host = parsed.netloc.lower().removeprefix('www.')
    return host or None


def source_organization_from_url(url: Any) -> str | None:
    urls = extract_urls(url)
    if not urls:
        return None

    parsed = urlparse(urls[0])
    host = (parsed.hostname or '').removeprefix('www.')
    path_parts = [part for part in parsed.path.split('/') if part]
    if host in {'x.com', 'twitter.com'} and path_parts:
        return normalize_slug(path_parts[0])

    # On hosting platforms the organization is the account that owns the
    # content, not the platform, so read it from the URL instead of the
    # domain. Editorial and paper URLs carry no account, so infer nothing.
    if host in {'github.com', 'gist.github.com', 'raw.githubusercontent.com'}:
        return normalize_slug(path_parts[0]) if path_parts else None
    if host == 'huggingface.co':
        if not path_parts or path_parts[0] in {
            'blog',
            'papers',
            'posts',
            'collections',
            'docs',
        }:
            return None
        if path_parts[0] in {'datasets', 'spaces'}:
            if len(path_parts) > 1:
                return normalize_slug(path_parts[1])
            return None
        return normalize_slug(path_parts[0])
    if host.endswith('.github.io'):
        owner = host.removesuffix('.github.io')
        return normalize_slug(owner) if owner else None
    if host == 'arxiv.org':
        return None

    domain_overrides = {
        'openai.com': 'openai',
        'anthropic.com': 'anthropic',
        'google.com': 'google',
        'blog.google': 'google',
        'deepmind.google': 'google',
        'ai.google.dev': 'google',
        'x.ai': 'xai',
        'artificialanalysis.ai': 'artificial-analysis',
    }
    if host in domain_overrides:
        return domain_overrides[host]

    parts = host.split('.')
    if len(parts) >= 2:
        return normalize_slug(parts[-2])
    return normalize_slug(host) if host else None


def explicit_score_source_organization(score: dict[str, Any]) -> str | None:
    inferred_from_url = bool_value(
        first_present(score, ('source_organization_inferred_from_url',))
    )
    for key in SOURCE_ORGANIZATION_KEYS:
        if (
            key in {'source_organization', 'sourceOrganization'}
            and inferred_from_url
        ):
            continue
        value = first_present(score, (key,))
        if value not in (None, ''):
            return normalize_slug(value)
    return None


def url_score_source_organization(score: dict[str, Any]) -> str | None:
    for key in URL_KEYS:
        source = source_organization_from_url(first_present(score, (key,)))
        if source:
            return source
    return None


def score_source_organization(score: dict[str, Any]) -> str | None:
    return explicit_score_source_organization(
        score
    ) or url_score_source_organization(score)


def model_organization_candidates(
    score: dict[str, Any],
    model: dict[str, Any] | None = None,
) -> set[str]:
    candidates = set()
    rows = [score]
    if model is not None:
        rows.append(model)

    for row in rows:
        provider_slug, provider_name = provider_value(row)
        for value in (provider_slug, provider_name):
            if value not in (None, ''):
                candidates.add(normalize_slug(value))
        for key in (
            'organization_id',
            'organizationId',
            'organization_name',
            'organizationName',
            'provider_id',
            'providerId',
        ):
            value = first_present(row, (key,))
            if value not in (None, ''):
                candidates.add(normalize_slug(value))

    if model is not None:
        raw_developer, _ = split_model_id(model_source_id(model))
        if raw_developer:
            candidates.add(normalize_slug(raw_developer))

    return {candidate for candidate in candidates if candidate != 'unknown'}


def bool_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {'true', '1', 'yes'}:
            return True
        if text in {'false', '0', 'no'}:
            return False
    return None


def score_self_reported(score: dict[str, Any]) -> bool | None:
    for key in (
        'is_self_reported',
        'self_reported',
        'isSelfReported',
        'selfReported',
    ):
        value = bool_value(first_present(score, (key,)))
        if value is not None:
            return value
    return None


def relationship_inference(
    score: dict[str, Any],
    model: dict[str, Any] | None = None,
) -> tuple[str, str]:
    explicit_keys = ('evaluator_relationship',) + tuple(PROVENANCE_KEYS)
    for key in explicit_keys:
        explicit = first_present(score, (key,))
        if isinstance(explicit, str) and explicit in RELATIONSHIP_VALUES:
            return explicit, f'explicit_{key}'

    source_organization = explicit_score_source_organization(score)
    model_organizations = model_organization_candidates(score, model)
    if source_organization and source_organization in model_organizations:
        return (
            EvaluatorRelationship.first_party.value,
            'explicit_source_matches_model_developer',
        )
    if source_organization:
        return (
            EvaluatorRelationship.third_party.value,
            'explicit_source_differs_from_model_developer',
        )

    url_source_organization = url_score_source_organization(score)
    if (
        url_source_organization
        and url_source_organization in model_organizations
    ):
        return (
            EvaluatorRelationship.first_party.value,
            'source_matches_model_developer',
        )

    self_reported = score_self_reported(score)
    if self_reported is True:
        return EvaluatorRelationship.first_party.value, 'self_reported_true'
    if self_reported is False:
        return EvaluatorRelationship.third_party.value, 'self_reported_false'

    if url_source_organization:
        return (
            EvaluatorRelationship.third_party.value,
            'source_differs_from_model_developer',
        )

    labels = []
    for key in PROVENANCE_KEYS:
        value = first_present(score, (key,))
        if value not in (None, '') and not isinstance(value, (dict, list)):
            labels.append(str(value))

    text = ' '.join(labels).lower().replace('-', '_').replace(' ', '_')
    if not text:
        return EvaluatorRelationship.other.value, 'no_provenance_signal'

    if any(
        marker in text
        for marker in (
            'first_party',
            'model_developer',
            'provider',
            'official',
            'model_card',
            'system_card',
            'self_reported',
            'selfreported',
        )
    ):
        return EvaluatorRelationship.first_party.value, 'provenance_text'
    if any(
        marker in text
        for marker in (
            'third_party',
            'independent',
            'external',
            'benchmark_runner',
            'thirdparty',
        )
    ):
        return EvaluatorRelationship.third_party.value, 'provenance_text'
    if 'collaborative' in text or 'joint' in text:
        return EvaluatorRelationship.collaborative.value, 'provenance_text'

    return EvaluatorRelationship.other.value, 'unrecognized_provenance_text'


def relationship_from_score(
    score: dict[str, Any],
    model: dict[str, Any] | None = None,
) -> str:
    relationship, _ = relationship_inference(score, model)
    return relationship


def provenance_details(
    score: dict[str, Any],
    model: dict[str, Any] | None = None,
) -> dict[str, str]:
    details: dict[str, Any] = {}
    raw_fields: dict[str, Any] = {}
    for key in PROVENANCE_KEYS:
        value = first_present(score, (key,))
        if value not in (None, ''):
            raw_fields[key] = value
    for key in (
        'self_reported',
        'selfReported',
        'is_self_reported',
        'isSelfReported',
        'self_reported_source',
        'selfReportedSource',
        'source_organization',
        'sourceOrganization',
        'source_domain',
        'sourceDomain',
    ):
        value = first_present(score, (key,))
        if value not in (None, ''):
            details[f'raw_{normalize_slug(key).replace("-", "_")}'] = value
    if 'raw_source_organization' not in details:
        source_organization = score_source_organization(score)
        if source_organization:
            details['raw_source_organization'] = source_organization
    if 'raw_source_domain' not in details:
        for key in URL_KEYS:
            source_domain = source_domain_from_url(first_present(score, (key,)))
            if source_domain:
                details['raw_source_domain'] = source_domain
                break
    if raw_fields:
        details['raw_provenance_fields_json'] = raw_fields
        details['raw_provenance_label'] = ' '.join(
            stringify(v) for v in raw_fields.values()
        )
    else:
        details['raw_provenance_label'] = 'unknown'

    for key in ('verified', 'is_verified', 'isVerified', 'status'):
        value = first_present(score, (key,))
        if value not in (None, ''):
            details[f'raw_{normalize_slug(key).replace("-", "_")}'] = value

    relationship, reason = relationship_inference(score, model)
    details['inferred_evaluator_relationship'] = relationship
    details['relationship_inference_reason'] = reason

    return stringify_details(details)


def extract_urls(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.startswith(('http://', 'https://')) else []
    if isinstance(value, list):
        urls: list[str] = []
        for item in value:
            urls.extend(extract_urls(item))
        return urls
    if isinstance(value, dict):
        urls = []
        for key in URL_KEYS + ('href',):
            if key in value:
                urls.extend(extract_urls(value[key]))
        return urls
    return []


def dedupe_urls(urls: list[str]) -> list[str]:
    seen = set()
    out = []
    for url in urls:
        if url and url not in seen:
            out.append(url)
            seen.add(url)
    return out


def llm_stats_model_url(model: dict[str, Any]) -> str | None:
    raw_id = model_source_id(model)
    return f'https://llm-stats.com/models/{normalize_slug(raw_id)}'


def llm_stats_benchmark_url(benchmark: dict[str, Any]) -> str | None:
    raw_id = benchmark_source_id(benchmark)
    return f'https://llm-stats.com/benchmarks/{normalize_slug(raw_id)}'


def score_source_urls(
    score: dict[str, Any],
    model: dict[str, Any],
    benchmark: dict[str, Any],
    base_url: str,
) -> list[str]:
    urls: list[str] = []
    for key in URL_KEYS:
        urls.extend(extract_urls(first_present(score, (key,))))
    for key in URL_KEYS:
        urls.extend(extract_urls(first_present(benchmark, (key,))))

    model_url = llm_stats_model_url(model)
    benchmark_url = llm_stats_benchmark_url(benchmark)
    if model_url:
        urls.append(model_url)
    if benchmark_url:
        urls.append(benchmark_url)
    raw_benchmark_id = benchmark_source_id(benchmark)
    if raw_benchmark_id != 'unknown':
        urls.append(
            api_url(base_url, f'/leaderboard/benchmarks/{raw_benchmark_id}')
        )
    if not urls:
        urls.append(ATTRIBUTION_URL)
    return dedupe_urls(urls)


def score_value_and_field(
    score: dict[str, Any],
) -> tuple[float | None, str | None, Any]:
    for key in SCORE_VALUE_KEYS:
        raw_value = first_present(score, (key,))
        value = parse_float(raw_value)
        if value is not None:
            return value, key, raw_value
    return None, None, None


def score_unit(score: dict[str, Any], benchmark: dict[str, Any]) -> str | None:
    value = first_present(
        score,
        ('unit', 'score_unit', 'scoreUnit', 'metric_unit', 'metricUnit'),
    )
    if value not in (None, ''):
        return str(value)
    value = first_present(
        benchmark,
        ('unit', 'score_unit', 'scoreUnit', 'metric_unit', 'metricUnit'),
    )
    return str(value) if value not in (None, '') else None


def lower_is_better(benchmark: dict[str, Any]) -> bool:
    value = first_present(
        benchmark, ('lower_is_better', 'lowerIsBetter', 'lower_better')
    )
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {'true', '1', 'yes'}
    return False


class NonRatingScore(ValueError):
    """A score on an Elo-rated benchmark that cannot be a rating."""


def metric_bounds_and_unit(
    score_value: float,
    raw_unit: str | None,
    benchmark: dict[str, Any],
) -> tuple[float | None, float | None, str | None, str]:
    """Return ``(min, max, unit, bound_strategy)`` for one score.

    Bounds are ``None`` when neither the source nor the metric's definition
    fixes the range (``bound_strategy`` ``undocumented``). Elo-style ratings
    are unbounded both ways.
    """
    min_raw = first_present(
        benchmark,
        ('min_score', 'minScore', 'minimum_score', 'minimumScore', 'min'),
    )
    max_raw = first_present(
        benchmark,
        ('max_score', 'maxScore', 'maximum_score', 'maximumScore', 'max'),
    )
    min_score = parse_float(min_raw)
    max_score = parse_float(max_raw)

    normalized_unit = normalize_metric_unit(raw_unit)
    if normalize_slug(benchmark_source_id(benchmark)) in ELO_BENCHMARK_IDS:
        if score_value <= 1.0:
            raise NonRatingScore(
                f'{benchmark_source_id(benchmark)} score {score_value} is not '
                'an Elo rating'
            )
        return float('-inf'), float('inf'), 'elo', 'elo_unbounded'

    if normalize_slug(benchmark_source_id(benchmark)) == (
        AA_OMNISCIENCE_BENCHMARK_ID
    ):
        if not (
            AA_OMNISCIENCE_MIN_SCORE <= score_value <= AA_OMNISCIENCE_MAX_SCORE
        ):
            raise ValueError(
                'AA-Omniscience canonical score must be within [-100, 100]; '
                f'got {score_value}'
            )
        return (
            AA_OMNISCIENCE_MIN_SCORE,
            AA_OMNISCIENCE_MAX_SCORE,
            'points',
            'aa_omniscience_signed_scale',
        )

    if normalize_slug(benchmark_source_id(benchmark)) == (
        VENDING_BENCH_2_BENCHMARK_ID
    ):
        if score_value < 0:
            raise ValueError(
                'Vending-Bench 2 final bank balance must be non-negative; '
                f'got {score_value}'
            )
        # The benchmark owner defines the score as the final bank balance in
        # dollars and explicitly documents that the benchmark has no ceiling.
        # LLM Stats currently advertises max_score=1 for this benchmark, which
        # is incompatible with its own dollar-valued source rows.
        return (
            0.0,
            float('inf'),
            'usd',
            'vending_bench_2_unbounded_dollars',
        )

    if min_score is not None and max_score is not None:
        if score_value > max_score and max_score == 1.0 and score_value <= 100:
            return 0.0, 100.0, 'percent', 'inferred_percent_from_score'
        if not min_score <= score_value <= max_score:
            raise ValueError(
                f'score {score_value} is outside documented benchmark bounds '
                f'[{min_score}, {max_score}]'
            )
        if not normalized_unit:
            normalized_unit = 'proportion' if max_score == 1.0 else 'points'
        return min_score, max_score, normalized_unit, 'benchmark_bounds'

    if score_value < 0:
        raise ValueError(
            f'negative score {score_value} has no documented adapter-specific '
            'lower bound'
        )

    if max_score is not None:
        if max_score == 1.0 and score_value > max_score and score_value <= 100:
            return 0.0, 100.0, 'percent', 'inferred_percent_from_score'
        if max_score <= 0:
            raise ValueError(
                f'benchmark max_score must be positive; got {max_score}'
            )
        if score_value > max_score:
            raise ValueError(
                f'score {score_value} exceeds documented benchmark max_score '
                f'{max_score}'
            )
        if not normalized_unit:
            normalized_unit = 'proportion' if max_score == 1.0 else 'points'
        return 0.0, max_score, normalized_unit, 'benchmark_max_with_zero_min'

    if normalized_unit == 'percent':
        if score_value > 100.0:
            raise ValueError(
                f'score {score_value} exceeds its stated percent unit'
            )
        return 0.0, 100.0, 'percent', 'source_unit_percent'
    if 0.0 <= score_value <= 1.0:
        return 0.0, 1.0, normalized_unit or 'proportion', 'inferred_proportion'

    return None, None, normalized_unit, 'undocumented'


def normalize_metric_unit(raw_unit: str | None) -> str | None:
    if raw_unit is None:
        return None
    text = raw_unit.strip().lower()
    if text in {'%', 'percent', 'percentage'}:
        return 'percent'
    if text in {'proportion', 'fraction', 'ratio'}:
        return 'proportion'
    if text in {'point', 'points', 'score'}:
        return 'points'
    return text or None


def benchmark_metric_kind(benchmark: dict[str, Any]) -> str:
    value = first_present(
        benchmark,
        (
            'metric_kind',
            'metricKind',
            'metric_type',
            'metricType',
            'score_type',
            'scoreType',
        ),
    )
    return str(value) if value not in (None, '') else 'benchmark_score'


def benchmark_metric_name(benchmark: dict[str, Any]) -> str:
    value = first_present(
        benchmark,
        ('metric_name', 'metricName', 'score_name', 'scoreName'),
    )
    if value not in (None, ''):
        return str(value)
    return f'{benchmark_display_name(benchmark)} score'


def make_source_data(
    score: dict[str, Any],
    model: dict[str, Any],
    benchmark: dict[str, Any],
    base_url: str,
) -> SourceDataUrl:
    raw_benchmark_id = benchmark_source_id(benchmark)
    raw_model_id = model_source_id(model)
    urls = score_source_urls(score, model, benchmark, base_url) or [
        ATTRIBUTION_URL
    ]
    return SourceDataUrl(
        dataset_name=benchmark_display_name(benchmark),
        source_type='url',
        url=urls or [ATTRIBUTION_URL],
        additional_details=stringify_details(
            {
                'raw_benchmark_id': raw_benchmark_id,
                'raw_model_id': raw_model_id,
                'source_role': 'aggregator',
            }
        ),
    )


def make_metric_details(
    benchmark: dict[str, Any],
    raw_score_field: str | None,
    bound_strategy: str,
) -> dict[str, str]:
    details: dict[str, Any] = {
        'raw_benchmark_id': benchmark_source_id(benchmark),
        'raw_score_field': raw_score_field,
        'bound_strategy': bound_strategy,
    }
    raw_min_score = first_present(
        benchmark,
        ('min_score', 'minScore', 'minimum_score', 'minimumScore', 'min'),
    )
    raw_max_score = first_present(
        benchmark,
        ('max_score', 'maxScore', 'maximum_score', 'maximumScore', 'max'),
    )
    if raw_min_score not in (None, ''):
        details['raw_min_score'] = raw_min_score
    if raw_max_score not in (None, ''):
        details['raw_max_score'] = raw_max_score
    for key in BENCHMARK_DETAIL_KEYS:
        value = first_present(benchmark, (key,))
        if value not in (None, ''):
            details[f'raw_{normalize_slug(key).replace("-", "_")}'] = value
    if normalize_slug(benchmark_source_id(benchmark)) == (
        VENDING_BENCH_2_BENCHMARK_ID
    ):
        details['canonical_scale_source_url'] = VENDING_BENCH_2_SCALE_URL
    if bound_strategy == 'undocumented':
        details['bounds_status'] = 'unknown'
    return stringify_details(details)


def make_score_details(
    score: dict[str, Any],
    model: dict[str, Any],
    benchmark: dict[str, Any],
    score_value: float,
    raw_score_field: str | None,
    raw_score_value: Any,
    raw_unit: str | None,
    urls: list[str],
    normalized_score_value: Any = None,
    transformation_strategy: str | None = None,
) -> ScoreDetails:
    details: dict[str, Any] = {
        'raw_score': raw_score_value,
        'raw_score_unit': raw_unit,
        'raw_score_field': raw_score_field,
        'raw_model_id': model_source_id(model),
        'raw_benchmark_id': benchmark_source_id(benchmark),
        'source_urls_json': urls,
        'transformation_strategy': transformation_strategy,
    }
    if transformation_strategy is not None:
        # Preserve an explicit upstream null as ``"null"`` so reviewers can
        # distinguish it from an adapter that never inspected the field.
        details['raw_normalized_score'] = stringify(normalized_score_value)

    score_id = first_present(score, ('id', 'score_id', 'scoreId'))
    if score_id not in (None, ''):
        details['raw_score_id'] = score_id

    details.update(provenance_details(score, model))
    return ScoreDetails(
        score=score_value,
        details=stringify_details(details),
    )


def canonical_score_value(
    score: dict[str, Any],
    benchmark: dict[str, Any],
) -> tuple[float | None, str | None, Any, Any, str | None]:
    """Return the datastore score plus the source fields used to derive it."""
    value, raw_score_field, raw_score_value = score_value_and_field(score)
    if normalize_slug(benchmark_source_id(benchmark)) != (
        AA_OMNISCIENCE_BENCHMARK_ID
    ):
        return value, raw_score_field, raw_score_value, None, None

    normalized_raw = first_present(
        score, ('normalized_score', 'normalizedScore')
    )
    if normalized_raw not in (None, ''):
        normalized = parse_float(normalized_raw)
        if normalized is None or not 0.0 <= normalized <= 1.0:
            raise ValueError(
                'AA-Omniscience normalized_score must be within [0, 1]; '
                f'got {normalized_raw!r}'
            )
        return (
            normalized * 200.0 - 100.0,
            raw_score_field,
            raw_score_value,
            normalized_raw,
            'normalized_score_to_signed_range',
        )

    self_reported = first_present(score, ('self_reported', 'selfReported'))
    if self_reported is True:
        if value is None:
            raise ValueError(
                'AA-Omniscience self-reported row has no raw score'
            )
        if not AA_OMNISCIENCE_MIN_SCORE <= value <= AA_OMNISCIENCE_MAX_SCORE:
            raise ValueError(
                'AA-Omniscience self-reported raw score must be within '
                f'[-100, 100]; got {value}'
            )
        return (
            value,
            raw_score_field,
            raw_score_value,
            None,
            'self_reported_signed_raw_score',
        )

    raise ValueError(
        'AA-Omniscience row has no normalized_score and is not explicitly '
        'self-reported; cannot determine its score scale'
    )


def make_evaluation_result(
    score: dict[str, Any],
    model: dict[str, Any],
    benchmark: dict[str, Any],
    base_url: str,
) -> EvaluationResult | None:
    (
        value,
        raw_score_field,
        raw_score_value,
        normalized_score_value,
        transformation_strategy,
    ) = canonical_score_value(score, benchmark)
    if value is None:
        return None

    raw_unit = score_unit(score, benchmark)
    min_score, max_score, metric_unit, bound_strategy = metric_bounds_and_unit(
        value, raw_unit, benchmark
    )
    raw_benchmark_id = benchmark_source_id(benchmark)
    benchmark_slug = normalize_slug(raw_benchmark_id)
    score_id = first_present(score, ('id', 'score_id', 'scoreId'))
    result_id_suffix = normalize_slug(score_id) if score_id else 'score'
    urls = score_source_urls(score, model, benchmark, base_url)

    timestamp = first_present(
        score,
        (
            'evaluation_timestamp',
            'evaluationTimestamp',
            'evaluated_at',
            'evaluatedAt',
            'created_at',
            'createdAt',
            'updated_at',
            'updatedAt',
            'date',
        ),
    )

    return EvaluationResult(
        evaluation_result_id=f'{benchmark_slug}::{result_id_suffix}',
        evaluation_name=f'llm_stats.{benchmark_slug}',
        source_data=make_source_data(score, model, benchmark, base_url),
        evaluation_timestamp=str(timestamp)
        if timestamp not in (None, '')
        else None,
        metric_config=MetricConfig(
            evaluation_description=(
                first_present(benchmark, ('description', 'summary'))
                or f'Score on {benchmark_display_name(benchmark)} reported by LLM Stats.'
            ),
            metric_id=f'llm_stats.{benchmark_slug}.score',
            metric_name=benchmark_metric_name(benchmark),
            metric_kind=benchmark_metric_kind(benchmark),
            metric_unit=metric_unit,
            lower_is_better=lower_is_better(benchmark),
            score_type=(
                ScoreType.continuous if max_score is not None else None
            ),
            min_score=min_score,
            max_score=max_score,
            additional_details=make_metric_details(
                benchmark, raw_score_field, bound_strategy
            ),
        ),
        score_details=make_score_details(
            score,
            model,
            benchmark,
            value,
            raw_score_field,
            raw_score_value,
            raw_unit,
            urls,
            normalized_score_value,
            transformation_strategy,
        ),
    )


def source_metadata(
    relationship: str,
    base_url: str,
) -> SourceMetadata:
    clean_base = base_url.rstrip('/')
    return SourceMetadata(
        source_name=f'LLM Stats API: {relationship} scores',
        source_type='documentation',
        source_organization_name='LLM Stats',
        source_organization_url=ATTRIBUTION_URL,
        evaluator_relationship=EvaluatorRelationship(relationship),
        additional_details={
            'models_endpoint': f'{clean_base}/v1/models',
            'benchmarks_endpoint': f'{clean_base}/leaderboard/benchmarks',
            'scores_endpoint': f'{clean_base}/v1/scores',
            'scores_endpoint_fallback': (
                f'{clean_base}/leaderboard/benchmarks/{{benchmark_id}}'
            ),
            'developer_page_url': DEVELOPER_PAGE_URL,
            'attribution_url': ATTRIBUTION_URL,
            'attribution_required': 'true',
            'source_role': 'aggregator',
        },
    )


def convert_logs(
    payload: dict[str, Any],
    base_url: str = DEFAULT_BASE_URL,
    retrieved_timestamp: str | None = None,
) -> SourceConversionResult[LogBundle]:
    models, benchmarks, scores = validate_payload(payload)
    source_failures = [
        SourceRecordFailure(
            source_ref=str(failure.get('source_ref') or 'unknown source'),
            reason=str(failure.get('reason') or 'unknown failure'),
            source_record=failure.get('source_record'),
        )
        for failure in payload.get('source_failures', [])
        if isinstance(failure, dict)
    ]
    source_exclusions = [
        SourceRecordExclusion(
            source_ref=str(exclusion.get('source_ref') or 'unknown source'),
            reason=str(exclusion.get('reason') or 'unknown exclusion'),
            source_record=exclusion.get('source_record'),
        )
        for exclusion in payload.get('source_exclusions', [])
        if isinstance(exclusion, dict)
    ]
    model_index = build_index(models, MODEL_ID_KEYS)
    benchmark_index = build_index(benchmarks, BENCHMARK_ID_KEYS)
    timestamp = retrieved_timestamp or str(time.time())

    groups: dict[tuple[str, str], list[EvaluationResult]] = defaultdict(list)
    model_infos: dict[tuple[str, str], tuple[ModelInfo, str, str]] = {}

    score_failures: list[SourceRecordFailure] = []
    for index, score in enumerate(scores):
        score_id = first_present(score, ('id', 'score_id', 'scoreId'))
        source_ref = (
            f'score {score_id!r}'
            if score_id is not None
            else f'score row {index}'
        )
        try:
            model = resolve_model(score, model_index)
            benchmark = resolve_benchmark(score, benchmark_index)
            model_info, developer, model_slug, record_key = (
                normalize_model_info(model)
            )
            relationship = relationship_from_score(score, model)
            result = make_evaluation_result(score, model, benchmark, base_url)
            if result is None:
                raise ValueError('missing or invalid score value')

            key = (record_key, relationship)
            groups[key].append(result)
            model_infos[key] = (model_info, developer, model_slug)
        except NonRatingScore as exc:
            source_exclusions.append(
                SourceRecordExclusion(
                    source_ref=source_ref,
                    reason=str(exc),
                    source_record=score,
                )
            )
        except Exception as exc:
            score_failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason=str(exc),
                    source_record=score,
                )
            )

    bundles: list[LogBundle] = []
    for (record_key, relationship), results in sorted(groups.items()):
        model_info, developer, model_slug = model_infos[
            (record_key, relationship)
        ]
        log = EvaluationLog(
            schema_version=SCHEMA_VERSION,
            evaluation_id=(
                f'llm-stats/{relationship}/{record_key}/{timestamp}'
            ),
            retrieved_timestamp=timestamp,
            source_metadata=source_metadata(relationship, base_url),
            eval_library=EvalLibrary(name='LLM Stats', version='unknown'),
            model_info=model_info,
            evaluation_results=sorted(
                results, key=lambda item: item.evaluation_result_id or ''
            ),
        )
        bundles.append(
            LogBundle(log=log, developer=developer, model=model_slug)
        )

    failures = [*source_failures, *score_failures]
    if not bundles and not failures and not source_exclusions:
        raise ValueError('LLM Stats: converted 0 source records')
    captured_source_count = payload.get('source_record_count')
    if isinstance(captured_source_count, int) and captured_source_count >= 0:
        total_records = captured_source_count
    elif source_failures and score_failures:
        total_records = len(benchmarks) + len(scores)
    elif source_failures:
        total_records = len(benchmarks)
    else:
        total_records = len(scores)
    return SourceConversionResult(
        source_name='LLM Stats',
        total_records=total_records,
        records=bundles,
        failures=failures,
        exclusions=source_exclusions,
    )


def make_logs(
    payload: dict[str, Any],
    base_url: str = DEFAULT_BASE_URL,
    retrieved_timestamp: str | None = None,
) -> list[LogBundle]:
    result = convert_logs(payload, base_url, retrieved_timestamp)
    result.raise_if_incomplete()
    return result.records


def export_logs(bundles: list[LogBundle], output_dir: Path) -> list[Path]:
    return save_evaluation_logs(
        EvaluationLogOutput(
            eval_log=bundle.log,
            base_dir=output_dir,
            developer=bundle.developer,
            model_name=bundle.model,
        )
        for bundle in bundles
    )


def run(args: argparse.Namespace) -> int:
    if args.save_raw_json is not None and is_subpath(
        args.save_raw_json, args.output_dir
    ):
        raise SystemExit(
            '--save-raw-json must point outside --output-dir so raw API '
            'snapshots are not validated as EvaluationLog files.'
        )

    if args.input_json is not None:
        payload = load_payload(args.input_json)
    else:
        api_key = args.api_key or os.environ.get('LLM_STATS_API_KEY')
        if not api_key:
            raise SystemExit(
                'Missing API key. Set LLM_STATS_API_KEY or pass --api-key.'
            )
        payload = fetch_payload(api_key, args.base_url)

    maybe_save_raw_json(payload, args.save_raw_json)
    result = convert_logs(payload, args.base_url)
    paths = export_logs(result.records, args.output_dir)
    for path in paths:
        print(path)
    if result.failures or result.exclusions:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Failure report: {report_path}')
    result.raise_if_incomplete()
    return len(paths)


if __name__ == '__main__':
    written = run(parse_args())
    print(f'Wrote {written} LLM Stats model log(s).')

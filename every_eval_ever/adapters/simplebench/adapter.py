"""Convert SimpleBench (simple-bench.com) leaderboard results into EEE logs.

Reads ``https://simple-bench.com/static/js/leaderboard-data.js``, excludes human
baseline rows via ``SourceRecordExclusion``, and emits one ``EvaluationLog`` per
model under ``data/simplebench/``.

Usage:
    uv run python -m every_eval_ever.adapters.simplebench.adapter \
        --output-dir /tmp/eee-simplebench/data/simplebench
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import requests

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    GenerationConfig,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataUrl,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    raw_capture,
    require_finite_number,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.eval_card_registry import (
    Registry,
    hf_namespace_of,
)
from every_eval_ever.helpers.io import (
    datastore_path_components,
    default_failure_report_path,
)

COLLECTION = 'simplebench'
SITE_URL = 'https://simple-bench.com/'
DATA_JS_URL = 'https://simple-bench.com/static/js/leaderboard-data.js'
GITHUB_URL = 'https://github.com/simple-bench/SimpleBench'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-simplebench-adapter'

_ARRAY_RE = re.compile(
    r'const\s+(leaderboardData|openEndedData)\s*=\s*\[(.*?)\];',
    re.S,
)
_ROW_RE = re.compile(
    r'\{\s*rank:\s*"(?P<rank>[^"]*)",\s*'
    r'model:\s*"(?P<model>[^"]*)",\s*'
    r'score:\s*"(?P<score>[^"]*)",\s*'
    r'organization:\s*"(?P<org>[^"]*)",\s*'
    r'dateAdded:\s*(?P<date>"[^"]*"|null)\s*\}'
)
_META_RE = re.compile(
    r'"(?P<model>[^"]+)":\s*\{(?P<body>[^}]+)\}'
)
_VARIANT_RE = re.compile(r'\s*\(([^()]+)\)\s*$')
_NON_SLUG_RE = re.compile(r'[^a-z0-9._-]+')


def _slugify(value: str) -> str:
    return _NON_SLUG_RE.sub('-', value.strip().lower()).strip('-') or 'unknown'


def fetch_leaderboard_js(*, capture: bool = True) -> str:
    """Fetch and optionally raw-capture simple-bench.com/static/js/leaderboard-data.js."""
    resp = requests.get(
        DATA_JS_URL,
        headers={'User-Agent': USER_AGENT},
        timeout=30,
    )
    resp.raise_for_status()
    if capture:
        raw_capture.record(
            url=DATA_JS_URL,
            content=resp.content,
            content_type='application/javascript',
            label=COLLECTION,
        )
    return resp.text


def source_version(js_text: str) -> str:
    """Return a deterministic digest of SimpleBench's published LLM scores."""
    rows, _ = parse_leaderboard_js(js_text)
    entries = sorted(
        (r['suite'], r['model'], r['score'])
        for r in rows
        if r['rank'] != '-' and r['organization']
    )
    payload = json.dumps(entries, separators=(',', ':'))
    digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]
    return f'{COLLECTION}:{digest}'


def parse_leaderboard_js(
    js_text: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Parse leaderboardData and openEndedData rows plus modelMeta from JS."""
    rows: list[dict[str, Any]] = []
    for arr_match in _ARRAY_RE.finditer(js_text):
        arr_name = arr_match.group(1)
        suite = 'open_ended' if arr_name == 'openEndedData' else 'multiple_choice'
        for match in _ROW_RE.finditer(arr_match.group(2)):
            raw_date = match.group('date')
            date_val = raw_date.strip('"') if raw_date != 'null' else None
            rows.append({
                'suite': suite,
                'rank': match.group('rank').strip(),
                'model': match.group('model').strip(),
                'score': match.group('score').strip(),
                'organization': match.group('org').strip(),
                'dateAdded': date_val,
            })
    if not rows:
        raise ValueError('no leaderboardData rows parsed from SimpleBench JS')

    extra_meta: dict[str, dict[str, str]] = {}
    for match in _META_RE.finditer(js_text):
        model_key = match.group('model').strip()
        body = match.group('body')
        fields: dict[str, str] = {}
        for kv in re.finditer(
            r'([a-zA-Z0-9_]+):\s*("[^"]*"|true|false|-?\d+(?:\.\d+)?)',
            body,
        ):
            fields[kv.group(1)] = kv.group(2).strip('"')
        if fields:
            extra_meta[model_key] = fields
    return rows, extra_meta


def _batch_resolve_models_exact(
    queries: list[str],
    *,
    enabled: bool,
    chunk_size: int = 100,
) -> dict[str, tuple[str | None, dict[str, str]]]:
    unique = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
    if not enabled:
        return {
            q: (None, {'model_registry_strategy': 'registry_disabled'})
            for q in unique
        }
    results: dict[str, tuple[str | None, dict[str, str]]] = {}
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT
    for start in range(0, len(unique), chunk_size):
        chunk = unique[start : start + chunk_size]
        try:
            resp = session.post(
                REGISTRY_BATCH_RESOLVE_URL,
                json=[
                    {'raw_value': q, 'entity_type': 'model', 'mode': 'exact'}
                    for q in chunk
                ],
                timeout=20,
            )
            resp.raise_for_status()
            items = resp.json()
            if not isinstance(items, list) or len(items) != len(chunk):
                raise ValueError('unexpected batch resolve response shape')
            for query, data in zip(chunk, items):
                if (
                    isinstance(data, dict)
                    and data.get('canonical_id')
                    and not data.get('created_new')
                ):
                    results[query] = (
                        str(data['canonical_id']),
                        {
                            'model_registry_strategy': str(
                                data.get('strategy') or 'live_exact'
                            ),
                            'model_registry_review_status': str(
                                data.get('review_status') or 'unknown'
                            ),
                            'model_registry_confidence': str(
                                data.get('confidence') or 'unknown'
                            ),
                            'model_registry_query': query,
                        },
                    )
                else:
                    results[query] = (
                        None,
                        {'model_registry_strategy': 'no_canonical'},
                    )
        except (requests.RequestException, ValueError, TypeError):
            for query in chunk:
                results[query] = (
                    None,
                    {'model_registry_strategy': 'registry_unavailable'},
                )
    return results


def _split_variant(raw_name: str) -> tuple[str, str | None]:
    m = _VARIANT_RE.search(raw_name)
    if m:
        return raw_name[: m.start()].strip() or raw_name, m.group(1).strip() or None
    return raw_name, None


def convert_leaderboard(
    js_text: str,
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert SimpleBench leaderboard-data.js into EEE aggregate logs."""
    registry = Registry(enabled=resolve)
    rows, extra_meta = parse_leaderboard_js(js_text)

    all_queries: list[str] = []
    for row in rows:
        if row['rank'] == '-' or not row['organization']:
            continue
        base_name, _ = _split_variant(row['model'])
        all_queries.append(base_name)
        all_queries.append(row['model'])
        if row['organization'].lower() != 'unknown':
            org_res = registry.org(row['organization'])
            dev = org_res.canonical_id or _slugify(row['organization'])
            pref = hf_namespace_of(dev) or dev
            all_queries.append(f'{pref}/{_slugify(base_name)}')

    resolved_map = _batch_resolve_models_exact(all_queries, enabled=resolve)
    canonical_prefix_casing: dict[str, str] = {}
    for cid, _ in resolved_map.values():
        if cid and '/' in cid:
            pref = cid.split('/', 1)[0]
            key = pref.lower()
            existing = canonical_prefix_casing.get(key)
            if existing is None or (existing == key and pref != key):
                canonical_prefix_casing[key] = pref

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    seen: set[str] = set()

    for idx, row in enumerate(rows, 1):
        source_ref = f'{row["suite"]} row {idx}'
        try:
            suite = row['suite']
            raw_model = row['model']
            raw_org = row['organization']
            if row['rank'] == '-' or not raw_org or 'human' in raw_model.lower():
                exclusions.append(
                    SourceRecordExclusion(
                        source_ref=source_ref,
                        reason='human baseline row, not an LLM evaluation',
                        source_record=row,
                    )
                )
                continue

            dedup_key = f'{suite}\0{raw_model}'
            if dedup_key in seen:
                raise ValueError(f'duplicate {suite} model row {raw_model!r}')
            seen.add(dedup_key)

            raw_score = row['score']
            if not raw_score.endswith('%'):
                raise ValueError(f'unexpected score format {raw_score!r}')
            score = require_finite_number(float(raw_score[:-1].strip()), 'score')
            if not 0.0 <= score <= 100.0:
                raise ValueError(f'score outside [0, 100]: {score}')

            base_name, variant = _split_variant(raw_model)
            if raw_org.lower() == 'unknown':
                developer = 'unattributed'
                path_prefix = 'unattributed'
            else:
                org_res = registry.org(raw_org)
                developer = org_res.canonical_id or _slugify(raw_org)
                path_prefix = hf_namespace_of(developer) or developer
                path_prefix = canonical_prefix_casing.get(
                    path_prefix.lower(), path_prefix
                )

            canonical_id: str | None = None
            reg_prov = {'model_registry_strategy': 'no_canonical'}
            candidates = [base_name, raw_model]
            if path_prefix != 'unattributed':
                candidates.append(f'{path_prefix}/{_slugify(base_name)}')
            for cand in candidates:
                cid, prov = resolved_map.get(
                    cand, (None, {'model_registry_strategy': 'no_canonical'})
                )
                if cid and '/' in cid:
                    cpref, cleaf = cid.split('/', 1)
                    aligned = canonical_prefix_casing.get(cpref.lower(), cpref)
                    canonical_id = f'{aligned}/{cleaf}'
                    reg_prov = prov
                    break
                reg_prov = prov

            model_id = canonical_id or f'{path_prefix}/{_slugify(base_name)}'
            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )

            # Omit rank: rank shifts for every existing model when a new leader
            # arrives, which would churn fingerprints on unchanged scores.
            meta = extra_meta.get(raw_model, {})
            score_details_extra: dict[str, str] = {
                'source_score_text': raw_score,
                'suite': suite,
            }
            if meta.get('cpr'):
                score_details_extra['cost_per_run_usd'] = meta['cpr']
            if meta.get('tout'):
                score_details_extra['avg_output_tokens'] = meta['tout']

            eval_ts = row.get('dateAdded')
            gen_config = (
                GenerationConfig(additional_details={'source_variant': variant})
                if variant
                else None
            )

            eval_name = (
                'simplebench.open_ended'
                if suite == 'open_ended'
                else 'simplebench'
            )
            eval_result = EvaluationResult(
                evaluation_name=eval_name,
                source_data=SourceDataUrl(
                    dataset_name=(
                        'SimpleBench (Open-Ended)'
                        if suite == 'open_ended'
                        else 'SimpleBench'
                    ),
                    source_type='url',
                    url=[SITE_URL, DATA_JS_URL, GITHUB_URL],
                    additional_details={'suite': suite},
                ),
                evaluation_timestamp=eval_ts,
                metric_config=MetricConfig(
                    metric_id='accuracy',
                    metric_name='Accuracy',
                    metric_kind='accuracy',
                    metric_unit='percent',
                    score_type='continuous',
                    min_score=0.0,
                    max_score=100.0,
                    lower_is_better=False,
                ),
                score_details=ScoreDetails(
                    score=score,
                    details=score_details_extra,
                ),
                generation_config=gen_config,
            )

            # SimpleBench evaluates via hosted provider APIs (LiteLLMModel in
            # simple-bench/SimpleBench/run_benchmark.py); model_availability is
            # not published by the leaderboard and stays unknown.
            model_details: dict[str, str] = {
                'deployment_type': 'externally_managed',
                'model_availability': 'unknown',
                'source_model_label': raw_model,
                **reg_prov,
            }
            if meta.get('released'):
                model_details['model_release_date'] = meta['released']

            identity = hashlib.sha256(dedup_key.encode('utf-8')).hexdigest()[:16]
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=f'{COLLECTION}/{suite}/{identity}',
                retrieved_timestamp=retrieved,
                evaluation_timestamp=eval_ts,
                source_metadata=SourceMetadata(
                    source_name='SimpleBench',
                    source_type='documentation',
                    source_organization_name='SimpleBench',
                    evaluator_relationship='third_party',
                    additional_details={
                        'leaderboard_url': SITE_URL,
                        'source_js_url': DATA_JS_URL,
                        'public_sample_repo': GITHUB_URL,
                    },
                ),
                eval_library=EvalLibrary(name='simplebench', version='unknown'),
                model_info=ModelInfo(
                    name=raw_model,
                    id=model_id,
                    developer=developer,
                    additional_details=model_details,
                ),
                evaluation_results=[eval_result],
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=log,
                    base_dir=output_dir,
                    developer=dev_dir,
                    model_name=model_dir,
                )
            )
        except Exception as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason=str(exc),
                    source_record=row,
                )
            )

    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=len(rows),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the SimpleBench adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument(
        '--input-js',
        type=Path,
        help='Read a saved leaderboard-data.js file offline.',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument('--no-registry-resolve', action='store_true')
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a digest of current SimpleBench published scores and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) SimpleBench leaderboard JS, convert, and write EEE logs."""
    if args.emit_source_version:
        js_text = (
            args.input_js.read_text(encoding='utf-8')
            if args.input_js
            else fetch_leaderboard_js(capture=False)
        )
        print(source_version(js_text))
        return []

    js_text = (
        args.input_js.read_text(encoding='utf-8')
        if args.input_js
        else fetch_leaderboard_js()
    )
    output_dir = args.output_dir or Path('data') / COLLECTION
    result = convert_leaderboard(
        js_text,
        output_dir,
        str(time.time()),
        resolve=not args.no_registry_resolve,
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} rows, '
        f'{len(paths)} records, {len(result.exclusions)} exclusions, '
        f'{len(result.failures)} failures'
    )
    if result.failures or result.exclusions:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(output_dir),
        )
        print(f'conversion report: {report}')
    if result.failures:
        result.raise_if_incomplete()
    return paths


if __name__ == '__main__':
    run(parse_args())

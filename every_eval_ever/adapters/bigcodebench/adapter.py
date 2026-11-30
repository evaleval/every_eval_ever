"""Convert BigCodeBench Full & Hard leaderboards into Every Eval Ever logs.

Reads the primary ``results.json`` (Full, 1,140 tasks) and ``results-hard.json``
(Hard, 148 tasks) files published in ``bigcode-bench/bigcode-bench.github.io``
at a pinned commit SHA, keeping Full vs Hard and Complete vs Instruct strictly
separated via ``evaluation_name``.

Usage:
    uv run python -m every_eval_ever.adapters.bigcodebench.adapter \
        --output-dir /tmp/eee-bigcodebench/data/bigcodebench
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataHf,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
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

COLLECTION = 'bigcodebench'
GITHUB_REPO = 'bigcode-bench/bigcode-bench.github.io'
DEFAULT_COMMIT = '81f563565f3c8e63d2baacec0fcbc5c0500e45e6'
LEADERBOARD_URL = 'https://bigcode-bench.github.io/'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-bigcodebench-adapter'

SPLITS: tuple[dict[str, Any], ...] = (
    {
        'key': 'full',
        'file': 'results.json',
        'base_eval': 'bigcodebench',
        'dataset_name': 'BigCodeBench',
        'hf_repo': 'bigcode/bigcodebench',
        'samples_number': 1140,
    },
    {
        'key': 'hard',
        'file': 'results-hard.json',
        'base_eval': 'bigcodebench-hard',
        'dataset_name': 'BigCodeBench-Hard',
        'hf_repo': 'bigcode/bigcodebench-hard',
        'samples_number': 148,
    },
)

DOMAIN_TO_ORG: dict[str, tuple[str, str]] = {
    'openai.com': ('openai', 'closed_weights'),
    'chat.openai.com': ('openai', 'closed_weights'),
    'anthropic.com': ('anthropic', 'closed_weights'),
    'www.anthropic.com': ('anthropic', 'closed_weights'),
    'claude.ai': ('anthropic', 'closed_weights'),
    'deepmind.google': ('google', 'closed_weights'),
    'blog.google': ('google', 'closed_weights'),
    'ai.google.dev': ('google', 'closed_weights'),
    'mistral.ai': ('mistralai', 'closed_weights'),
    'www.deepseek.com': ('deepseek', 'unknown'),
    'api-docs.deepseek.com': ('deepseek', 'unknown'),
    'x.ai': ('xai', 'closed_weights'),
    'grok.com': ('xai', 'closed_weights'),
    'qwenlm.github.io': ('alibaba', 'closed_weights'),
    'www.lingyiwanwu.com': ('01-ai', 'closed_weights'),
    'openrouter.ai': ('openrouter', 'closed_weights'),
    'cohere.com': ('cohere', 'closed_weights'),
}

_HF_URL_RE = re.compile(
    r'^https?://huggingface\.co/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?:/.*)?$'
)
_BARE_HF_RE = re.compile(r'^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$')
_NON_SLUG_RE = re.compile(r'[^a-z0-9._-]+')


def _slugify(value: str) -> str:
    return _NON_SLUG_RE.sub('-', value.strip().lower()).strip('-') or 'unknown'


def _raw_url(commit: str, filename: str) -> str:
    return f'https://raw.githubusercontent.com/{GITHUB_REPO}/{commit}/{filename}'


def fetch_snapshot(*, commit: str = DEFAULT_COMMIT) -> dict[str, Any]:
    """Fetch pinned results.json and results-hard.json from BigCodeBench."""
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT
    data: dict[str, Any] = {'commit': commit, 'splits': {}}
    for split in SPLITS:
        url = _raw_url(commit, split['file'])
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        raw_capture.record(
            url=url,
            content=resp.content,
            content_type='application/json',
            label=f'{COLLECTION}_{split["key"]}_{commit[:12]}',
        )
        parsed = resp.json()
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError(f'expected non-empty mapping in {split["file"]}')
        data['splits'][split['key']] = parsed
    return data


def _extract_hf_repo(link: str) -> str | None:
    link = link.strip()
    m = _HF_URL_RE.match(link)
    if m:
        return m.group(1)
    if _BARE_HF_RE.match(link):
        return link
    return None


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


def convert_snapshot(
    snapshot: dict[str, Any],
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert BigCodeBench Full & Hard mappings into EEE EvaluationLogs."""
    registry = Registry(enabled=resolve)
    commit = str(snapshot.get('commit') or DEFAULT_COMMIT)
    splits_data: dict[str, dict[str, Any]] = dict(snapshot.get('splits') or {})

    model_names = sorted(
        {
            name
            for split_map in splits_data.values()
            if isinstance(split_map, dict)
            for name in split_map
        }
    )

    all_queries: list[str] = []
    for name in model_names:
        meta = (
            splits_data.get('full', {}).get(name)
            or splits_data.get('hard', {}).get(name)
            or {}
        )
        link = str(meta.get('link') or '').strip()
        hf_repo = _extract_hf_repo(link)
        if hf_repo:
            all_queries.append(hf_repo)
        all_queries.append(name)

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

    for model_name in model_names:
        try:
            full_row = splits_data.get('full', {}).get(model_name)
            hard_row = splits_data.get('hard', {}).get(model_name)
            meta = full_row if isinstance(full_row, dict) else (
                hard_row if isinstance(hard_row, dict) else {}
            )
            link = str(meta.get('link') or '').strip()
            hf_repo = _extract_hf_repo(link)

            candidates: list[str] = []
            if hf_repo:
                candidates.append(hf_repo)
            candidates.append(model_name)

            canonical_id: str | None = None
            reg_prov = {'model_registry_strategy': 'no_canonical'}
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

            if hf_repo:
                raw_owner = hf_repo.split('/', 1)[0]
                org_res = registry.org(raw_owner)
                developer = org_res.canonical_id or raw_owner
                availability = 'open_weights'
                deployment_type = 'unknown'
                if canonical_id:
                    model_id = canonical_id
                else:
                    aligned_owner = canonical_prefix_casing.get(
                        raw_owner.lower(), raw_owner
                    )
                    model_id = f'{aligned_owner}/{hf_repo.split("/", 1)[1]}'
            else:
                domain = urlparse(link).netloc.lower() if link else ''
                mapped = DOMAIN_TO_ORG.get(domain)
                if mapped:
                    raw_org, availability = mapped
                    org_res = registry.org(raw_org)
                    developer = org_res.canonical_id or raw_org
                    path_prefix = hf_namespace_of(developer) or developer
                    path_prefix = canonical_prefix_casing.get(
                        path_prefix.lower(), path_prefix
                    )
                    deployment_type = (
                        'externally_managed'
                        if availability == 'closed_weights'
                        else 'unknown'
                    )
                    model_id = canonical_id or f'{path_prefix}/{_slugify(model_name)}'
                elif canonical_id:
                    cpref = canonical_id.split('/', 1)[0]
                    org_res = registry.org(cpref)
                    developer = org_res.canonical_id or cpref
                    availability = 'unknown'
                    deployment_type = 'unknown'
                    model_id = canonical_id
                else:
                    developer = 'unattributed'
                    availability = 'unknown'
                    deployment_type = 'unknown'
                    model_id = f'unattributed/{_slugify(model_name)}'

            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )

            eval_results: list[EvaluationResult] = []
            for split in SPLITS:
                row = splits_data.get(split['key'], {}).get(model_name)
                if not isinstance(row, dict):
                    continue
                pass_at_1 = row.get('pass@1')
                if not isinstance(pass_at_1, dict):
                    continue
                row_date = row.get('date')
                eval_ts = (
                    str(row_date).strip()
                    if isinstance(row_date, str)
                    and re.fullmatch(r'\d{4}-\d{2}-\d{2}', row_date.strip())
                    else None
                )
                source_data = SourceDataHf(
                    dataset_name=split['dataset_name'],
                    source_type='hf_dataset',
                    hf_repo=split['hf_repo'],
                    samples_number=split['samples_number'],
                    additional_details={
                        'source_json': _raw_url(commit, split['file']),
                        'split': split['key'],
                    },
                )
                for mode in ('complete', 'instruct'):
                    raw_score = pass_at_1.get(mode)
                    if raw_score is None:
                        continue
                    score = require_finite_number(
                        raw_score, f'{split["key"]}.{mode}'
                    )
                    if not 0.0 <= score <= 100.0:
                        raise ValueError(
                            f'{split["key"]}.{mode} outside [0, 100]: {score}'
                        )
                    details: dict[str, str] = {
                        'split': split['key'],
                        'protocol': mode,
                    }
                    for opt_k in ('prompted', 'prefill', 'open-data'):
                        if row.get(opt_k) is not None:
                            details[opt_k.replace('-', '_')] = str(row[opt_k])
                    eval_results.append(
                        EvaluationResult(
                            evaluation_name=f'{split["base_eval"]}.{mode}',
                            source_data=source_data,
                            evaluation_timestamp=eval_ts,
                            metric_config=MetricConfig(
                                metric_id='pass-at-1',
                                metric_name='Pass@1',
                                metric_kind='pass_rate',
                                metric_unit='percent',
                                score_type='continuous',
                                min_score=0.0,
                                max_score=100.0,
                                lower_is_better=False,
                            ),
                            score_details=ScoreDetails(
                                score=score,
                                details=details,
                            ),
                        )
                    )

            if not eval_results:
                raise ValueError(
                    f'no valid pass@1 scores found for {model_name!r}'
                )

            model_details: dict[str, str] = {
                'deployment_type': deployment_type,
                'model_availability': availability,
                'source_model_name': model_name,
                **reg_prov,
            }
            if link:
                model_details['source_model_link'] = link
            if meta.get('size') is not None:
                model_details['parameters_billions'] = str(meta['size'])
            if meta.get('act_param') is not None:
                model_details['active_parameters_billions'] = str(
                    meta['act_param']
                )
            if meta.get('moe') is not None:
                model_details['is_moe'] = str(meta['moe']).lower()

            identity = hashlib.sha256(model_name.encode('utf-8')).hexdigest()[:16]
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=f'{COLLECTION}/{identity}',
                retrieved_timestamp=retrieved,
                source_metadata=SourceMetadata(
                    source_name='BigCodeBench Leaderboard',
                    source_type='documentation',
                    source_organization_name='BigCode Project',
                    evaluator_relationship='third_party',
                    additional_details={
                        'leaderboard_url': LEADERBOARD_URL,
                        'github_repo': f'https://github.com/{GITHUB_REPO}',
                        'github_commit': commit,
                    },
                ),
                eval_library=EvalLibrary(name='bigcodebench', version='unknown'),
                model_info=ModelInfo(
                    name=model_name,
                    id=model_id,
                    developer=developer,
                    additional_details=model_details,
                ),
                evaluation_results=eval_results,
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
                    source_ref=f'model {model_name}',
                    reason=str(exc),
                    source_record={
                        'model': model_name,
                        'full': splits_data.get('full', {}).get(model_name),
                        'hard': splits_data.get('hard', {}).get(model_name),
                    },
                )
            )

    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=len(model_names),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the BigCodeBench adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--commit', default=DEFAULT_COMMIT)
    parser.add_argument(
        '--snapshot-json',
        type=Path,
        help='Read a saved snapshot JSON offline instead of fetching GitHub.',
    )
    parser.add_argument(
        '--save-snapshot',
        type=Path,
        help='Write the fetched snapshot JSON to this path before converting.',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument('--no-registry-resolve', action='store_true')
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the pinned BigCodeBench commit SHA and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) BigCodeBench results, convert, and publish EEE logs."""
    if args.emit_source_version:
        print(f'{COLLECTION}:{args.commit}')
        return []

    output_dir = args.output_dir or Path('data') / COLLECTION
    if args.save_snapshot and args.save_snapshot.resolve().is_relative_to(
        output_dir.resolve()
    ):
        raise SystemExit(
            '--save-snapshot must point outside --output-dir so the '
            'validator cannot mistake raw snapshots for evaluation data'
        )

    if args.snapshot_json:
        snapshot = json.loads(args.snapshot_json.read_text(encoding='utf-8'))
    else:
        snapshot = fetch_snapshot(commit=args.commit)
        if args.save_snapshot:
            args.save_snapshot.parent.mkdir(parents=True, exist_ok=True)
            args.save_snapshot.write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2),
                encoding='utf-8',
            )

    result = convert_snapshot(
        snapshot,
        output_dir,
        str(time.time()),
        resolve=not args.no_registry_resolve,
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} models, '
        f'{len(paths)} records, {len(result.failures)} failures'
    )
    if result.failures:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(output_dir),
        )
        print(f'failure report: {report}')
        result.raise_if_incomplete()
    return paths


if __name__ == '__main__':
    run(parse_args())

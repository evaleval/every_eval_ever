"""Convert LiveCodeBench v5 & v6 code-generation leaderboards into EEE logs.

Reads the pinned-commit per-problem performance files published in
``LiveCodeBench/livecodebench.github.io`` (``build/v5.json`` for release v5,
880 problems; ``build/performances_generation.json`` for release v6, 1,055
problems) and aggregates overall, Easy, Medium, and Hard Pass@1 scores using
the exact unweighted mean formula from ``src/leaderboardLib.tsx``.

Usage:
    uv run python -m every_eval_ever.adapters.livecodebench.adapter \
        --output-dir /tmp/eee-livecodebench/data/livecodebench
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    GenerationConfig,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataHf,
    SourceMetadata,
    Uncertainty,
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

COLLECTION = 'livecodebench'
GITHUB_REPO = 'LiveCodeBench/livecodebench.github.io'
DEFAULT_COMMIT = 'f186ab5041d6b768733b8ae8145151c867942134'
LEADERBOARD_URL = 'https://livecodebench.github.io/'
HF_DATASET = 'livecodebench/code_generation_lite'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-livecodebench-adapter'

RELEASES: tuple[dict[str, str], ...] = (
    {
        'version': 'v5',
        'file': 'build/v5.json',
        'base_eval': 'livecodebench-v5',
        'dataset_name': 'LiveCodeBench v5',
        'hf_split': 'release_v5',
    },
    {
        'version': 'v6',
        'file': 'build/performances_generation.json',
        'base_eval': 'livecodebench-v6',
        'dataset_name': 'LiveCodeBench v6',
        'hf_split': 'release_v6',
    },
)

DOMAIN_TO_ORG: dict[str, tuple[str, str]] = {
    'openai.com': ('openai', 'closed_weights'),
    'platform.openai.com': ('openai', 'closed_weights'),
    'anthropic.com': ('anthropic', 'closed_weights'),
    'www.anthropic.com': ('anthropic', 'closed_weights'),
    'blog.google': ('google', 'closed_weights'),
    'developers.googleblog.com': ('google', 'closed_weights'),
    'ai.google.dev': ('google', 'closed_weights'),
    'deepmind.google': ('google', 'closed_weights'),
    'mistral.ai': ('mistralai', 'closed_weights'),
    'api-docs.deepseek.com': ('deepseek', 'unknown'),
    'www.deepseek.com': ('deepseek', 'unknown'),
    'x.com': ('xai', 'closed_weights'),
    'x.ai': ('xai', 'closed_weights'),
    'kimi.moonshot.cn': ('moonshotai', 'closed_weights'),
    'azerogpt.soundai.com': ('soundai', 'closed_weights'),
    'www.wenxiaobai.com': ('metastone', 'unknown'),
}

# Remote API platforms declared directly by LiveCodeBench's `model_style` field.
STYLE_TO_PLATFORM: dict[str, str] = {
    'OpenAIChat': 'openai',
    'OpenAIReason': 'openai',
    'OpenAIReasonPreview': 'openai',
    'Claude3': 'anthropic',
    'Claude3Thinking': 'anthropic',
    'Gemini': 'google',
    'GeminiThinking': 'google',
    'DeepSeekAPI': 'deepseek',
    'MistralWeb': 'mistral',
    'TogetherAI': 'together',
    'Grok': 'xai',
}

_HF_URL_RE = re.compile(
    r'^https?://huggingface\.co/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)(?:/.*)?$'
)
_VARIANT_RE = re.compile(r'\s*\(([^()]+)\)\s*$')
_NON_SLUG_RE = re.compile(r'[^a-z0-9._-]+')


def _slugify(value: str) -> str:
    return _NON_SLUG_RE.sub('-', value.strip().lower()).strip('-') or 'unknown'


def _raw_url(commit: str, rel_path: str) -> str:
    return f'https://raw.githubusercontent.com/{GITHUB_REPO}/{commit}/{rel_path}'


def _clean_url(raw: str) -> str:
    url = raw.strip()
    if url.startswith('htthttps://'):
        return 'https://' + url[len('htthttps://'):]
    return url


def _split_variant(raw_name: str) -> tuple[str, str | None]:
    m = _VARIANT_RE.search(raw_name)
    if m:
        return raw_name[: m.start()].strip() or raw_name, m.group(1).strip() or None
    return raw_name, None


def fetch_snapshot(*, commit: str = DEFAULT_COMMIT) -> dict[str, Any]:
    """Fetch pinned LiveCodeBench v5 and v6 JSON bundles from GitHub."""
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT
    releases: dict[str, Any] = {}
    for rel in RELEASES:
        url = _raw_url(commit, rel['file'])
        resp = session.get(url, timeout=60)
        resp.raise_for_status()
        raw_capture.record(
            url=url,
            content=resp.content,
            content_type='application/json',
            label=f'{COLLECTION}_{rel["version"]}_{commit[:12]}',
        )
        payload = resp.json()
        if not isinstance(payload, dict) or 'performances' not in payload:
            raise ValueError(f'unexpected JSON shape in {rel["file"]}')
        releases[rel['version']] = payload
    return {'commit': commit, 'releases': releases}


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


def _aggregate_release(
    payload: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, list[float]]]]:
    """Aggregate per-problem pass@1 scores by model and difficulty bucket."""
    models_meta: dict[str, dict[str, Any]] = {}
    for m in payload.get('models') or []:
        if isinstance(m, dict) and m.get('model_repr'):
            models_meta[str(m['model_repr']).strip()] = m

    buckets: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for perf in payload.get('performances') or []:
        if not isinstance(perf, dict):
            continue
        mname = str(perf.get('model') or '').strip()
        if not mname:
            continue
        score = require_finite_number(perf.get('pass@1'), 'pass@1')
        if not 0.0 <= score <= 100.0:
            raise ValueError(f'pass@1 outside [0, 100] for {mname}: {score}')
        diff = str(perf.get('difficulty') or '').strip().lower()
        buckets[mname]['overall'].append(score)
        if diff in ('easy', 'medium', 'hard'):
            buckets[mname][diff].append(score)
    return models_meta, buckets


def convert_snapshot(
    snapshot: dict[str, Any],
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert LiveCodeBench v5 & v6 snapshots into EEE aggregate logs."""
    registry = Registry(enabled=resolve)
    commit = str(snapshot.get('commit') or DEFAULT_COMMIT)
    releases_data: dict[str, Any] = dict(snapshot.get('releases') or {})

    # Aggregate each release and merge model metadata (preferring HF links when present).
    per_release: dict[str, tuple[dict[str, dict[str, Any]], dict[str, dict[str, list[float]]]]] = {}
    merged_meta: dict[str, dict[str, Any]] = {}
    for rel in RELEASES:
        ver = rel['version']
        if ver not in releases_data:
            continue
        m_meta, buckets = _aggregate_release(releases_data[ver])
        per_release[ver] = (m_meta, buckets)
        for mname, info in m_meta.items():
            existing = merged_meta.get(mname)
            if existing is None or (
                'huggingface.co/' not in str(existing.get('link') or '')
                and 'huggingface.co/' in str(info.get('link') or '')
            ):
                merged_meta[mname] = info

    all_model_names = sorted(
        {mname for _, buckets in per_release.values() for mname in buckets}
    )

    all_queries: list[str] = []
    for mname in all_model_names:
        info = merged_meta.get(mname, {})
        link = _clean_url(str(info.get('link') or ''))
        hf_m = _HF_URL_RE.match(link)
        if hf_m:
            all_queries.append(hf_m.group(1))
        base_name, _ = _split_variant(mname)
        all_queries.append(base_name)
        all_queries.append(mname)
        if info.get('model_name'):
            all_queries.append(str(info['model_name']).strip())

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

    for mname in all_model_names:
        try:
            info = merged_meta.get(mname, {})
            link = _clean_url(str(info.get('link') or ''))
            hf_m = _HF_URL_RE.match(link)
            hf_repo = hf_m.group(1) if hf_m else None
            base_name, variant = _split_variant(mname)

            candidates: list[str] = []
            if hf_repo:
                candidates.append(hf_repo)
            candidates.extend([base_name, mname])
            if info.get('model_name'):
                candidates.append(str(info['model_name']).strip())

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
            elif canonical_id:
                cpref = canonical_id.split('/', 1)[0]
                org_res = registry.org(cpref)
                developer = org_res.canonical_id or cpref
                domain = urlparse(link).netloc.lower() if link else ''
                availability = DOMAIN_TO_ORG.get(domain, ('', 'unknown'))[1]
                deployment_type = (
                    'externally_managed'
                    if availability == 'closed_weights'
                    else 'unknown'
                )
                model_id = canonical_id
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
                    model_id = f'{path_prefix}/{_slugify(base_name)}'
                else:
                    developer = 'unattributed'
                    availability = 'unknown'
                    deployment_type = 'unknown'
                    model_id = f'unattributed/{_slugify(base_name)}'

            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )

            model_style = str(info.get('model_style') or '').strip()
            inference_platform = STYLE_TO_PLATFORM.get(model_style)
            if inference_platform is not None:
                deployment_type = 'externally_managed'

            eval_results: list[EvaluationResult] = []
            gen_config = (
                GenerationConfig(additional_details={'source_variant': variant})
                if variant
                else None
            )
            for rel in RELEASES:
                ver = rel['version']
                if ver not in per_release:
                    continue
                _, buckets = per_release[ver]
                model_buckets = buckets.get(mname)
                if not model_buckets:
                    continue
                for diff_key in ('overall', 'easy', 'medium', 'hard'):
                    scores = model_buckets.get(diff_key)
                    if not scores:
                        continue
                    mean_score = round(sum(scores) / len(scores), 4)
                    ev_name = (
                        rel['base_eval']
                        if diff_key == 'overall'
                        else f'{rel["base_eval"]}.{diff_key}'
                    )
                    eval_results.append(
                        EvaluationResult(
                            evaluation_name=ev_name,
                            source_data=SourceDataHf(
                                dataset_name=rel['dataset_name'],
                                source_type='hf_dataset',
                                hf_repo=HF_DATASET,
                                hf_split=rel['hf_split'],
                                samples_number=len(scores),
                                additional_details={
                                    'release_version': ver,
                                    'difficulty': diff_key,
                                    'source_json': _raw_url(commit, rel['file']),
                                },
                            ),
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
                                score=mean_score,
                                uncertainty=Uncertainty(num_samples=len(scores)),
                                details={
                                    'release_version': ver,
                                    'difficulty': diff_key,
                                    'aggregation': 'unweighted_mean_over_problems',
                                },
                            ),
                            generation_config=gen_config,
                        )
                    )

            if not eval_results:
                raise ValueError(f'no scores aggregated for {mname!r}')

            model_details: dict[str, str] = {
                'deployment_type': deployment_type,
                'model_availability': availability,
                'source_model_repr': mname,
                **reg_prov,
            }
            if link:
                model_details['source_model_link'] = link
            if isinstance(info.get('release_date'), (int, float)):
                rel_dt = datetime.datetime.fromtimestamp(
                    float(info['release_date']) / 1000.0,
                    datetime.timezone.utc,
                ).strftime('%Y-%m-%d')
                model_details['model_release_date'] = rel_dt
            if info.get('model_style'):
                model_details['livecodebench_style'] = str(info['model_style'])

            identity = hashlib.sha256(mname.encode('utf-8')).hexdigest()[:16]
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=f'{COLLECTION}/{identity}',
                retrieved_timestamp=retrieved,
                source_metadata=SourceMetadata(
                    source_name='LiveCodeBench Code Generation Leaderboard',
                    source_type='documentation',
                    source_organization_name='LiveCodeBench',
                    evaluator_relationship='third_party',
                    additional_details={
                        'leaderboard_url': LEADERBOARD_URL,
                        'github_repo': f'https://github.com/{GITHUB_REPO}',
                        'github_commit': commit,
                    },
                ),
                eval_library=EvalLibrary(name='livecodebench', version=commit[:12]),
                model_info=ModelInfo(
                    name=mname,
                    id=model_id,
                    developer=developer,
                    inference_platform=inference_platform,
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
                    source_ref=f'model {mname}',
                    reason=str(exc),
                    source_record={'model': mname},
                )
            )

    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=len(all_model_names),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the LiveCodeBench adapter."""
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
        help='Print the pinned LiveCodeBench commit SHA and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) LiveCodeBench v5 & v6 data, convert, and write EEE logs."""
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

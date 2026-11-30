"""Convert CursorBench (cursor.com/cursorbench) leaderboard results into EEE logs.

Cursor evaluates frontier coding agents on ambiguous, multi-file tasks drawn
from real Cursor sessions across reasoning-effort tiers. The page serves a
structured JS data chunk containing per-(model, effort) scores, average cost,
output tokens, and steps per task.

Usage:
    uv run python -m every_eval_ever.adapters.cursorbench.adapter \
        --output-dir /tmp/eee-cursorbench/data/cursorbench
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
    GenerationArgs,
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

COLLECTION = 'cursorbench'
PAGE_URL = 'https://cursor.com/cursorbench'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-cursorbench-adapter'

# Family keys used in CursorBench's dataset chunk mapped to
# (canonical_org, family_display_prefix, model_availability).
# Open/mixed families stay 'unknown' so future additions are never mislabeled.
FAMILY_TO_ORG: dict[str, tuple[str, str, str]] = {
    'fable': ('anthropic', 'Claude Fable', 'closed_weights'),
    'opus': ('anthropic', 'Claude Opus', 'closed_weights'),
    'sonnet': ('anthropic', 'Claude Sonnet', 'closed_weights'),
    'haiku': ('anthropic', 'Claude Haiku', 'closed_weights'),
    'claude': ('anthropic', 'Claude', 'closed_weights'),
    'gpt': ('openai', 'GPT', 'closed_weights'),
    'openai': ('openai', 'GPT', 'closed_weights'),
    'gemini': ('google', 'Gemini', 'closed_weights'),
    'grok': ('xai', 'Grok', 'closed_weights'),
    'muse': ('meta', 'Muse', 'closed_weights'),
    'composer': ('cursor', 'Composer', 'closed_weights'),
    'deepseek': ('deepseek', 'DeepSeek', 'unknown'),
    'qwen': ('alibaba', 'Qwen', 'unknown'),
}

_CHUNK_PATH_RE = re.compile(
    r'/marketing-static/_next/static/immutable/chunks/[A-Za-z0-9_-]+\.js'
)
_VERSION_RE = re.compile(r'CursorBench\s+(\d+(?:\.\d+)+)')
_NON_SLUG_RE = re.compile(r'[^a-z0-9._-]+')


def _slugify(value: str) -> str:
    return _NON_SLUG_RE.sub('-', value.strip().lower()).strip('-') or 'unknown'


def _js_array_to_json(js_literal: str) -> Any:
    """Parse a minified JS array of plain objects/numbers/strings/booleans."""
    # Replace minified booleans (!0 / !1), leading-dot floats (.69 -> 0.69),
    # and unquoted identifier keys ({effort: -> {"effort":).
    text = re.sub(r'(?<=[:,\[\s])!0\b', 'true', js_literal)
    text = re.sub(r'(?<=[:,\[\s])!1\b', 'false', text)
    text = re.sub(r'(?<=[:,\[\s])\.(\d+)', r'0.\1', text)
    text = re.sub(
        r'([{\[,]\s*)([A-Za-z_$][A-Za-z0-9_$]*)\s*:',
        r'\1"\2":',
        text,
    )
    return json.loads(text)


def extract_families_from_chunk(chunk_js: str) -> list[dict[str, Any]]:
    """Extract the model-families array containing ``runs:[...]`` from a chunk."""
    match = re.search(
        r'let\s+[A-Za-z_$][A-Za-z0-9_$]*\s*=\s*(\[\s*\{key:"[^"]+",name:"[^"]+",(?:[^{]*?)children:\[)',
        chunk_js,
    )
    if not match:
        raise ValueError('could not locate CursorBench model-families array in JS chunk')
    start = match.start(1)
    depth = 0
    in_str: str | None = None
    escaped = False
    end = -1
    for idx in range(start, len(chunk_js)):
        ch = chunk_js[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == '[':
                depth += 1
            elif ch == ']':
                depth -= 1
                if depth == 0:
                    end = idx + 1
                    break
    if end == -1:
        raise ValueError('unterminated CursorBench model-families array in JS chunk')
    parsed = _js_array_to_json(chunk_js[start:end])
    if not isinstance(parsed, list) or not parsed:
        raise ValueError('parsed CursorBench families array is empty')
    return parsed


def extract_version_from_html(html: str) -> str:
    """Extract the current CursorBench benchmark version string (e.g. '4.1')."""
    # Prefer the heading or first prominent CursorBench X.Y mention.
    match = _VERSION_RE.search(html)
    if not match:
        raise ValueError('could not detect CursorBench version on page')
    return match.group(1)


def fetch_snapshot(*, capture: bool = True) -> dict[str, Any]:
    """Fetch cursor.com/cursorbench HTML and locate its immutable data JS chunk."""
    session = requests.Session()
    session.headers['User-Agent'] = 'Mozilla/5.0 (compatible; every-eval-ever)'
    page_resp = session.get(PAGE_URL, timeout=30)
    page_resp.raise_for_status()
    if capture:
        raw_capture.record(
            url=PAGE_URL,
            content=page_resp.content,
            content_type='text/html',
            label=f'{COLLECTION}_page',
        )
    version = extract_version_from_html(page_resp.text)
    chunk_paths = sorted(set(_CHUNK_PATH_RE.findall(page_resp.text)))
    for chunk_path in chunk_paths:
        chunk_url = f'https://cursor.com{chunk_path}'
        resp = session.get(chunk_url, timeout=30)
        resp.raise_for_status()
        if 'avgCost:' in resp.text and 'runs:[' in resp.text:
            if capture:
                raw_capture.record(
                    url=chunk_url,
                    content=resp.content,
                    content_type='application/javascript',
                    label=f'{COLLECTION}_chunk',
                )
            families = extract_families_from_chunk(resp.text)
            return {
                'page_url': PAGE_URL,
                'chunk_url': chunk_url,
                'benchmark_version': version,
                'families': families,
            }
    raise ValueError('no Next.js chunk on cursor.com/cursorbench contained runs data')


def source_version(snapshot: dict[str, Any]) -> str:
    """Return a deterministic digest of CursorBench's published runs."""
    version = str(snapshot.get('benchmark_version') or '')
    entries: list[tuple[str, str, Any]] = []
    for fam in snapshot.get('families') or []:
        for child in fam.get('children') or []:
            ckey = str(child.get('key') or '')
            for run in child.get('runs') or []:
                entries.append((ckey, str(run.get('effort') or ''), run.get('score')))
    entries.sort()
    payload = json.dumps(
        {'version': version, 'entries': entries}, separators=(',', ':')
    )
    digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]
    return f'{COLLECTION}:{version}:{digest}'


def _batch_resolve_models_exact(
    queries: list[str],
    *,
    enabled: bool,
) -> dict[str, tuple[str | None, dict[str, str]]]:
    unique = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
    if not enabled:
        return {
            q: (None, {'model_registry_strategy': 'registry_disabled'})
            for q in unique
        }
    results: dict[str, tuple[str | None, dict[str, str]]] = {}
    try:
        resp = requests.post(
            REGISTRY_BATCH_RESOLVE_URL,
            json=[
                {'raw_value': q, 'entity_type': 'model', 'mode': 'exact'}
                for q in unique
            ],
            headers={'User-Agent': USER_AGENT},
            timeout=20,
        )
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list) or len(items) != len(unique):
            raise ValueError('unexpected batch resolve response shape')
        for query, data in zip(unique, items):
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
        for query in unique:
            results[query] = (
                None,
                {'model_registry_strategy': 'registry_unavailable'},
            )
    return results


def _candidate_names(family_key: str, label: str, prefix: str) -> list[str]:
    base_label = label.strip()
    cands = [base_label]
    if family_key in ('fable', 'opus', 'sonnet', 'haiku') and not base_label.lower().startswith('claude'):
        cands.append(f'Claude {base_label}')
        cands.append(f'{prefix}/claude-{_slugify(base_label)}')
    cands.append(f'{prefix}/{_slugify(base_label)}')
    return list(dict.fromkeys(cands))


def convert_snapshot(
    snapshot: dict[str, Any],
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert a CursorBench snapshot into EEE aggregate EvaluationLogs."""
    registry = Registry(enabled=resolve)
    version = str(snapshot.get('benchmark_version') or '').strip()
    if not version:
        raise ValueError('snapshot missing benchmark_version')
    families = list(snapshot.get('families') or [])
    eval_name = f'cursorbench-{version}'

    # Flatten (family, child, run) tuples and prepare registry queries.
    flat_runs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    all_queries: list[str] = []
    for fam in families:
        fam_key = str(fam.get('key') or '').strip().lower()
        org_slug = FAMILY_TO_ORG.get(fam_key, (None, '', 'unknown'))[0]
        org_res = registry.org(org_slug) if org_slug else None
        dev = (org_res.canonical_id if org_res and org_res.canonical_id else org_slug) or ''
        pref = (hf_namespace_of(dev) or dev) if dev else ''
        for child in fam.get('children') or []:
            label = str(child.get('label') or '').strip()
            if pref and label:
                all_queries.extend(_candidate_names(fam_key, label, pref))
            for run in child.get('runs') or []:
                flat_runs.append((fam, child, run))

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
    seen_ids: set[str] = set()

    for idx, (fam, child, run) in enumerate(flat_runs, 1):
        source_ref = f'run {idx}'
        try:
            fam_key = str(fam.get('key') or '').strip().lower()
            child_key = str(child.get('key') or '').strip()
            label = str(child.get('label') or '').strip()
            if not child_key or not label:
                raise ValueError('missing child key or label')

            effort = str(run.get('effort') or '').strip() or 'default'
            run_key = f'{version}/{child_key}/{effort}'
            if run_key in seen_ids:
                raise ValueError(f'duplicate CursorBench run {run_key!r}')
            seen_ids.add(run_key)

            score = require_finite_number(run.get('score'), 'score')
            if not 0.0 <= score <= 100.0:
                raise ValueError(f'score outside [0, 100]: {score}')

            org_info = FAMILY_TO_ORG.get(fam_key)
            if org_info is None:
                raise ValueError(f'unmapped CursorBench model family {fam_key!r}')
            raw_org, _, availability = org_info
            org_res = registry.org(raw_org)
            developer = org_res.canonical_id or raw_org
            path_prefix = hf_namespace_of(developer) or developer
            path_prefix = canonical_prefix_casing.get(
                path_prefix.lower(), path_prefix
            )

            canonical_id: str | None = None
            reg_prov = {'model_registry_strategy': 'no_canonical'}
            for cand in _candidate_names(fam_key, label, path_prefix):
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

            if canonical_id:
                model_id = canonical_id
            else:
                if fam_key in ('fable', 'opus', 'sonnet', 'haiku') and not label.lower().startswith('claude'):
                    leaf = f'claude-{_slugify(label)}'
                else:
                    leaf = _slugify(label)
                model_id = f'{path_prefix}/{leaf}'

            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )

            score_details_extra: dict[str, str] = {
                'effort': effort,
                'source_model_key': child_key,
            }
            if run.get('avgCost') is not None:
                score_details_extra['avg_cost_usd_per_task'] = str(run['avgCost'])
            if run.get('outputTokens') is not None:
                score_details_extra['avg_output_tokens_per_task'] = str(
                    run['outputTokens']
                )
            if run.get('avgSteps') is not None:
                score_details_extra['avg_steps_per_task'] = str(run['avgSteps'])
            if run.get('isDefaultEffort') is True:
                score_details_extra['is_default_effort'] = 'true'

            # Omit volatile Next.js chunk_url from records (raw_capture keeps the
            # exact chunk bytes) so CSS/site rebuilds do not churn fingerprints.
            source_data = SourceDataUrl(
                dataset_name=f'CursorBench {version}',
                source_type='url',
                url=[PAGE_URL],
                additional_details={
                    'benchmark_version': version,
                },
            )
            eval_result = EvaluationResult(
                evaluation_name=eval_name,
                source_data=source_data,
                metric_config=MetricConfig(
                    metric_id='cursorbench.score',
                    metric_name='CursorBench Score',
                    metric_kind='score',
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
                generation_config=GenerationConfig(
                    generation_args=GenerationArgs(reasoning=(effort != 'none')),
                    additional_details={
                        'reasoning_effort': effort,
                        'cursorbench_model_key': child_key,
                    },
                ),
            )

            identity = hashlib.sha256(run_key.encode('utf-8')).hexdigest()[:16]
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=f'{COLLECTION}/{version}/{child_key}/{effort}/{identity}',
                retrieved_timestamp=retrieved,
                source_metadata=SourceMetadata(
                    source_name=f'CursorBench {version}',
                    source_type='documentation',
                    source_organization_name='Cursor (Anysphere)',
                    evaluator_relationship=(
                        'first_party' if developer == 'cursor' else 'third_party'
                    ),
                    additional_details={
                        'leaderboard_url': PAGE_URL,
                        'benchmark_version': version,
                    },
                ),
                eval_library=EvalLibrary(name='cursorbench', version=version),
                model_info=ModelInfo(
                    name=f'{label} ({effort})' if effort != 'default' else label,
                    id=model_id,
                    developer=developer,
                    additional_details={
                        'deployment_type': 'externally_managed',
                        'model_availability': availability,
                        'cursorbench_family': fam_key,
                        'cursorbench_model_key': child_key,
                        'reasoning_effort': effort,
                        **reg_prov,
                    },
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
                    source_record={'family': fam.get('key'), 'child': child.get('key'), 'run': run},
                )
            )

    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=len(flat_runs),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the CursorBench adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument(
        '--snapshot-json',
        type=Path,
        help='Read a saved snapshot JSON offline instead of fetching cursor.com.',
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
        help='Print a digest of current CursorBench published runs and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) CursorBench data, convert, and write EEE logs."""
    if args.emit_source_version:
        snapshot = (
            json.loads(args.snapshot_json.read_text(encoding='utf-8'))
            if args.snapshot_json
            else fetch_snapshot(capture=False)
        )
        print(source_version(snapshot))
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
        snapshot = fetch_snapshot()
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
        f'{result.source_name}: {result.total_records} runs, '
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

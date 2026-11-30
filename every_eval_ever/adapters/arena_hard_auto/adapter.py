"""Convert Arena-Hard-Auto v0.1 & v2.0 leaderboards into Every Eval Ever logs.

Reads pinned-commit official leaderboards and judge configurations from
``lmarena/arena-hard-auto``:
- ``leaderboard/arena_hard_leaderboard_20240731.csv`` (v0.1, 60 models, GPT-4 judge)
- ``README.md`` v2.0 tables (Hard Prompt w/ Gemini-2.5 judge, Hard Prompt w/
  GPT-4.1 judge, and Creative Writing w/ GPT-4.1 + Gemini-2.5 ensemble judge).

Usage:
    uv run python -m every_eval_ever.adapters.arena_hard_auto.adapter \
        --output-dir /tmp/eee-arena-hard-auto/data/arena-hard-auto
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import time
from pathlib import Path
from typing import Any

import requests
import yaml

from every_eval_ever.eval_types import (
    ConfidenceInterval,
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    JudgeConfig,
    LlmScoring,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataUrl,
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

COLLECTION = 'arena-hard-auto'
GITHUB_REPO = 'lmarena/arena-hard-auto'
DEFAULT_COMMIT = '48e797c1eea94d4307f4fe2af00cc2e21cbfd10f'
V01_CSV_PATH = 'leaderboard/arena_hard_leaderboard_20240731.csv'
V01_CFG_PATH = 'config/arena-hard-v0.1.yaml'
V20_CFG_PATH = 'config/arena-hard-v2.0.yaml'
README_PATH = 'README.md'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-arena-hard-auto-adapter'

V20_TABLES: tuple[dict[str, Any], ...] = (
    {
        'key': 'v2_hard_gemini',
        'heading_marker': 'Hard Prompt, Style Control, and Gemini-2.5 as Judge',
        'evaluation_name': 'arena-hard-v2.hard_prompt.gemini-2.5',
        'dataset_name': 'Arena-Hard-v2.0 Hard Prompt',
        'samples_number': 500,
        'baseline_model': 'o3-mini-2025-01-31',
        'style_control': True,
        'judges': [('google/gemini-2.5-pro', 'google', 'Gemini 2.5 Pro')],
    },
    {
        'key': 'v2_hard_gpt41',
        'heading_marker': 'Hard Prompt, Style Control, and GPT-4.1 as Judge',
        'evaluation_name': 'arena-hard-v2.hard_prompt.gpt-4.1',
        'dataset_name': 'Arena-Hard-v2.0 Hard Prompt',
        'samples_number': 500,
        'baseline_model': 'o3-mini-2025-01-31',
        'style_control': True,
        'judges': [('openai/gpt-4.1', 'openai', 'GPT-4.1')],
    },
    {
        'key': 'v2_creative_ensemble',
        'heading_marker': 'Creative Writing, Ensemble GPT-4.1 and Gemini 2.5 as Judges',
        'evaluation_name': 'arena-hard-v2.creative_writing.ensemble',
        'dataset_name': 'Arena-Hard-v2.0 Creative Writing',
        'samples_number': 250,
        'baseline_model': 'gemini-2.0-flash-001',
        'style_control': True,
        'judges': [
            ('openai/gpt-4.1', 'openai', 'GPT-4.1'),
            ('google/gemini-2.5-pro', 'google', 'Gemini 2.5 Pro'),
        ],
    },
)

# Longest-first prefix fallback for bare model names when registry exact match misses.
MODEL_PREFIX_TO_ORG: tuple[tuple[str, str], ...] = (
    ('gpt-', 'openai'),
    ('chatgpt-', 'openai'),
    ('o1-', 'openai'),
    ('o3-', 'openai'),
    ('o4-', 'openai'),
    ('claude-', 'anthropic'),
    ('gemini-', 'google'),
    ('gemma-', 'google'),
    ('deepseek-', 'deepseek'),
    ('qwen', 'alibaba'),
    ('qwq', 'alibaba'),
    ('llama', 'meta'),
    ('meta-llama', 'meta'),
    ('mistral', 'mistralai'),
    ('mixtral', 'mistralai'),
    ('command-r', 'cohere'),
    ('yi-', '01-ai'),
    ('glm-', 'zai'),
    ('dbrx', 'databricks'),
    ('nemotron', 'nvidia'),
    ('phi-', 'microsoft'),
    ('reka-', 'reka'),
    ('jamba', 'ai21'),
    ('snowflake-arctic', 'snowflake'),
    ('athene-', 'nexusflow'),
    ('starling-', 'berkeley-nest'),
    ('tulu-', 'allenai'),
    ('olmo', 'allenai'),
    ('vicuna', 'lmsys'),
    ('wizardlm', 'microsoft'),
    ('yi-', '01-ai'),
    ('internlm', 'internlm'),
    ('s1.1-', 'simplescaling'),
    ('openthinker', 'open-thoughts'),
    ('grok', 'xai'),
)

_CONSOLE_ROW_RE = re.compile(
    r'^\s*\d+\s+(?P<model>\S+)\s+(?P<score>\d+(?:\.\d+)?)\s+(?P<ci>\([^)]*\)?)\s*$'
)
_CI_DELTA_RE = re.compile(
    r'\(\s*-(?P<lo>\d+(?:\.\d+)?)\s*/\s*\+(?P<hi>\d+(?:\.\d+)?)\s*\)'
)
_NON_SLUG_RE = re.compile(r'[^a-z0-9._-]+')


def _slugify(value: str) -> str:
    return _NON_SLUG_RE.sub('-', value.strip().lower()).strip('-') or 'unknown'


def _raw_url(commit: str, rel_path: str) -> str:
    return f'https://raw.githubusercontent.com/{GITHUB_REPO}/{commit}/{rel_path}'


def _blob_url(commit: str, rel_path: str) -> str:
    return f'https://github.com/{GITHUB_REPO}/blob/{commit}/{rel_path}'


def _fetch_text(
    session: requests.Session,
    commit: str,
    rel_path: str,
    content_type: str,
    label: str,
) -> str:
    url = _raw_url(commit, rel_path)
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    raw_capture.record(
        url=url,
        content=resp.content,
        content_type=content_type,
        label=label,
    )
    return resp.text


def fetch_snapshot(*, commit: str = DEFAULT_COMMIT) -> dict[str, Any]:
    """Fetch pinned v0.1 CSV, README v2.0 tables, and judge YAML configs."""
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT
    v01_csv = _fetch_text(
        session, commit, V01_CSV_PATH, 'text/csv', f'{COLLECTION}_v01_csv'
    )
    readme = _fetch_text(
        session, commit, README_PATH, 'text/markdown', f'{COLLECTION}_readme'
    )
    v01_cfg = yaml.safe_load(
        _fetch_text(
            session, commit, V01_CFG_PATH, 'application/yaml', f'{COLLECTION}_v01_cfg'
        )
    )
    v20_cfg = yaml.safe_load(
        _fetch_text(
            session, commit, V20_CFG_PATH, 'application/yaml', f'{COLLECTION}_v20_cfg'
        )
    )
    return {
        'commit': commit,
        'v01_csv': v01_csv,
        'readme': readme,
        'v01_prompt_template': str(v01_cfg.get('prompt_template') or ''),
        'v20_prompt_template': str(v20_cfg.get('prompt_template') or ''),
    }


def parse_v20_console_table(readme: str, heading_marker: str) -> list[dict[str, str]]:
    """Extract rows from a fenced ``console`` block following ``heading_marker``."""
    idx = readme.find(heading_marker)
    if idx == -1:
        raise ValueError(f'heading marker not found in README: {heading_marker!r}')
    fence_start = readme.find('```console', idx)
    if fence_start == -1:
        raise ValueError(f'no ```console block after {heading_marker!r}')
    block_start = readme.index('\n', fence_start) + 1
    fence_end = readme.find('```', block_start)
    if fence_end == -1:
        raise ValueError(f'unterminated ```console block after {heading_marker!r}')
    block = readme[block_start:fence_end]
    rows: list[dict[str, str]] = []
    for line in block.splitlines():
        m = _CONSOLE_ROW_RE.match(line)
        if m:
            rows.append({
                'model': m.group('model').strip(),
                'score': m.group('score').strip(),
                'ci': m.group('ci').strip(),
            })
    if not rows:
        raise ValueError(f'no model rows parsed for {heading_marker!r}')
    return rows


def _make_llm_scoring(
    judges: list[tuple[str, str, str]],
    prompt_template: str,
    *,
    extra: dict[str, str] | None = None,
) -> LlmScoring:
    judge_objs = [
        JudgeConfig(
            model_info=ModelInfo(
                name=display,
                id=jid,
                developer=dev,
                additional_details={
                    'deployment_type': 'externally_managed',
                    'model_availability': 'closed_weights',
                },
            )
        )
        for jid, dev, display in judges
    ]
    return LlmScoring(
        judges=judge_objs,
        input_prompt=prompt_template,
        aggregation_method='average' if len(judge_objs) > 1 else None,
        additional_details=extra,
    )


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


def _fallback_org(raw_model: str) -> str:
    low = raw_model.lower()
    for prefix, org in MODEL_PREFIX_TO_ORG:
        if low.startswith(prefix):
            return org
    return 'unattributed'


def convert_snapshot(
    snapshot: dict[str, Any],
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert Arena-Hard-Auto v0.1 and v2.0 tables into EEE logs."""
    registry = Registry(enabled=resolve)
    commit = str(snapshot.get('commit') or DEFAULT_COMMIT)
    v01_prompt = str(snapshot.get('v01_prompt_template') or '').strip()
    v20_prompt = str(snapshot.get('v20_prompt_template') or '').strip()
    if not v01_prompt or not v20_prompt:
        raise ValueError('snapshot missing judge prompt_template(s)')

    # Collect per-model EvaluationResults across all four tables.
    grouped: dict[str, list[tuple[str, EvaluationResult]]] = {}
    failures: list[SourceRecordFailure] = []
    total_rows = 0

    # 1. v0.1 CSV
    v01_llm = _make_llm_scoring(
        [('openai/gpt-4-1106-preview', 'openai', 'GPT-4 Turbo (1106)')],
        v01_prompt,
        extra={'baseline_model': 'gpt-4-0314', 'version': 'v0.1'},
    )
    v01_source = SourceDataUrl(
        dataset_name='Arena-Hard-v0.1',
        source_type='url',
        url=[
            _blob_url(commit, 'data/arena-hard-v0.1/question.jsonl'),
            _blob_url(commit, V01_CSV_PATH),
        ],
        additional_details={'samples_number': '500', 'github_commit': commit},
    )
    for idx, row in enumerate(
        csv.DictReader(io.StringIO(snapshot.get('v01_csv') or '')), 1
    ):
        total_rows += 1
        try:
            model = (row.get('model') or '').strip()
            if not model:
                raise ValueError('empty model name')
            score = require_finite_number(float(row['score']), 'score')
            if not 0.0 <= score <= 100.0:
                raise ValueError(f'score outside [0, 100]: {score}')
            lo = (
                require_finite_number(float(row['rating_q025']), 'rating_q025')
                if row.get('rating_q025')
                else None
            )
            hi = (
                require_finite_number(float(row['rating_q975']), 'rating_q975')
                if row.get('rating_q975')
                else None
            )
            ci = (
                ConfidenceInterval(
                    lower=lo,
                    upper=hi,
                    confidence_level=0.95,
                    method='bootstrap',
                )
                if lo is not None and hi is not None
                else None
            )
            details: dict[str, str] = {'baseline_model': 'gpt-4-0314'}
            if row.get('avg_tokens'):
                details['avg_tokens'] = str(row['avg_tokens'])
            if row.get('CI'):
                details['source_ci_text'] = str(row['CI'])
            eval_ts = (row.get('date') or '').strip() or None
            ev = EvaluationResult(
                evaluation_name='arena-hard-v0.1',
                source_data=v01_source,
                evaluation_timestamp=eval_ts,
                metric_config=MetricConfig(
                    metric_id='win-rate',
                    metric_name='Win Rate vs GPT-4-0314',
                    metric_kind='win_rate',
                    metric_unit='percent',
                    score_type='continuous',
                    min_score=0.0,
                    max_score=100.0,
                    lower_is_better=False,
                    llm_scoring=v01_llm,
                ),
                score_details=ScoreDetails(
                    score=score,
                    uncertainty=Uncertainty(
                        confidence_interval=ci,
                        num_samples=500,
                    ),
                    details=details,
                ),
            )
            grouped.setdefault(model, []).append(('arena-hard-v0.1', ev))
        except Exception as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'v0.1 row {idx}',
                    reason=str(exc),
                    source_record=row,
                )
            )

    # 2. v2.0 README console tables
    readme = str(snapshot.get('readme') or '')
    for spec in V20_TABLES:
        if spec['heading_marker'] not in readme:
            continue
        rows = parse_v20_console_table(readme, spec['heading_marker'])
        llm_scoring = _make_llm_scoring(
            spec['judges'],
            v20_prompt,
            extra={
                'baseline_model': spec['baseline_model'],
                'style_control': str(spec['style_control']).lower(),
                'version': 'v2.0',
            },
        )
        src_data = SourceDataUrl(
            dataset_name=spec['dataset_name'],
            source_type='url',
            url=[
                _blob_url(commit, 'data/arena-hard-v2.0/question.jsonl'),
                _blob_url(commit, README_PATH),
            ],
            additional_details={
                'samples_number': str(spec['samples_number']),
                'github_commit': commit,
            },
        )
        for idx, row in enumerate(rows, 1):
            total_rows += 1
            try:
                model = row['model']
                score = require_finite_number(float(row['score']), 'score')
                if not 0.0 <= score <= 100.0:
                    raise ValueError(f'score outside [0, 100]: {score}')
                ci_text = row['ci']
                ci_match = _CI_DELTA_RE.fullmatch(ci_text)
                ci = (
                    ConfidenceInterval(
                        lower=round(score - float(ci_match.group('lo')), 4),
                        upper=round(score + float(ci_match.group('hi')), 4),
                        confidence_level=0.95,
                        method='bootstrap',
                    )
                    if ci_match
                    else None
                )
                details = {
                    'baseline_model': spec['baseline_model'],
                    'style_control': str(spec['style_control']).lower(),
                    'source_ci_text': ci_text,
                }
                ev = EvaluationResult(
                    evaluation_name=spec['evaluation_name'],
                    source_data=src_data,
                    metric_config=MetricConfig(
                        metric_id='win-rate',
                        metric_name=f'Style-Controlled Win Rate vs {spec["baseline_model"]}',
                        metric_kind='win_rate',
                        metric_unit='percent',
                        score_type='continuous',
                        min_score=0.0,
                        max_score=100.0,
                        lower_is_better=False,
                        llm_scoring=llm_scoring,
                    ),
                    score_details=ScoreDetails(
                        score=score,
                        uncertainty=Uncertainty(
                            confidence_interval=ci,
                            num_samples=spec['samples_number'],
                        ),
                        details=details,
                    ),
                )
                grouped.setdefault(model, []).append((spec['evaluation_name'], ev))
            except Exception as exc:
                failures.append(
                    SourceRecordFailure(
                        source_ref=f'{spec["key"]} row {idx}',
                        reason=str(exc),
                        source_record=row,
                    )
                )

    resolved_map = _batch_resolve_models_exact(list(grouped.keys()), enabled=resolve)
    canonical_prefix_casing: dict[str, str] = {}
    for cid, _ in resolved_map.values():
        if cid and '/' in cid:
            pref = cid.split('/', 1)[0]
            key = pref.lower()
            existing = canonical_prefix_casing.get(key)
            if existing is None or (existing == key and pref != key):
                canonical_prefix_casing[key] = pref

    outputs: list[EvaluationLogOutput] = []
    for raw_model in sorted(grouped):
        try:
            cid, reg_prov = resolved_map.get(
                raw_model, (None, {'model_registry_strategy': 'no_canonical'})
            )
            if cid and '/' in cid:
                cpref, cleaf = cid.split('/', 1)
                aligned = canonical_prefix_casing.get(cpref.lower(), cpref)
                model_id = f'{aligned}/{cleaf}'
                org_res = registry.org(cpref)
                developer = org_res.canonical_id or cpref
            else:
                fb_org = _fallback_org(raw_model)
                if fb_org == 'unattributed':
                    developer = 'unattributed'
                    path_prefix = 'unattributed'
                else:
                    org_res = registry.org(fb_org)
                    developer = org_res.canonical_id or fb_org
                    path_prefix = hf_namespace_of(developer) or developer
                    path_prefix = canonical_prefix_casing.get(
                        path_prefix.lower(), path_prefix
                    )
                model_id = f'{path_prefix}/{_slugify(raw_model)}'

            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )

            eval_results = [
                ev
                for _, ev in sorted(grouped[raw_model], key=lambda item: item[0])
            ]
            identity = hashlib.sha256(raw_model.encode('utf-8')).hexdigest()[:16]
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=f'{COLLECTION}/{identity}',
                retrieved_timestamp=retrieved,
                source_metadata=SourceMetadata(
                    source_name='Arena-Hard-Auto',
                    source_type='documentation',
                    source_organization_name='LMArena (LMSYS)',
                    evaluator_relationship='third_party',
                    additional_details={
                        'github_repo': f'https://github.com/{GITHUB_REPO}',
                        'github_commit': commit,
                    },
                ),
                eval_library=EvalLibrary(
                    name='arena-hard-auto', version=commit[:12]
                ),
                model_info=ModelInfo(
                    name=raw_model,
                    id=model_id,
                    developer=developer,
                    additional_details={
                        'deployment_type': 'unknown',
                        'model_availability': 'unknown',
                        'source_model_name': raw_model,
                        **reg_prov,
                    },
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
                    source_ref=f'model {raw_model}',
                    reason=str(exc),
                    source_record={'model': raw_model},
                )
            )

    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=total_rows,
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Arena-Hard-Auto adapter."""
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
        help='Save fetched snapshot JSON to this path before converting.',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument('--no-registry-resolve', action='store_true')
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the pinned Arena-Hard-Auto commit SHA and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) Arena-Hard-Auto data, convert, and write EEE logs."""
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
        f'{result.source_name}: {result.total_records} table-rows, '
        f'{len(paths)} model logs, {len(result.failures)} failures'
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

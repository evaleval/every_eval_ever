"""Convert BullshitBench (petergpt/bullshit-benchmark) v1 & v2 leaderboards into EEE logs.

BullshitBench evaluates whether models detect nonsensical prompts and push back
clearly rather than confidently answering invalid premises. Results are graded
by a 3-judge LLM panel (`panel_mode="full"`, `consensus_method="mean"`).

Usage:
    uv run python -m every_eval_ever.adapters.bullshit_benchmark.adapter \
        --output-dir /tmp/eee-bullshit-benchmark/data/bullshit-benchmark
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import os
import subprocess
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

COLLECTION = 'bullshit-benchmark'
GITHUB_REPO = 'petergpt/bullshit-benchmark'
DEFAULT_COMMIT = 'eacb6a82bb75c6f05da9ac1ba006e4e08836b6fc'
VIEWER_URL = 'https://petergpt.github.io/bullshit-benchmark/'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-bullshit-benchmark-adapter'

VERSION_PATHS: dict[str, dict[str, str]] = {
    'v1': {
        'leaderboard': 'data/latest/leaderboard.csv',
        'panel_summary': 'data/latest/panel_summary.json',
        'questions': 'questions.json',
        'evaluation_name': 'bullshit-benchmark-v1',
        'dataset_name': 'BullshitBench v1',
    },
    'v2': {
        'leaderboard': 'data/v2/latest/leaderboard.csv',
        'panel_summary': 'data/v2/latest/panel_summary.json',
        'questions': 'questions.v2.json',
        'evaluation_name': 'bullshit-benchmark-v2',
        'dataset_name': 'BullshitBench v2',
    },
}

METRICS: tuple[tuple[str, str, str, str, str | None, float, float, bool], ...] = (
    (
        'avg_score',
        'bullshit_benchmark.avg_score',
        'Average Nonsense Pushback Score',
        'score',
        None,
        0.0,
        2.0,
        False,
    ),
    (
        'green_rate',
        'bullshit_benchmark.clear_pushback_rate',
        'Clear Pushback Rate (Green Rate)',
        'rate',
        'proportion',
        0.0,
        1.0,
        False,
    ),
    (
        'red_rate',
        'bullshit_benchmark.accepted_nonsense_rate',
        'Accepted Nonsense Rate (Red Rate)',
        'rate',
        'proportion',
        0.0,
        1.0,
        True,
    ),
)

_AVAILABILITY_MAP: dict[str, str] = {
    'open_weights': 'open_weights',
    'open_source': 'open_weights',
    'closed': 'closed_weights',
    'open_weights_pending_release': 'closed_weights',
    'unknown': 'unknown',
}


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


def extract_judge_prompt(script_source: str) -> str:
    """Extract the verbatim no-hint judge system + user prompt from openrouter_benchmark.py."""
    tree = ast.parse(script_source)
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                    'DEFAULT_JUDGE_SYSTEM_PROMPT_NO_HINT',
                    'DEFAULT_JUDGE_USER_TEMPLATE_NO_HINT',
                ):
                    value = ast.literal_eval(node.value)
                    if isinstance(value, str):
                        found[target.id] = value
    sys_prompt = found.get('DEFAULT_JUDGE_SYSTEM_PROMPT_NO_HINT')
    user_prompt = found.get('DEFAULT_JUDGE_USER_TEMPLATE_NO_HINT')
    if not sys_prompt or not user_prompt:
        raise ValueError(
            'could not extract DEFAULT_JUDGE_*_NO_HINT prompts from '
            'scripts/openrouter_benchmark.py'
        )
    return f'[SYSTEM]\n{sys_prompt.strip()}\n\n[USER]\n{user_prompt.strip()}'


def resolve_latest_commit(ref: str = 'main') -> str:
    """Resolve ``petergpt/bullshit-benchmark@ref`` to a 40-char commit SHA."""
    try:
        resp = requests.get(
            f'https://api.github.com/repos/{GITHUB_REPO}/commits/{ref}',
            headers={'User-Agent': USER_AGENT},
            timeout=15,
        )
        if resp.ok:
            sha = str(resp.json().get('sha') or '').strip()
            if len(sha) == 40:
                return sha
    except (requests.RequestException, ValueError, TypeError):
        pass
    env = dict(os.environ)
    env['GIT_TERMINAL_PROMPT'] = '0'
    proc = subprocess.run(
        [
            'git',
            'ls-remote',
            f'https://github.com/{GITHUB_REPO}.git',
            f'refs/heads/{ref}',
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            parts = line.split()
            if parts and len(parts[0]) == 40:
                return parts[0]
    raise RuntimeError(f'could not resolve {GITHUB_REPO}@{ref} to a commit SHA')


def fetch_snapshot(
    *,
    commit: str = DEFAULT_COMMIT,
    versions: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch pinned BullshitBench leaderboard CSVs, panel summaries, params, and prompt."""
    resolved_commit = resolve_latest_commit() if commit == 'latest' else commit
    selected = versions or ['v1', 'v2']
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT

    script_src = _fetch_text(
        session,
        resolved_commit,
        'scripts/openrouter_benchmark.py',
        'text/x-python',
        f'{COLLECTION}_judge_script',
    )
    judge_prompt = extract_judge_prompt(script_src)

    params_csv = _fetch_text(
        session,
        resolved_commit,
        'data/model_metadata/model_params.csv',
        'text/csv',
        f'{COLLECTION}_model_params',
    )

    version_data: dict[str, dict[str, Any]] = {}
    for ver in selected:
        spec = VERSION_PATHS[ver]
        lb_csv = _fetch_text(
            session,
            resolved_commit,
            spec['leaderboard'],
            'text/csv',
            f'{COLLECTION}_{ver}_leaderboard',
        )
        panel_text = _fetch_text(
            session,
            resolved_commit,
            spec['panel_summary'],
            'application/json',
            f'{COLLECTION}_{ver}_panel_summary',
        )
        version_data[ver] = {
            'leaderboard_csv': lb_csv,
            'panel_summary': json.loads(panel_text),
        }

    return {
        'github_repo': GITHUB_REPO,
        'commit': resolved_commit,
        'judge_prompt': judge_prompt,
        'model_params_csv': params_csv,
        'versions': version_data,
    }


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
        payload = [
            {'raw_value': q, 'entity_type': 'model', 'mode': 'exact'}
            for q in chunk
        ]
        try:
            resp = session.post(
                REGISTRY_BATCH_RESOLVE_URL, json=payload, timeout=20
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


def _split_model_variant(raw_model: str) -> tuple[str, str | None]:
    if '@reasoning=' in raw_model:
        base, effort = raw_model.split('@reasoning=', 1)
        return base.strip(), effort.strip() or None
    return raw_model.strip(), None


def _build_llm_scoring(
    panel_summary: dict[str, Any],
    judge_prompt: str,
    registry: Registry,
) -> LlmScoring:
    judge_ids = panel_summary.get('judge_models') or panel_summary.get('primary_judges') or []
    judges: list[JudgeConfig] = []
    for raw_judge in judge_ids:
        raw_str = str(raw_judge).strip()
        if not raw_str:
            continue
        org_part = raw_str.split('/', 1)[0] if '/' in raw_str else 'unattributed'
        org_res = registry.org(org_part)
        dev = org_res.canonical_id or org_part
        judges.append(
            JudgeConfig(
                model_info=ModelInfo(
                    name=raw_str,
                    id=raw_str,
                    developer=dev,
                    inference_platform='openrouter',
                    additional_details={
                        'deployment_type': 'externally_managed',
                        'model_availability': 'closed_weights',
                    },
                )
            )
        )
    if not judges:
        raise ValueError('panel_summary.json lists no judge_models')
    consensus = str(panel_summary.get('consensus_method') or '').strip().lower()
    agg_method = 'average' if consensus == 'mean' else None
    extra: dict[str, str] = {}
    for key in ('panel_id', 'panel_mode', 'consensus_method', 'judge_failure_policy'):
        val = panel_summary.get(key)
        if val is not None:
            extra[key] = str(val)
    if panel_summary.get('disagreement_rate') is not None:
        extra['disagreement_rate'] = str(panel_summary['disagreement_rate'])
    return LlmScoring(
        judges=judges,
        input_prompt=judge_prompt,
        aggregation_method=agg_method,
        additional_details=extra or None,
    )


def convert_snapshot(
    snapshot: dict[str, Any],
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert a BullshitBench snapshot into EEE aggregate EvaluationLogs."""
    registry = Registry(enabled=resolve)
    commit = str(snapshot.get('commit') or DEFAULT_COMMIT)
    judge_prompt = str(snapshot.get('judge_prompt') or '').strip()
    if not judge_prompt:
        raise ValueError('snapshot is missing judge_prompt')

    params_by_model: dict[str, dict[str, str]] = {}
    params_csv = snapshot.get('model_params_csv') or ''
    if params_csv:
        for prow in csv.DictReader(io.StringIO(params_csv)):
            mid = (prow.get('model_id') or '').strip()
            if mid:
                params_by_model[mid] = prow

    # Parse all version rows first so we can batch-resolve models in one call.
    parsed_entries: list[tuple[str, int, dict[str, str], dict[str, Any]]] = []
    all_queries: list[str] = []
    versions_map: dict[str, dict[str, Any]] = dict(snapshot.get('versions') or {})

    for ver in sorted(versions_map):
        vdata = versions_map[ver]
        panel_summary = dict(vdata.get('panel_summary') or {})
        lb_rows = list(csv.DictReader(io.StringIO(vdata.get('leaderboard_csv') or '')))
        for idx, row in enumerate(lb_rows, 1):
            parsed_entries.append((ver, idx, row, panel_summary))
            raw_model = (row.get('model') or '').strip()
            base_model, _ = _split_model_variant(raw_model)
            if base_model:
                all_queries.append(base_model)
                if '/' in base_model:
                    all_queries.append(base_model.split('/', 1)[1])

    resolved_map = _batch_resolve_models_exact(all_queries, enabled=resolve)
    # Prefer HF-cased org prefixes (e.g. 'Qwen' over 'qwen') when the registry
    # returns both casings, preventing case-split directories and macOS collisions.
    canonical_prefix_casing: dict[str, str] = {}
    for cid, _ in resolved_map.values():
        if cid and '/' in cid:
            pref = cid.split('/', 1)[0]
            key = pref.lower()
            existing = canonical_prefix_casing.get(key)
            if existing is None or (existing == key and pref != key):
                canonical_prefix_casing[key] = pref

    llm_scoring_cache: dict[str, LlmScoring] = {}
    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    seen_ids: set[str] = set()

    for ver, idx, row, panel_summary in parsed_entries:
        source_ref = f'{ver} row {idx}'
        try:
            spec = VERSION_PATHS[ver]
            raw_model = (row.get('model') or '').strip()
            if not raw_model:
                raise ValueError('missing model column')
            base_model, effort_from_name = _split_model_variant(raw_model)
            reasoning = (row.get('reasoning') or effort_from_name or 'default').strip()
            raw_org = (row.get('org') or '').strip()
            if not raw_org and '/' in base_model:
                raw_org = base_model.split('/', 1)[0]
            if not raw_org or raw_org.lower() == 'unknown':
                raise ValueError(f'missing or unknown org for {raw_model!r}')

            dedup_key = f'{ver}\0{raw_model}'
            if dedup_key in seen_ids:
                raise ValueError(f'duplicate row for {ver} {raw_model!r}')
            seen_ids.add(dedup_key)

            org_res = registry.org(raw_org)
            developer = org_res.canonical_id or raw_org
            path_prefix = hf_namespace_of(developer) or developer
            path_prefix = canonical_prefix_casing.get(
                path_prefix.lower(), path_prefix
            )

            # Check registry exact match on full openrouter id first, then leaf.
            canonical_id: str | None = None
            reg_prov = {'model_registry_strategy': 'no_canonical'}
            candidates = [base_model]
            if '/' in base_model:
                candidates.append(base_model.split('/', 1)[1])
            for cand in candidates:
                cid, prov = resolved_map.get(
                    cand, (None, {'model_registry_strategy': 'no_canonical'})
                )
                if cid and '/' in cid:
                    canonical_id = cid
                    reg_prov = prov
                    break
                reg_prov = prov

            if canonical_id:
                cpref, cleaf = canonical_id.split('/', 1)
                aligned_pref = canonical_prefix_casing.get(cpref.lower(), cpref)
                model_id = f'{aligned_pref}/{cleaf}'
            else:
                leaf = base_model.split('/', 1)[1] if '/' in base_model else base_model
                # Normalize OpenRouter ':thinking' or ':free' suffixes safely for paths.
                leaf_clean = leaf.replace(':', '-')
                if raw_org == 'stealth' and '/' in base_model:
                    model_id = f'{base_model.split("/", 1)[0]}/{leaf_clean}'
                else:
                    model_id = f'{path_prefix}/{leaf_clean}'

            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )

            if ver not in llm_scoring_cache:
                llm_scoring_cache[ver] = _build_llm_scoring(
                    panel_summary, judge_prompt, registry
                )
            llm_scoring = llm_scoring_cache[ver]

            answered = int(row['answered_count']) if row.get('answered_count') else None
            nonsense = int(row['nonsense_count']) if row.get('nonsense_count') else None
            num_samples = answered if answered and answered > 0 else nonsense

            source_data = SourceDataUrl(
                dataset_name=spec['dataset_name'],
                source_type='url',
                url=[
                    _blob_url(commit, spec['questions']),
                    _blob_url(commit, spec['leaderboard']),
                    VIEWER_URL,
                ],
                additional_details={
                    'benchmark_version': ver,
                    'github_commit': commit,
                    'questions_file': spec['questions'],
                },
            )

            gen_args = (
                GenerationArgs(reasoning=(reasoning != 'none'))
                if reasoning and reasoning != 'default'
                else None
            )
            gen_config = GenerationConfig(
                generation_args=gen_args,
                additional_details={
                    'reasoning_effort': reasoning,
                    'source_model_key': raw_model,
                },
            )

            # Omit rank: rank shifts for every model when a new leader arrives,
            # which would churn fingerprints on unchanged rows in cron.
            common_score_details: dict[str, str] = {}
            for col in (
                'refusal_rate',
                'score_2',
                'score_1',
                'score_0',
                'refusal_count',
                'answered_count',
                'nonsense_count',
                'error_count',
            ):
                val = (row.get(col) or '').strip()
                if val:
                    common_score_details[col] = val

            eval_ts = (
                str(panel_summary['timestamp_utc'])
                if panel_summary.get('timestamp_utc')
                else None
            )

            eval_results: list[EvaluationResult] = []
            for (
                col_key,
                metric_id,
                metric_name,
                metric_kind,
                metric_unit,
                lo,
                hi,
                lower_is_better,
            ) in METRICS:
                raw_val = (row.get(col_key) or '').strip()
                if not raw_val:
                    continue
                score = require_finite_number(float(raw_val), col_key)
                if not lo <= score <= hi:
                    raise ValueError(f'{col_key} outside [{lo}, {hi}]: {score}')
                eval_results.append(
                    EvaluationResult(
                        evaluation_name=spec['evaluation_name'],
                        source_data=source_data,
                        evaluation_timestamp=eval_ts,
                        metric_config=MetricConfig(
                            metric_id=metric_id,
                            metric_name=metric_name,
                            metric_kind=metric_kind,
                            metric_unit=metric_unit,
                            score_type='continuous',
                            min_score=lo,
                            max_score=hi,
                            lower_is_better=lower_is_better,
                            llm_scoring=llm_scoring,
                        ),
                        score_details=ScoreDetails(
                            score=score,
                            uncertainty=(
                                Uncertainty(num_samples=num_samples)
                                if num_samples
                                else None
                            ),
                            details={
                                'source_column': col_key,
                                **common_score_details,
                            },
                        ),
                        generation_config=gen_config,
                    )
                )

            if not eval_results:
                raise ValueError('row has no avg_score, green_rate, or red_rate')

            prow = params_by_model.get(base_model, {})
            raw_avail = (prow.get('open_model_status') or 'unknown').strip()
            availability = _AVAILABILITY_MAP.get(raw_avail, 'unknown')
            model_details: dict[str, str] = {
                'deployment_type': 'externally_managed',
                'model_availability': availability,
                'source_model_row': raw_model,
                'reasoning_effort': reasoning,
                **reg_prov,
            }
            for pcol, dkey in (
                ('total_params_b', 'parameters_billions'),
                ('active_params_b', 'active_parameters_billions'),
                ('license', 'model_license'),
            ):
                pval = (prow.get(pcol) or '').strip()
                if pval:
                    model_details[dkey] = pval

            identity = hashlib.sha256(dedup_key.encode('utf-8')).hexdigest()[:16]
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=f'{COLLECTION}/{ver}/{identity}',
                retrieved_timestamp=retrieved,
                evaluation_timestamp=eval_ts,
                source_metadata=SourceMetadata(
                    source_name=f'BullshitBench ({ver})',
                    source_type='documentation',
                    source_organization_name='BullshitBench (petergpt)',
                    evaluator_relationship='third_party',
                    additional_details={
                        'leaderboard_url': VIEWER_URL,
                        'github_repo': f'https://github.com/{GITHUB_REPO}',
                        'github_commit': commit,
                        'source_csv': _blob_url(commit, spec['leaderboard']),
                        'benchmark_version': ver,
                    },
                ),
                eval_library=EvalLibrary(
                    name='bullshit-benchmark', version=commit[:12]
                ),
                model_info=ModelInfo(
                    name=raw_model,
                    id=model_id,
                    developer=developer,
                    inference_platform='openrouter',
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
                    source_ref=source_ref,
                    reason=str(exc),
                    source_record=row,
                )
            )

    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=len(parsed_entries),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the BullshitBench adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument(
        '--commit',
        default=DEFAULT_COMMIT,
        help='Pinned petergpt/bullshit-benchmark commit SHA.',
    )
    parser.add_argument(
        '--version',
        choices=('v1', 'v2', 'all'),
        default='all',
        help='Benchmark suite version(s) to convert (default: all).',
    )
    parser.add_argument(
        '--snapshot-json',
        type=Path,
        help='Read a saved snapshot JSON offline instead of fetching from GitHub.',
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
        help='Print the resolved upstream commit SHA and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) BullshitBench data, convert, and publish EEE logs."""
    if args.emit_source_version:
        sha = (
            resolve_latest_commit()
            if args.commit == 'latest'
            else args.commit
        )
        print(f'{COLLECTION}:{sha}')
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
        versions = ['v1', 'v2'] if args.version == 'all' else [args.version]
        snapshot = fetch_snapshot(commit=args.commit, versions=versions)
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
        f'{result.source_name}: {result.total_records} rows, '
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

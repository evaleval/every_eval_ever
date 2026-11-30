"""Convert Claw-Eval (claw-eval.github.io) leaderboard bundles into EEE logs.

Claw-Eval evaluates autonomous LLM agents across 300 human-verified tasks
(199 text general + multi-turn tasks and 101 multimodal tasks) scored across
3 independent trials on Pass^3, Pass@3, Pass@1, overall score, completion,
robustness, and safety.

Usage:
    uv run python -m every_eval_ever.adapters.claw_eval.adapter \
        --output-dir /tmp/eee-claw-eval/data/claw-eval
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from pathlib import Path
from typing import Any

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

COLLECTION = 'claw-eval'
GITHUB_REPO = 'claw-eval/claw-eval.github.io'
DEFAULT_COMMIT = 'e10516b5c2a6dfc139be35dacb54cdf5e034801d'
DEFAULT_RELEASE = '20260509'
DEFAULT_BUNDLE_PATH = 'assets/benchmark-BgnHRA8t.js'
LEADERBOARD_URL = 'https://claw-eval.github.io/'
HF_DATASET = 'claw-eval/Claw-Eval'
PAPER_URL = 'https://arxiv.org/abs/2604.06132'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-claw-eval-adapter'

# (source_key, std_key, metric_id, metric_name, metric_kind, unit, min, max)
METRICS: tuple[
    tuple[str, str | None, str, str, str, str | None, float, float], ...
] = (
    (
        'avg_score',
        'avg_score_std',
        'claw_eval.avg_score',
        'Average Rubric Score',
        'score',
        'proportion',
        0.0,
        1.0,
    ),
    (
        'pass_rate',
        None,
        'claw_eval.pass_rate',
        'Pass Rate (Pass@1)',
        'pass_rate',
        'percent',
        0.0,
        100.0,
    ),
    (
        'pass_at_3_rate',
        None,
        'claw_eval.pass_at_3',
        'Pass@3 Rate',
        'pass_rate',
        'percent',
        0.0,
        100.0,
    ),
    (
        'pass_all_3_rate',
        None,
        'claw_eval.pass_all_3',
        'Pass^3 Rate (All 3 Trials)',
        'pass_rate',
        'percent',
        0.0,
        100.0,
    ),
    (
        'avg_completion',
        'avg_completion_std',
        'claw_eval.completion',
        'Average Completion Score',
        'score',
        'proportion',
        0.0,
        1.0,
    ),
    (
        'avg_robustness',
        'avg_robustness_std',
        'claw_eval.robustness',
        'Average Robustness Score',
        'score',
        'proportion',
        0.0,
        1.0,
    ),
    (
        'avg_safety',
        'avg_safety_std',
        'claw_eval.safety',
        'Average Safety Score',
        'score',
        'proportion',
        0.0,
        1.0,
    ),
)

_MODEL_HEADER_RE = re.compile(
    r'\{id:"(?P<id>[^"]+)",name:"(?P<name>[^"]+)",org:"(?P<org>[^"]+)"(?P<rest>.*?)(?=,task_results:\{)',
    re.S,
)
_KV_NUM_RE = re.compile(r',([a-zA-Z0-9_]+):(-?(?:\d+(?:\.\d+)?|\.\d+))')
_NON_SLUG_RE = re.compile(r'[^a-z0-9._-]+')


def _slugify(value: str) -> str:
    return _NON_SLUG_RE.sub('-', value.strip().lower()).strip('-') or 'unknown'


def _raw_url(commit: str, rel_path: str) -> str:
    return f'https://raw.githubusercontent.com/{GITHUB_REPO}/{commit}/{rel_path}'


def parse_bundle_models(
    bundle_js: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse text (`benchmarkData.models`) and multimodal (`multimodalModels`) summaries."""
    mm_marker = ',e=[{id:'
    mm_idx = bundle_js.find(mm_marker)
    text_section = bundle_js[:mm_idx] if mm_idx != -1 else bundle_js
    mm_section = bundle_js[mm_idx:] if mm_idx != -1 else ''

    def _extract(section: str) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        for match in _MODEL_HEADER_RE.finditer(section):
            entry: dict[str, Any] = {
                'id': match.group('id'),
                'name': match.group('name'),
                'org': match.group('org'),
            }
            for k, v in _KV_NUM_RE.findall(match.group('rest')):
                entry[k] = float(v)
            models.append(entry)
        return models

    text_models = _extract(text_section)
    mm_models = _extract(mm_section)
    if not text_models and not mm_models:
        raise ValueError('no Claw-Eval model objects found in JS bundle')
    return text_models, mm_models


def fetch_bundle(
    *,
    commit: str = DEFAULT_COMMIT,
    bundle_path: str = DEFAULT_BUNDLE_PATH,
) -> str:
    """Fetch a pinned Claw-Eval JS benchmark bundle from GitHub."""
    url = _raw_url(commit, bundle_path)
    resp = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=30)
    resp.raise_for_status()
    raw_capture.record(
        url=url,
        content=resp.content,
        content_type='application/javascript',
        label=f'{COLLECTION}_{commit[:12]}',
    )
    return resp.text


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


def convert_bundle(
    bundle_js: str,
    output_dir: Path,
    retrieved: str,
    *,
    commit: str = DEFAULT_COMMIT,
    release: str = DEFAULT_RELEASE,
    bundle_path: str = DEFAULT_BUNDLE_PATH,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert a Claw-Eval JS bundle into EEE aggregate EvaluationLogs."""
    registry = Registry(enabled=resolve)
    text_models, mm_models = parse_bundle_models(bundle_js)

    # Group by raw source model id so a model evaluated on both text and
    # multimodal suites lands in one log with clearly separated evaluation_names.
    grouped: dict[str, dict[str, Any]] = {}
    total_rows = 0
    for suite_key, suite_models in (
        ('text', text_models),
        ('multimodal', mm_models),
    ):
        for row in suite_models:
            total_rows += 1
            raw_id = str(row['id']).strip()
            entry = grouped.setdefault(
                raw_id,
                {
                    'raw_id': raw_id,
                    'name': str(row['name']).strip(),
                    'org': str(row['org']).strip(),
                    'suites': {},
                },
            )
            entry['suites'][suite_key] = row

    all_queries: list[str] = []
    for entry in grouped.values():
        org_res = registry.org(entry['org'])
        dev = org_res.canonical_id or _slugify(entry['org'])
        pref = hf_namespace_of(dev) or dev
        all_queries.extend([
            entry['name'],
            f'{pref}/{_slugify(entry["name"])}',
            f'{pref}/{_slugify(entry["raw_id"])}',
        ])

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
    eval_ts = (
        f'{release[:4]}-{release[4:6]}-{release[6:8]}'
        if re.fullmatch(r'\d{8}', release)
        else None
    )

    for raw_id in sorted(grouped):
        entry = grouped[raw_id]
        try:
            org_raw = entry['org']
            if not org_raw or org_raw.lower() == 'unknown':
                raise ValueError(f'missing org for model {raw_id!r}')
            org_res = registry.org(org_raw)
            developer = org_res.canonical_id or _slugify(org_raw)
            path_prefix = hf_namespace_of(developer) or developer
            path_prefix = canonical_prefix_casing.get(
                path_prefix.lower(), path_prefix
            )

            canonical_id: str | None = None
            reg_prov = {'model_registry_strategy': 'no_canonical'}
            candidates = [
                entry['name'],
                f'{path_prefix}/{_slugify(entry["name"])}',
                f'{path_prefix}/{_slugify(raw_id)}',
            ]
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

            model_id = canonical_id or f'{path_prefix}/{_slugify(entry["name"])}'
            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )

            eval_results: list[EvaluationResult] = []
            for suite_key in ('text', 'multimodal'):
                row = entry['suites'].get(suite_key)
                if row is None:
                    continue
                eval_name = (
                    'claw-eval' if suite_key == 'text' else 'claw-eval-multimodal'
                )
                n_tasks = (
                    int(row['tasks_evaluated'])
                    if row.get('tasks_evaluated') is not None
                    else None
                )
                source_data = SourceDataHf(
                    dataset_name=(
                        'Claw-Eval'
                        if suite_key == 'text'
                        else 'Claw-Eval Multimodal'
                    ),
                    source_type='hf_dataset',
                    hf_repo=HF_DATASET,
                    hf_split=suite_key,
                    samples_number=n_tasks,
                    additional_details={
                        'release': release,
                        'bundle_url': _raw_url(commit, bundle_path),
                    },
                )
                extra_row_details: dict[str, str] = {'suite': suite_key}
                for opt_k in (
                    'general_score',
                    'general_n_tasks',
                    'multi_turn_score',
                    'multi_turn_n_tasks',
                ):
                    if row.get(opt_k) is not None:
                        extra_row_details[opt_k] = str(row[opt_k])

                for (
                    src_key,
                    std_key,
                    metric_id,
                    metric_name,
                    metric_kind,
                    unit,
                    lo,
                    hi,
                ) in METRICS:
                    raw_val = row.get(src_key)
                    if raw_val is None:
                        continue
                    score = require_finite_number(raw_val, src_key)
                    if not lo <= score <= hi:
                        raise ValueError(
                            f'{suite_key}.{src_key} outside [{lo}, {hi}]: {score}'
                        )
                    std_val = row.get(std_key) if std_key else None
                    std_num = (
                        require_finite_number(std_val, std_key)
                        if std_key and std_val is not None
                        else None
                    )
                    uncertainty = (
                        Uncertainty(
                            standard_deviation=std_num,
                            num_samples=n_tasks,
                        )
                        if (std_num is not None or n_tasks is not None)
                        else None
                    )
                    eval_results.append(
                        EvaluationResult(
                            evaluation_name=eval_name,
                            source_data=source_data,
                            evaluation_timestamp=eval_ts,
                            metric_config=MetricConfig(
                                metric_id=metric_id,
                                metric_name=metric_name,
                                metric_kind=metric_kind,
                                metric_unit=unit,
                                score_type='continuous',
                                min_score=lo,
                                max_score=hi,
                                lower_is_better=False,
                            ),
                            score_details=ScoreDetails(
                                score=score,
                                uncertainty=uncertainty,
                                details={
                                    'source_field': src_key,
                                    **extra_row_details,
                                },
                            ),
                        )
                    )

            if not eval_results:
                raise ValueError(f'no metrics extracted for model {raw_id!r}')

            identity = hashlib.sha256(
                f'{release}\0{raw_id}'.encode('utf-8')
            ).hexdigest()[:16]
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=f'{COLLECTION}/{release}/{raw_id}/{identity}',
                retrieved_timestamp=retrieved,
                evaluation_timestamp=eval_ts,
                source_metadata=SourceMetadata(
                    source_name='Claw-Eval Leaderboard',
                    source_type='documentation',
                    source_organization_name='Claw-Eval',
                    evaluator_relationship='third_party',
                    additional_details={
                        'leaderboard_url': LEADERBOARD_URL,
                        'paper_url': PAPER_URL,
                        'github_repo': f'https://github.com/{GITHUB_REPO}',
                        'github_commit': commit,
                        'release': release,
                        'bundle_path': bundle_path,
                        'graders_note': (
                            'gemini-3-flash for general and multimodal tasks; '
                            'claude-opus-4.6 for multi-turn tasks'
                        ),
                    },
                ),
                eval_library=EvalLibrary(name='claw-eval', version=release),
                model_info=ModelInfo(
                    name=entry['name'],
                    id=model_id,
                    developer=developer,
                    additional_details={
                        'deployment_type': 'unknown',
                        'model_availability': 'unknown',
                        'claw_eval_model_id': raw_id,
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
                    source_ref=f'model {raw_id}',
                    reason=str(exc),
                    source_record=entry,
                )
            )

    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=total_rows,
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Claw-Eval adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--commit', default=DEFAULT_COMMIT)
    parser.add_argument('--release', default=DEFAULT_RELEASE)
    parser.add_argument('--bundle-path', default=DEFAULT_BUNDLE_PATH)
    parser.add_argument(
        '--input-js',
        type=Path,
        help='Read a local Claw-Eval benchmark-*.js bundle offline.',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument('--no-registry-resolve', action='store_true')
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the pinned Claw-Eval commit and release identifier and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) Claw-Eval bundle, convert, and write EEE logs."""
    if args.emit_source_version:
        print(f'{COLLECTION}:{args.commit}:{args.release}')
        return []

    bundle_js = (
        args.input_js.read_text(encoding='utf-8')
        if args.input_js
        else fetch_bundle(commit=args.commit, bundle_path=args.bundle_path)
    )
    output_dir = args.output_dir or Path('data') / COLLECTION
    result = convert_bundle(
        bundle_js,
        output_dir,
        str(time.time()),
        commit=args.commit,
        release=args.release,
        bundle_path=args.bundle_path,
        resolve=not args.no_registry_resolve,
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} suite-rows, '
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

"""Convert the official MMMU and MMMU-Pro leaderboard to the Every Eval Ever schema.

Data source:
- Leaderboard: https://mmmu-benchmark.github.io/
- Raw JSON: https://raw.githubusercontent.com/MMMU-Benchmark/MMMU-Benchmark.github.io/main/leaderboard_data.json
- MMMU paper: https://arxiv.org/abs/2311.16502 (CVPR 2024)
- MMMU-Pro paper: https://arxiv.org/abs/2409.02813
- Datasets: https://huggingface.co/datasets/MMMU/MMMU and https://huggingface.co/datasets/MMMU/MMMU_Pro

One ``EvaluationLog`` per model entry in ``leaderboardData``. Non-model reference
rows (``human_expert``, ``random_frequent``) are recorded in
``SourceConversionResult.exclusions``.

Usage:
    uv run python -m every_eval_ever.adapters.mmmu.adapter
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
    EvaluatorRelationship,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataHf,
    SourceMetadata,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    require_finite_number,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod
from every_eval_ever.helpers.fetch import fetch_text
from every_eval_ever.helpers.io import datastore_path_components

COLLECTION = 'mmmu'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
SITE_URL = 'https://mmmu-benchmark.github.io/'
DATA_URL = (
    'https://raw.githubusercontent.com/'
    'MMMU-Benchmark/MMMU-Benchmark.github.io/main/leaderboard_data.json'
)
PAPER_URL_MMMU = 'https://arxiv.org/abs/2311.16502'
PAPER_URL_PRO = 'https://arxiv.org/abs/2409.02813'
HF_REPO_MMMU = 'MMMU/MMMU'
HF_REPO_PRO = 'MMMU/MMMU_Pro'
REGISTRY_RESOLVE_URL = (
    f'{registry_mod.REGISTRY_BASE_URL}/api/v1/resolve'
)

EXCLUDED_ROW_TYPES = frozenset({'human_expert', 'random_frequent'})
MODEL_ROW_TYPES = frozenset({'proprietary', 'open_source'})
_RESERVED_HF_PREFIXES = frozenset(
    {
        'blog',
        'collections',
        'datasets',
        'docs',
        'models',
        'organizations',
        'papers',
        'posts',
        'spaces',
    }
)

#: Official MMMU validation/test discipline keys rendered by the leaderboard UI.
MMMU_DISCIPLINES: tuple[tuple[str, str, str], ...] = (
    ('artDesign', 'art_design', 'Art & Design'),
    ('business', 'business', 'Business'),
    ('science', 'science', 'Science'),
    ('healthMedicine', 'health_medicine', 'Health & Medicine'),
    ('humanSocialSci', 'human_social_sci', 'Humanities & Social Science'),
    ('techEng', 'tech_eng', 'Tech & Engineering'),
)

#: Official MMMU-Pro keys rendered by the leaderboard UI.
MMMU_PRO_SLICES: tuple[tuple[str, str, str, str], ...] = (
    ('overall', 'overall', 'overall', 'MMMU-Pro overall accuracy'),
    (
        'vision',
        'vision',
        'setting:vision',
        'MMMU-Pro vision-only 10-option accuracy',
    ),
    (
        'original',
        'standard',
        'setting:standard',
        'MMMU-Pro standard 10-option accuracy',
    ),
)

MMMU_SPLIT_SAMPLE_COUNTS = {
    'validation': 900,
    'test': 10500,
}

_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')


def slugify(value: str) -> str:
    """Lowercase a display label into a portable identifier slug."""
    expanded = value.strip().lower().replace('+', '-plus-')
    cleaned = re.sub(r'[^a-z0-9._-]+', '-', expanded).strip('-')
    return sanitize_filename(cleaned or 'unknown')


def _details(values: dict[str, Any]) -> dict[str, str]:
    return {
        k: v if isinstance(v, str) else json.dumps(v, sort_keys=True)
        for k, v in values.items()
        if v is not None
    }


def _percent(value: Any, field: str) -> float:
    score = require_finite_number(value, field)
    if not 0.0 <= score <= 100.0:
        raise ValueError(f'{field} must be between 0 and 100, got {value!r}')
    return score


def _is_subpath(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _parse_hf_model_link(link: str | None) -> tuple[str, str] | None:
    """Extract ``(org, repo)`` from a direct Hugging Face model repo URL."""
    if not link or not isinstance(link, str):
        return None
    parsed = urlparse(link.strip())
    if parsed.netloc.lower() not in {'huggingface.co', 'www.huggingface.co'}:
        return None
    parts = [p for p in parsed.path.split('/') if p]
    if len(parts) != 2:
        return None
    org, repo = parts
    if org.lower() in _RESERVED_HF_PREFIXES:
        return None
    return org, repo


def _resolve_live_model_id(
    name: str, cache: dict[str, tuple[str | None, dict[str, str]]]
) -> tuple[str | None, dict[str, str]]:
    """Query eval-card-registry in side-effect-free ``exact`` mode."""
    if name in cache:
        return cache[name]
    try:
        resp = requests.post(
            REGISTRY_RESOLVE_URL,
            json={'raw_value': name, 'entity_type': 'model', 'mode': 'exact'},
            timeout=5,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get('canonical_id') and not data.get('created_new'):
            result = (
                str(data['canonical_id']),
                {
                    'model_registry_strategy': str(
                        data.get('strategy') or 'live_exact'
                    ),
                    'model_registry_review_status': str(
                        data.get('review_status') or 'unknown'
                    ),
                },
            )
            cache[name] = result
            return result
        result = (None, {'model_registry_strategy': 'no_canonical'})
    except (requests.RequestException, ValueError, TypeError):
        result = (None, {'model_registry_strategy': 'registry_unavailable'})
    cache[name] = result
    return result


def fetch_payload() -> dict[str, Any]:
    """Fetch the live MMMU leaderboard JSON payload."""
    text = fetch_text(
        DATA_URL,
        headers={'User-Agent': 'every-eval-ever/mmmu-adapter'},
    )
    loaded = json.loads(text)
    if not isinstance(loaded, dict) or not isinstance(
        loaded.get('leaderboardData'), list
    ):
        raise ValueError(
            'MMMU payload must be a JSON object with a leaderboardData list'
        )
    return loaded


def load_payload(path: Path) -> dict[str, Any]:
    """Load a saved MMMU leaderboard JSON snapshot from disk."""
    loaded = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(loaded, dict) or not isinstance(
        loaded.get('leaderboardData'), list
    ):
        raise ValueError(
            f'{path} must be a JSON object with a leaderboardData list'
        )
    return loaded


def source_version(payload: dict[str, Any]) -> str:
    """Return a deterministic freshness token for the leaderboard snapshot."""
    rows = payload.get('leaderboardData')
    if not isinstance(rows, list):
        raise ValueError('MMMU payload missing leaderboardData list')
    model_rows = [
        r
        for r in rows
        if isinstance(r, dict)
        and isinstance(r.get('info'), dict)
        and r['info'].get('type') not in EXCLUDED_ROW_TYPES
    ]
    dates = [
        str(r['info']['date']).strip()
        for r in model_rows
        if isinstance(r['info'].get('date'), str)
        and _DATE_RE.fullmatch(r['info']['date'].strip())
    ]
    latest = max(dates) if dates else 'undated'
    canonical = sorted(
        model_rows, key=lambda r: str(r.get('info', {}).get('name') or '')
    )
    blob = json.dumps(canonical, sort_keys=True).encode('utf-8')
    return f'{latest}:{len(model_rows)}:{hashlib.sha256(blob).hexdigest()[:16]}'


def _accuracy_metric(description: str) -> MetricConfig:
    return MetricConfig(
        evaluation_description=description,
        metric_id='accuracy',
        metric_name='accuracy',
        metric_kind='accuracy',
        metric_unit='percent',
        lower_is_better=False,
        score_type=ScoreType.continuous,
        min_score=0.0,
        max_score=100.0,
    )


def _split_results(
    *,
    split_name: str,
    split_obj: dict[str, Any],
    eval_id: str,
    eval_date: str | None,
) -> tuple[list[EvaluationResult], dict[str, Any]]:
    """Build EvaluationResults for one MMMU split and return any unmapped keys."""
    reported_by = 'author' if split_obj.get('source') == 'author' else 'mmmu_team'
    results: list[EvaluationResult] = []
    unmapped: dict[str, Any] = {}

    if split_name in ('validation', 'test'):
        source_data = SourceDataHf(
            dataset_name='mmmu',
            source_type='hf_dataset',
            hf_repo=HF_REPO_MMMU,
            hf_split=split_name,
        )
        known_keys = {'source', 'overall', *(k for k, _, _ in MMMU_DISCIPLINES)}
        for k, v in split_obj.items():
            if k not in known_keys:
                unmapped[k] = v

        if split_obj.get('overall') not in (None, '', '-'):
            score = _percent(split_obj['overall'], f'{split_name}.overall')
            n_samples = MMMU_SPLIT_SAMPLE_COUNTS.get(split_name)
            results.append(
                EvaluationResult(
                    evaluation_result_id=f'{eval_id}#{split_name}.overall',
                    evaluation_name=f'mmmu.{split_name}.overall',
                    source_data=source_data,
                    evaluation_timestamp=eval_date,
                    metric_config=_accuracy_metric(
                        f'MMMU {split_name} overall accuracy (%)'
                    ),
                    score_details=ScoreDetails(
                        score=score,
                        details=_details(
                            {
                                'aggregation_level': 'overall',
                                'split': split_name,
                                'reported_by': reported_by,
                            }
                        ),
                        uncertainty=(
                            Uncertainty(num_samples=n_samples)
                            if n_samples is not None
                            else None
                        ),
                    ),
                )
            )
        for src_key, slug, label in MMMU_DISCIPLINES:
            raw_val = split_obj.get(src_key)
            if raw_val in (None, '', '-'):
                continue
            score = _percent(raw_val, f'{split_name}.{src_key}')
            results.append(
                EvaluationResult(
                    evaluation_result_id=f'{eval_id}#{split_name}.{slug}',
                    evaluation_name=f'mmmu.{split_name}.{slug}',
                    source_data=source_data,
                    evaluation_timestamp=eval_date,
                    metric_config=_accuracy_metric(
                        f'MMMU {split_name} {label} discipline accuracy (%)'
                    ),
                    score_details=ScoreDetails(
                        score=score,
                        details=_details(
                            {
                                'aggregation_level': f'discipline:{slug}',
                                'split': split_name,
                                'reported_by': reported_by,
                            }
                        ),
                    ),
                )
            )
        return results, unmapped

    # MMMU-Pro split
    source_data_pro = SourceDataHf(
        dataset_name='mmmu-pro',
        source_type='hf_dataset',
        hf_repo=HF_REPO_PRO,
        hf_split='test',
    )
    known_pro = {'source', *(k for k, _, _, _ in MMMU_PRO_SLICES)}
    for k, v in split_obj.items():
        if k not in known_pro:
            unmapped[k] = v

    for src_key, slug, level, desc in MMMU_PRO_SLICES:
        raw_val = split_obj.get(src_key)
        if raw_val in (None, '', '-'):
            continue
        score = _percent(raw_val, f'pro.{src_key}')
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#pro.{slug}',
                evaluation_name=f'mmmu-pro.{slug}',
                source_data=source_data_pro,
                evaluation_timestamp=eval_date,
                metric_config=_accuracy_metric(f'{desc} (%)'),
                score_details=ScoreDetails(
                    score=score,
                    details=_details(
                        {
                            'aggregation_level': level,
                            'split': 'pro',
                            'reported_by': reported_by,
                        }
                    ),
                ),
            )
        )
    return results, unmapped


def _evaluator_relationship(row: dict[str, Any]) -> EvaluatorRelationship:
    present_sources: set[str] = set()
    for split_name in ('validation', 'test', 'pro'):
        split_obj = row.get(split_name)
        if isinstance(split_obj, dict) and any(
            k != 'source' and v not in (None, '', '-')
            for k, v in split_obj.items()
        ):
            present_sources.add(
                'author' if split_obj.get('source') == 'author' else 'official'
            )
    if present_sources == {'author'}:
        return EvaluatorRelationship.first_party
    if present_sources == {'official'}:
        return EvaluatorRelationship.third_party
    return EvaluatorRelationship.other


def convert_row(
    *,
    row: dict[str, Any],
    retrieved_ts: str,
    registry: registry_mod.Registry,
    live_model_cache: dict[str, tuple[str | None, dict[str, str]]],
) -> tuple[EvaluationLog, str, str]:
    """Convert one MMMU leaderboard model row into an EvaluationLog."""
    info = row.get('info')
    if not isinstance(info, dict):
        raise ValueError('row.info must be an object')

    raw_name = require_identity(info.get('name'), 'info.name')
    row_type = require_identity(info.get('type'), 'info.type')
    if row_type not in MODEL_ROW_TYPES:
        raise ValueError(f'unsupported model row type {row_type!r}')

    raw_date = info.get('date')
    eval_date: str | None = None
    if isinstance(raw_date, str) and raw_date.strip() not in ('', '-'):
        candidate = raw_date.strip()
        if not _DATE_RE.fullmatch(candidate):
            raise ValueError(f'invalid info.date {raw_date!r}')
        eval_date = candidate
    date_token = eval_date or 'undated'

    # Record identity is keyed strictly on the stable raw source label and date.
    eval_id = f'{COLLECTION}/{slugify(raw_name)}/{date_token}'

    link = str(info.get('link') or '').strip() or None
    size_raw = str(info.get('size') or '').strip()
    model_size = size_raw if size_raw not in ('', '-') else None

    hf_pair = _parse_hf_model_link(link)
    provenance: dict[str, Any] = {}
    if hf_pair is not None:
        hf_org, hf_repo = hf_pair
        dev_res = registry.org(hf_org)
        developer = dev_res.canonical_id or hf_org
        model_id = f'{hf_org}/{hf_repo}'
        model_id_source = 'leaderboard_hf_link'
        model_id_verified = 'true'
        provenance.update(dev_res.provenance('developer'))
    elif registry.live and registry.enabled:
        live_id, live_prov = _resolve_live_model_id(raw_name, live_model_cache)
        provenance.update(live_prov)
        if live_id is not None:
            model_id = live_id
            developer = live_id.split('/')[0] if '/' in live_id else 'unattributed'
            model_id_source = 'eval_card_registry'
            model_id_verified = 'true'
        else:
            model_id = raw_name
            developer = 'unattributed'
            model_id_source = 'leaderboard_labels'
            model_id_verified = 'false'
    else:
        model_id = raw_name
        developer = 'unattributed'
        model_id_source = 'leaderboard_labels'
        model_id_verified = 'false'

    _, dev_dir, model_dir = datastore_path_components(
        COLLECTION, model_id, developer
    )

    results: list[EvaluationResult] = []
    unmapped_by_split: dict[str, dict[str, Any]] = {}
    for split_name in ('validation', 'test', 'pro'):
        split_obj = row.get(split_name)
        if not isinstance(split_obj, dict):
            continue
        split_res, unmapped = _split_results(
            split_name=split_name,
            split_obj=split_obj,
            eval_id=eval_id,
            eval_date=eval_date,
        )
        results.extend(split_res)
        if unmapped:
            unmapped_by_split[split_name] = unmapped

    if not results:
        raise ValueError(f'row {raw_name!r} has no numeric scores in any split')

    is_proprietary = row_type == 'proprietary'
    source_details: dict[str, Any] = {
        'leaderboard_url': SITE_URL,
        'leaderboard_json_url': DATA_URL,
        'paper_url_mmmu': PAPER_URL_MMMU,
        'paper_url_mmmu_pro': PAPER_URL_PRO,
        'model_link': link,
    }
    if unmapped_by_split:
        source_details['unmapped_source_fields'] = unmapped_by_split

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=eval_id,
        retrieved_timestamp=retrieved_ts,
        evaluation_timestamp=eval_date,
        source_metadata=SourceMetadata(
            source_name='MMMU Leaderboard',
            source_type='documentation',
            source_organization_name='MMMU Benchmark Team',
            source_organization_url=SITE_URL,
            evaluator_relationship=_evaluator_relationship(row),
            additional_details=_details(source_details),
        ),
        eval_library=EvalLibrary(name='unknown', version='unknown'),
        model_info=ModelInfo(
            name=raw_name,
            id=model_id,
            developer=developer,
            additional_details=_details(
                {
                    'deployment_type': 'externally_managed'
                    if is_proprietary
                    else 'unknown',
                    'model_availability': 'closed_weights'
                    if is_proprietary
                    else 'open_weights',
                    'model_id_verified': model_id_verified,
                    'model_id_source': model_id_source,
                    'source_model_type': row_type,
                    'reported_parameter_size': model_size,
                    **provenance,
                }
            ),
        ),
        evaluation_results=results,
    )
    return log, dev_dir, model_dir


def convert_payload(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert all model rows from an MMMU leaderboard JSON payload."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()
    rows = payload.get('leaderboardData')
    if not isinstance(rows, list):
        raise ValueError('MMMU payload is missing leaderboardData list')

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    live_cache: dict[str, tuple[str | None, dict[str, str]]] = {}
    seen_eval_ids: set[str] = set()

    for idx, row in enumerate(rows):
        ref = f'leaderboardData[{idx}]'
        if not isinstance(row, dict):
            failures.append(
                SourceRecordFailure(
                    source_ref=ref, reason='row is not an object'
                )
            )
            continue
        info = row.get('info')
        row_type = info.get('type') if isinstance(info, dict) else None
        raw_name = info.get('name') if isinstance(info, dict) else None
        label = str(raw_name or ref)

        if row_type in EXCLUDED_ROW_TYPES:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=label,
                    reason=(
                        f'non-model reference baseline (type={row_type!r})'
                    ),
                )
            )
            continue

        try:
            log, dev_dir, model_dir = convert_row(
                row=row,
                retrieved_ts=ts,
                registry=reg,
                live_model_cache=live_cache,
            )
            if log.evaluation_id in seen_eval_ids:
                raise ValueError(
                    f'duplicate evaluation_id {log.evaluation_id!r}'
                )
            seen_eval_ids.add(log.evaluation_id)
            outputs.append(
                EvaluationLogOutput(
                    eval_log=EvaluationLog.model_validate(log.model_dump()),
                    base_dir=output_dir,
                    developer=dev_dir,
                    model_name=model_dir,
                )
            )
        except Exception as err:
            failures.append(
                SourceRecordFailure(
                    source_ref=label,
                    reason=str(err),
                    source_record={'info': info},
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='MMMU leaderboardData',
                reason='converted 0 model records',
            )
        )
    return SourceConversionResult(
        source_name='MMMU Leaderboard',
        total_records=len(rows),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the official MMMU & MMMU-Pro leaderboard.'
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved leaderboard_data.json snapshot offline.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the fetched JSON payload outside --output-dir.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(OUTPUT_DIR),
        help=f'Collection directory (default: {OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--failure-report',
        type=Path,
        help='Write rejected or excluded rows here.',
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Skip eval-card-registry lookups and keep source organization slugs.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry in side-effect-free exact mode.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a freshness token for the current leaderboard and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = (
        load_payload(args.input_json)
        if args.input_json is not None
        else fetch_payload()
    )
    if args.emit_source_version:
        print(source_version(payload))
        return 0
    if args.save_raw_json is not None and _is_subpath(
        args.save_raw_json, args.output_dir
    ):
        raise SystemExit(
            '--save-raw-json must point outside --output-dir so the '
            'validator cannot mistake source JSON for evaluation data'
        )
    if args.save_raw_json is not None:
        args.save_raw_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_raw_json.write_text(
            json.dumps(payload, indent=2) + '\n', encoding='utf-8'
        )

    reg = registry_mod.Registry(
        enabled=not args.no_registry_resolve, live=args.registry_live
    )
    result = convert_payload(payload, args.output_dir, registry=reg)
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f'Generated {len(paths)} files in {args.output_dir}/')
    if result.failures or result.exclusions:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Provenance report: {report_path}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Convert the official CharXiv validation leaderboard to the Every Eval Ever schema.

Data source:
- Leaderboard: https://charxiv.github.io/
- Raw CSV: https://raw.githubusercontent.com/charxiv/charxiv.github.io/main/data/val_result.csv
- Paper: https://arxiv.org/abs/2406.18521 (NeurIPS 2024 Spotlight)
- Dataset: https://huggingface.co/datasets/princeton-nlp/CharXiv (validation split)

One ``EvaluationLog`` per model entry in ``val_result.csv``. Non-model reference
rows (``Human``, ``Random (GPT-4o)`` / ``Weight == "N/A"``) are recorded in
``SourceConversionResult.exclusions``.

Usage:
    uv run python -m every_eval_ever.adapters.charxiv.adapter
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

COLLECTION = 'charxiv'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
SITE_URL = 'https://charxiv.github.io/'
DATA_URL = (
    'https://raw.githubusercontent.com/'
    'charxiv/charxiv.github.io/main/data/val_result.csv'
)
PAPER_URL = 'https://arxiv.org/abs/2406.18521'
HF_REPO = 'princeton-nlp/CharXiv'
REASONING_SAMPLE_COUNT = 1000
DESCRIPTIVE_SAMPLE_COUNT = 4000
REGISTRY_RESOLVE_URL = f'{registry_mod.REGISTRY_BASE_URL}/api/v1/resolve'

EXPECTED_HEADER: tuple[str, ...] = (
    'Model',
    'Weight',
    'Size [V/L] (B)',
    'Overall',
    'TC',
    'TG',
    'NC',
    'NG',
    'Overall',
    'INEX',
    'ENUM',
    'PATT',
    'CNTG',
    'COMP',
)

VALID_WEIGHT_CATEGORIES = frozenset({'Proprietary', 'Open', 'Domain-specific'})

#: Positional reasoning question columns (indices 3..7).
REASONING_COLUMNS: tuple[tuple[int, str, str, str, int | None], ...] = (
    (
        3,
        'overall',
        'overall',
        'CharXiv validation reasoning overall accuracy',
        REASONING_SAMPLE_COUNT,
    ),
    (
        4,
        'tc',
        'reasoning_type:tc',
        'CharXiv validation reasoning Text-in-Chart (TC) accuracy',
        None,
    ),
    (
        5,
        'tg',
        'reasoning_type:tg',
        'CharXiv validation reasoning Text-in-General (TG) accuracy',
        None,
    ),
    (
        6,
        'nc',
        'reasoning_type:nc',
        'CharXiv validation reasoning Number-in-Chart (NC) accuracy',
        None,
    ),
    (
        7,
        'ng',
        'reasoning_type:ng',
        'CharXiv validation reasoning Number-in-General (NG) accuracy',
        None,
    ),
)

#: Positional descriptive question columns (indices 8..13).
DESCRIPTIVE_COLUMNS: tuple[tuple[int, str, str, str, int | None], ...] = (
    (
        8,
        'overall',
        'overall',
        'CharXiv validation descriptive overall accuracy',
        DESCRIPTIVE_SAMPLE_COUNT,
    ),
    (
        9,
        'inex',
        'descriptive_type:inex',
        'CharXiv validation descriptive Information Extraction (INEX) accuracy',
        None,
    ),
    (
        10,
        'enum',
        'descriptive_type:enum',
        'CharXiv validation descriptive Enumeration (ENUM) accuracy',
        None,
    ),
    (
        11,
        'patt',
        'descriptive_type:patt',
        'CharXiv validation descriptive Pattern Recognition (PATT) accuracy',
        None,
    ),
    (
        12,
        'cntg',
        'descriptive_type:cntg',
        'CharXiv validation descriptive Counting (CNTG) accuracy',
        None,
    ),
    (
        13,
        'comp',
        'descriptive_type:comp',
        'CharXiv validation descriptive Compositeness (COMP) accuracy',
        None,
    ),
)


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


def _is_non_model_baseline(model_name: str, weight: str) -> bool:
    if weight.upper() == 'N/A':
        return True
    lowered = model_name.strip().lower()
    return lowered in {'human', 'random'} or lowered.startswith('random (')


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


def parse_csv(text: str) -> list[list[str]]:
    """Parse ``val_result.csv`` and validate its exact 14-column header."""
    rows = [
        [cell.strip() for cell in row]
        for row in csv.reader(io.StringIO(text))
        if any(cell.strip() for cell in row)
    ]
    if not rows:
        raise ValueError('CharXiv CSV payload is empty')
    header = tuple(rows[0])
    if header != EXPECTED_HEADER:
        raise ValueError(
            f'Unexpected CharXiv CSV header {header!r}; '
            f'expected {EXPECTED_HEADER!r}'
        )
    return rows[1:]


def fetch_csv_text() -> str:
    """Fetch the live CharXiv validation leaderboard CSV."""
    text = fetch_text(
        DATA_URL,
        headers={'User-Agent': 'every-eval-ever/charxiv-adapter'},
    )
    # Validate header immediately so bad upstream responses fail fast.
    parse_csv(text)
    return text


def load_csv_text(path: Path) -> str:
    """Load a saved CharXiv ``val_result.csv`` snapshot from disk."""
    text = path.read_text(encoding='utf-8')
    parse_csv(text)
    return text


def source_version(rows: list[list[str]]) -> str:
    """Return a deterministic freshness token independent of row order."""
    model_rows = [
        row
        for row in rows
        if len(row) >= 2 and not _is_non_model_baseline(row[0], row[1])
    ]
    canonical = sorted(model_rows, key=lambda r: r[0])
    blob = json.dumps(canonical).encode('utf-8')
    return f'{len(model_rows)}:{hashlib.sha256(blob).hexdigest()[:16]}'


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


def convert_row(
    *,
    row: list[str],
    retrieved_ts: str,
    registry: registry_mod.Registry,
    live_model_cache: dict[str, tuple[str | None, dict[str, str]]],
) -> tuple[EvaluationLog, str, str]:
    """Convert one CharXiv CSV model row into an EvaluationLog."""
    if len(row) != len(EXPECTED_HEADER):
        raise ValueError(
            f'expected {len(EXPECTED_HEADER)} columns, got {len(row)}'
        )

    raw_name = require_identity(row[0], 'Model')
    weight = require_identity(row[1], 'Weight')
    if weight not in VALID_WEIGHT_CATEGORIES:
        raise ValueError(f'unsupported Weight category {weight!r}')

    size_raw = row[2].strip()
    model_size = size_raw if size_raw not in ('', '-', 'Unknown') else None

    eval_id = f'{COLLECTION}/{slugify(raw_name)}'

    provenance: dict[str, Any] = {}
    if registry.live and registry.enabled:
        live_id, live_prov = _resolve_live_model_id(raw_name, live_model_cache)
        provenance.update(live_prov)
        if live_id is not None:
            model_id = live_id
            developer = (
                live_id.split('/')[0] if '/' in live_id else 'unattributed'
            )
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

    source_data = SourceDataHf(
        dataset_name='charxiv',
        source_type='hf_dataset',
        hf_repo=HF_REPO,
        hf_split='validation',
    )

    results: list[EvaluationResult] = []
    for col_idx, slug, level, desc, n_samples in REASONING_COLUMNS:
        raw_val = row[col_idx]
        if raw_val in ('', '-', 'N/A'):
            continue
        score = _percent(raw_val, f'reasoning.{slug}')
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#validation.reasoning.{slug}',
                evaluation_name=f'charxiv.validation.reasoning.{slug}',
                source_data=source_data,
                metric_config=_accuracy_metric(f'{desc} (%)'),
                score_details=ScoreDetails(
                    score=score,
                    details=_details(
                        {
                            'aggregation_level': level,
                            'question_type': 'reasoning',
                            'split': 'validation',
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

    for col_idx, slug, level, desc, n_samples in DESCRIPTIVE_COLUMNS:
        raw_val = row[col_idx]
        if raw_val in ('', '-', 'N/A'):
            continue
        score = _percent(raw_val, f'descriptive.{slug}')
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#validation.descriptive.{slug}',
                evaluation_name=f'charxiv.validation.descriptive.{slug}',
                source_data=source_data,
                metric_config=_accuracy_metric(f'{desc} (%)'),
                score_details=ScoreDetails(
                    score=score,
                    details=_details(
                        {
                            'aggregation_level': level,
                            'question_type': 'descriptive',
                            'split': 'validation',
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

    if not results:
        raise ValueError(f'row {raw_name!r} has no numeric scores')

    if weight == 'Proprietary':
        deployment_type = 'externally_managed'
        model_availability = 'closed_weights'
    elif weight == 'Open':
        deployment_type = 'unknown'
        model_availability = 'open_weights'
    else:
        deployment_type = 'unknown'
        model_availability = 'unknown'

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=eval_id,
        retrieved_timestamp=retrieved_ts,
        source_metadata=SourceMetadata(
            source_name='CharXiv Leaderboard',
            source_type='documentation',
            source_organization_name='CharXiv Authors (Princeton NLP)',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.other,
            additional_details=_details(
                {
                    'leaderboard_url': SITE_URL,
                    'leaderboard_csv_url': DATA_URL,
                    'paper_url': PAPER_URL,
                }
            ),
        ),
        eval_library=EvalLibrary(name='unknown', version='unknown'),
        model_info=ModelInfo(
            name=raw_name,
            id=model_id,
            developer=developer,
            additional_details=_details(
                {
                    'deployment_type': deployment_type,
                    'model_availability': model_availability,
                    'model_id_verified': model_id_verified,
                    'model_id_source': model_id_source,
                    'source_weight_category': weight,
                    'reported_parameter_size_vl_b': model_size,
                    **provenance,
                }
            ),
        ),
        evaluation_results=results,
    )
    return log, dev_dir, model_dir


def convert_rows(
    rows: list[list[str]],
    output_dir: Path,
    *,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert all model rows from a parsed CharXiv CSV table."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    live_cache: dict[str, tuple[str | None, dict[str, str]]] = {}
    seen_eval_ids: set[str] = set()

    for idx, row in enumerate(rows, start=2):
        label = row[0] if row and row[0] else f'row[{idx}]'
        weight = row[1] if len(row) > 1 else ''
        if row and _is_non_model_baseline(row[0], weight):
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=label,
                    reason=(
                        f'non-model reference baseline (Weight={weight!r})'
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
                    source_record={'line': idx, 'row': row},
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='CharXiv val_result.csv',
                reason='converted 0 model records',
            )
        )
    return SourceConversionResult(
        source_name='CharXiv Leaderboard',
        total_records=len(rows),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the official CharXiv validation leaderboard.'
    )
    parser.add_argument(
        '--input-csv',
        type=Path,
        help='Replay a saved val_result.csv snapshot offline.',
    )
    parser.add_argument(
        '--save-raw-csv',
        type=Path,
        help='Save the fetched CSV outside --output-dir.',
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
    csv_text = (
        load_csv_text(args.input_csv)
        if args.input_csv is not None
        else fetch_csv_text()
    )
    rows = parse_csv(csv_text)
    if args.emit_source_version:
        print(source_version(rows))
        return 0
    if args.save_raw_csv is not None and _is_subpath(
        args.save_raw_csv, args.output_dir
    ):
        raise SystemExit(
            '--save-raw-csv must point outside --output-dir so the '
            'validator cannot mistake source files for evaluation data'
        )
    if args.save_raw_csv is not None:
        args.save_raw_csv.parent.mkdir(parents=True, exist_ok=True)
        args.save_raw_csv.write_text(csv_text, encoding='utf-8')

    reg = registry_mod.Registry(
        enabled=not args.no_registry_resolve, live=args.registry_live
    )
    result = convert_rows(rows, args.output_dir, registry=reg)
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

"""Convert the CRUXEval official leaderboard to the Every Eval Ever schema.

Data source:
- Official leaderboard: https://crux-eval.github.io/leaderboard.html
- Leaderboard CSV: https://crux-eval.github.io/data.csv
- Paper: https://arxiv.org/abs/2401.03065 (ICML 2024)
- Code & harness: https://github.com/facebookresearch/cruxeval
- Dataset: https://huggingface.co/datasets/cruxeval-org/cruxeval (800 functions,
  ``test`` split)

Fetches ``data.csv`` via ``every_eval_ever.helpers.fetch.fetch_csv`` (automatic
``raw_capture`` participation, zero extra dependencies) and emits one
``EvaluationLog`` per leaderboard row covering CRUXEval-I (input prediction:
``i@1``, ``i@5``) and CRUXEval-O (output prediction: ``o@1``, ``o@5``) on the
source ``[0.0, 100.0]`` percent scale.

Protocol notes published on the official leaderboard:
- ``pass@1`` scores are evaluated at ``temperature = 0.2`` and ``pass@5``
  scores at ``temperature = 0.8``, with ``n = 10`` generations per problem
  unless a row explicitly states ``(n=1)`` or ``(n=3)``.
- Rows with ``+cot`` evaluate chain-of-thought prompting
  (``generation_args.reasoning = True``) and share ``model_info.id`` and
  datastore directory with their direct-prompting counterparts while keeping
  distinct ``evaluation_id``s.
- Unreported cells (``-``, e.g. ``pass@5`` when ``n < 5``) are omitted rather
  than imputed.

Usage:
    uv run python -m every_eval_ever.adapters.cruxeval.adapter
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
from urllib.parse import urlparse

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    GenerationArgs,
    GenerationConfig,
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
from every_eval_ever.helpers.fetch import fetch_csv
from every_eval_ever.helpers.io import datastore_path_components

COLLECTION = 'cruxeval'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'

SITE_URL = 'https://crux-eval.github.io/leaderboard.html'
LEADERBOARD_CSV_URL = 'https://crux-eval.github.io/data.csv'
PAPER_URL = 'https://arxiv.org/abs/2401.03065'
CODE_URL = 'https://github.com/facebookresearch/cruxeval'
HF_DATASET_REPO = 'cruxeval-org/cruxeval'
HF_DATASET_SPLIT = 'test'
NUM_SAMPLES = 800
DEFAULT_GENERATIONS_PER_PROBLEM = 10

_MISSING_CELLS = frozenset({'', '-', '--', 'n/a', 'na', 'none'})

#: (csv_column, task_slug, task_label, metric_suffix, metric_id, metric_name, k, temp)
METRICS: tuple[tuple[str, str, str, str, str, str, int, float], ...] = (
    (
        'i@1',
        'input_prediction',
        'CRUXEval-I (input prediction)',
        'pass_at_1',
        'cruxeval.pass_at_1',
        'pass@1',
        1,
        0.2,
    ),
    (
        'i@5',
        'input_prediction',
        'CRUXEval-I (input prediction)',
        'pass_at_5',
        'cruxeval.pass_at_5',
        'pass@5',
        5,
        0.8,
    ),
    (
        'o@1',
        'output_prediction',
        'CRUXEval-O (output prediction)',
        'pass_at_1',
        'cruxeval.pass_at_1',
        'pass@1',
        1,
        0.2,
    ),
    (
        'o@5',
        'output_prediction',
        'CRUXEval-O (output prediction)',
        'pass_at_5',
        'cruxeval.pass_at_5',
        'pass@5',
        5,
        0.8,
    ),
)

_HF_MODEL_RE = re.compile(
    r'^https?://huggingface\.co/(?!blog/|datasets/|spaces/)([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)(?:/.*)?$'
)
_UNDER_VERIFICATION_RE = re.compile(
    r'\s*\(under verification\)\s*', re.IGNORECASE
)
_NUM_SAMPLES_RE = re.compile(r'\s*\(n\s*=\s*(\d+)\)\s*', re.IGNORECASE)
_COT_SUFFIX_RE = re.compile(r'\+cot$', re.IGNORECASE)


def slugify(value: str) -> str:
    """Lowercase a display label into a portable identifier slug."""
    cleaned = re.sub(r'[^a-z0-9._-]+', '-', value.strip().lower()).strip('-')
    return sanitize_filename(cleaned or 'unknown')


def _details(values: dict[str, Any]) -> dict[str, str]:
    return {
        k: v if isinstance(v, str) else json.dumps(v)
        for k, v in values.items()
        if v is not None
    }


def _is_subpath(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _percent(value: Any, field: str) -> float:
    raw = value.strip() if isinstance(value, str) else value
    try:
        numeric = float(raw) if isinstance(raw, str) else raw
    except ValueError as err:
        raise ValueError(f'{field} must be numeric, got {value!r}') from err
    score = require_finite_number(numeric, field)
    if not 0.0 <= score <= 100.0:
        raise ValueError(f'{field} must be between 0 and 100, got {value!r}')
    return score


def parse_model_label(
    raw_model: str,
) -> tuple[str, bool, int | None, bool]:
    """Parse a CRUXEval ``Model`` column label.

    Returns ``(base_name, is_cot, n_generations_override, under_verification)``.
    """
    text = raw_model.strip()
    under_verification = bool(_UNDER_VERIFICATION_RE.search(text))
    text = _UNDER_VERIFICATION_RE.sub(' ', text).strip()

    n_override: int | None = None
    n_match = _NUM_SAMPLES_RE.search(text)
    if n_match:
        n_override = int(n_match.group(1))
        text = _NUM_SAMPLES_RE.sub(' ', text).strip()

    is_cot = bool(_COT_SUFFIX_RE.search(text))
    if is_cot:
        text = _COT_SUFFIX_RE.sub('', text).strip()

    return text, is_cot, n_override, under_verification


def fetch_rows(url: str = LEADERBOARD_CSV_URL) -> list[dict[str, str]]:
    """Fetch live CRUXEval leaderboard rows via the shared CSV fetch helper."""
    rows = fetch_csv(
        url,
        headers={'User-Agent': 'every-eval-ever/cruxeval-adapter'},
    )
    if not rows:
        raise ValueError(f'{url} returned 0 CSV rows')
    return rows


def load_rows_json(path: Path) -> list[dict[str, Any]]:
    """Load a saved JSON snapshot of CRUXEval row dicts from disk."""
    loaded = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(loaded, list):
        raise ValueError(f'{path} JSON root must be a list of row objects')
    return loaded


def load_rows_csv(path: Path) -> list[dict[str, str]]:
    """Load a saved CRUXEval ``data.csv`` file from disk."""
    text = path.read_text(encoding='utf-8')
    return list(csv.DictReader(io.StringIO(text)))


def source_version(rows: list[dict[str, Any]]) -> str:
    """Return a deterministic freshness token over the leaderboard rows."""
    blob = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode(
        'utf-8'
    )
    return f'{len(rows)}:{hashlib.sha256(blob).hexdigest()[:16]}'


def _resolve_identity(
    base_name: str,
    link: str,
    *,
    registry: registry_mod.Registry,
) -> tuple[str, str, str | None, str, str, str, str, dict[str, str]]:
    """Resolve model identity and deployment metadata from CRUXEval row fields.

    Returns ``(model_id, developer, inference_platform, deployment_type,
    model_availability, id_source, id_verified, dev_prov)``.
    """
    clean_link = link.strip()

    # 1. Direct Hugging Face model repository URL is authoritative.
    hf_match = _HF_MODEL_RE.match(clean_link)
    if hf_match:
        hf_org, hf_repo = hf_match.group(1), hf_match.group(2)
        org_res = registry.org(hf_org)
        developer = org_res.canonical_id or hf_org
        return (
            f'{hf_org}/{hf_repo}',
            developer,
            None,
            'unknown',
            'open_weights',
            'leaderboard_hf_link',
            'true',
            org_res.provenance('developer'),
        )

    host = urlparse(clean_link).netloc.lower()
    base_slug = slugify(base_name)

    # 2. Known closed API providers identified by official model link host.
    if host.endswith('openai.com'):
        org_res = registry.org('openai')
        developer = org_res.canonical_id or 'openai'
        return (
            f'openai/{base_slug}',
            developer,
            'openai',
            'externally_managed',
            'closed_weights',
            'leaderboard_provider_link',
            'false',
            org_res.provenance('developer'),
        )

    if host.endswith('anthropic.com'):
        org_res = registry.org('anthropic')
        developer = org_res.canonical_id or 'anthropic'
        return (
            f'anthropic/{base_slug}',
            developer,
            'anthropic',
            'externally_managed',
            'closed_weights',
            'leaderboard_provider_link',
            'false',
            org_res.provenance('developer'),
        )

    if host.endswith(('deepmind.google', 'ai.google.dev', 'blog.google')):
        org_res = registry.org('google')
        developer = org_res.canonical_id or 'google'
        return (
            f'google/{base_slug}',
            developer,
            'google',
            'externally_managed',
            'closed_weights',
            'leaderboard_provider_link',
            'false',
            org_res.provenance('developer'),
        )

    # 3. Unattributed fallback (never guess an unknown developer).
    return (
        f'unattributed/{base_slug}',
        'unattributed',
        None,
        'unknown',
        'unknown',
        'leaderboard_labels',
        'false',
        {'developer_resolution': 'unattributed'},
    )


def convert_row(
    row: dict[str, Any],
    *,
    retrieved_ts: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one CRUXEval ``data.csv`` row into an ``EvaluationLog``."""
    if not isinstance(row, dict):
        raise ValueError('row must be a mapping')

    raw_model = require_identity(row.get('Model'), 'Model')
    link = str(row.get('link') or '').strip()

    base_name, is_cot, n_override, under_verification = parse_model_label(
        raw_model
    )
    if not base_name:
        raise ValueError(f'Model label {raw_model!r} has empty base model name')

    (
        model_id,
        developer,
        inference_platform,
        deployment_type,
        model_availability,
        id_source,
        id_verified,
        dev_prov,
    ) = _resolve_identity(base_name, link, registry=registry)

    eval_id = f'{COLLECTION}/{slugify(raw_model)}'
    n_generations = (
        n_override
        if n_override is not None
        else DEFAULT_GENERATIONS_PER_PROBLEM
    )
    n_generations_source = (
        'row_label' if n_override is not None else 'leaderboard_notes_default'
    )

    source_data = SourceDataHf(
        dataset_name='CRUXEval',
        source_type='hf_dataset',
        hf_repo=HF_DATASET_REPO,
        hf_split=HF_DATASET_SPLIT,
        additional_details=_details(
            {
                'leaderboard_url': SITE_URL,
                'paper_url': PAPER_URL,
                'code_url': CODE_URL,
            }
        ),
    )

    results: list[EvaluationResult] = []
    for (
        col,
        task_slug,
        task_label,
        metric_suffix,
        metric_id,
        metric_name,
        k_val,
        temp,
    ) in METRICS:
        raw_val = row.get(col)
        if raw_val is None:
            continue
        if (
            isinstance(raw_val, str)
            and raw_val.strip().lower() in _MISSING_CELLS
        ):
            continue
        score = _percent(raw_val, col)

        gen_cfg = GenerationConfig(
            generation_args=GenerationArgs(
                temperature=temp,
                reasoning=is_cot,
            ),
            additional_details=_details(
                {
                    'prompting_strategy': 'cot' if is_cot else 'direct',
                    'num_generations_per_problem': n_generations,
                    'num_generations_source': n_generations_source,
                    'raw_model_label': raw_model,
                    'verification_status': (
                        'under_verification' if under_verification else None
                    ),
                }
            ),
        )

        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#{task_slug}.{metric_suffix}',
                evaluation_name=f'{COLLECTION}.{task_slug}.{metric_suffix}',
                source_data=source_data,
                metric_config=MetricConfig(
                    evaluation_description=(
                        f'{task_label} {metric_name} (percentage in [0, 100]) '
                        f'across {NUM_SAMPLES} Python functions at T={temp}.'
                    ),
                    metric_id=metric_id,
                    metric_name=metric_name,
                    metric_kind='pass_at_k',
                    metric_unit='percent',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=0.0,
                    max_score=100.0,
                    additional_details=_details(
                        {
                            'k': k_val,
                            'task': task_slug,
                            'source_column': col,
                        }
                    ),
                ),
                score_details=ScoreDetails(
                    score=score,
                    uncertainty=Uncertainty(num_samples=NUM_SAMPLES),
                    details=_details(
                        {
                            'task': task_slug,
                            'source_column': col,
                            'prompting_strategy': 'cot' if is_cot else 'direct',
                            'temperature': temp,
                            'num_generations_per_problem': n_generations,
                            'verification_status': (
                                'under_verification'
                                if under_verification
                                else None
                            ),
                        }
                    ),
                ),
                generation_config=gen_cfg,
            )
        )

    if not results:
        raise ValueError('row produced 0 numeric evaluation results')

    model_info = ModelInfo(
        name=raw_model,
        id=model_id,
        developer=developer,
        inference_platform=inference_platform,
        additional_details=_details(
            {
                'deployment_type': deployment_type,
                'model_availability': model_availability,
                'model_id_verified': id_verified,
                'model_id_source': id_source,
                'base_model_label': base_name,
                'model_url': link or None,
                'verification_status': (
                    'under_verification' if under_verification else None
                ),
                **dev_prov,
            }
        ),
    )

    _, dev_dir, model_dir = datastore_path_components(
        COLLECTION, model_info.id, model_info.developer
    )

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=eval_id,
        retrieved_timestamp=retrieved_ts,
        source_metadata=SourceMetadata(
            source_name='CRUXEval official leaderboard',
            source_type='documentation',
            source_organization_name='Meta AI & MIT (CRUXEval Authors)',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': SITE_URL,
                    'leaderboard_csv_url': LEADERBOARD_CSV_URL,
                    'paper_url': PAPER_URL,
                    'code_url': CODE_URL,
                    'hf_dataset': HF_DATASET_REPO,
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='cruxeval',
            version='unknown',
            additional_details=_details(
                registry.harness('cruxeval').provenance('harness')
            ),
        ),
        model_info=model_info,
        evaluation_results=results,
    )
    return log, dev_dir, model_dir


def convert_rows(
    rows: list[dict[str, Any]],
    output_dir: Path,
    *,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every row in CRUXEval ``data.csv``."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    seen_eval_ids: set[str] = set()

    for idx, row in enumerate(rows):
        source_ref = (
            str(row.get('Model')).strip()
            if isinstance(row, dict) and row.get('Model')
            else f'row[{idx}]'
        )
        try:
            log, dev_dir, model_dir = convert_row(
                row,
                retrieved_ts=ts,
                registry=reg,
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
                    source_ref=source_ref,
                    reason=str(err),
                    source_record=dict(row) if isinstance(row, dict) else None,
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='CRUXEval leaderboard',
                reason='converted 0 model records',
            )
        )
    return SourceConversionResult(
        source_name='CRUXEval official leaderboard',
        total_records=len(rows),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the CRUXEval official leaderboard.'
    )
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved JSON list of CRUXEval row dicts offline.',
    )
    input_group.add_argument(
        '--input-csv',
        type=Path,
        help='Replay a saved CRUXEval data.csv file offline.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the fetched rows as JSON outside --output-dir.',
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
        help='Skip eval-card-registry lookups and keep source developer labels.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry for values the snapshot lacks.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a freshness token for the current leaderboard and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input_json is not None:
        rows: list[dict[str, Any]] = load_rows_json(args.input_json)
    elif args.input_csv is not None:
        rows = load_rows_csv(args.input_csv)
    else:
        rows = fetch_rows()

    if args.emit_source_version:
        print(source_version(rows))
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
            json.dumps(rows, indent=2) + '\n', encoding='utf-8'
        )

    reg = registry_mod.Registry(
        enabled=not args.no_registry_resolve, live=args.registry_live
    )
    result = convert_rows(
        rows,
        args.output_dir,
        registry=reg,
    )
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

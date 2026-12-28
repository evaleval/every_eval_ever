"""Convert the official MathVista leaderboard to the Every Eval Ever schema.

Data source:
- Leaderboard: https://mathvista.github.io/
- Raw JS data: https://raw.githubusercontent.com/mathvista/mathvista.github.io/main/data/results/model_scores.js
- Paper: https://arxiv.org/abs/2310.02255 (ICLR 2024 Oral)
- Dataset: https://huggingface.co/datasets/AI4Math/MathVista (testmini split, 1,000 samples)

One ``EvaluationLog`` per model entry in ``score_table``. Non-model reference
baselines (``Human Performance*``, ``Random Chance``) are recorded in
``SourceConversionResult.exclusions``.

Usage:
    uv run python -m every_eval_ever.adapters.mathvista.adapter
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

COLLECTION = 'mathvista'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
SITE_URL = 'https://mathvista.github.io/'
DATA_URL = (
    'https://raw.githubusercontent.com/'
    'mathvista/mathvista.github.io/main/data/results/model_scores.js'
)
PAPER_URL = 'https://arxiv.org/abs/2310.02255'
HF_REPO = 'AI4Math/MathVista'
TESTMINI_SAMPLE_COUNT = 1000
REGISTRY_RESOLVE_URL = f'{registry_mod.REGISTRY_BASE_URL}/api/v1/resolve'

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

#: Official MathVista task-type columns rendered by the testmini leaderboard.
TASK_METRICS: tuple[tuple[str, str, str], ...] = (
    ('FQA', 'fqa', 'Figure Question Answering (FQA)'),
    ('GPS', 'gps', 'Geometry Problem Solving (GPS)'),
    ('MWP', 'mwp', 'Math Word Problem (MWP)'),
    ('TQA', 'tqa', 'Textbook Question Answering (TQA)'),
    ('VQA', 'vqa', 'Visual Question Answering (VQA)'),
)

#: Official MathVista mathematical-reasoning columns rendered by the leaderboard.
REASONING_METRICS: tuple[tuple[str, str, str], ...] = (
    ('ALG', 'alg', 'Algebraic Reasoning (ALG)'),
    ('ARI', 'ari', 'Arithmetic Reasoning (ARI)'),
    ('GEO', 'geo', 'Geometry Reasoning (GEO)'),
    ('LOG', 'log', 'Logical Reasoning (LOG)'),
    ('NUM', 'num', 'Numeric Commonsense (NUM)'),
    ('SCI', 'sci', 'Scientific Reasoning (SCI)'),
    ('STA', 'sta', 'Statistical Reasoning (STA)'),
)

_KNOWN_ROW_KEYS = frozenset(
    {
        'Model',
        'Method',
        'Source',
        'Date',
        'ALL',
        *(k for k, _, _ in TASK_METRICS),
        *(k for k, _, _ in REASONING_METRICS),
    }
)

_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_JS_ASSIGN_RE = re.compile(
    r'^\s*(?:(?:var|let|const)\s+)?score_table\s*=\s*', re.ASCII
)
_MEDAL_RE = re.compile(r'[\U0001F947\U0001F948\U0001F949\u2b50\u2728]+')
_METHOD_TOKEN_RE = re.compile(r'[A-Za-z0-9_+/\-]+')
_ALNUM_RE = re.compile(r'[^a-z0-9]+')


def slugify(value: str) -> str:
    """Lowercase a display label into a portable identifier slug."""
    expanded = value.strip().lower().replace('+', '-plus-')
    cleaned = re.sub(r'[^a-z0-9._-]+', '-', expanded).strip('-')
    return sanitize_filename(cleaned or 'unknown')


def clean_model_name(raw_name: str) -> str:
    """Strip transient leaderboard rank medal icons and surrounding whitespace."""
    cleaned = _MEDAL_RE.sub('', raw_name)
    return re.sub(r'\s+', ' ', cleaned).strip()


def _normalize_alnum(value: str) -> str:
    return _ALNUM_RE.sub('', value.lower())


def _is_non_model_baseline(clean_name: str, method: str | None) -> bool:
    lowered = clean_name.lower().rstrip('*').strip()
    if lowered in {'human performance', 'human', 'random chance', 'random'}:
        return True
    if method == '-' and (
        lowered.startswith('human') or lowered.startswith('random')
    ):
        return True
    return False


def _clean_method(raw_method: Any) -> str | None:
    if not isinstance(raw_method, str):
        return None
    stripped = raw_method.strip()
    if stripped in ('', '-'):
        return None
    tokens = _METHOD_TOKEN_RE.findall(stripped)
    return ' '.join(tokens) if tokens else stripped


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


def _parse_matching_hf_model_link(
    link: str | None, clean_name: str
) -> tuple[str, str] | None:
    """Extract ``(org, repo)`` from a Hugging Face model URL only when it
    matches ``clean_name``.

    Upstream MathVista rows occasionally share another model's Hugging Face
    link (e.g. a sibling release page); checking normalized name agreement
    prevents misattributing two distinct models to the same repository id.
    """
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
    norm_name = _normalize_alnum(clean_name)
    norm_repo = _normalize_alnum(repo)
    if not norm_name or not norm_repo:
        return None
    if norm_name == norm_repo:
        return org, repo
    # Accept truncated display names (e.g. "Phi-4-multimodal-ins" ->
    # "Phi-4-multimodal-instruct") when the prefix is long and unambiguous.
    if len(norm_name) >= 12 and norm_repo.startswith(norm_name):
        return org, repo
    return None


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


def parse_model_scores_js(text: str) -> dict[str, Any]:
    """Parse ``model_scores.js`` (or a plain JSON object) into a mapping."""
    stripped = text.strip()
    if stripped.startswith('{'):
        body = stripped
    else:
        body = _JS_ASSIGN_RE.sub('', stripped, count=1).strip()
        if body.endswith(';'):
            body = body[:-1].strip()
    loaded = json.loads(body)
    if not isinstance(loaded, dict):
        raise ValueError(
            'MathVista score_table payload must decode to a JSON object'
        )
    return loaded


def fetch_payload() -> dict[str, Any]:
    """Fetch the live MathVista leaderboard JS payload."""
    text = fetch_text(
        DATA_URL,
        headers={'User-Agent': 'every-eval-ever/mathvista-adapter'},
    )
    return parse_model_scores_js(text)


def load_payload(path: Path) -> dict[str, Any]:
    """Load a saved MathVista ``model_scores.js`` or JSON snapshot from disk."""
    return parse_model_scores_js(path.read_text(encoding='utf-8'))


def source_version(payload: dict[str, Any]) -> str:
    """Return a deterministic freshness token independent of rank keys."""
    if not isinstance(payload, dict):
        raise ValueError('MathVista payload must be a dict')
    model_rows: list[dict[str, Any]] = []
    dates: list[str] = []
    for row in payload.values():
        if not isinstance(row, dict):
            continue
        raw_name = row.get('Model')
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        cleaned = clean_model_name(raw_name)
        method = row.get('Method')
        if _is_non_model_baseline(
            cleaned, method if isinstance(method, str) else None
        ):
            continue
        normalized_row = dict(row)
        normalized_row['Model'] = cleaned
        model_rows.append(normalized_row)
        raw_date = row.get('Date')
        if isinstance(raw_date, str) and _DATE_RE.fullmatch(raw_date.strip()):
            dates.append(raw_date.strip())
    latest = max(dates) if dates else 'undated'
    canonical = sorted(
        model_rows,
        key=lambda r: (str(r.get('Model') or ''), str(r.get('Date') or '')),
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


def convert_row(
    *,
    rank_key: str,
    row: dict[str, Any],
    retrieved_ts: str,
    registry: registry_mod.Registry,
    live_model_cache: dict[str, tuple[str | None, dict[str, str]]],
) -> tuple[EvaluationLog, str, str]:
    """Convert one MathVista ``score_table`` row into an EvaluationLog."""
    raw_name = require_identity(row.get('Model'), 'Model')
    display_name = clean_model_name(raw_name)
    if not display_name:
        raise ValueError(f'empty normalized model name from {raw_name!r}')

    raw_date = row.get('Date')
    eval_date: str | None = None
    if isinstance(raw_date, str) and raw_date.strip() not in ('', '-'):
        candidate = raw_date.strip()
        if not _DATE_RE.fullmatch(candidate):
            raise ValueError(f'invalid Date {raw_date!r}')
        eval_date = candidate
    date_token = eval_date or 'undated'

    eval_id = f'{COLLECTION}/{slugify(display_name)}/{date_token}'

    source_url = str(row.get('Source') or '').strip() or None
    raw_method = str(row.get('Method') or '').strip() or None
    method_category = _clean_method(raw_method)

    hf_pair = _parse_matching_hf_model_link(source_url, display_name)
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
        live_id, live_prov = _resolve_live_model_id(
            display_name, live_model_cache
        )
        provenance.update(live_prov)
        if live_id is not None:
            model_id = live_id
            developer = (
                live_id.split('/')[0] if '/' in live_id else 'unattributed'
            )
            model_id_source = 'eval_card_registry'
            model_id_verified = 'true'
        else:
            model_id = display_name
            developer = 'unattributed'
            model_id_source = 'leaderboard_labels'
            model_id_verified = 'false'
    else:
        model_id = display_name
        developer = 'unattributed'
        model_id_source = 'leaderboard_labels'
        model_id_verified = 'false'

    _, dev_dir, model_dir = datastore_path_components(
        COLLECTION, model_id, developer
    )

    source_data = SourceDataHf(
        dataset_name='mathvista',
        source_type='hf_dataset',
        hf_repo=HF_REPO,
        hf_split='testmini',
    )

    results: list[EvaluationResult] = []
    if row.get('ALL') not in (None, '', '-'):
        score = _percent(row['ALL'], 'ALL')
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#testmini.all',
                evaluation_name='mathvista.testmini.all',
                source_data=source_data,
                evaluation_timestamp=eval_date,
                metric_config=_accuracy_metric(
                    'MathVista testmini overall accuracy (%)'
                ),
                score_details=ScoreDetails(
                    score=score,
                    details=_details(
                        {
                            'aggregation_level': 'overall',
                            'split': 'testmini',
                            'method_category': method_category,
                        }
                    ),
                    uncertainty=Uncertainty(num_samples=TESTMINI_SAMPLE_COUNT),
                ),
            )
        )

    for src_key, slug, label in TASK_METRICS:
        raw_val = row.get(src_key)
        if raw_val in (None, '', '-'):
            continue
        score = _percent(raw_val, src_key)
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#testmini.{slug}',
                evaluation_name=f'mathvista.testmini.{slug}',
                source_data=source_data,
                evaluation_timestamp=eval_date,
                metric_config=_accuracy_metric(
                    f'MathVista testmini {label} accuracy (%)'
                ),
                score_details=ScoreDetails(
                    score=score,
                    details=_details(
                        {
                            'aggregation_level': f'task:{slug}',
                            'split': 'testmini',
                            'method_category': method_category,
                        }
                    ),
                ),
            )
        )

    for src_key, slug, label in REASONING_METRICS:
        raw_val = row.get(src_key)
        if raw_val in (None, '', '-'):
            continue
        score = _percent(raw_val, src_key)
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#testmini.{slug}',
                evaluation_name=f'mathvista.testmini.{slug}',
                source_data=source_data,
                evaluation_timestamp=eval_date,
                metric_config=_accuracy_metric(
                    f'MathVista testmini {label} accuracy (%)'
                ),
                score_details=ScoreDetails(
                    score=score,
                    details=_details(
                        {
                            'aggregation_level': f'reasoning:{slug}',
                            'split': 'testmini',
                            'method_category': method_category,
                        }
                    ),
                ),
            )
        )

    if not results:
        raise ValueError(f'row {display_name!r} has no numeric scores')

    unmapped = {k: v for k, v in row.items() if k not in _KNOWN_ROW_KEYS}
    source_details: dict[str, Any] = {
        'leaderboard_url': SITE_URL,
        'leaderboard_data_url': DATA_URL,
        'paper_url': PAPER_URL,
        'source_url': source_url,
        'source_rank_key': rank_key,
    }
    if unmapped:
        source_details['unmapped_source_fields'] = unmapped

    model_details: dict[str, Any] = {
        'deployment_type': 'unknown',
        'model_availability': 'open_weights'
        if hf_pair is not None
        else 'unknown',
        'model_id_verified': model_id_verified,
        'model_id_source': model_id_source,
        'method_category': method_category,
        'source_method_label': raw_method,
        **provenance,
    }
    if raw_name != display_name:
        model_details['raw_source_model_label'] = raw_name

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=eval_id,
        retrieved_timestamp=retrieved_ts,
        evaluation_timestamp=eval_date,
        source_metadata=SourceMetadata(
            source_name='MathVista Leaderboard',
            source_type='documentation',
            source_organization_name='MathVista Team',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.other,
            additional_details=_details(source_details),
        ),
        eval_library=EvalLibrary(name='unknown', version='unknown'),
        model_info=ModelInfo(
            name=display_name,
            id=model_id,
            developer=developer,
            additional_details=_details(model_details),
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
    """Convert all model rows from a MathVista ``score_table`` payload."""
    if not isinstance(payload, dict):
        raise ValueError('MathVista payload must be a JSON object')
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    live_cache: dict[str, tuple[str | None, dict[str, str]]] = {}
    seen_eval_ids: set[str] = set()

    for rank_key, row in payload.items():
        ref = f'score_table[{rank_key!r}]'
        if not isinstance(row, dict):
            failures.append(
                SourceRecordFailure(
                    source_ref=ref, reason='row is not an object'
                )
            )
            continue

        raw_name = row.get('Model')
        method = row.get('Method')
        cleaned = (
            clean_model_name(raw_name) if isinstance(raw_name, str) else ''
        )
        label = cleaned or ref

        if cleaned and _is_non_model_baseline(
            cleaned, method if isinstance(method, str) else None
        ):
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=label,
                    reason='non-model reference baseline',
                )
            )
            continue

        try:
            log, dev_dir, model_dir = convert_row(
                rank_key=str(rank_key),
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
                    source_record={'rank_key': str(rank_key), 'row': row},
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='MathVista score_table',
                reason='converted 0 model records',
            )
        )
    return SourceConversionResult(
        source_name='MathVista Leaderboard',
        total_records=len(payload),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the official MathVista leaderboard.'
    )
    parser.add_argument(
        '--input-js',
        type=Path,
        help='Replay a saved model_scores.js (or JSON) snapshot offline.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the parsed score_table JSON outside --output-dir.',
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
        load_payload(args.input_js)
        if args.input_js is not None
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

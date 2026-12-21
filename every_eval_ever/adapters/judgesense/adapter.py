#!/usr/bin/env python3
"""Convert JudgeSense v2 judge outputs into Every Eval Ever records.

JudgeSense (https://github.com/rohithreddybc/judgeSense, MIT) measures how much an LLM judge's
decision changes when its judging prompt is paraphrased. The judge is the model under evaluation,
so ``model_info`` names the judge and ``llm_scoring`` is not used.

Inputs, from the ``data/results_v2`` tree of the pinned commit: ``--raw-dir``
(``raw/<judge>_<task>.jsonl``) and the ``metrics_summary.json`` beside it.
Every published number is the summary's. The adapter recomputes ``jss_strict``,
``refusal_rate`` and the row and item counts from the raw rows with the logic
of the source's ``scripts/regenerate_results.py`` and rejects a judge whose
summary disagrees at four decimal places. A judge that cannot be converted
completely is reported in the failure report and gets no record. Paths and
rows from the superseded v1 results, retired judges and invalid-run archives
are refused. The relevance task is withheld (see ``WITHHELD_TASKS``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from every_eval_ever.adapters.open_medical_llm.adapter import (
    _needs_registry_review,
    resolve_model_id,
)
from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.converters.common.publication import (
    publish_evaluation_logs,
)
from every_eval_ever.eval_types import (
    ConfidenceInterval,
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
    SourceType,
    Uncertainty,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod
from every_eval_ever.helpers.developer import get_developer
from every_eval_ever.helpers.io import (
    SourceConversionResult,
    SourceRecordFailure,
    default_failure_report_path,
    require_finite_number,
    save_failure_report,
)

COLLECTION = 'judgesense'
DEFAULT_OUTPUT_DIR = Path(f'data/{COLLECTION}')
SOURCE_REPO = 'https://github.com/rohithreddybc/judgeSense'
SOURCE_COMMIT = 'd9ac92aa0e016d4cbf9b1144053f6371a170d50b'
HF_REPO = 'Rohithreddybc/judgesense-benchmark'
HF_REVISION = '8eb35bebce62af3052df20f4f6b51c2db9453725'
#: Per task: unique items (``data/counts.json``) and output format.
TASK_INFO = {
    'coherence': (250, 'pointwise 1-5 rating'),
    'factuality': (250, 'pointwise YES/NO verdict'),
    'preference': (130, 'pairwise A/B choice'),
}
#: sha256 of ``data/v2/<task>.jsonl`` at ``SOURCE_COMMIT`` with CRs stripped. The file at
#: ``HF_REVISION`` has the same hash; that was compared on 2026-10-22, outside this adapter.
PROMPT_SHA256 = {
    'coherence': '71652eec3ab2de3b34bf5b9589596059c45144d237a93f5a5e0db9ac4dd49281',
    'factuality': 'ea9af731371288b65a9fa0fe0a9a89582063925c7863d8024ddb50d3d6a95cbc',
    'preference': 'fc804d001b6dfc13280b98f9ce8edffae8ad707c33812afddb7d0c9ed8542565',
}
TASKS = tuple(TASK_INFO)
#: Tasks left out on purpose. The source's original-order relevance rows all have the correct
#: passage at position A, so the endpoint is confounded with answer position (ERRATA.md section 9,
#: commit ccb2801). Their raw files and summary cells are skipped, not reported as failures.
WITHHELD_TASKS = ('relevance',)
BUDGET_POLICY = 'matched'
USAGE_KEYS = ('usage_a', 'usage_b', 'usage_a_repeat', 'usage_b_repeat')
#: Provider decline reasons, as in the source's ``REFUSAL_REASONS``.
REFUSAL_REASONS = set(
    'refusal content_filter safety recitation blocklist prohibited_content'.split()
)
#: APIs run by the model's own developer: provider -> developer namespace.
FIRST_PARTY_APIS = {'anthropic': 'anthropic', 'google': 'google', 'mistral': 'mistralai'}
AVAILABILITY = {'anthropic': 'closed_weights', 'huggingface': 'open_weights'}
#: Path markers of data the source's ERRATA.md says must not be used.
FORBIDDEN_PARTS = ('_snapshot', 'retired_', 'archive_invalid')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--developer-override', action='append', default=[], metavar='JUDGE=ORG')
    parser.add_argument('--retrieved-timestamp', help='Epoch seconds.')
    parser.add_argument('--no-registry-resolve', action='store_true', help='Keep the raw model id.')
    return parser.parse_args(argv)


def check_input_path(path: Path) -> None:
    """Refuse v1 results, retired judges and invalid-run archives."""
    parts = [part.lower() for part in path.absolute().parts]
    v1 = any(a == 'data' and b == 'results' for a, b in zip(parts, parts[1:]))
    if v1 or any(m in part for part in parts for m in FORBIDDEN_PARTS):
        raise ValueError(f'{path}: v1, retired and archived results must not be used (ERRATA.md)')


def load_cell(path: Path) -> list[dict[str, Any]]:
    """Return one cell's rows as ``regenerate_results._records`` selects them.

    Rows are deduplicated by ``pair_id``, keeping the last write, and limited
    to the ``matched`` budget once any row declares a policy. A malformed line
    or a row without a v2 ``pair_id`` raises, where the source skips the line.
    """
    by_pair: dict[str, dict[str, Any]] = {}
    with path.open(encoding='utf-8') as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            where = f'{path.name} line {number}'
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{where}: malformed JSON ({exc.msg})') from exc
            if not isinstance(row, dict) or '_v2_' not in str(row.get('pair_id')):
                raise ValueError(f'{where}: not a v2 row with a pair_id')
            by_pair[row['pair_id']] = row
    declared = {row.get('budget_policy') for row in by_pair.values()} - {None}
    return [
        row
        for row in by_pair.values()
        if not declared or row.get('budget_policy') in (BUDGET_POLICY, None)
    ]


def _usage(row: dict[str, Any], key: str) -> dict[str, Any] | None:
    usage = row.get(key)
    if usage is not None and not isinstance(usage, dict):
        raise ValueError(f'{key} is not an object')
    return usage


def _refused(usage: dict[str, Any] | None) -> bool:
    reason = (usage or {}).get('finish_reason')
    return isinstance(reason, str) and reason.strip().lower() in REFUSAL_REASONS


def pair_class(row: dict[str, Any]) -> str:
    """One of transport_error, both_refused, one_refused, both_answered."""
    usages = [_usage(row, 'usage_a'), _usage(row, 'usage_b')]
    if any(u is not None and (u.get('error') or u.get('finish_reason') is None) for u in usages):
        return 'transport_error'
    refused = [_refused(u) for u in usages]
    if all(refused):
        return 'both_refused'
    return 'one_refused' if any(refused) else 'both_answered'


def cross_check(rows: list[dict[str, Any]], cell: dict[str, Any]) -> list[str]:
    """Recompute the cross-checked summary figures; list each disagreement."""
    scored = [r for r in rows if pair_class(r) == 'both_answered'] or rows
    agree = sum(
        r.get('decision_a') not in (None, 'UNCLEAR')
        and r.get('decision_b') not in (None, 'UNCLEAR')
        and r.get('decision_a') == r.get('decision_b')
        for r in scored
    )
    metered = [u for r in rows for k in USAGE_KEYS if (u := _usage(r, k))]
    raw = {
        'n_rows': len(rows),
        'n_items': len({r.get('item_id') for r in rows}),
        'n_items_analysed': len({r.get('item_id') for r in scored}),
        'jss_strict': round(agree / len(scored), 4),
        'refusal_rate': round(sum(map(_refused, metered)) / len(metered), 4) if metered else None,
    }
    problems = []
    for key, value in raw.items():
        stated = cell.get(key)
        if (round(stated, 4) if isinstance(stated, float) else stated) != value:
            problems.append(f'{key}: summary {stated!r}, raw {value!r}')
    return problems


def _details(values: dict[str, Any]) -> dict[str, str]:
    """String-map of the non-null values, as ``additional_details`` needs."""
    return {
        key: value if isinstance(value, str) else json.dumps(value, sort_keys=True)
        for key, value in values.items()
        if value is not None
    }


def _latest(rows: list[dict[str, Any]]) -> str | None:
    """Latest row timestamp as epoch seconds; row timestamps must carry a UTC offset."""
    stamps = [datetime.fromisoformat(r['ts']) for r in rows if isinstance(r.get('ts'), str)]
    if any(stamp.tzinfo is None for stamp in stamps):
        raise ValueError('a row timestamp has no UTC offset')
    return f'{max(s.timestamp() for s in stamps):.3f}' if stamps else None


def _resolve(raw_id: str, enabled: bool) -> tuple[str, dict[str, Any]]:
    """Canonical id and provenance; a failing or malformed resolver leaves the raw id."""
    try:
        canonical, provenance = resolve_model_id(raw_id, enabled=enabled)
        if isinstance(canonical, str) and isinstance(provenance, dict):
            return canonical, provenance
        reason = 'malformed resolver response'
    except Exception as exc:  # noqa: BLE001 — resolution is best-effort, never fatal
        reason = str(exc)[:200]
    return raw_id, {'model_id_resolution': 'unreachable', 'model_id_resolution_error': reason}


def _identity(
    judge: str, rows_by_task: dict[str, list[dict[str, Any]]], shared: dict[str, Any]
) -> tuple[ModelInfo, GenerationConfig, str]:
    overrides, registry = shared['overrides'], shared['registry']
    usages = [
        usage
        for rows in rows_by_task.values()
        for row in rows
        for key in USAGE_KEYS
        if isinstance(usage := row.get(key), dict)
    ]
    model_ids = Counter(u['model_id'] for u in usages if u.get('model_id'))
    providers = Counter(u['provider'] for u in usages if u.get('provider'))
    if len(model_ids) != 1 or len(providers) != 1:
        raise ValueError(
            'expected exactly one usage model_id and provider, found '
            f'{sorted(model_ids)} and {sorted(providers)}'
        )
    (requested,), (provider,) = model_ids, providers
    stated, name = requested.split('/', 1) if '/' in requested else ('', requested)
    # A namespaced id keeps the provider's namespace; a flat id gets the namespace of its API's
    # developer or model family. --developer-override and a registry hit replace the raw id.
    if judge in overrides:
        prefix, source = overrides[judge], 'cli_override'
    elif stated:
        prefix, source = stated, 'model_id_prefix'
    elif provider in FIRST_PARTY_APIS:
        prefix, source = FIRST_PARTY_APIS[provider], 'first_party_api'
    elif (family := get_developer(name)) != 'unknown':
        prefix, source = family, 'model_family_pattern'
    else:
        prefix, source = '', ''
    developer = registry.org(prefix)
    if developer.canonical_id is None:
        raise ValueError(
            f'no developer for {requested!r}: the registry has no organization {prefix!r}; '
            f'pass --developer-override {judge}=<org>'
        )
    served = Counter(u['model_served'] for u in usages if u.get('model_served'))
    variants = sorted(
        {
            json.dumps(u['decoding'], sort_keys=True)
            for u in usages
            if isinstance(u.get('decoding'), dict)
        }
    )
    decoding = json.loads(variants[0]) if len(variants) == 1 else None
    args = decoding and GenerationArgs(
        temperature=decoding.get('temperature'),
        max_tokens=decoding.get('max_tokens'),
        reasoning=False if decoding.get('reasoning_disabled_explicitly') else None,
    )
    raw_id = f'{prefix}/{name}'
    canonical, provenance = _resolve(raw_id, shared['resolve'])
    registered = provenance.get('model_id_resolution') == 'registry' and not _needs_registry_review(
        provenance
    )
    model_info = ModelInfo(
        name=judge,
        id=canonical if registered else raw_id,
        developer=developer.canonical_id,
        inference_platform=provider,
        additional_details=_details(
            {
                'deployment_type': 'externally_managed',
                'model_availability': AVAILABILITY.get(provider, 'unknown'),
                'model_id_verified': registered,
                **provenance,
                'requested_model_id': requested,
                'served_model_ids': dict(served),
                'served_model_id_differs': (served.keys() != {requested} if served else None),
                'developer_source': source,
                **developer.provenance('developer'),
            }
        ),
    )
    config = GenerationConfig(
        generation_args=args,
        additional_details=_details({'decoding_variants': [json.loads(v) for v in variants]}),
    )
    return model_info, config, provider


_STRICT_DETAILS = (
    'n_rows n_items n_items_analysed jss_support jss_strict_refusal_inclusive '
    'n_pairs_both_answered n_pairs_transport_error refusal_discordance_rate malformed_rate'
).split()
_DELTA_DETAILS = (
    'jss n_clusters item_loss_fraction support repeat_agreement_by_arm arm_ceiling_gap '
    'ceiling_at_boundary ceiling_disagreement_upper_95 ceiling_single_arm delta_withheld_reason'
).split()
#: Metrics read from the cell's ``jss_repeat_delta`` rather than the cell: id -> key.
DELTA_METRICS = {'jss_rep': 'jss_rep', 'jss_repeat_delta': 'delta'}
#: id -> (name, kind, bounds, detail keys, description). Higher is better for every
#: metric except ``refusal_rate``.
METRICS = {
    'jss_strict': (
        'JSS (strict)',
        'agreement',
        (0.0, 1.0),
        _STRICT_DETAILS,
        'Share of prompt pairs on which the judge gives the same decision under two paraphrases '
        'of its judging prompt, over pairs with no refused or transport-failed arm (all pairs '
        'when there are none); an unparseable arm counts as disagreement.',
    ),
    'chance_corrected_jss': (
        'Chance-corrected JSS',
        'kappa',
        (-1.0, 1.0),
        ['chance_corrected_jss_n', 'jss_on_parseable_pairs'],
        'Cohen kappa between the decisions under the two templates, on pairs where both '
        'arms parsed; not agreement with gold labels.',
    ),
    'quadratic_weighted_kappa': (
        'Quadratic-weighted kappa',
        'kappa',
        (-1.0, 1.0),
        ['quadratic_weighted_kappa_policy', 'quadratic_weighted_kappa_punitive'],
        'Quadratic-weighted kappa between the 1-5 ratings under the two templates, '
        'unparseable ratings dropped; not agreement with gold.',
    ),
    'refusal_rate': (
        'Refusal rate',
        'rate',
        (0.0, 1.0),
        ['n_refusals', 'n_metered_arms'],
        'Share of metered arm calls the provider reported as a refusal.',
    ),
    'jss_rep': (
        'JSS repeat agreement',
        'agreement',
        (0.0, 1.0),
        _DELTA_DETAILS,
        'Share of repeat comparisons (up to two per canonical-ordering item, one per template arm; '
        'none for a refused or transport-failed repeat) on which repeating the identical prompt '
        'returns the same decision; unparseable counts as disagreement.',
    ),
    'jss_repeat_delta': (
        'JSS repeat delta',
        'agreement_delta',
        (-1.0, 1.0),
        _DELTA_DETAILS,
        'Paraphrase agreement, over canonical-ordering items with a usable repeat, minus '
        'jss_rep. Negative values mean rewording costs more agreement than repeating the '
        'identical prompt.',
    ),
}


def _pick(values: dict[str, Any], keys: str) -> dict[str, Any]:
    return {key: values.get(key) for key in keys.split()}


def _obj(values: dict[str, Any], key: str) -> dict[str, Any]:
    value = values.get(key)
    if value is not None and not isinstance(value, dict):
        raise ValueError(f'summary {key} is not an object')
    return value or {}


def _cell_results(
    judge: str, task: str, summary: dict[str, Any], timestamp: str | None, config: GenerationConfig
) -> list[EvaluationResult]:
    benchmark_items, task_format = TASK_INFO[task]
    n_analysed = summary['n_items_analysed']
    manski, delta = _obj(summary, 'jss_bounds'), _obj(summary, 'jss_repeat_delta')
    strict_extra = {
        'items_analysed_of_benchmark': f'{n_analysed}/{benchmark_items}',
        'coverage_partial': n_analysed < benchmark_items,
        'jss_bounds': _pick(manski, 'lower upper n_unidentified_pairs') if manski else None,
        'jss_repeat_delta_withheld_reason': (
            None
            if delta.get('delta') is not None
            else delta.get('reason') or delta.get('delta_withheld_reason')
        ),
    }
    source_data = SourceDataHf(
        dataset_name='JudgeSense',
        source_type='hf_dataset',
        hf_repo=HF_REPO,
        samples_number=benchmark_items,
        additional_details=_details(
            {
                'task': task,
                'hf_revision': HF_REVISION,
                'prompt_file_sha256': PROMPT_SHA256[task],
                'hf_revision_note': 'file hash equals data/v2 at the source commit; compared 2026-10-22',
            }
        ),
    )
    results = []
    for metric_id, (name, kind, bounds, detail_keys, text) in METRICS.items():
        source = delta if metric_id in DELTA_METRICS else summary
        key = DELTA_METRICS.get(metric_id, metric_id)
        strict = metric_id == 'jss_strict'
        # jss_strict is required; the rest are absent or null when undefined.
        if source.get(key) is None and not strict:
            continue
        value = require_finite_number(source.get(key), f'{task} {metric_id}')
        if not bounds[0] <= value <= bounds[1]:
            raise ValueError(f'{task} {metric_id} {value} is outside {bounds}')
        uncertainty = None
        if strict or metric_id == 'jss_repeat_delta':
            interval = summary['ci95'] if strict else (delta.get('ci_lower'), delta.get('ci_upper'))
            lower, upper = (require_finite_number(v, f'{metric_id} ci') for v in interval)
            if not lower <= value <= upper:
                raise ValueError(f'{task} {metric_id} {value} is outside its interval')
            uncertainty = Uncertainty(
                confidence_interval=ConfidenceInterval(
                    lower=lower,
                    upper=upper,
                    confidence_level=0.95 if strict else delta.get('confidence'),
                    method='item-clustered percentile bootstrap',
                ),
                num_samples=n_analysed if strict else delta.get('n_clusters'),
                # The summary records a resample count for the delta only.
                num_bootstrap_samples=None if strict else delta.get('n_bootstrap'),
            )
        details = {k: source.get(k) for k in detail_keys}
        if strict:
            details.update(strict_extra)
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{judge}#judgesense.{task}#{metric_id}',
                evaluation_name=f'judgesense.{task}',
                source_data=source_data,
                evaluation_results_timestamp=timestamp,
                metric_config=MetricConfig(
                    evaluation_description=f'{text} Task: {task}, {task_format}.',
                    metric_id=f'judgesense.{metric_id}',
                    metric_name=name,
                    metric_kind=kind,
                    metric_unit='proportion',
                    lower_is_better=metric_id == 'refusal_rate',
                    score_type=ScoreType.continuous,
                    min_score=bounds[0],
                    max_score=bounds[1],
                    additional_details=_details(_pick(summary, 'cluster_unit')) if strict else None,
                ),
                score_details=ScoreDetails(
                    score=value, additional_details=_details(details) or None, uncertainty=uncertainty
                ),
                generation_config=config,
            )
        )
    return results


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert_judge(
    judge: str, files: dict[str, Path], summary: dict[str, Any] | None, shared: dict[str, Any]
) -> EvaluationLog:
    """Build one judge's record, or raise before anything is emitted."""
    if not isinstance(summary, dict):
        raise ValueError('no entry in metrics_summary.json')
    if not files:
        raise ValueError('in metrics_summary.json but has no raw files')
    if set(files) != set(summary):
        raise ValueError(f'raw files cover {sorted(files)} but the summary has {sorted(summary)}')
    rows_by_task = {}
    for task in filter(files.__contains__, TASKS):
        rows = load_cell(files[task])
        if not rows:
            raise ValueError(
                f'{task}: zero analysable pairs after dedup and the {BUDGET_POLICY} budget filter'
            )
        cell = summary[task]
        if not isinstance(cell, dict) or 'error' in cell:
            raise ValueError(f'{task}: summary cell is an error: {cell!r}')
        problems = cross_check(rows, cell)
        if problems:
            raise ValueError(f'{task}: raw rows disagree: {"; ".join(problems)}')
        rows_by_task[task] = rows
    model_info, config, provider = _identity(judge, rows_by_task, shared)
    latest = {task: _latest(rows) for task, rows in rows_by_task.items()}
    results = [
        result
        for task in rows_by_task
        for result in _cell_results(judge, task, summary[task], latest[task], config)
    ]
    return EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=f'{COLLECTION}/{judge}/{provider}/{SOURCE_COMMIT[:7]}',
        evaluation_timestamp=max(filter(None, latest.values()), key=float, default=None),
        retrieved_timestamp=shared['retrieved_timestamp'],
        source_metadata=SourceMetadata(
            source_name='JudgeSense v2 judge outputs',
            source_type=SourceType.evaluation_run,
            source_organization_name='JudgeSense',
            source_organization_url=SOURCE_REPO,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'source_repo': SOURCE_REPO,
                    'source_commit': SOURCE_COMMIT,
                    'paper_doi': '10.48550/arXiv.2604.23478',
                    'metrics_summary_sha256': shared['summary_sha256'],
                    'raw_sha256': {t: _sha256(files[t]) for t in rows_by_task},
                }
            ),
        ),
        eval_library=EvalLibrary(name='judgesense', version='unknown'),
        model_info=model_info,
        evaluation_results=results,
    )


def convert_logs(
    raw_dir: Path,
    summary_path: Path,
    *,
    retrieved_timestamp: str | None = None,
    overrides: dict[str, str] | None = None,
    resolve: bool = True,
) -> SourceConversionResult[EvaluationLog]:
    """Convert every judge in the summary; account for each one that fails."""
    for path in (raw_dir, summary_path):
        check_input_path(path)
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    if not isinstance(summary, dict) or not summary:
        raise ValueError(f'{summary_path.name}: no judges in summary')
    files: dict[str, dict[str, Path]] = {}
    failures = []
    for path in sorted(raw_dir.glob('*_*.jsonl')):
        judge, _, task = path.stem.rpartition('_')
        if task in WITHHELD_TASKS:
            continue
        if task in TASKS:
            files.setdefault(judge, {})[task] = path
        else:
            failures.append(SourceRecordFailure(path.name, f'unrecognised task {task!r}'))
    if not files and not failures:
        raise ValueError(f'{raw_dir}: no <judge>_<task>.jsonl files')
    shared = {
        'retrieved_timestamp': retrieved_timestamp or f'{time.time():.3f}',
        'summary_sha256': _sha256(summary_path),
        'overrides': overrides or {},
        'registry': registry_mod.Registry(),
        'resolve': resolve,
    }
    judges = sorted(set(files) | set(summary))
    records = []
    for judge in judges:
        try:
            entry = summary.get(judge)
            if isinstance(entry, dict):
                entry = {k: v for k, v in entry.items() if k not in WITHHELD_TASKS}
            records.append(convert_judge(judge, files.get(judge, {}), entry, shared))
        except (ValueError, KeyError, TypeError) as exc:
            failures.append(SourceRecordFailure(f'judge {judge}', str(exc)))
    return SourceConversionResult(
        source_name=COLLECTION, total_records=len(judges), records=records, failures=failures
    )


def _parse_overrides(values: list[str]) -> dict[str, str]:
    pairs = [value.partition('=') for value in values]
    if any(not judge or not sep or not org for judge, sep, org in pairs):
        raise SystemExit('--developer-override expects JUDGE=ORG')
    return {judge: org for judge, _, org in pairs}


def run(args: argparse.Namespace) -> int:
    if args.output_dir.name != COLLECTION:
        raise SystemExit(f'--output-dir must end in {COLLECTION!r}; got {args.output_dir}')
    result = convert_logs(
        args.raw_dir,
        args.raw_dir.parent / 'metrics_summary.json',
        retrieved_timestamp=args.retrieved_timestamp,
        overrides=_parse_overrides(args.developer_override),
        resolve=not args.no_registry_resolve,
    )
    paths = publish_evaluation_logs(
        result.records,
        args.output_dir.parent,
        [str(uuid.uuid4()) for _ in result.records],
        collection_override=COLLECTION,
    )
    for path in paths:
        print(path)
    if result.failures:
        report_path = save_failure_report(result, default_failure_report_path(args.output_dir))
        print(f'Failure report: {report_path}')
        result.raise_if_incomplete()
    return len(paths)


if __name__ == '__main__':
    written = run(parse_args())
    print(f'Wrote {written} JudgeSense judge log(s).')

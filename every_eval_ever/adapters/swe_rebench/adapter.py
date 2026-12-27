"""Convert the SWE-rebench leaderboard to the Every Eval Ever schema.

Data source:
- Leaderboard: https://swe-rebench.com (Nebius AI)
- Paper: https://arxiv.org/abs/2505.20411
- Task dataset: https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard

The leaderboard page embeds its structured state (``dates``, ``problems``, and
``items[].rangeStats``) in Next.js App Router ``self.__next_f.push`` chunks.
By default this adapter converts the active published window
(``dates.initialStartIndex`` to ``dates.initialEndIndex``), where every listed
model shares the same task set. Pass ``--window YYYY-MM-DD:YYYY-MM-DD`` for a
specific historical window.

Usage:
    uv run python -m every_eval_ever.adapters.swe_rebench.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    SourceDataUrl,
    SourceMetadata,
    StandardError,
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

COLLECTION = 'swe-rebench'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
SITE_URL = 'https://swe-rebench.com'
DATASET_URL = 'https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard'
PAPER_URL = 'https://arxiv.org/abs/2505.20411'

#: Developers whose frontier lines on this leaderboard are strictly API-only
#: closed weights; other developers stay ``unknown`` rather than guessing.
CLOSED_API_DEVELOPERS = frozenset({'anthropic', 'google', 'openai', 'xai'})
LANGUAGES = ('go', 'java', 'python', 'rust', 'typescript')

_RSC_CHUNK_RE = re.compile(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', re.DOTALL)
_ITEMS_RE = re.compile(r'"items"\s*:\s*(\[\s*\{)')
_DATES_RE = re.compile(r'"dates"\s*:\s*(\{)')
_PROBLEMS_RE = re.compile(r'"problems"\s*:\s*(\[\s*\{)')
_EFFORT_RE = re.compile(r'\[([a-zA-Z0-9_-]+)\]\s*$')


def slugify(value: str) -> str:
    """Lowercase a display label into a portable identifier slug."""
    cleaned = re.sub(r'[^a-z0-9._-]+', '-', value.strip().lower()).strip('-')
    return sanitize_filename(cleaned or 'unknown')


def _strip_effort_suffix(model_name: str) -> str:
    """Remove a trailing bracketed reasoning-effort tag (e.g. ``[high]``)."""
    stripped = _EFFORT_RE.sub('', model_name).strip()
    return stripped or model_name.strip()


def _details(values: dict[str, Any]) -> dict[str, str]:
    return {
        k: v if isinstance(v, str) else json.dumps(v)
        for k, v in values.items()
        if v is not None
    }


def _ms_to_date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime(
        '%Y-%m-%d'
    )


def _date_to_ms(date_str: str) -> int:
    dt = datetime.strptime(date_str.strip(), '%Y-%m-%d').replace(
        tzinfo=timezone.utc
    )
    return int(dt.timestamp() * 1000)


def _parse_int(value: Any, field: str) -> int:
    num = require_finite_number(value, field)
    if num < 0 or not num.is_integer():
        raise ValueError(
            f'{field} must be a non-negative integer, got {value!r}'
        )
    return int(num)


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


def extract_rsc_payload(html: str) -> dict[str, Any]:
    """Extract ``dates``, ``problems``, and ``items`` from SWE-rebench HTML."""
    parts: list[str] = []
    for chunk in _RSC_CHUNK_RE.findall(html):
        try:
            parts.append(json.loads(f'"{chunk}"'))
        except json.JSONDecodeError:
            continue
    stream = ''.join(parts)
    if not stream:
        raise ValueError('SWE-rebench HTML had no decodable Next.js RSC chunks')

    dec = json.JSONDecoder()
    items_match = _ITEMS_RE.search(stream)
    if items_match is None:
        raise ValueError('SWE-rebench RSC stream missing items array')
    items, after_items = dec.raw_decode(stream, items_match.start(1))

    dates_match = _DATES_RE.search(stream, after_items) or _DATES_RE.search(
        stream
    )
    if dates_match is None:
        raise ValueError('SWE-rebench RSC stream missing dates object')
    dates_obj, _ = dec.raw_decode(stream, dates_match.start(1))

    problems: list[dict[str, Any]] = []
    prob_matches = list(_PROBLEMS_RE.finditer(stream, 0, items_match.start()))
    if prob_matches:
        parsed, _ = dec.raw_decode(stream, prob_matches[-1].start(1))
        if isinstance(parsed, list):
            problems = parsed

    return {'dates': dates_obj, 'problems': problems, 'items': items}


def fetch_payload() -> dict[str, Any]:
    """Fetch the live SWE-rebench page and extract its JSON payload."""
    html = fetch_text(
        SITE_URL,
        headers={'User-Agent': 'every-eval-ever/swe-rebench-adapter'},
    )
    return extract_rsc_payload(html)


def load_payload(path: Path) -> dict[str, Any]:
    """Load an extracted JSON snapshot or raw HTML file from disk."""
    text = path.read_text(encoding='utf-8')
    if text.lstrip().startswith('{'):
        loaded = json.loads(text)
        if not isinstance(loaded, dict):
            raise ValueError(f'{path} JSON root must be an object')
        return loaded
    return extract_rsc_payload(text)


def resolve_window(
    payload: dict[str, Any], window: str | None = None
) -> tuple[int, int, str, str, str]:
    """Return ``(from_ms, to_ms, range_key, from_date, to_date)``."""
    if window:
        parts = window.split(':')
        if len(parts) != 2:
            raise ValueError(
                f'--window must be YYYY-MM-DD:YYYY-MM-DD, got {window!r}'
            )
        from_ms, to_ms = _date_to_ms(parts[0]), _date_to_ms(parts[1])
        if to_ms <= from_ms:
            raise ValueError(f'--window end must follow start, got {window!r}')
        return (
            from_ms,
            to_ms,
            f'{from_ms}:{to_ms}',
            _ms_to_date(from_ms),
            _ms_to_date(to_ms),
        )

    dates_obj = payload.get('dates')
    if not isinstance(dates_obj, dict):
        raise ValueError('SWE-rebench payload is missing dates object')
    ticks = dates_obj.get('dates')
    s_idx = dates_obj.get('initialStartIndex')
    e_idx = dates_obj.get('initialEndIndex')
    if (
        not isinstance(ticks, list)
        or not isinstance(s_idx, int)
        or not isinstance(e_idx, int)
        or not (0 <= s_idx < e_idx < len(ticks))
    ):
        raise ValueError('SWE-rebench dates has invalid initial window indices')
    from_ms = _parse_int(ticks[s_idx], 'dates[initialStartIndex]')
    to_ms = _parse_int(ticks[e_idx], 'dates[initialEndIndex]')
    return (
        from_ms,
        to_ms,
        f'{from_ms}:{to_ms}',
        _ms_to_date(from_ms),
        _ms_to_date(to_ms),
    )


def count_window_problems(
    payload: dict[str, Any], from_ms: int, to_ms: int
) -> tuple[int | None, dict[str, int]]:
    """Count total and per-language problems in ``[from_ms, to_ms)``."""
    problems = payload.get('problems')
    if not isinstance(problems, list) or not problems:
        return None, {}
    by_lang: dict[str, int] = {}
    total = 0
    for prob in problems:
        if not isinstance(prob, dict):
            continue
        ts = prob.get('timestamp')
        if (
            isinstance(ts, (int, float))
            and not isinstance(ts, bool)
            and from_ms <= ts < to_ms
        ):
            total += 1
            lang = prob.get('language')
            if isinstance(lang, str) and lang:
                by_lang[lang.lower()] = by_lang.get(lang.lower(), 0) + 1
    return (total if total > 0 else None), by_lang


def source_version(payload: dict[str, Any], window: str | None = None) -> str:
    """Return a deterministic freshness token for the selected window."""
    from_ms, to_ms, win_key, from_date, to_date = resolve_window(
        payload, window
    )
    total_tasks, lang_counts = count_window_problems(payload, from_ms, to_ms)
    rows: list[dict[str, Any]] = []
    for item in payload.get('items') or []:
        if not isinstance(item, dict):
            continue
        rs = item.get('rangeStats')
        if not isinstance(rs, dict):
            continue
        cell = (rs.get('all') or {}).get(win_key)
        if not isinstance(cell, dict) or not (cell.get('runsCount') or 0):
            continue
        rows.append(
            {
                'modelId': item.get('modelId'),
                'stats': {
                    lg: (rs.get(lg) or {}).get(win_key)
                    for lg in ('all', *LANGUAGES)
                    if isinstance(rs.get(lg), dict) and win_key in rs[lg]
                },
            }
        )
    rows.sort(key=lambda r: str(r.get('modelId') or ''))
    blob = json.dumps(
        {
            'window': win_key,
            'tasks': total_tasks,
            'langs': lang_counts,
            'rows': rows,
        },
        sort_keys=True,
    ).encode('utf-8')
    return f'{from_date}_{to_date}:{len(rows)}:{hashlib.sha256(blob).hexdigest()[:16]}'


def _generation_config(model_name: str, agent_version: str) -> GenerationConfig:
    reasoning: bool | None = None
    effort: str | None = None
    match = _EFFORT_RE.search(model_name)
    if match:
        effort, reasoning = match.group(1).lower(), True
    elif 'no-thinking' in model_name.lower():
        reasoning = False
    elif 'thinking' in model_name.lower():
        reasoning = True
    return GenerationConfig(
        generation_args=GenerationArgs(reasoning=reasoning),
        additional_details=_details(
            {'agent_version': agent_version, 'reasoning_effort': effort}
        ),
    )


def _cell_results(
    *,
    cell: dict[str, Any],
    slice_name: str,
    level: str,
    task_count: int | None,
    eval_id: str,
    from_date: str,
    to_date: str,
    source_data: SourceDataUrl,
    gen_cfg: GenerationConfig,
) -> list[EvaluationResult]:
    rate = _percent(cell.get('resolvedRate'), 'resolvedRate')
    runs = _parse_int(cell.get('runsCount'), 'runsCount')
    if runs < 1:
        raise ValueError(f'runsCount must be >= 1, got {runs}')
    std_err: StandardError | None = None
    if cell.get('sem') is not None:
        sem_val = require_finite_number(cell['sem'], 'sem')
        if sem_val < 0:
            raise ValueError(f'sem must be non-negative, got {sem_val!r}')
        std_err = StandardError(value=sem_val, method='reported')

    base: dict[str, Any] = {
        'aggregation_level': level,
        'window_from': from_date,
        'window_to': to_date,
        'runs_count': runs,
    }
    rr_details = dict(base)
    for src, dst in (
        ('instanceCosts', 'mean_instance_cost_usd'),
        ('totalTokenUsage', 'mean_total_tokens'),
        ('cachedTokenPercentage', 'cached_token_percentage'),
    ):
        if cell.get(src) is not None:
            rr_details[dst] = round(require_finite_number(cell[src], src), 4)

    def _mk_metric(
        metric_id: str,
        name: str,
        desc: str,
        params: dict[str, Any] | None = None,
    ) -> MetricConfig:
        return MetricConfig(
            evaluation_description=desc,
            metric_id=metric_id,
            metric_name=name,
            metric_kind='pass_rate',
            metric_unit='percent',
            metric_parameters=params,
            lower_is_better=False,
            score_type=ScoreType.continuous,
            min_score=0.0,
            max_score=100.0,
        )

    out = [
        EvaluationResult(
            evaluation_result_id=f'{eval_id}#{slice_name}.resolved_rate',
            evaluation_name=f'{COLLECTION}.{slice_name}.resolved_rate',
            source_data=source_data,
            evaluation_timestamp=to_date,
            metric_config=_mk_metric(
                'swe_rebench.resolved_rate',
                'resolved rate',
                f'Mean % of SWE-rebench {slice_name} tasks resolved across '
                f'{runs} runs ({from_date} to {to_date})',
            ),
            score_details=ScoreDetails(
                score=rate,
                details=_details(rr_details),
                uncertainty=(
                    Uncertainty(standard_error=std_err, num_samples=task_count)
                    if (std_err is not None or task_count is not None)
                    else None
                ),
            ),
            generation_config=gen_cfg,
        )
    ]
    if cell.get('passN') is not None:
        out.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#{slice_name}.pass_at_{runs}',
                evaluation_name=f'{COLLECTION}.{slice_name}.pass_at_{runs}',
                source_data=source_data,
                evaluation_timestamp=to_date,
                metric_config=_mk_metric(
                    'swe_rebench.pass_at_k',
                    f'pass@{runs}',
                    f'% of SWE-rebench {slice_name} tasks resolved in at '
                    f'least 1 of {runs} runs ({from_date} to {to_date})',
                    {'k': runs},
                ),
                score_details=ScoreDetails(
                    score=_percent(cell['passN'], 'passN'),
                    details=_details(base),
                    uncertainty=(
                        Uncertainty(num_samples=task_count)
                        if task_count is not None
                        else None
                    ),
                ),
                generation_config=gen_cfg,
            )
        )
    return out


def convert_item(
    *,
    item: dict[str, Any],
    win_key: str,
    from_date: str,
    to_date: str,
    total_tasks: int | None,
    lang_counts: dict[str, int],
    retrieved_ts: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one active SWE-rebench model row into an EvaluationLog."""
    model_name = require_identity(item.get('modelName'), 'modelName')
    agent_ver = str(item.get('agentVersion') or 'unknown').strip()
    meta = item.get('meta')
    if not isinstance(meta, dict):
        raise ValueError('item.meta must be an object')
    raw_dev = require_identity(meta.get('developer'), 'meta.developer')

    dev_res = registry.org(raw_dev)
    dev_slug = slugify(dev_res.canonical_id or raw_dev)
    model_slug = slugify(_strip_effort_suffix(model_name))
    eval_model_slug = slugify(model_name)
    eval_id = f'{COLLECTION}/{dev_slug}/{eval_model_slug}/{slugify(agent_ver)}_{from_date}_{to_date}'

    source_data = SourceDataUrl(
        dataset_name=COLLECTION,
        source_type='url',
        url=[SITE_URL, DATASET_URL],
        additional_details=_details(
            {
                'window_from': from_date,
                'window_to': to_date,
                'task_count': total_tasks,
            }
        ),
    )
    gen_cfg = _generation_config(model_name, agent_ver)
    rs = item.get('rangeStats')
    if not isinstance(rs, dict) or not isinstance(
        (rs.get('all') or {}).get(win_key), dict
    ):
        raise ValueError(f'item missing rangeStats.all[{win_key!r}]')

    results = _cell_results(
        cell=rs['all'][win_key],
        slice_name='overall',
        level='overall',
        task_count=total_tasks,
        eval_id=eval_id,
        from_date=from_date,
        to_date=to_date,
        source_data=source_data,
        gen_cfg=gen_cfg,
    )
    active_langs = [
        (lg, rs[lg][win_key])
        for lg in LANGUAGES
        if isinstance(rs.get(lg), dict)
        and isinstance(rs[lg].get(win_key), dict)
        and (rs[lg][win_key].get('runsCount') or 0) > 0
    ]
    if len(active_langs) > 1:
        for lg, lg_cell in active_langs:
            results.extend(
                _cell_results(
                    cell=lg_cell,
                    slice_name=lg,
                    level=f'language:{lg}',
                    task_count=lang_counts.get(lg),
                    eval_id=eval_id,
                    from_date=from_date,
                    to_date=to_date,
                    source_data=source_data,
                    gen_cfg=gen_cfg,
                )
            )

    rel = item.get('release')
    rel_date = (
        str(rel['date']) if isinstance(rel, dict) and rel.get('date') else None
    )
    is_closed = raw_dev.lower() in CLOSED_API_DEVELOPERS

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=eval_id,
        retrieved_timestamp=retrieved_ts,
        evaluation_timestamp=to_date,
        source_metadata=SourceMetadata(
            source_name='SWE-rebench leaderboard',
            source_type='documentation',
            source_organization_name='Nebius AI',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': SITE_URL,
                    'paper_url': PAPER_URL,
                    'dataset_url': DATASET_URL,
                    'window_from': from_date,
                    'window_to': to_date,
                    'task_count': total_tasks,
                    'source_model_id': item.get('modelId'),
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='swe-rebench',
            version=f'{from_date}_{to_date}',
            additional_details=_details(
                registry.harness('swe-rebench').provenance('harness')
            ),
        ),
        model_info=ModelInfo(
            name=model_name,
            id=f'{dev_slug}/{model_slug}',
            developer=dev_res.canonical_id or raw_dev,
            additional_details=_details(
                {
                    'deployment_type': 'externally_managed'
                    if is_closed
                    else 'unknown',
                    'model_availability': 'closed_weights'
                    if is_closed
                    else 'unknown',
                    'model_id_verified': 'false',
                    'model_id_source': 'leaderboard_labels',
                    'agent_version': agent_ver,
                    'model_release_date': rel_date,
                    **dev_res.provenance('developer'),
                }
            ),
        ),
        evaluation_results=results,
    )
    return log, dev_slug, model_slug


def convert_payload(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    window: str | None = None,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every model evaluated in the selected SWE-rebench window."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()
    from_ms, to_ms, win_key, from_date, to_date = resolve_window(
        payload, window
    )
    total_tasks, lang_counts = count_window_problems(payload, from_ms, to_ms)
    items = payload.get('items')
    if not isinstance(items, list):
        raise ValueError('SWE-rebench payload is missing an items list')

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    in_window = 0

    for idx, item in enumerate(items):
        ref = f'items[{idx}]'
        if not isinstance(item, dict):
            failures.append(
                SourceRecordFailure(
                    source_ref=ref, reason='item is not an object'
                )
            )
            continue
        rs = item.get('rangeStats')
        cell = (
            (rs.get('all') or {}).get(win_key) if isinstance(rs, dict) else None
        )
        if not isinstance(cell, dict) or not (cell.get('runsCount') or 0):
            continue

        in_window += 1
        meta = item.get('meta')
        inst_type = (
            meta.get('instance_type') if isinstance(meta, dict) else None
        )
        if inst_type is not None and inst_type != 'model':
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=str(item.get('modelId') or ref),
                    reason=(
                        f'non-model entry (instance_type={inst_type!r}) '
                        'without a single model identifier'
                    ),
                )
            )
            continue
        try:
            log, dev_slug, model_slug = convert_item(
                item=item,
                win_key=win_key,
                from_date=from_date,
                to_date=to_date,
                total_tasks=total_tasks,
                lang_counts=lang_counts,
                retrieved_ts=ts,
                registry=reg,
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=EvaluationLog.model_validate(log.model_dump()),
                    base_dir=output_dir,
                    developer=dev_slug,
                    model_name=model_slug,
                )
            )
        except Exception as err:
            failures.append(
                SourceRecordFailure(
                    source_ref=str(item.get('modelId') or ref),
                    reason=str(err),
                    source_record={
                        'modelId': item.get('modelId'),
                        'modelName': item.get('modelName'),
                        'meta': item.get('meta'),
                    },
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref=f'SWE-rebench {from_date}:{to_date}',
                reason='converted 0 model records in selected window',
            )
        )
    return SourceConversionResult(
        source_name=f'SWE-rebench leaderboard ({from_date} to {to_date})',
        total_records=in_window,
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the SWE-rebench leaderboard.'
    )
    parser.add_argument(
        '--window',
        default=None,
        help='Date window YYYY-MM-DD:YYYY-MM-DD (defaults to active window).',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved extracted JSON snapshot or raw HTML file offline.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the extracted JSON payload outside --output-dir.',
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
        help='Skip eval-card-registry lookups and keep source developer names.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry for values the snapshot lacks.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a freshness token for the current window and exit.',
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
        print(source_version(payload, args.window))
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
    result = convert_payload(
        payload, args.output_dir, window=args.window, registry=reg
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

"""Convert the ZeroBench leaderboard to the Every Eval Ever schema.

Data source:
- Official leaderboard: https://zerobench.github.io/
- Leaderboard HTML: https://raw.githubusercontent.com/zerobench/zerobench.github.io/main/index.html
- Paper (ICML 2026): https://arxiv.org/abs/2502.09696
- Dataset: https://huggingface.co/datasets/jonathan-roberts1/zerobench

The leaderboard page embeds its structured state inside
``<script id="zb-results-data" type="application/json">`` with ``schema``,
``built``, and ``points[]``. By default this adapter converts the first-party
official evaluations (``ds == "official"``) across the 100 main questions
(``pass@1``, ``pass@5``, ``pass^5``) and 334 subquestions (``pass@1``),
recording externally reported points (``ds == "reported"``) as exclusions.
Pass ``--include-reported`` to also convert externally reported runs.

Usage:
    uv run python -m every_eval_ever.adapters.zerobench.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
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

COLLECTION = 'zerobench'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
SITE_URL = 'https://zerobench.github.io/'
LEADERBOARD_HTML_URL = (
    'https://raw.githubusercontent.com/zerobench/zerobench.github.io/'
    'main/index.html'
)
PAPER_URL = 'https://arxiv.org/abs/2502.09696'
HF_DATASET_REPO = 'jonathan-roberts1/zerobench'

MAIN_QUESTIONS = 100
SUB_QUESTIONS = 334

#: Strict API-only closed families represented on ZeroBench.
CLOSED_API_DEVELOPERS = frozenset(
    {'anthropic', 'google', 'openai', 'reka', 'reka-ai', 'xai'}
)
OPEN_WEIGHT_DEVELOPERS = frozenset({'alibaba', 'meta', 'mistralai', 'nvidia'})

#: Deterministic prefix-to-developer map for model families evaluated on ZeroBench.
MODEL_PREFIX_DEVELOPERS: tuple[tuple[str, str], ...] = (
    ('claude ', 'anthropic'),
    ('gpt-', 'openai'),
    ('openai ', 'openai'),
    ('o1', 'openai'),
    ('o3', 'openai'),
    ('o4', 'openai'),
    ('gemini ', 'google'),
    ('gemma ', 'google'),
    ('grok ', 'xai'),
    ('llama ', 'meta'),
    ('nvlm', 'nvidia'),
    ('nemotron', 'nvidia'),
    ('pixtral', 'mistralai'),
    ('mistral ', 'mistralai'),
    ('qwen', 'alibaba'),
    ('qvq', 'alibaba'),
    ('reka ', 'reka'),
    ('deepseek', 'deepseek'),
    ('kimi ', 'moonshotai'),
    ('glm-', 'zai'),
    ('seed', 'bytedance'),
    ('doubao', 'bytedance'),
    ('internvl', 'opengvlab'),
    ('step-', 'stepfun'),
    ('minimax', 'minimax'),
    ('ernie', 'baidu'),
    ('hunyuan', 'tencent'),
    ('nova ', 'amazon'),
)

#: Exact ZeroBench metric spec: (eval_suffix, metric_id, metric_name, k, desc).
METRIC_SPECS: dict[str, tuple[str, str, str, int, str]] = {
    'pass@1': (
        'pass_at_1',
        'zerobench.pass_at_1',
        'pass@1',
        1,
        'pass@1 accuracy (%)',
    ),
    'pass@5': (
        'pass_at_5',
        'zerobench.pass_at_5',
        'pass@5',
        5,
        'pass@5 accuracy (%; at least 1 of 5 samples correct)',
    ),
    'pass^5': (
        'pass_hat_5',
        'zerobench.pass_hat_5',
        'pass^5',
        5,
        'pass^5 reliability (%; all 5 of 5 samples correct)',
    ),
}

_SCRIPT_DATA_RE = re.compile(
    r'<script[^>]*\bid=["\']zb-results-data["\'][^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
_BOLD_NAME_RE = re.compile(r'<b>(.*?)</b>', re.DOTALL)
_RELEASED_RE = re.compile(r'Released:\s*(\d{4}-\d{2}-\d{2})')
_REPORTED_IN_RE = re.compile(r'Reported in:\s*([^<]+)')
_REASONING_SUFFIX_RE = re.compile(
    r'\s*\((think|thinking|reasoning|non-reasoning)\)\s*$', re.IGNORECASE
)
_LEADING_OPENAI_RE = re.compile(r'^openai\s+', re.IGNORECASE)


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
    score = require_finite_number(value, field)
    if not 0.0 <= score <= 100.0:
        raise ValueError(f'{field} must be between 0 and 100, got {value!r}')
    return score


def _opt_finite(value: Any, field: str) -> float | None:
    if value is None:
        return None
    return require_finite_number(value, field)


def extract_results_payload(html: str) -> dict[str, Any]:
    """Extract the ``#zb-results-data`` JSON object from ZeroBench HTML."""
    match = _SCRIPT_DATA_RE.search(html)
    if match is None:
        raise ValueError(
            'ZeroBench HTML missing <script id="zb-results-data"> payload'
        )
    loaded = json.loads(match.group(1))
    if not isinstance(loaded, dict) or not isinstance(
        loaded.get('points'), list
    ):
        raise ValueError('ZeroBench #zb-results-data payload missing points[]')
    return loaded


def fetch_payload(url: str = LEADERBOARD_HTML_URL) -> dict[str, Any]:
    """Fetch the live ZeroBench HTML page and extract its JSON payload."""
    html = fetch_text(
        url,
        headers={'User-Agent': 'every-eval-ever/zerobench-adapter'},
    )
    return extract_results_payload(html)


def load_payload(path: Path) -> dict[str, Any]:
    """Load an extracted JSON snapshot or raw ZeroBench HTML file from disk."""
    text = path.read_text(encoding='utf-8')
    if text.lstrip().startswith('{'):
        loaded = json.loads(text)
        if not isinstance(loaded, dict) or not isinstance(
            loaded.get('points'), list
        ):
            raise ValueError(f'{path} JSON root must contain points[]')
        return loaded
    return extract_results_payload(text)


def _parse_tooltip(tt: str) -> tuple[str, str | None, str | None]:
    """Extract ``(model_name, release_date, reported_in)`` from a tooltip."""
    name_m = _BOLD_NAME_RE.search(tt)
    if name_m is None:
        raise ValueError('point tooltip missing <b>model</b> header')
    model_name = ' '.join(name_m.group(1).split())
    rel_m = _RELEASED_RE.search(tt)
    rel_date = rel_m.group(1) if rel_m else None
    rep_m = _REPORTED_IN_RE.search(tt)
    reported_in = ' '.join(rep_m.group(1).split()) if rep_m else None
    return model_name, rel_date, reported_in


def _infer_developer(model_name: str) -> str | None:
    low = model_name.strip().lower()
    for prefix, dev in MODEL_PREFIX_DEVELOPERS:
        if low.startswith(prefix):
            return dev
    return None


def _strip_reasoning_tag(
    model_name: str,
) -> tuple[str, bool | None, str | None]:
    """Split reasoning suffix into ``(base_name, reasoning_flag, mode_label)``."""
    m = _REASONING_SUFFIX_RE.search(model_name)
    if not m:
        return model_name.strip(), None, None
    tag = m.group(1).lower()
    base = model_name[: m.start()].strip()
    if tag == 'non-reasoning':
        return base, False, 'non-reasoning'
    return base, True, tag


def source_version(
    payload: dict[str, Any], *, include_reported: bool = False
) -> str:
    """Return a deterministic freshness token over the selected ZeroBench points."""
    built = str(payload.get('built') or 'unknown')
    pts = [
        p
        for p in (payload.get('points') or [])
        if isinstance(p, dict)
        and (include_reported or p.get('ds') == 'official')
    ]
    canonical = sorted(
        (
            {
                'ds': p.get('ds'),
                'split': p.get('split'),
                'group': p.get('group'),
                'score': p.get('score'),
                'date_jit': p.get('date_jit'),
                'tool': p.get('tool'),
                'tt': p.get('tt'),
            }
            for p in pts
        ),
        key=lambda x: (
            str(x['ds']),
            str(x['tt']),
            str(x['split']),
            str(x['group']),
        ),
    )
    blob = json.dumps(
        {'built': built, 'points': canonical}, sort_keys=True
    ).encode('utf-8')
    return f'{built}:{len(pts)}:{hashlib.sha256(blob).hexdigest()[:16]}'


def _convert_group(
    *,
    ds: str,
    model_name: str,
    release_date: str | None,
    date_jit: str | None,
    tool_flag: str,
    reported_in: str | None,
    group_points: list[dict[str, Any]],
    built_date: str | None,
    retrieved_ts: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one grouped ZeroBench evaluation run into an ``EvaluationLog``."""
    raw_dev = _infer_developer(model_name)
    if raw_dev is None:
        raise ValueError(f'unknown developer for model {model_name!r}')
    dev_res = registry.org(raw_dev)
    dev_slug = slugify(dev_res.canonical_id or raw_dev)

    base_name, reasoning_flag, reasoning_tag = _strip_reasoning_tag(model_name)
    cleaned_base = (
        _LEADING_OPENAI_RE.sub('', base_name).strip()
        if dev_slug == 'openai'
        else base_name
    )
    model_slug = slugify(cleaned_base)
    model_id = f'{dev_slug}/{model_slug}'

    eval_model_slug = slugify(model_name)
    date_token = release_date or date_jit or 'undated'
    parts = [COLLECTION, dev_slug, eval_model_slug, ds]
    if tool_flag and tool_flag != 'none':
        parts.append(f'tool-{slugify(tool_flag)}')
    if reported_in:
        parts.append(slugify(reported_in)[:48])
    parts.append(date_token)
    eval_id = '/'.join(parts)

    source_data = SourceDataHf(
        dataset_name='zerobench',
        source_type='hf_dataset',
        hf_repo=HF_DATASET_REPO,
        samples_number=MAIN_QUESTIONS,
        additional_details=_details(
            {
                'leaderboard_url': SITE_URL,
                'paper_url': PAPER_URL,
                'main_questions': MAIN_QUESTIONS,
                'sub_questions': SUB_QUESTIONS,
                'leaderboard_built': built_date,
            }
        ),
    )

    gen_cfg = GenerationConfig(
        generation_args=GenerationArgs(reasoning=reasoning_flag),
        additional_details=_details(
            {
                'tool_use': tool_flag,
                'reasoning_mode_tag': reasoning_tag,
                'evaluation_source_kind': ds,
                'reported_in': reported_in,
            }
        ),
    )

    # Sort deterministically: main before sub, pass@1 -> pass@5 -> pass^5.
    order_split = {'main': 0, 'sub': 1}
    order_metric = {'pass@1': 0, 'pass@5': 1, 'pass^5': 2}
    ordered_pts = sorted(
        group_points,
        key=lambda p: (
            order_split.get(str(p.get('split')), 9),
            order_metric.get(str(p.get('group')), 9),
        ),
    )

    seen_eval_names: set[str] = set()
    results: list[EvaluationResult] = []
    for p in ordered_pts:
        split = str(p.get('split') or '').strip().lower()
        if split not in {'main', 'sub'}:
            raise ValueError(f'unexpected split {split!r}')
        metric_key = str(p.get('group') or '').strip()
        if metric_key not in METRIC_SPECS:
            raise ValueError(f'unexpected metric group {metric_key!r}')
        eval_suffix, metric_id, metric_name, k_val, desc_suffix = METRIC_SPECS[
            metric_key
        ]
        eval_name = f'{COLLECTION}.{split}.{eval_suffix}'
        if eval_name in seen_eval_names:
            raise ValueError(f'duplicate result {eval_name!r} in group')
        seen_eval_names.add(eval_name)

        score = _percent(p.get('score'), f'{model_name}.{split}.{metric_key}')
        n_questions = MAIN_QUESTIONS if split == 'main' else SUB_QUESTIONS

        cell_details: dict[str, Any] = {
            'aggregation_level': f'split:{split}',
            'split': split,
            'evaluation_source_kind': ds,
            'tool_use': tool_flag,
        }
        for src_k, dst_k in (
            ('cost_q', 'mean_cost_per_question_usd'),
            ('cost_lo', 'cost_per_question_ci95_low_usd'),
            ('cost_hi', 'cost_per_question_ci95_high_usd'),
            ('tokens_q', 'mean_tokens_per_question'),
            ('tokens_lo', 'tokens_per_question_ci95_low'),
            ('tokens_hi', 'tokens_per_question_ci95_high'),
            ('price_in', 'list_price_input_per_1m_usd'),
            ('price_out', 'list_price_output_per_1m_usd'),
        ):
            val = _opt_finite(p.get(src_k), src_k)
            if val is not None:
                cell_details[dst_k] = round(val, 6)

        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#{split}.{eval_suffix}',
                evaluation_name=eval_name,
                source_data=source_data,
                evaluation_timestamp=built_date,
                metric_config=MetricConfig(
                    evaluation_description=(
                        f'ZeroBench {split} split ({n_questions} questions) '
                        f'{desc_suffix}.'
                    ),
                    metric_id=metric_id,
                    metric_name=metric_name,
                    metric_kind='pass_rate',
                    metric_unit='percent',
                    metric_parameters={'k': k_val},
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=0.0,
                    max_score=100.0,
                ),
                score_details=ScoreDetails(
                    score=score,
                    details=_details(cell_details),
                    uncertainty=Uncertainty(num_samples=n_questions),
                ),
                generation_config=gen_cfg,
            )
        )

    is_closed = dev_slug in CLOSED_API_DEVELOPERS
    is_open = dev_slug in OPEN_WEIGHT_DEVELOPERS
    deployment_type = 'externally_managed' if is_closed else 'unknown'
    model_availability = (
        'closed_weights'
        if is_closed
        else ('open_weights' if is_open else 'unknown')
    )

    model_info = ModelInfo(
        name=model_name,
        id=model_id,
        developer=dev_res.canonical_id or dev_slug,
        additional_details=_details(
            {
                'deployment_type': deployment_type,
                'model_availability': model_availability,
                'model_id_verified': 'false',
                'model_id_source': 'leaderboard_labels',
                'model_release_date': release_date,
                **dev_res.provenance('developer'),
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
        evaluation_timestamp=built_date,
        source_metadata=SourceMetadata(
            source_name='ZeroBench leaderboard',
            source_type='documentation',
            source_organization_name='ZeroBench Authors',
            source_organization_url=SITE_URL,
            evaluator_relationship=(
                EvaluatorRelationship.first_party
                if ds == 'official'
                else EvaluatorRelationship.third_party
            ),
            additional_details=_details(
                {
                    'leaderboard_url': SITE_URL,
                    'leaderboard_html_url': LEADERBOARD_HTML_URL,
                    'paper_url': PAPER_URL,
                    'hf_dataset': HF_DATASET_REPO,
                    'leaderboard_built': built_date,
                    'evaluation_source_kind': ds,
                    'reported_in': reported_in,
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='zerobench',
            version=built_date or 'unknown',
            additional_details=_details(
                registry.harness('zerobench').provenance('harness')
            ),
        ),
        model_info=model_info,
        evaluation_results=results,
    )
    return log, dev_dir, model_dir


def convert_payload(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    include_reported: bool = False,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert ZeroBench points grouped into one ``EvaluationLog`` per run."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()
    built_date = str(payload['built']).strip() if payload.get('built') else None
    points = payload.get('points')
    if not isinstance(points, list):
        raise ValueError('ZeroBench payload missing points list')

    grouped: dict[
        tuple[str, str, str | None, str | None, str, str | None],
        list[dict[str, Any]],
    ] = {}
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []

    for idx, pt in enumerate(points):
        ref = f'points[{idx}]'
        if not isinstance(pt, dict):
            failures.append(
                SourceRecordFailure(
                    source_ref=ref, reason='point is not an object'
                )
            )
            continue
        ds = str(pt.get('ds') or '').strip().lower()
        if ds not in {'official', 'reported'}:
            failures.append(
                SourceRecordFailure(
                    source_ref=ref, reason=f'unexpected ds value {ds!r}'
                )
            )
            continue
        tt = str(pt.get('tt') or '')
        try:
            model_name, rel_date, reported_in = _parse_tooltip(tt)
        except Exception as err:
            failures.append(
                SourceRecordFailure(
                    source_ref=ref, reason=str(err), source_record={'tt': tt}
                )
            )
            continue
        if ds == 'reported' and not include_reported:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=f'{ref}:{model_name}',
                    reason=(
                        'externally reported point excluded by default '
                        '(pass --include-reported to include third-party '
                        'reported runs)'
                    ),
                )
            )
            continue

        date_jit = str(pt.get('date_jit') or '') or None
        tool_flag = str(pt.get('tool') or 'none').strip().lower()
        gkey = (ds, model_name, rel_date, date_jit, tool_flag, reported_in)
        grouped.setdefault(gkey, []).append(pt)

    outputs: list[EvaluationLogOutput] = []
    for (
        ds,
        model_name,
        rel_date,
        date_jit,
        tool_flag,
        reported_in,
    ), g_pts in grouped.items():
        if ds == 'reported' and _infer_developer(model_name) is None:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=f'reported:{model_name}',
                    reason=(
                        'externally reported model without a mapped developer '
                        'prefix'
                    ),
                )
            )
            continue
        try:
            log, dev_dir, model_dir = _convert_group(
                ds=ds,
                model_name=require_identity(model_name, 'model_name'),
                release_date=rel_date,
                date_jit=date_jit,
                tool_flag=tool_flag,
                reported_in=reported_in,
                group_points=g_pts,
                built_date=built_date,
                retrieved_ts=ts,
                registry=reg,
            )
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
                    source_ref=f'{ds}:{model_name}',
                    reason=str(err),
                    source_record={
                        'ds': ds,
                        'model_name': model_name,
                        'release_date': rel_date,
                        'tool': tool_flag,
                        'reported_in': reported_in,
                    },
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='ZeroBench leaderboard',
                reason='converted 0 model records',
            )
        )
    return SourceConversionResult(
        source_name=f'ZeroBench leaderboard (built {built_date or "unknown"})',
        total_records=len(points),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the ZeroBench official leaderboard.'
    )
    parser.add_argument(
        '--include-reported',
        action='store_true',
        help='Also convert externally reported (third-party) leaderboard runs.',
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
    payload = (
        load_payload(args.input_json)
        if args.input_json is not None
        else fetch_payload()
    )
    if args.emit_source_version:
        print(source_version(payload, include_reported=args.include_reported))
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
        payload,
        args.output_dir,
        include_reported=args.include_reported,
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

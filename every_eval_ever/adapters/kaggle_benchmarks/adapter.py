"""Convert Kaggle Benchmarks leaderboards into EEE aggregate records.

Data source: the public leaderboard endpoint
``https://www.kaggle.com/api/v1/benchmarks/<owner>/<slug>/leaderboard``, which
returns ``{"rows": [...]}``, one row per candidate (a model version, a model
version run under a named configuration, or an agent), each carrying one
result per benchmark task. Kaggle runs every candidate itself.

Kaggle publishes no public list of benchmarks, so the benchmarks to read are
pinned in ``benchmarks.json`` beside this module; ``--benchmark owner/slug``
(repeatable) reads others instead. The same file pins which tasks publish an
Elo-style rating (``rating_tasks``).

One ``EvaluationLog`` is written per (benchmark, leaderboard row), with one
``EvaluationResult`` per task, into the single collection
``data/kaggle-benchmarks/``.

Model, benchmark, metric and harness ids are resolved against the hosted
eval-card-registry in its side-effect-free ``exact`` mode, organizations
against the vendored snapshot; ``--no-registry-resolve`` turns both off.

Usage:
    uv run python -m every_eval_ever.adapters.kaggle_benchmarks.adapter
    uv run python -m every_eval_ever.adapters.kaggle_benchmarks.adapter \\
        --benchmark kaggle/game-arena --benchmark openai/simpleqa \\
        --output-dir /tmp/kaggle-smoke/data/kaggle-benchmarks
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from every_eval_ever.eval_types import (
    AgenticEvalConfig,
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
    SourceDataUrl,
    SourceMetadata,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    FetchError,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    fetch_json,
    get_developer,
    require_finite_number,
    require_identity,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod

COLLECTION = 'kaggle-benchmarks'
OUTPUT_DIR = f'data/{COLLECTION}'
SITE_URL = 'https://www.kaggle.com'
API_URL = SITE_URL + '/api/v1/benchmarks/{owner}/{slug}/leaderboard'
PAGE_URL = SITE_URL + '/benchmarks/{owner}/{slug}'
BENCHMARKS_FILE = Path(__file__).with_name('benchmarks.json')
REQUEST_DELAY_SECONDS = 1.0
REGISTRY_TIMEOUT = 120
REGISTRY_BATCH_SIZE = 100

#: Benchmarks another adapter already converts; never read here.
EXCLUDED_BENCHMARKS = {
    'cohere-labs/global-mmlu-lite': 'converted by the global_mmlu_lite adapter',
}

TASK_METRIC_ID = 'kaggle-benchmarks.task_result'
TASK_METRIC_NAME = 'Kaggle Benchmarks task result'
RATING_METRIC_QUERY = 'elo'
HARNESS_QUERY = 'kaggle-benchmarks'
#: Kaggle's own name for the aggregate column it adds to a multi-task board.
OVERALL_TASK = '(Overall)'
#: Kaggle suffixes a model version slug with this for its default config.
DEFAULT_CONFIG_SUFFIX = '-default'

#: displayType -> metric_unit, for the display types that name a unit.
DISPLAY_UNITS = {
    'percentages': 'proportion',
    'rawPercentages': 'percent',
    'cents': 'US cents',
}

_REF_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$')


# -- benchmark list -----------------------------------------------------------


def parse_benchmark_ref(ref: str) -> tuple[str, str]:
    """Split ``owner/slug`` into its two parts, rejecting anything else."""
    if not isinstance(ref, str) or not _REF_RE.fullmatch(ref.strip()):
        raise ValueError(f'not an owner/slug benchmark reference: {ref!r}')
    owner, slug = ref.strip().split('/')
    return owner, slug


def _load_pins(path: Path = BENCHMARKS_FILE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def load_benchmarks(path: Path = BENCHMARKS_FILE) -> list[str]:
    """The pinned ``owner/slug`` list, validated and de-duplicated in order."""
    seen: dict[str, None] = {}
    for ref in _load_pins(path)['benchmarks']:
        owner, slug = parse_benchmark_ref(ref)
        seen.setdefault(f'{owner}/{slug}', None)
    return list(seen)


def load_rating_tasks(path: Path = BENCHMARKS_FILE) -> dict[str, set[str]]:
    """``owner/slug`` -> names of tasks whose value is an Elo-style rating."""
    pins = _load_pins(path).get('rating_tasks') or {}
    return {ref: set(tasks) for ref, tasks in pins.items()}


def payload_filename(ref: str) -> str:
    owner, slug = parse_benchmark_ref(ref)
    return f'{owner}__{slug}.json'


def fetch_leaderboard(ref: str) -> dict[str, Any]:
    owner, slug = parse_benchmark_ref(ref)
    payload = fetch_json(API_URL.format(owner=owner, slug=slug))
    if not isinstance(payload, dict):
        raise FetchError(f'{ref}: leaderboard response is not an object')
    return payload


# -- registry -----------------------------------------------------------------


@dataclass
class Resolutions:
    """Registry answers for one run, keyed by the raw value queried.

    Each map holds only accepted canonicals; ``error`` records why the hosted
    resolver could not be used, if it could not.
    """

    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    benchmarks: dict[str, dict[str, Any]] = field(default_factory=dict)
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    harnesses: dict[str, dict[str, Any]] = field(default_factory=dict)
    error: str | None = None
    #: lowercased namespace -> the one spelling this run files it under.
    namespace_casing: dict[str, str] = field(default_factory=dict)


def resolve_batch(
    entity_type: str,
    values: list[str],
    base_url: str = registry_mod.REGISTRY_BASE_URL,
) -> list[dict[str, Any]]:
    """Ask the registry's batch resolver about ``values`` in ``exact`` mode.

    ``exact`` is the one mode that never creates a draft canonical. Raises on
    a transport error; the caller decides that is not fatal.
    """
    answers: list[dict[str, Any]] = []
    unique = sorted(set(values))
    for start in range(0, len(unique), REGISTRY_BATCH_SIZE):
        response = requests.post(
            f'{base_url.rstrip("/")}/api/v1/resolve/batch',
            json=[
                {'raw_value': v, 'entity_type': entity_type, 'mode': 'exact'}
                for v in unique[start : start + REGISTRY_BATCH_SIZE]
            ],
            timeout=REGISTRY_TIMEOUT,
        )
        response.raise_for_status()
        answers.extend(response.json())
    return answers


def accept_model(answer: dict[str, Any]) -> bool:
    """Whether a model answer names this model and not a neighbour.

    A ``normalized`` match can drop a variant suffix
    (``grok-4.1-fast-reasoning`` -> ``xai/grok-4-1``), so a non-exact answer is
    kept only when its name differs from the query by case and punctuation.
    """
    canonical = answer.get('canonical_id')
    if not canonical or answer.get('created_new') or '/' not in canonical:
        return False
    if answer.get('strategy') == 'exact':
        return True
    return registry_mod.normalize(
        canonical.split('/', 1)[1]
    ) == registry_mod.normalize(answer.get('raw_value') or '')


def accept_exact(answer: dict[str, Any]) -> bool:
    return bool(
        answer.get('canonical_id')
        and not answer.get('created_new')
        and answer.get('strategy') == 'exact'
    )


def fetch_metric_record(
    metric_id: str, base_url: str = registry_mod.REGISTRY_BASE_URL
) -> dict[str, Any]:
    """The registry's metric entry (direction and declared bounds)."""
    response = requests.get(
        f'{base_url.rstrip("/")}/api/v1/metrics/{metric_id}',
        timeout=REGISTRY_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def resolve_entities(
    payloads: dict[str, Any],
    resolve: Any = resolve_batch,
    metric_record: Any = fetch_metric_record,
) -> Resolutions:
    """Resolve every model, benchmark, metric and harness this run emits."""
    resolutions = Resolutions()
    slugs = [s for s, _ in model_queries(payloads)]
    benchmarks = [parse_benchmark_ref(ref)[1] for ref in payloads]
    plan = (
        ('model', slugs, accept_model, resolutions.models),
        ('benchmark', benchmarks, accept_exact, resolutions.benchmarks),
        (
            'metric',
            [RATING_METRIC_QUERY, TASK_METRIC_ID],
            accept_exact,
            resolutions.metrics,
        ),
        ('harness', [HARNESS_QUERY], accept_exact, resolutions.harnesses),
    )
    try:
        for entity_type, values, accept, target in plan:
            for answer in resolve(entity_type, values):
                if accept(answer):
                    target[answer['raw_value']] = answer
        shared = {s for s in benchmarks if benchmarks.count(s) > 1}
        for slug in shared & set(resolutions.benchmarks):
            del resolutions.benchmarks[slug]
        for answer in resolutions.metrics.values():
            answer['record'] = metric_record(answer['canonical_id'])
    except Exception as error:  # never fatal: ids stay source-derived
        resolutions.error = f'{type(error).__name__}: {error}'
    return resolutions


def _registry_details(prefix: str, answer: dict[str, Any] | None) -> dict:
    if answer is None:
        return {f'{prefix}_registry_strategy': 'unresolved'}
    return {
        f'{prefix}_registry_id': str(answer['canonical_id']),
        f'{prefix}_registry_strategy': str(answer.get('strategy')),
        f'{prefix}_registry_confidence': str(answer.get('confidence')),
        f'{prefix}_registry_review_status': str(answer.get('review_status')),
    }


# -- model identity -----------------------------------------------------------


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ''


#: Run settings Kaggle marks in parentheses at the end of a display name
#: (``Claude Sonnet 4.5 (thinking)``). ``reasoning`` / ``non-reasoning`` are
#: left out on purpose: on Kaggle they name distinct xAI API models
#: (``grok-4.20-0309-non-reasoning``), which stay part of the identity.
THINKING_MODE_TOKENS = frozenset(
    {'thinking', 'non-thinking', 'no thinking', 'no-thinking'}
)
EFFORT_TOKENS = frozenset(
    {'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'}
)
_TRAILING_GROUP_RE = re.compile(r'\s*\(([^()]*)\)\s*$')


def display_settings(name: str) -> dict[str, str]:
    """Thinking mode / effort marked in a display name's trailing parentheses.

    Settings are spelled as the source spells them. Any other parenthesised
    token is left alone.
    """
    settings: dict[str, str] = {}
    rest = name.strip()
    while True:
        match = _TRAILING_GROUP_RE.search(rest)
        if not match or not rest[: match.start()].strip():
            break
        for token in (t.strip() for t in match.group(1).split(',')):
            low = token.lower()
            if low in THINKING_MODE_TOKENS:
                settings.setdefault('thinking_mode', token)
            elif low in EFFORT_TOKENS:
                settings.setdefault('reasoning_effort', token)
        rest = rest[: match.start()].rstrip()
    return settings


def _without_default(row: dict[str, Any]) -> str:
    """The slug without Kaggle's ``-default`` config marker.

    Kaggle names a model's default configuration by suffixing the slug
    (``claude-opus-4-6-default``, display name ``Claude Opus 4.6``); that is a
    run setting, not part of the model. The suffix is kept when the display
    name itself says ``default``.
    """
    slug = require_identity(
        _text(row.get('modelVersionSlug')), 'modelVersionSlug'
    )
    name = _text(row.get('modelVersionName')).lower()
    if slug.endswith(DEFAULT_CONFIG_SUFFIX) and 'default' not in name:
        trimmed = slug[: -len(DEFAULT_CONFIG_SUFFIX)]
        if trimmed:
            return trimmed
    return slug


def model_split(row: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """The model slug to resolve, and the run settings taken off it.

    A setting is taken off only when the display name marks it in trailing
    parentheses; its spelling is then removed from the slug as a whole
    hyphen-separated segment (``claude-sonnet-4-5-thinking-20250929`` ->
    ``claude-sonnet-4-5-20250929``).
    """
    query = _without_default(row)
    settings = display_settings(_text(row.get('modelVersionName')))
    for value in settings.values():
        segment = re.escape(re.sub(r'\s+', '-', value.lower()))
        trimmed = re.sub(rf'-{segment}(?=-|$)', '', query, count=1)
        if trimmed:
            query = trimmed
    return query, settings


def model_query(row: dict[str, Any]) -> str:
    """The model slug to resolve: run settings and config markers removed."""
    return model_split(row)[0]


def model_queries(payloads: dict[str, Any]) -> list[tuple[str, str]]:
    """Distinct ``(query slug, raw slug)`` pairs across every payload."""
    pairs = set()
    for payload in payloads.values():
        rows = payload.get('rows') if isinstance(payload, dict) else None
        for row in rows if isinstance(rows, list) else []:
            try:
                pairs.add((model_query(row), _text(row['modelVersionSlug'])))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    return sorted(pairs)


def model_identity(
    query: str,
    resolutions: Resolutions,
    registry: registry_mod.Registry,
) -> tuple[str, str, dict[str, str]]:
    """Return ``(model_id, developer, provenance details)`` for one slug.

    A registry canonical wins; otherwise the publishing namespace comes from
    ``helpers.get_developer`` and the id is ``<namespace>/<slug>``, marked
    unresolved. A slug neither can attribute raises, so it is reported rather
    than filed under a guessed developer.
    """
    answer = resolutions.models.get(query)
    details = _registry_details('model', answer)
    if answer is not None:
        model_id = answer['canonical_id']
        namespace = model_id.split('/', 1)[0]
    else:
        namespace = require_identity(
            get_developer(query), f'developer of Kaggle model {query!r}'
        )
        model_id = f'{namespace}/{query}'
    spelling = resolutions.namespace_casing.get(namespace.lower(), namespace)
    if spelling != namespace:
        namespace = spelling
        model_id = f'{spelling}/{model_id.split("/", 1)[1]}'
    org = registry.org(namespace)
    details.update(
        {k: v for k, v in org.provenance('developer').items() if v is not None}
    )
    return model_id, org.canonical_id or namespace, details


def namespace_casing(
    queries: list[str], resolutions: Resolutions
) -> dict[str, str]:
    """One spelling per model-id namespace, keyed by its lowercase form.

    The registry spells some namespaces two ways (``Qwen/Qwen3-32B`` beside
    ``qwen/qwen3.8-max``), which would file one publisher under two datastore
    directories. The spelling most of this run's models use wins; a tie goes
    to the lowercase one.
    """
    counts: dict[str, dict[str, int]] = {}
    for query in set(queries):
        answer = resolutions.models.get(query)
        namespace = (
            answer['canonical_id'].split('/', 1)[0]
            if answer
            else get_developer(query)
        )
        if not namespace or namespace == 'unknown':
            continue
        spellings = counts.setdefault(namespace.lower(), {})
        spellings[namespace] = spellings.get(namespace, 0) + 1
    return {
        key: min(spellings, key=lambda s: (-spellings[s], s != s.lower(), s))
        for key, spellings in counts.items()
    }


# -- values -------------------------------------------------------------------


def parse_timestamp(value: Any) -> str | None:
    """Kaggle's ISO-8601 UTC time as a Unix-epoch string; None if absent."""
    text = _text(value)
    if not text:
        return None
    match = re.fullmatch(
        r'(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})',
        text,
    )
    if not match:
        raise ValueError(f'unparseable evaluationDate: {value!r}')
    base, fraction, zone = match.groups()
    # fromisoformat takes at most six fractional digits; Kaggle sends seven
    stamp = base + (f'.{fraction[:6]}' if fraction else '')
    stamp += '+00:00' if zone == 'Z' else zone
    parsed = datetime.fromisoformat(stamp).astimezone(timezone.utc)
    return _epoch(parsed.timestamp())


def _epoch(value: float) -> str:
    return f'{value:.6f}'.rstrip('0').rstrip('.')


def _numeric_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    payload = result.get('numericResult')
    if not isinstance(payload, dict):
        payload = result.get('numericResultNullable')
    return payload if isinstance(payload, dict) else None


def _task_value(task: dict[str, Any]) -> tuple[str, Any] | None:
    """``('numeric', value)``, ``('boolean', value)``, or None if absent."""
    result = task.get('result')
    if not isinstance(result, dict):
        return None
    if result.get('hasNumericResult'):
        payload = _numeric_payload(result)
        if payload is None or payload.get('value') is None:
            return None
        return 'numeric', payload['value']
    if result.get('hasBooleanResult'):
        value = result.get('booleanResult')
        if isinstance(value, bool):
            return 'boolean', value
    return None


def unit_interval_tasks(rows: list[dict[str, Any]]) -> set[str]:
    """Task names whose every published value is a ``percentages`` in [0, 1].

    ``percentages`` is a display format, not a range: some benchmarks publish
    negative values under it. A task gets [0, 1] bounds only when no row of
    its leaderboard contradicts them, so one task never carries two scales.
    """
    ok: dict[str, bool] = {}
    for row in rows:
        tasks = row.get('taskResults') if isinstance(row, dict) else None
        for task in tasks if isinstance(tasks, list) else []:
            if not isinstance(task, dict):
                continue
            name = _text(task.get('benchmarkTaskName'))
            if not name:
                continue
            value = _task_value(task)
            fits = task.get('displayType') == 'percentages' and (
                value is None
                or (
                    value[0] == 'numeric'
                    and isinstance(value[1], (int, float))
                    and not isinstance(value[1], bool)
                    and math.isfinite(value[1])
                    and 0.0 <= value[1] <= 1.0
                )
            )
            ok[name] = ok.get(name, True) and fits
    return {name for name, fits in ok.items() if fits}


def task_names(rows: list[dict[str, Any]]) -> set[str]:
    names = set()
    for row in rows:
        tasks = row.get('taskResults') if isinstance(row, dict) else None
        for task in tasks if isinstance(tasks, list) else []:
            if isinstance(task, dict) and _text(task.get('benchmarkTaskName')):
                names.add(_text(task['benchmarkTaskName']))
    return names


def _uncertainty(
    score: float, payload: dict[str, Any], details: dict[str, str]
) -> Uncertainty | None:
    """Kaggle's interval and spread, as absolute bounds around the score."""
    interval = None
    if payload.get('hasUnevenConfidenceInterval'):
        uneven = payload.get('unevenConfidenceInterval')
        if not isinstance(uneven, dict):
            raise ValueError('uneven confidence interval payload is missing')
        plus = require_finite_number(uneven.get('plus'), 'CI plus')
        minus = require_finite_number(uneven.get('minus'), 'CI minus')
        interval = ConfidenceInterval(
            lower=score - minus, upper=score + plus, method='reported_by_source'
        )
        details['kaggle_ci_plus'] = repr(plus)
        details['kaggle_ci_minus'] = repr(minus)
    elif payload.get('hasConfidenceInterval'):
        half = require_finite_number(
            payload.get('confidenceInterval'), 'confidence interval'
        )
        interval = ConfidenceInterval(
            lower=score - half, upper=score + half, method='reported_by_source'
        )
        details['kaggle_ci_half_width'] = repr(half)
    deviation = None
    if payload.get('hasStandardDeviation'):
        deviation = require_finite_number(
            payload.get('standardDeviation'), 'standard deviation'
        )
    if interval is None and deviation is None:
        return None
    return Uncertainty(
        confidence_interval=interval, standard_deviation=deviation
    )


# -- conversion ---------------------------------------------------------------


class MissingResult(ValueError):
    """A leaderboard cell the model was not scored on: a gap, not an error."""


@dataclass
class BoardContext:
    """What every row of one leaderboard shares."""

    ref: str
    parent: str
    single_task: bool
    bounded_tasks: set[str]
    rating_tasks: set[str]
    versioned_tasks: set[str]
    benchmark_details: dict[str, str]
    resolutions: Resolutions


def board_context(
    ref: str,
    rows: list[dict[str, Any]],
    resolutions: Resolutions,
    rating_tasks: set[str],
) -> BoardContext:
    """The benchmark's evaluation name and the per-task scale decisions.

    The parent evaluation name is the registry canonical when the Kaggle slug
    resolves exactly, else the source's own ``owner/slug``.
    """
    slug = parse_benchmark_ref(ref)[1]
    answer = resolutions.benchmarks.get(slug)
    names = task_names(rows)
    versioned = repeated_task_names(rows)
    return BoardContext(
        ref=ref,
        parent=answer['canonical_id'] if answer else ref,
        single_task=len(names) == 1 and not versioned,
        bounded_tasks=unit_interval_tasks(rows),
        rating_tasks=rating_tasks & names,
        versioned_tasks=versioned,
        benchmark_details=_registry_details('benchmark', answer),
        resolutions=resolutions,
    )


def repeated_task_names(rows: list[dict[str, Any]]) -> set[str]:
    """Task names that occur more than once within a single row.

    Kaggle lists two versions of one task under the same name on some boards;
    those are told apart by ``taskVersion``.
    """
    repeated = set()
    for row in rows:
        tasks = row.get('taskResults') if isinstance(row, dict) else None
        seen: set[str] = set()
        for task in tasks if isinstance(tasks, list) else []:
            name = (
                _text(task.get('benchmarkTaskName'))
                if isinstance(task, dict)
                else ''
            )
            if name in seen:
                repeated.add(name)
            seen.add(name)
    return repeated


def task_key(ctx: BoardContext, task: dict[str, Any]) -> str:
    """The task's name, qualified by its version where the name repeats."""
    name = _text(task.get('benchmarkTaskName'))
    if name in ctx.versioned_tasks:
        return f'{name}@v{task.get("taskVersion")}'
    return name


def evaluation_name(ctx: BoardContext, task: str) -> str:
    """``<benchmark>`` for its headline, ``<benchmark>.<task>`` otherwise.

    The headline is the only task of a single-task board, or the
    ``(Overall)`` column Kaggle adds to a multi-task one.
    """
    if ctx.single_task or task == OVERALL_TASK:
        return ctx.parent
    return f'{ctx.parent}.{task}'


def _metric(
    ctx: BoardContext,
    name: str,
    value_kind: str,
    display_type: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    """``MetricConfig`` keyword arguments and details for one task."""
    details: dict[str, str] = {'kaggle_task_name': name}
    if display_type:
        details['kaggle_display_type'] = display_type
    if name == OVERALL_TASK:
        details['aggregation_level'] = 'overall'
    rating = ctx.resolutions.metrics.get(RATING_METRIC_QUERY)
    if name in ctx.rating_tasks and rating is not None:
        record = rating.get('record') or {}
        kwargs: dict[str, Any] = {
            'metric_id': rating['canonical_id'],
            'metric_name': 'Elo rating',
            'metric_kind': 'elo',
            'lower_is_better': bool(record.get('lower_is_better', False)),
        }
        details.update(_registry_details('metric', rating))
        details['bounds_status'] = 'unknown'
        return kwargs, details
    task_metric = ctx.resolutions.metrics.get(TASK_METRIC_ID)
    kwargs = {
        'metric_id': task_metric['canonical_id']
        if task_metric
        else TASK_METRIC_ID,
        'metric_name': TASK_METRIC_NAME,
        'lower_is_better': False,
    }
    details['polarity'] = 'unknown'
    details.update(_registry_details('metric', task_metric))
    if name in ctx.rating_tasks:
        details['rating_metric_registry_strategy'] = 'unresolved'
    if value_kind == 'boolean':
        kwargs.update(score_type=ScoreType.binary, min_score=0.0, max_score=1.0)
    elif name in ctx.bounded_tasks and name not in ctx.rating_tasks:
        kwargs.update(
            score_type=ScoreType.continuous, min_score=0.0, max_score=1.0
        )
    else:
        details['bounds_status'] = 'unknown'
    unit = DISPLAY_UNITS.get(display_type)
    if unit and value_kind == 'numeric':
        kwargs['metric_unit'] = unit
    return kwargs, details


def task_result(
    ctx: BoardContext,
    task: dict[str, Any],
    generation_config: GenerationConfig | None,
) -> EvaluationResult:
    """One leaderboard cell -> one EvaluationResult; raises if it has none."""
    owner, slug = parse_benchmark_ref(ctx.ref)
    name = require_identity(
        _text(task.get('benchmarkTaskName')), 'benchmarkTaskName'
    )
    result = task.get('result')
    if not isinstance(result, dict):
        raise ValueError('task result must be an object')
    value = _task_value(task)
    if value is None:
        raise MissingResult(
            f'task has no result (resultCase {result.get("resultCase")!r})'
        )

    score_details: dict[str, str] = {}
    uncertainty = None
    if value[0] == 'boolean':
        score = 1.0 if value[1] else 0.0
        score_details['kaggle_boolean_result'] = str(value[1]).lower()
    else:
        score = require_finite_number(value[1], 'task value')
        uncertainty = _uncertainty(
            score, _numeric_payload(result) or {}, score_details
        )
    metric_kwargs, metric_details = _metric(
        ctx, name, value[0], _text(task.get('displayType'))
    )

    source_details = {'kaggle_benchmark': ctx.ref, **ctx.benchmark_details}
    key = task_key(ctx, task)
    if evaluation_name(ctx, key) != ctx.parent:
        source_details['parent_benchmark'] = ctx.parent
    task_slug = _text(task.get('benchmarkTaskSlug'))
    if task_slug:
        source_details['kaggle_task_url'] = (
            SITE_URL + task_slug if task_slug.startswith('/') else task_slug
        )
    if task.get('taskVersion') is not None:
        source_details['kaggle_task_version'] = str(task['taskVersion'])

    return EvaluationResult(
        evaluation_result_id=f'{COLLECTION}/{ctx.ref}/{key}',
        evaluation_name=evaluation_name(ctx, key),
        source_data=SourceDataUrl(
            dataset_name=ctx.ref,
            source_type='url',
            url=[PAGE_URL.format(owner=owner, slug=slug)],
            additional_details=source_details,
        ),
        evaluation_timestamp=parse_timestamp(result.get('evaluationDate')),
        metric_config=MetricConfig(
            evaluation_description=f'Kaggle Benchmarks {ctx.ref}: task {name}',
            additional_details=metric_details,
            **metric_kwargs,
        ),
        score_details=ScoreDetails(
            score=score,
            uncertainty=uncertainty,
            details=score_details or None,
        ),
        generation_config=generation_config,
    )


def candidate_settings(row: dict[str, Any]) -> GenerationConfig | None:
    """The configuration and agent a row names, as generation settings.

    Kaggle's configuration (e.g. a reasoning level) and agent/harness are run
    settings, so they live here and never in the model identity.
    """
    details: dict[str, str] = {}
    candidate_class = _text(row.get('candidateClass'))
    if candidate_class:
        details['kaggle_candidate_class'] = candidate_class
    slug = _text(row.get('modelVersionSlug'))
    if slug and slug != _without_default(row):
        details['kaggle_model_config'] = DEFAULT_CONFIG_SUFFIX.lstrip('-')
    for key, name in (
        ('modelVersionConfigName', 'kaggle_model_config_name'),
        ('modelVersionConfigSlug', 'kaggle_model_config_slug'),
    ):
        if _text(row.get(key)):
            details[name] = _text(row.get(key))
    agentic = {
        name: _text(row.get(key))
        for key, name in (
            ('agentName', 'agent_name'),
            ('agentSlug', 'agent_slug'),
            ('harnessName', 'harness_name'),
            ('harnessSlug', 'harness_slug'),
        )
        if _text(row.get(key))
    }
    args = (
        GenerationArgs(
            agentic_eval_config=AgenticEvalConfig(additional_details=agentic)
        )
        if agentic
        else None
    )
    if not details and args is None:
        return None
    return GenerationConfig(
        generation_args=args, additional_details=details or None
    )


def row_identity(ref: str, row: dict[str, Any]) -> str:
    """The stable record identity: raw Kaggle ids, never a resolved id."""
    model_slug = require_identity(
        _text(row.get('modelVersionSlug')), 'modelVersionSlug'
    )
    identity = f'{COLLECTION}/{ref}/{model_slug}'
    config = _text(row.get('modelVersionConfigSlug')) or _text(
        row.get('modelVersionConfigName')
    )
    agent = _text(row.get('agentSlug')) or _text(row.get('agentName'))
    if config:
        identity += f'/config={config}'
    if agent:
        identity += f'/agent={agent}'
    return identity


def _eval_library(resolutions: Resolutions) -> EvalLibrary:
    harness = resolutions.harnesses.get(HARNESS_QUERY)
    return EvalLibrary(
        name=harness['canonical_id'] if harness else HARNESS_QUERY,
        version='unknown',
        additional_details={
            'platform_url': SITE_URL + '/benchmarks',
            **_registry_details('harness', harness),
        },
    )


def convert_row(
    ctx: BoardContext,
    row: dict[str, Any],
    retrieved_timestamp: str,
    registry: registry_mod.Registry,
    failures: list[SourceRecordFailure],
    row_ref: str,
    exclusions: list[SourceRecordExclusion],
) -> tuple[EvaluationLog, str, str]:
    """One leaderboard row -> its log and datastore path components.

    An unscored cell is an exclusion; a row with no scored cell at all raises
    ``MissingResult``.
    """
    failures_before = len(failures)
    owner, slug = parse_benchmark_ref(ctx.ref)
    raw_slug = _text(row.get('modelVersionSlug'))
    model_id, developer, model_details = model_identity(
        model_query(row), ctx.resolutions, registry
    )
    settings = candidate_settings(row)
    tasks = row.get('taskResults')
    if not isinstance(tasks, list):
        raise ValueError('taskResults must be a list')
    results: list[EvaluationResult] = []
    seen_tasks: set[str] = set()
    for task_index, task in enumerate(tasks):
        try:
            if not isinstance(task, dict):
                raise ValueError('task result must be an object')
            key = task_key(ctx, task)
            if key in seen_tasks:
                raise ValueError(f'duplicate task {key!r}')
            seen_tasks.add(key)
            results.append(task_result(ctx, task, settings))
        except MissingResult as exc:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=f'{row_ref} task {task_index}',
                    reason=str(exc),
                    source_record=task,
                )
            )
        except Exception as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'{row_ref} task {task_index}',
                    reason=str(exc),
                    source_record=task,
                )
            )
    if not results:
        if len(failures) == failures_before:
            raise MissingResult('row has no scored task')
        raise ValueError('row has no usable task results')

    stamps = [
        float(r.evaluation_timestamp) for r in results if r.evaluation_timestamp
    ]
    display_name = _text(row.get('modelVersionName'))
    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=row_identity(ctx.ref, row),
        retrieved_timestamp=retrieved_timestamp,
        evaluation_timestamp=_epoch(max(stamps)) if stamps else None,
        source_metadata=SourceMetadata(
            source_name='Kaggle Benchmarks',
            source_type='documentation',
            source_organization_name='Kaggle',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details={
                'kaggle_benchmark': ctx.ref,
                'benchmark_owner': owner,
                'benchmark_url': PAGE_URL.format(owner=owner, slug=slug),
                'leaderboard_api_url': API_URL.format(owner=owner, slug=slug),
            },
        ),
        eval_library=_eval_library(ctx.resolutions),
        model_info=ModelInfo(
            name=display_name or raw_slug,
            id=model_id,
            developer=developer,
            additional_details={
                'kaggle_model_version_slug': raw_slug,
                **(
                    {'kaggle_model_version_name': display_name}
                    if display_name
                    else {}
                ),
                **model_details,
                **model_split(row)[1],
                'deployment_type': 'unknown',
                'model_availability': 'unknown',
            },
        ),
        evaluation_results=results,
    )
    namespace, model_name = model_id.split('/', 1)
    return log, namespace, model_name


def convert_leaderboard(
    ref: str,
    payload: dict[str, Any],
    output_dir: str | Path,
    retrieved_timestamp: str,
    resolutions: Resolutions,
    registry: registry_mod.Registry,
    rating_tasks: set[str] = frozenset(),
) -> tuple[
    list[EvaluationLogOutput],
    list[SourceRecordFailure],
    list[SourceRecordExclusion],
    int,
]:
    """Convert one board; returns outputs, failures, exclusions, row count."""
    rows = payload.get('rows')
    if not isinstance(rows, list) or not rows:
        failure = SourceRecordFailure(
            source_ref=ref,
            reason='leaderboard has no rows',
            source_record={'rows': rows if isinstance(rows, list) else None},
        )
        return [], [failure], [], 0
    ctx = board_context(ref, rows, resolutions, set(rating_tasks))
    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(rows):
        row_ref = f'{ref} row {index}'
        before = len(failures)
        try:
            if not isinstance(row, dict):
                raise ValueError('leaderboard row must be an object')
            identity = row_identity(ref, row)
            if identity in seen_ids:
                raise ValueError(f'duplicate row identity {identity!r}')
            seen_ids.add(identity)
            log, namespace, model_name = convert_row(
                ctx,
                row,
                retrieved_timestamp,
                registry,
                failures,
                row_ref,
                exclusions,
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=log,
                    base_dir=output_dir,
                    developer=namespace,
                    model_name=model_name,
                )
            )
        except MissingResult as exc:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=row_ref, reason=str(exc), source_record=row
                )
            )
        except Exception as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=row_ref,
                    reason=(
                        f'no output written: {exc}'
                        if len(failures) > before
                        else str(exc)
                    ),
                    source_record=row,
                )
            )
    return outputs, failures, exclusions, len(rows)


def convert_benchmarks(
    payloads: dict[str, dict[str, Any] | Exception],
    output_dir: str | Path,
    retrieved_timestamp: str,
    resolutions: Resolutions | None = None,
    registry: registry_mod.Registry | None = None,
    rating_tasks: dict[str, set[str]] | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every fetched leaderboard; a fetch error is a failure too."""
    registry = registry if registry is not None else registry_mod.Registry()
    resolutions = resolutions if resolutions is not None else Resolutions()
    if not resolutions.namespace_casing:
        fetched = {k: v for k, v in payloads.items() if isinstance(v, dict)}
        resolutions.namespace_casing = namespace_casing(
            [query for query, _ in model_queries(fetched)], resolutions
        )
    rating_tasks = rating_tasks if rating_tasks is not None else {}
    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    total = 0
    for ref, payload in payloads.items():
        if isinstance(payload, Exception):
            failures.append(
                SourceRecordFailure(
                    source_ref=ref, reason=f'fetch failed: {payload}'
                )
            )
            continue
        converted, failed, excluded, count = convert_leaderboard(
            ref,
            payload,
            output_dir,
            retrieved_timestamp,
            resolutions,
            registry,
            rating_tasks.get(ref, set()),
        )
        outputs.extend(converted)
        failures.extend(failed)
        exclusions.extend(excluded)
        total += count
    return SourceConversionResult(
        source_name='Kaggle Benchmarks',
        total_records=total,
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def resolution_summary(
    payloads: dict[str, Any], resolutions: Resolutions
) -> dict[str, tuple[int, int]]:
    """``entity kind -> (resolved, queried)`` for the run report."""
    models = {q for q, _ in model_queries(payloads)}
    benchmarks = {parse_benchmark_ref(ref)[1] for ref in payloads}
    return {
        'model': (len(models & set(resolutions.models)), len(models)),
        'benchmark': (
            len(benchmarks & set(resolutions.benchmarks)),
            len(benchmarks),
        ),
        'metric': (len(resolutions.metrics), 2),
        'harness': (len(resolutions.harnesses), 1),
    }


# -- command line -------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Convert Kaggle Benchmarks leaderboards to EEE records.'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(OUTPUT_DIR),
        help=f'Datastore collection directory (default: {OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--benchmark',
        action='append',
        metavar='OWNER/SLUG',
        help=(
            'Read this benchmark instead of the pinned list; repeatable. '
            f'Default: every entry of {BENCHMARKS_FILE.name}.'
        ),
    )
    parser.add_argument(
        '--input-dir',
        type=Path,
        help=(
            'Read saved leaderboard payloads (<owner>__<slug>.json) instead '
            'of fetching.'
        ),
    )
    parser.add_argument(
        '--save-raw-dir',
        type=Path,
        help='Also write each fetched payload here as <owner>__<slug>.json.',
    )
    parser.add_argument(
        '--request-delay',
        type=float,
        default=REQUEST_DELAY_SECONDS,
        help='Seconds to wait between leaderboard requests (default: 1).',
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Skip eval-card-registry lookups and keep source-derived ids.',
    )
    return parser.parse_args(argv)


def selected_benchmarks(requested: list[str] | None) -> list[str]:
    refs = requested or load_benchmarks()
    chosen = []
    for ref in refs:
        owner, slug = parse_benchmark_ref(ref)
        ref = f'{owner}/{slug}'
        if ref in EXCLUDED_BENCHMARKS:
            print(f'Skipping {ref}: {EXCLUDED_BENCHMARKS[ref]}')
            continue
        if ref not in chosen:
            chosen.append(ref)
    return chosen


def gather_payloads(
    refs: list[str],
    input_dir: Path | None,
    save_raw_dir: Path | None,
    delay: float,
) -> dict[str, dict[str, Any] | Exception]:
    payloads: dict[str, dict[str, Any] | Exception] = {}
    for position, ref in enumerate(refs):
        try:
            if input_dir is not None:
                payloads[ref] = json.loads(
                    (input_dir / payload_filename(ref)).read_text('utf-8')
                )
            else:
                if position and delay > 0:
                    time.sleep(delay)
                payloads[ref] = fetch_leaderboard(ref)
                if save_raw_dir is not None:
                    save_raw_dir.mkdir(parents=True, exist_ok=True)
                    (save_raw_dir / payload_filename(ref)).write_text(
                        json.dumps(payloads[ref]), encoding='utf-8'
                    )
        except (FetchError, OSError, ValueError) as exc:
            payloads[ref] = exc
        rows = payloads[ref]
        count = (
            len(rows.get('rows') or [])
            if isinstance(rows, dict)
            else f'error: {rows}'
        )
        print(f'[{position + 1}/{len(refs)}] {ref}: {count}')
    return payloads


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    refs = selected_benchmarks(args.benchmark)
    retrieved_timestamp = str(time.time())
    payloads = gather_payloads(
        refs, args.input_dir, args.save_raw_dir, args.request_delay
    )
    fetched = {k: v for k, v in payloads.items() if isinstance(v, dict)}

    resolutions = Resolutions()
    if not args.no_registry_resolve:
        resolutions = resolve_entities(fetched)
        if resolutions.error:
            print(
                f'Registry unavailable, ids stay unresolved: {resolutions.error}'
            )
        for kind, (hit, asked) in resolution_summary(
            fetched, resolutions
        ).items():
            print(f'Registry {kind}: {hit}/{asked} resolved')
    registry = registry_mod.Registry(enabled=not args.no_registry_resolve)

    result = convert_benchmarks(
        payloads,
        args.output_dir,
        retrieved_timestamp,
        resolutions,
        registry,
        load_rating_tasks(),
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'Wrote {len(paths)} records from {result.total_records} rows of '
        f'{len(refs)} benchmarks to {args.output_dir}'
    )
    if result.failures or result.exclusions:
        report = save_failure_report(
            result, default_failure_report_path(args.output_dir)
        )
        print(
            f'{len(result.failures)} failures, {len(result.exclusions)} '
            f'exclusions (unscored task cells); report: {report}'
        )
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

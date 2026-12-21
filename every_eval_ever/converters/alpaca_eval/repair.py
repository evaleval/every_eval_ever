"""One-time repair of published ``alpaca_eval_v1`` / ``alpaca_eval_v2`` records.

The published records predate the current converter. From the record alone,
this brings each one as close as it allows to what the converter now emits:

- identity: the leaderboard slug (``model_info.name``) is re-attributed with
  the converter's ``name_pattern`` rung (the fixed ``get_developer``). A record
  filed under no developer is re-attributed that way or deleted. A record whose
  org prefix the slug does not start with, and that the rung cannot place, was
  attributed by a family name inside a finetune's name
  (``meta-llama/openbuddy-llama2-70b-v10.1``) and raises :class:`Unrepairable`;
- ``model_info.developer`` is the registry's canonical org;
- a ``-best-of-N`` slug loses that tail in ``model_info.id``, and ``N`` goes to
  each result's ``generation_config.additional_details.best_of``;
- every result gets the converter's metric id, name, kind, unit, bounds,
  description and ``evaluation_name``; win rates move to the registry's scale
  (a decimal shift, so exact) and the standard error with them.
"""

from __future__ import annotations

import copy
import math
import re
from decimal import Decimal
from typing import Any, Dict, Optional, Tuple

from every_eval_ever.converters.alpaca_eval.adapter import (
    LEADERBOARDS,
    _resolve_metrics,
    _ResolvedMetric,
)
from every_eval_ever.converters.alpaca_eval.identity import peel_best_of
from every_eval_ever.helpers.developer import (
    DEVELOPER_PATTERNS,
    developer_for,
    get_developer,
)
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import is_unattributed

#: Legacy ``evaluation_name`` -> the converter's source column.
LEGACY_RESULT_COLUMNS = {
    'Win Rate': 'win_rate',
    'Length-Controlled Win Rate': 'length_controlled_winrate',
    'Discrete Win Rate': 'discrete_win_rate',
    'Average Response Length': 'avg_length',
}

#: Families the legacy converter filed under an org that ``DEVELOPER_PATTERNS``
#: does not name. Only used to tell a prefix the slug starts with from one
#: matched inside the slug.
LEGACY_FAMILIES = {
    'HuggingFaceH4': ('zephyr',),
    'timdettmers': ('guanaco',),
}

_COLLECTIONS = {cfg['collection']: cfg for cfg in LEADERBOARDS.values()}
_NON_ALNUM = re.compile(r'[^a-z0-9]+')


def _norm(value: str) -> str:
    return _NON_ALNUM.sub('', value.lower())


def _leaderboard(record: Dict[str, Any]) -> Dict[str, Any]:
    collection = str(record.get('evaluation_id') or '').split('/', 1)[0]
    if collection not in _COLLECTIONS:
        raise Unrepairable(
            f'evaluation_id names no AlpacaEval leaderboard: '
            f'{record.get("evaluation_id")!r}'
        )
    return _COLLECTIONS[collection]


def _prefix_starts_slug(prefix: str, slug: str) -> bool:
    """True when *slug* begins with a family the legacy converter filed under *prefix*."""
    lowered = slug.lower().replace('_', '-')
    for pattern, namespace in DEVELOPER_PATTERNS.items():
        if namespace != prefix or not lowered.startswith(pattern):
            continue
        rest = lowered[len(pattern) :]
        if not rest or not rest[0].isalpha() or len(pattern) >= 4:
            return True
    families = (prefix, *LEGACY_FAMILIES.get(prefix, ()))
    return any(_norm(slug).startswith(_norm(family)) for family in families)


def _namespace(record: Dict[str, Any], slug: str) -> Tuple[str, bool]:
    """``(id namespace, whether the name_pattern rung chose it)``.

    The namespace is ``''`` for a record filed under no developer that the rung
    cannot place either.
    """
    model_id = str((record.get('model_info') or {}).get('id') or '')
    prefix = model_id.split('/', 1)[0] if '/' in model_id else ''
    found = get_developer(slug)
    if is_unattributed(record):
        return (found, True) if found != 'unknown' else ('', False)
    if found != 'unknown':
        return found, found != prefix
    if _prefix_starts_slug(prefix, slug):
        return prefix, False
    raise Unrepairable(
        f'{model_id}: the {prefix!r} prefix matches a family inside the slug, '
        'not its start, and the slug names no developer; re-resolving it needs '
        "the entry's upstream config"
    )


def _fix_identity(out: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Correct ``model_info`` in place: ``(keep the record, best_of)``."""
    info = out.setdefault('model_info', {})
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    model_id = str(info.get('id') or '')
    slug = str(info.get('name') or model_id.split('/')[-1])
    tail = model_id.split('/')[-1] or slug
    base, best_of = peel_best_of(tail)
    if details.get('identity_source') not in (None, 'name_pattern'):
        # Resolved from upstream evidence by the current converter.
        return True, best_of
    namespace, by_pattern = _namespace(out, base)
    if not namespace:
        return False, None
    new_id = f'{namespace}/{base}'
    if new_id != model_id:
        details.setdefault('raw_model_id', model_id)
        info['id'] = new_id
    if by_pattern:
        details['identity_source'] = 'name_pattern'
    details.setdefault('leaderboard_slug', slug)
    raw_developer = info.get('developer')
    developer = developer_for(namespace)
    if raw_developer and raw_developer != developer:
        details.setdefault('raw_developer', raw_developer)
    info['developer'] = developer
    for key, value in Registry().org(namespace).provenance('developer').items():
        if value is not None:
            details.setdefault(key, str(value))
    return True, best_of


def _shift(value: Any, factor: Decimal) -> Any:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return value
    return float(Decimal(repr(value)) * factor)


def _scale_factor(config: Dict[str, Any], metric: _ResolvedMetric) -> Decimal:
    """What a stored score is multiplied by to land on *metric*'s bounds."""
    if metric.spec.source_max is None:
        return Decimal(1)
    old_min, old_max = config.get('min_score'), config.get('max_score')
    if old_min == metric.min_score and old_max == metric.max_score:
        return Decimal(1)
    try:
        factor = Decimal(repr(float(metric.max_score))) / Decimal(
            repr(float(old_max))
        )
    except (TypeError, ValueError, ArithmeticError):
        factor = Decimal(0)
    exact = factor > 0 and factor == Decimal(10) ** factor.adjusted()
    if not exact or old_min != metric.min_score:
        raise Unrepairable(
            f'{metric.spec.column} stored on [{old_min}, {old_max}] does not '
            f'convert exactly to [{metric.min_score}, {metric.max_score}]'
        )
    return factor


def _bound(value: float) -> Any:
    if math.isinf(value):
        return 'Infinity' if value > 0 else '-Infinity'
    return value


def _fix_result(
    result: Dict[str, Any],
    record: Dict[str, Any],
    cfg: Dict[str, Any],
    metrics: Dict[str, _ResolvedMetric],
    evaluation_name: str,
    benchmark_provenance: Dict[str, Any],
    best_of: Optional[str],
) -> Dict[str, Any]:
    config = result.setdefault('metric_config', {})
    column = LEGACY_RESULT_COLUMNS.get(result.get('evaluation_name'))
    if column is None:
        column = next(
            (
                m.spec.column
                for m in metrics.values()
                if m.spec.metric_name == config.get('metric_name')
            ),
            None,
        )
    if column is None:
        raise Unrepairable(
            f'unrecognised result {result.get("evaluation_name")!r}'
        )
    metric = metrics[column]
    spec = metric.spec

    factor = _scale_factor(config, metric)
    score_details = result.setdefault('score_details', {})
    if factor != 1:
        score_details['score'] = _shift(score_details.get('score'), factor)
    error = (score_details.get('uncertainty') or {}).get('standard_error')
    if isinstance(error, dict):
        if factor != 1:
            error['value'] = _shift(error.get('value'), factor)
        # Upstream reports pandas' `.sem()`, not a bootstrap estimate.
        error['method'] = 'analytic'

    description = spec.description.format(
        samples='',
        annotator=cfg['annotator'],
        baseline=cfg['baseline'],
        preference_rule=cfg['preference_rule'],
    )
    details = dict(config.get('additional_details') or {})
    details.update(
        {
            'source_column': spec.column,
            'source_scale': spec.metric_unit,
            'score_scale_divisor': str(metric.scale),
            'direction': (
                'higher_is_better'
                if spec.judge_scored
                else 'not a quality metric: neither direction is better'
            ),
        }
    )
    for key, value in {
        **metric.resolution.provenance('metric'),
        **benchmark_provenance,
    }.items():
        if value is not None:
            details[key] = str(value)
    config.update(
        {
            'evaluation_description': re.sub(r'\s+', ' ', description),
            'metric_id': metric.metric_id,
            'metric_name': spec.metric_name,
            'metric_kind': spec.metric_kind,
            'metric_unit': metric.metric_unit,
            'metric_parameters': {
                'baseline_model': cfg['baseline'],
                'annotator': cfg['annotator'],
                'leaderboard_version': cfg['leaderboard_version'],
            },
            'lower_is_better': metric.lower_is_better,
            'score_type': 'continuous',
            'min_score': _bound(metric.min_score),
            'max_score': _bound(metric.max_score),
            'additional_details': details,
        }
    )
    result['evaluation_name'] = evaluation_name
    result.setdefault(
        'evaluation_result_id', f'{record["evaluation_id"]}/{spec.metric_name}'
    )
    if best_of:
        generation = result.get('generation_config')
        if not isinstance(generation, dict):
            generation = {}
            result['generation_config'] = generation
        extra = generation.get('additional_details')
        if not isinstance(extra, dict):
            extra = {}
            generation['additional_details'] = extra
        extra.setdefault('best_of', best_of)
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    cfg = _leaderboard(out)
    keep, best_of = _fix_identity(out)
    if not keep:
        return None
    registry = Registry()
    metrics = {m.spec.column: m for m in _resolve_metrics(registry)}
    benchmark = registry.benchmark(cfg['benchmark_query'])
    evaluation_name = benchmark.canonical_id or cfg['evaluation_name']
    out['evaluation_results'] = [
        _fix_result(
            result,
            out,
            cfg,
            metrics,
            evaluation_name,
            benchmark.provenance('benchmark'),
            best_of,
        )
        for result in out.get('evaluation_results') or []
    ]
    return out

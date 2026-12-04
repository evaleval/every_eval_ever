"""Correct published llm-stats records to what the fixed adapter emits.

- ``developer`` is the registry org for the LLM Stats provider slug, and the
  id prefix follows it (``qwen/`` -> ``alibaba/``, ``zai-org/`` -> ``zai/``).
- A trailing effort tier leaves the id for ``additional_details.reasoning_effort``
  when the record's display name states the same tier.
- Codeforces / CFEval ratings are unbounded Elo scores; a value <= 1 there is
  not a rating and its result is dropped.
- A cap taken from the observed score (``bound_strategy: observed_value``) or
  a percent scale guessed from the score (``inferred_percent``) gives way to
  no bounds and ``bounds_status: unknown``.

A record left with no results is removed.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.llm_stats.adapter import (
    ELO_BENCHMARK_IDS,
    model_developer,
    normalize_metric_unit,
    normalize_slug,
    stated_reasoning_effort,
)
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import (
    is_unattributed,
    map_results,
)

_DISPLAY_NAME_KEYS = (
    'raw_display_name',
    'raw_displayname',
    'raw_name',
    'raw_model_name',
)


def _fix_model_info(record: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    model_id = info.get('id')
    raw_developer = info.get('developer')
    if not isinstance(model_id, str) or '/' not in model_id:
        raise Unrepairable(
            f'model_info.id has no developer prefix: {model_id!r}'
        )
    if not isinstance(raw_developer, str) or not raw_developer.strip():
        raise Unrepairable('model_info.developer is blank')
    try:
        developer = model_developer(raw_developer)
    except ValueError as exc:
        raise Unrepairable(str(exc)) from exc

    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    display = next(
        (details[key] for key in _DISPLAY_NAME_KEYS if details.get(key)),
        info.get('name'),
    )
    model_part = model_id.split('/', 1)[1]
    peeled, effort = stated_reasoning_effort(model_part, display)
    if effort is not None:
        stated = details.get('reasoning_effort')
        if stated is not None and str(stated).lower() != effort:
            peeled = model_part
        else:
            details['reasoning_effort'] = effort
    info['id'] = f'{developer}/{peeled}'
    info['developer'] = developer
    return out


def _benchmark_id(result: Dict[str, Any]) -> str:
    config = result.get('metric_config') or {}
    raw = (config.get('additional_details') or {}).get('raw_benchmark_id')
    if raw:
        return normalize_slug(raw)
    name = str(result.get('evaluation_name') or '')
    return name.removeprefix('llm_stats.')


def _unbound(config: Dict[str, Any], result: Dict[str, Any]) -> None:
    for key in ('score_type', 'min_score', 'max_score'):
        config.pop(key, None)
    raw_unit = ((result.get('score_details') or {}).get('details') or {}).get(
        'raw_score_unit'
    )
    unit = normalize_metric_unit(raw_unit)
    if unit:
        config['metric_unit'] = unit
    else:
        config.pop('metric_unit', None)
    details = config.setdefault('additional_details', {})
    details['bound_strategy'] = 'undocumented'
    details['bounds_status'] = 'unknown'


def _fix_result(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    config = result.get('metric_config') or {}
    details = config.get('additional_details') or {}
    score = (result.get('score_details') or {}).get('score')

    if _benchmark_id(result) in ELO_BENCHMARK_IDS:
        if not isinstance(score, (int, float)):
            return None
        if score <= 1.0:
            _unbound(config, result)
            return result
        config['score_type'] = 'continuous'
        config['min_score'] = '-Infinity'
        config['max_score'] = 'Infinity'
        config['metric_unit'] = 'elo'
        config.setdefault('additional_details', {})['bound_strategy'] = (
            'elo_unbounded'
        )
        return result

    strategy = details.get('bound_strategy')
    if strategy == 'observed_value':
        _unbound(config, result)
    elif strategy == 'inferred_percent':
        raw_unit = (
            (result.get('score_details') or {}).get('details') or {}
        ).get('raw_score_unit')
        if normalize_metric_unit(raw_unit) == 'percent':
            details['bound_strategy'] = 'source_unit_percent'
        else:
            _unbound(config, result)
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    if is_unattributed(record):
        return None
    return map_results(_fix_model_info(record), _fix_result)

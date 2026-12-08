"""Repair published ``artificial-analysis-llms`` records to what the adapter now emits.

- A 0 on a cost, latency or throughput metric is Artificial Analysis's value
  for "not measured": that result is dropped, and a record left with no
  results is removed.
- Index metrics are bounded 0-100; prices and speeds have no upper bound
  (``"Infinity"``) instead of a cap observed in one snapshot.
- ``model_info.developer`` and the id prefix are the creator resolved through
  the registry (:func:`adapter.resolve_developer`).
- Run settings stated in the model name (``(Non-reasoning, Low Effort)``) go to
  ``model_info.additional_details`` and the matching slug tail leaves the id
  (:func:`adapter.model_identity`).

Benchmark scores of 0 are left alone: they are real results on hard benchmarks.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Optional

from every_eval_ever.adapters.artificial_analysis.adapter import (
    INDEX_MAX_SCORE,
    UNREPORTED_ZERO_KINDS,
    index_metric_id,
    make_model_path_name,
    model_identity,
    resolve_developer,
)
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import (
    is_sentinel,
    map_results,
    unbound_observed_max,
)


def _raw(details: Dict[str, Any], key: str) -> Optional[str]:
    value = details.get(key)
    if value in (None, '', 'null'):
        return None
    return str(value)


_developer = lru_cache(maxsize=None)(resolve_developer)


def _fix_result(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    config = result.get('metric_config') or {}
    kind = config.get('metric_kind')
    score = (result.get('score_details') or {}).get('score')
    if kind in UNREPORTED_ZERO_KINDS and is_sentinel(score):
        return None
    if kind == 'index':
        config['max_score'] = INDEX_MAX_SCORE
        config['metric_id'] = index_metric_id(result.get('evaluation_name'))
        details = config.setdefault('additional_details', {})
        details['bound_strategy'] = 'fixed'
    elif kind in UNREPORTED_ZERO_KINDS:
        result = unbound_observed_max(result, UNREPORTED_ZERO_KINDS)
        details = result['metric_config'].setdefault('additional_details', {})
        details['bound_strategy'] = 'unbounded'
    return result


def _fix_model_info(record: Dict[str, Any]) -> None:
    info = record.get('model_info') or {}
    details = info.get('additional_details')
    if not isinstance(details, dict):
        raise Unrepairable('model_info.additional_details is missing')
    creator_name = _raw(details, 'raw_creator_name')
    model_name = _raw(details, 'raw_model_name') or info.get('name')
    if not creator_name or not model_name:
        raise Unrepairable('record lacks the raw creator or model name')
    developer = _developer(creator_name, _raw(details, 'raw_creator_slug'))
    raw_path = make_model_path_name(
        {'name': model_name, 'slug': _raw(details, 'raw_model_slug')}
    )
    base, settings = model_identity(model_name, raw_path)
    info['id'] = f'{developer}/{base}'
    info['developer'] = developer
    details.update(settings)


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    fixed = map_results(record, _fix_result)
    if fixed is None:
        return None
    _fix_model_info(fixed)
    return fixed

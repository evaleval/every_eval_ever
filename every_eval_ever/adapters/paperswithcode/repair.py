"""Correct published Papers with Code records to what the fixed adapter emits.

Identity is re-derived from the record's own ``raw_model_name`` and
``hf_model_url`` with :func:`adapter.model_identity`; a row it cannot attribute
is removed. Unresolved metrics lose their observed-value bounds and an unknown
direction is marked, as in ``converters/common/metrics.py``.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.paperswithcode.adapter import (
    canonical_benchmark,
    model_identity,
)
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import (
    drop_or_flag,
    map_results,
)


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    config = result.get('metric_config') or {}
    details = config.get('additional_details')
    if isinstance(details, dict):
        if details.get('bound_source') == 'observed_unresolved':
            for key in ('min_score', 'max_score', 'score_type', 'metric_unit'):
                config.pop(key, None)
            details['bound_source'] = 'unresolved'
            details['bounds_status'] = 'unknown'
        if details.get('direction_source') == 'unknown':
            details['polarity'] = 'unknown'
    source = result.get('source_data') or {}
    canonical = canonical_benchmark(source.get('dataset_name'))
    if canonical:
        result['evaluation_name'] = canonical
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
    display = details.get('raw_model_name') or info.get('name')
    try:
        identity = model_identity(display, details.get('hf_model_url'))
    except ValueError as exc:
        return drop_or_flag(
            record, f'not attributable by the fixed adapter: {exc}'
        )

    old_id = info.get('id')
    for key, value in identity.settings.items():
        if key in details and str(details[key]) != value:
            raise Unrepairable(
                f'model_info.additional_details.{key}={details[key]!r} '
                f'disagrees with {value!r} read from {display!r}'
            )
        details[key] = value
    if identity.model_id != old_id:
        details.setdefault('raw_model_id', old_id)
    info['additional_details'] = details
    info['id'] = identity.model_id
    info['developer'] = identity.developer
    out['model_info'] = info
    return map_results(out, _fix_result)

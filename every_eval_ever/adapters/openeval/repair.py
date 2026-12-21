"""Correct published OpenEval records to what the fixed adapter emits.

Identity is re-derived from the record's ``raw_model_name`` with
:func:`adapter.model_identity`; a name no known lab publishes is removed.
Each result's range and direction are recomputed with
:func:`adapter.metric_scale` from its metric name and whether its scores were
all 0/1, replacing bounds taken from observed values.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional

from every_eval_ever.adapters.openeval.adapter import (
    metric_scale,
    model_identity,
)
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import (
    drop_or_flag,
    map_results,
)

_SCALE_KEYS = ('score_type', 'min_score', 'max_score', 'metric_unit')


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    config = result.get('metric_config')
    if not isinstance(config, dict):
        return result
    details = config.get('additional_details')
    if not isinstance(details, dict):
        details = {}
    name = details.get('raw_metric_name') or config.get('metric_name')
    if not isinstance(name, str) or not name:
        raise Unrepairable('a result has no metric name to read its scale from')
    binary = str(details.get('score_values_are_binary')).lower() == 'true'
    scale = metric_scale(name, binary)
    for key in _SCALE_KEYS:
        value = scale[key]
        if value is None:
            config.pop(key, None)
        elif key == 'score_type':
            config[key] = value.value
        elif isinstance(value, float) and math.isinf(value):
            config[key] = 'Infinity' if value > 0 else '-Infinity'
        else:
            config[key] = value
    config['lower_is_better'] = scale['lower_is_better']
    for key in ('bounds_source', 'bounds_status', 'polarity'):
        details.pop(key, None)
    details.update(scale['details'])
    config['additional_details'] = details
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
    name = details.get('raw_model_name') or info.get('name')
    try:
        identity = model_identity(name)
    except ValueError as exc:
        return drop_or_flag(
            record, f'not attributable by the fixed adapter: {exc}'
        )

    old_id = info.get('id')
    for key, value in identity.settings.items():
        if key in details and str(details[key]) != value:
            raise Unrepairable(
                f'model_info.additional_details.{key}={details[key]!r} '
                f'disagrees with {value!r} read from {name!r}'
            )
        details[key] = value
    if identity.model_id != old_id:
        details.setdefault('raw_model_id', old_id)
    info['additional_details'] = details
    info['id'] = identity.model_id
    info['developer'] = identity.developer
    out['model_info'] = info
    return map_results(out, _fix_result)

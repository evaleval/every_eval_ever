"""Repair published Global MMLU Lite records to what the fixed adapter emits."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.global_mmlu_lite.adapter import (
    METRIC_ID,
    absolute_interval,
    model_identity,
    task_evaluation_name,
)
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import map_results

#: Keys :func:`model_identity` owns in ``model_info.additional_details``.
IDENTITY_KEYS = (
    'display_name',
    'raw_model_id',
    'reasoning_effort',
    'reasoning',
    'thinking_budget',
    'config_label',
)


def _fix_interval(result: Dict[str, Any]) -> None:
    """Rewrite a half-width CI stored as ``[-ci, +ci]`` as ``[score-ci, score+ci]``."""
    details = result.get('score_details') or {}
    interval = (details.get('uncertainty') or {}).get('confidence_interval')
    if not isinstance(interval, dict):
        return
    score, lower, upper = (
        details.get('score'),
        interval.get('lower'),
        interval.get('upper'),
    )
    if not all(isinstance(v, (int, float)) for v in (score, lower, upper)):
        return
    # A symmetric pair around zero beside a positive score can only be offsets.
    if lower == -upper and lower <= 0 < score:
        interval['lower'], interval['upper'] = absolute_interval(score, upper)


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    config = result.setdefault('metric_config', {})
    details = config.get('additional_details')
    if not isinstance(details, dict):
        details = {}
    raw_name = details.get('raw_evaluation_name') or result.get(
        'evaluation_name'
    )
    evaluation_name = task_evaluation_name(raw_name)
    if evaluation_name != raw_name:
        details['raw_evaluation_name'] = raw_name
    result['evaluation_name'] = evaluation_name
    if details:
        config['additional_details'] = details
    config.setdefault('metric_id', METRIC_ID)
    config.setdefault('metric_name', 'Accuracy')
    config.setdefault('metric_kind', 'accuracy')
    config.setdefault('metric_unit', 'proportion')
    _fix_interval(result)
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = dict(info.get('additional_details') or {})
    source_id = details.get('raw_model_id') or info.get('id')
    if not isinstance(source_id, str) or not source_id:
        raise Unrepairable('record has no model id')
    slug = source_id.split('/', 1)[-1]
    try:
        model_id, developer, identity = model_identity(
            slug, details.get('display_name')
        )
    except ValueError:
        return None
    for key in IDENTITY_KEYS:
        details.pop(key, None)
    details.update(identity)
    info['id'] = model_id
    info['developer'] = developer
    info['additional_details'] = details
    return map_results(out, _fix_result)

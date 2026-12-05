"""One-time repair of published HAL records.

Re-derives the identity from ``additional_details.hal_model_name`` with the
adapter's own functions: ``model_info.id`` takes the model family's publishing
namespace (``deepseek/`` -> ``deepseek-ai/``), ``model_info.developer`` its
registry org, and a trailing effort tier is recorded as ``reasoning_effort``
(formerly ``inference_effort``). Every result gains the ``accuracy`` metric id
and loses the ``max_attempts: 1`` older schema versions filled in by default.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.hal.adapter import (
    ACCURACY_METRIC,
    get_developer_for_model,
    get_model_id,
    split_effort,
)
from every_eval_ever.tools.repair_normalization.core import Unrepairable


def _drop_default_max_attempts(result: Dict[str, Any]) -> None:
    """Remove the ``max_attempts: 1`` the schema used to fill in by default."""
    args = (result.get('generation_config') or {}).get('generation_args')
    if isinstance(args, dict) and args.get('max_attempts') == 1:
        del args['max_attempts']


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    raw = details.get('hal_model_name') or info.get('name')
    if not raw:
        raise Unrepairable('no HAL model name to re-derive the identity')
    try:
        model_id = get_model_id(raw)
    except ValueError as exc:
        raise Unrepairable(str(exc)) from exc
    info['id'] = model_id
    info['developer'] = get_developer_for_model(model_id)

    _, effort = split_effort(raw)
    details.pop('inference_effort', None)
    if effort:
        details['reasoning_effort'] = effort
    else:
        details.pop('reasoning_effort', None)

    for result in out.get('evaluation_results') or []:
        _drop_default_max_attempts(result)
        config = result.setdefault('metric_config', {})
        for key, value in ACCURACY_METRIC.items():
            config.setdefault(key, value)
    return out

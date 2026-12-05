"""Repair published CocoaBench records to what the fixed adapter emits."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.cocoabench.adapter import (
    BENCHMARK_ID,
    DEFAULT_ROW_MAP,
    model_identity,
)
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import (
    map_results,
    unbound_observed_max,
)

#: ``metric_kind`` values whose scale has no upper end.
OPEN_ENDED_KINDS = ('latency', 'cost')


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    config = result.setdefault('metric_config', {})
    if result.get('evaluation_name') != BENCHMARK_ID:
        details = config.get('additional_details')
        if not isinstance(details, dict):
            details = {}
            config['additional_details'] = details
        details.setdefault('raw_evaluation_name', result.get('evaluation_name'))
        result['evaluation_name'] = BENCHMARK_ID
    return unbound_observed_max(result, OPEN_ENDED_KINDS)


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.get('additional_details') or {}
    label = details.get('agent_label')
    row_meta = DEFAULT_ROW_MAP.get(label)
    if row_meta is None:
        raise Unrepairable(f'agent label {label!r} is not in the row map')
    if not row_meta.get('model_id'):
        return None  # an agent product with no stated underlying model
    model_id, developer, identity = model_identity(row_meta)
    info['id'] = model_id
    info['developer'] = developer
    details.update(identity)
    info['additional_details'] = details
    return map_results(out, _fix_result)

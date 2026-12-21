"""Repair published BFCL records to what the fixed adapter emits."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.bfcl.adapter import BENCHMARK_ID, model_identity
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import (
    map_results,
    unbound_observed_max,
)

#: ``metric_kind`` values whose scale has no upper end.
OPEN_ENDED_KINDS = ('rank', 'cost', 'latency')


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    config = result.setdefault('metric_config', {})
    details = config.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        config['additional_details'] = details
    if result.get('evaluation_name') != BENCHMARK_ID:
        details.setdefault('raw_evaluation_name', result.get('evaluation_name'))
        result['evaluation_name'] = BENCHMARK_ID
    result = unbound_observed_max(result, OPEN_ENDED_KINDS)
    if config.get('metric_kind') == 'rank':
        config['min_score'] = 1.0
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.get('additional_details') or {}
    raw_model = details.get('raw_model_name') or info.get('name')
    organization = details.get('organization')
    if not raw_model or not organization:
        raise Unrepairable(
            'record carries no raw BFCL model cell or organization'
        )
    model_id, developer = model_identity(
        raw_model, organization, details.get('model_link')
    )
    if info.get('id') != model_id:
        details.setdefault('raw_model_id', info.get('id'))
        info['id'] = model_id
    info['developer'] = developer
    info['additional_details'] = details
    return map_results(out, _fix_result)

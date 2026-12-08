"""Repair published LiveCodeBench Pro records to what the fixed migration emits."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.livecodebenchpro.adapter import (
    evaluation_name_for,
    model_identity,
)
from every_eval_ever.tools.repair_normalization.fixes import map_results


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    raw_name = result.get('evaluation_name')
    evaluation_name = evaluation_name_for(raw_name)
    if evaluation_name != raw_name:
        config = result.setdefault('metric_config', {})
        details = config.get('additional_details')
        if not isinstance(details, dict):
            details = {}
            config['additional_details'] = details
        details.setdefault('raw_evaluation_name', raw_name)
        result['evaluation_name'] = evaluation_name
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    identity = model_identity(info)
    if identity is None:
        return None  # an endpoint handle or an unattributable model
    model_id, developer, platform = identity
    if model_id != info.get('id'):
        details = info.get('additional_details')
        if not isinstance(details, dict):
            details = {}
            info['additional_details'] = details
        details.setdefault('raw_model_id', info.get('id'))
    info['id'] = model_id
    info['developer'] = developer
    info.update(platform)
    return map_results(out, _fix_result)

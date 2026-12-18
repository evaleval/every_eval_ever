"""Repair published SciArena records to what the fixed adapter emits."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.sciarena.adapter import (
    BENCHMARK_ID,
    normalize_model,
)
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import map_results

#: metric_kind -> (min_score, max_score) written as the schema's JSON strings.
BOUNDS = {
    'elo': ('-Infinity', 'Infinity'),
    'rank': (1.0, 'Infinity'),
    'cost': (0.0, 'Infinity'),
}

#: Bare metric ids the adapter now qualifies with the benchmark id.
BARE_METRIC_IDS = ('rank',)


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    config = result.setdefault('metric_config', {})
    config.pop('metric_type', None)
    if result.get('evaluation_name') != BENCHMARK_ID:
        details = config.get('additional_details')
        if not isinstance(details, dict):
            details = {}
            config['additional_details'] = details
        details.setdefault('raw_evaluation_name', result.get('evaluation_name'))
        result['evaluation_name'] = BENCHMARK_ID
    if config.get('metric_id') in BARE_METRIC_IDS:
        config['metric_id'] = f'{BENCHMARK_ID}.{config["metric_id"]}'
    bounds = BOUNDS.get(config.get('metric_kind'))
    if bounds:
        config['min_score'], config['max_score'] = bounds
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.get('additional_details') or {}
    raw = details.get('raw_model_id') or info.get('name')
    try:
        model_id, developer = normalize_model(raw)
    except KeyError as exc:
        raise Unrepairable(str(exc)) from exc
    info['id'] = model_id
    info['developer'] = developer
    return map_results(out, _fix_result)

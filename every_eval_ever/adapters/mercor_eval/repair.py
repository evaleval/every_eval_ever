"""Repair published Mercor (APEX) records to what the fixed adapter emits."""

from __future__ import annotations

import copy
from decimal import Decimal
from typing import Any, Dict, Optional

from every_eval_ever.adapters.mercor_eval.adapter import (
    evaluation_name_for,
    resolve_model_identity,
)
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import map_results

#: Bare metric ids the adapter now qualifies with the benchmark slug.
BARE_METRIC_IDS = ('mean_score',)


def _absolute_interval(result: Dict[str, Any]) -> None:
    """Rewrite a CI stored as offsets from the score as absolute bounds."""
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
    # A negative lower bound on a 0-1 rate can only be an offset.
    if not (lower < 0 <= upper and score > 0):
        return
    center = Decimal(repr(score))
    interval['lower'] = float(center + Decimal(repr(lower)))
    interval['upper'] = float(center + Decimal(repr(upper)))


def _fixer(benchmark_slug: str):
    def fix(result: Dict[str, Any]) -> Dict[str, Any]:
        raw_name = result.get('evaluation_name')
        evaluation_name = evaluation_name_for(benchmark_slug, raw_name)
        config = result.setdefault('metric_config', {})
        if evaluation_name != raw_name:
            details = config.get('additional_details')
            if not isinstance(details, dict):
                details = {}
                config['additional_details'] = details
            details.setdefault('raw_evaluation_name', raw_name)
            result['evaluation_name'] = evaluation_name
        if config.get('metric_id') in BARE_METRIC_IDS:
            config['metric_id'] = f'{benchmark_slug}.{config["metric_id"]}'
        _absolute_interval(result)
        return result

    return fix


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    benchmark_slug = str(out.get('evaluation_id') or '').split('/', 1)[0]
    if benchmark_slug not in ('apex-agents', 'apex-v1'):
        raise Unrepairable(f'unexpected Mercor benchmark {benchmark_slug!r}')
    info = out.get('model_info') or {}
    details = dict(info.get('additional_details') or {})
    name = info.get('name')
    if not isinstance(name, str) or not name.strip():
        raise Unrepairable('record has no Mercor model name')
    try:
        model_id, developer, identity = resolve_model_identity(
            name, details.get('provider') or info.get('developer')
        )
    except ValueError:
        return None
    # A legacy record's developer field was the provider the adapter saw.
    if model_id != info.get('id'):
        details.setdefault('raw_model_id', info.get('id'))
    details.update(identity)
    info['id'] = model_id
    info['developer'] = developer
    info['additional_details'] = details
    return map_results(out, _fixer(benchmark_slug))

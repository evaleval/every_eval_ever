"""Correct published HF Open LLM v2 records to what the fixed adapter emits.

``model_info.developer`` becomes the registry's canonical org for the HF
namespace (the id keeps the namespace), every result carries the metric
fields the adapter writes, and ``evaluation_name`` becomes the registry's
benchmark id where the registry resolves the display name.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from every_eval_ever.adapters.hfopenllm_v2.adapter import (
    DEFAULT_METRIC,
    METRICS,
    canonical_evaluation_name,
)
from every_eval_ever.tools.repair_normalization import fixes

#: Published display name -> the adapter's evaluation key.
_KEY_BY_NAME = {
    'IFEval': 'ifeval',
    'BBH': 'bbh',
    'MATH Level 5': 'math',
    'GPQA': 'gpqa',
    'MUSR': 'musr',
    'MMLU-PRO': 'mmlu_pro',
}


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    name = result.get('evaluation_name')
    config = result.setdefault('metric_config', {})
    key = _KEY_BY_NAME.get(str(name))
    if key is not None:
        metric_id, metric_name, metric_kind = METRICS.get(key, DEFAULT_METRIC)
        config.setdefault('metric_id', metric_id)
        config.setdefault('metric_name', metric_name)
        config.setdefault('metric_kind', metric_kind)
        config.setdefault('metric_unit', 'proportion')
    if isinstance(name, str):
        result['evaluation_name'] = canonical_evaluation_name(name)
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    if fixes.is_unattributed(record):
        return None
    fixed = fixes.canonicalize_developer(record)
    return fixes.map_results(fixed, _fix_result)

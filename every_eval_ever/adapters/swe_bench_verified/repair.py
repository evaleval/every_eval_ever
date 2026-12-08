"""Repair published swe-bench-verified-leaderboard records to the adapter's conventions.

The model is ``model_info.name`` (the first ``tags.model`` entry), resolved by
:func:`resolve_model_identity`. A record whose name is its submission name or
directory came from the fallback the adapter no longer has: the submission
stated no model (``Lingma Agent + Lingma SWE-GPT 72b``, ``Amazon Q Developer
Agent``), so it is removed, as is a model nobody can be credited with. The
submission's system details move to the agentic config and the result gets the
qualified resolved-rate metric id.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.swe_bench_verified.adapter import (
    METRIC_ID,
    SYSTEM_DETAIL_KEYS,
)
from every_eval_ever.adapters.swe_helpers import (
    repair_resolved_rate_result,
    resolve_model_identity,
)
from every_eval_ever.tools.repair_normalization.fixes import drop_or_flag


def _agentic_details(record: Dict[str, Any]) -> Dict[str, str]:
    for result in record.get('evaluation_results') or []:
        args = (result.get('generation_config') or {}).get(
            'generation_args'
        ) or {}
        details = (args.get('agentic_eval_config') or {}).get(
            'additional_details'
        )
        if isinstance(details, dict):
            return dict(details)
    return {}


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.setdefault('model_info', {})
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    system = _agentic_details(out)
    for key in SYSTEM_DETAIL_KEYS:
        if key in details:
            system[key] = str(details.pop(key))
    model = str(info.get('name') or '').strip()
    if not model or model in (
        system.get('submission_name'),
        details.get('submission_dir'),
    ):
        return drop_or_flag(record, 'the submission names no model')
    identity = resolve_model_identity(model)
    if identity is None:
        return drop_or_flag(record, f'model {model!r} does not resolve')
    model_id, developer, settings = identity
    info['id'] = model_id
    info['developer'] = developer
    if settings:
        details['raw_model_id'] = model
        details.update(settings)
    for result in out.get('evaluation_results') or []:
        repair_resolved_rate_result(result, METRIC_ID, system)
    return out

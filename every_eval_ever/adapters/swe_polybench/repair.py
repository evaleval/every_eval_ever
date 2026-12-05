"""Repair published swe-polybench-leaderboard records to the adapter's conventions.

The model is the one the submission directory names, resolved by
:func:`resolve_model_identity`; a directory with no model part (an agent-only
submission such as ``20260201_iswe_agent``) or a model nobody can be credited
with is removed. The agent moves to the agentic config and the result gets the
qualified resolved-rate metric id.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.swe_helpers import (
    parse_model_from_dir,
    repair_resolved_rate_result,
    resolve_model_identity,
)
from every_eval_ever.adapters.swe_polybench.adapter import METRIC_ID
from every_eval_ever.tools.repair_normalization.fixes import drop_or_flag


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.setdefault('model_info', {})
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    agent, model = parse_model_from_dir(
        str(details.get('submission_dir') or '')
    )
    if model is None:
        return drop_or_flag(record, 'the submission directory names no model')
    identity = resolve_model_identity(model)
    if identity is None:
        return drop_or_flag(record, f'model {model!r} does not resolve')
    model_id, developer, settings = identity
    info['name'] = model
    info['id'] = model_id
    info['developer'] = developer
    details.pop('agent', None)
    if settings:
        details['raw_model_id'] = model
        details.update(settings)
    for result in out.get('evaluation_results') or []:
        repair_resolved_rate_result(result, METRIC_ID, {'agent': agent})
    return out

"""One-time repair of published ARC Prize records.

Re-derives the model identity from what the record kept of the source
(``raw_model_id``, ``source_display_name``, ``source_provider_id``) with the
adapter's own :func:`model_identity`:

- ``model_info.id`` loses its run settings and the leaderboard's doubled
  vendor prefix; the settings go in ``model_info.additional_details`` and a
  serving tag in ``model_info.inference_platform``;
- ``model_info.developer`` is the registry org of the provider (of the
  published developer, for records that kept no provider);
- the score's ``metric_id`` ``score`` becomes ``arc-agi.score``;
- cost results lose the observed-maximum cap (``max_score: "Infinity"``).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.arc_agi.adapter import (
    model_identity,
    resolve_developer,
)
from every_eval_ever.helpers.developer import developer_for
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import (
    unbound_observed_max,
)


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    config = result.get('metric_config') or {}
    if config.get('metric_id') == 'score':
        config['metric_id'] = 'arc-agi.score'
    return unbound_observed_max(result, ['cost'])


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.get('additional_details')
    if not isinstance(details, dict) or not details.get('raw_model_id'):
        raise Unrepairable('no raw_model_id to re-derive the model identity')
    provider = details.get('source_provider_id')
    if provider:
        developer = resolve_developer(provider)
    else:
        developer = developer_for(info.get('developer'))
    if not developer:
        return None
    _, base, settings, platform = model_identity(
        details['raw_model_id'],
        developer,
        details.get('source_display_name'),
        provider,
    )
    info['developer'] = developer
    info['id'] = f'{developer}/{base}'
    details.update(settings)
    if platform:
        info['inference_platform'] = platform
    out['evaluation_results'] = [
        _fix_result(result) for result in out.get('evaluation_results') or []
    ]
    return out

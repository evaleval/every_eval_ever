"""One-time repair of published ``livebench`` records.

Recomputes a record's identity the way the adapter now does, from the LiveBench
model name (``model_info.name``) and the site organization the record kept
(``livebench_organization``):

- the effort / thinking / budget tail leaves the model id for
  ``model_info.additional_details`` before the pinned registry lookup;
- ``developer`` is the canonical org id, not the site's display string;
- a community finetune filed under its base lab goes to its author.

A record with no organization (``Unknown``) is removed.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.livebench.adapter import (
    load_registry_map,
    model_identity,
)
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import is_unattributed

#: additional_details keys :func:`model_identity` owns.
IDENTITY_KEYS = (
    'livebench_organization',
    'developer_registry_id',
    'developer_registry_strategy',
    'developer_registry_review_status',
    'model_registry_id',
    'model_registry_strategy',
    'model_registry_confidence',
    'model_registry_review_status',
    'developer_from_model_name',
)

_PINNED: Optional[Dict[str, Dict[str, Any]]] = None


def _pinned() -> Dict[str, Dict[str, Any]]:
    global _PINNED
    if _PINNED is None:
        _PINNED = load_registry_map()
    return _PINNED


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    if is_unattributed(record):
        return None
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
    model = info.get('name')
    if not isinstance(model, str) or not model.strip():
        raise Unrepairable('no LiveBench model name in model_info.name')
    try:
        model_id, developer, identity = model_identity(
            model.strip(),
            details.get('livebench_organization'),
            Registry(),
            _pinned(),
        )
    except ValueError as exc:
        raise Unrepairable(str(exc)) from exc
    for key in IDENTITY_KEYS:
        details.pop(key, None)
    details.update({k: str(v) for k, v in identity.items() if v is not None})
    # LiveBench spells some names two ways across releases; a case-only
    # difference keeps the record's directory rather than splitting it.
    if str(info.get('id', '')).lower() != model_id.lower():
        info['id'] = model_id
    info['developer'] = developer
    info['additional_details'] = details
    return out

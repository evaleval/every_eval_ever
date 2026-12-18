"""Repair published mmlu-pro records to the adapter's conventions.

The id, developer and run settings are recomputed from the CSV model name the
record keeps (``raw_model_name``) by :func:`model_identity`, so records of one
model filed under two developer folders converge. A name nothing attributes is
removed when the record was filed under ``unknown``; when it was attributed by
the override table the adapter no longer has, it is left for review.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.mmlu_pro.adapter import model_identity
from every_eval_ever.tools.repair_normalization.core import Unrepairable
from every_eval_ever.tools.repair_normalization.fixes import is_unattributed


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.setdefault('model_info', {})
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    name = str(details.get('raw_model_name') or info.get('name') or '')
    try:
        model_id, developer, model_slug, settings = model_identity(name)
    except ValueError as exc:
        if is_unattributed(record):
            return None
        raise Unrepairable(
            f'{exc}; filed under {info.get("developer")!r} by the removed '
            'developer override table'
        ) from exc
    info['id'] = model_id
    info['developer'] = developer
    if settings:
        prefix = model_id.split('/', 1)[0]
        details['raw_model_id'] = f'{prefix}/{model_slug}'
        details.update(settings)
    return out

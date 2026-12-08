"""One-time repair of published ``epoch-ai-benchmarking`` records.

Brings a record to what the adapter now writes, from the record alone:

- a reasoning suffix the adapter used to leave in the model id (``_thinking``,
  ``-thinking``, `` (16K thinking)``) moves to ``additional_details``
  (``epoch_variant_suffix`` and the settings it states);
- a display name used as the model name (``PaLM 540B``) becomes its slug, the
  display name kept as ``epoch_display_name``;
- the ``google-deepmind/`` id prefix becomes ``google/``.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.epoch_ai.adapter import (
    ID_PREFIX_OVERRIDES,
    display_name_slug,
    split_variant,
    variant_settings,
)


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    model_id = info.get('id')
    if not isinstance(model_id, str) or '/' not in model_id:
        return out
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
    prefix, name = model_id.split('/', 1)

    if 'epoch_variant_suffix' not in details:
        base, suffix = split_variant(name)
        if suffix is not None:
            name = base
            details['epoch_variant_suffix'] = suffix
            details.update(variant_settings(suffix))

    slug = display_name_slug(name)
    if slug != name:
        details.setdefault('epoch_display_name', name)
        details['model_name_resolution'] = 'display_name_slug'
        name = slug

    prefix = ID_PREFIX_OVERRIDES.get(prefix, prefix)
    new_id = f'{prefix}/{name}'
    if new_id == model_id:
        return out
    info['id'] = new_id
    info['name'] = name
    info['additional_details'] = details
    return out

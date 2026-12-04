"""One-time repair of published LM-Harmony records.

``model_info.developer`` becomes the registry org of the source model string's
namespace (``Qwen`` -> ``alibaba``); a record whose source string has no
namespace is unattributable and is removed. Ids are unchanged.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.helpers.developer import developer_for


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.get('additional_details') or {}
    raw = str(details.get('source_model_string') or info.get('id') or '')
    namespace, _, name = raw.partition('/')
    developer = developer_for(namespace) if name else None
    if not developer:
        return None
    info['developer'] = developer
    return out

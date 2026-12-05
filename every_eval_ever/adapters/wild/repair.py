"""One-time repair of published WILD records.

``model_info.developer`` becomes the registry org of the source model's
publisher (``Qwen`` -> ``alibaba``, ``CohereForAI`` -> ``cohere``,
``meta-llama`` -> ``meta``). Flat source ids (``llama-3.1-8b``) are filed under
their developer, so the copies an earlier run left under ``meta-llama/`` and
``meta/`` converge and are de-duplicated. Ids are unchanged; a model whose
publisher cannot be named is removed.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.helpers.developer import developer_for, get_developer


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.get('additional_details') or {}
    raw = str(details.get('wild_model_id') or info.get('id') or '')
    namespace = get_developer(raw)
    developer = developer_for(namespace) if namespace != 'unknown' else None
    if not developer:
        return None
    info['developer'] = developer
    return out

"""Correct published Open Medical-LLM records to what the fixed adapter emits.

``model_info.developer`` becomes the registry org of the resolved id's
namespace (``CohereLabs/aya-23-8B`` -> ``cohere``), and ``evaluation_name``
the registry's benchmark id for the task once the registry resolves it.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.open_medical_llm.adapter import (
    SRC,
    developer_of,
    evaluation_name_for,
)
from every_eval_ever.tools.repair_normalization import fixes


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    result_id = str(result.get('evaluation_result_id') or '')
    if result_id.startswith(f'{SRC}.'):
        result['evaluation_name'] = evaluation_name_for(
            result_id.removeprefix(f'{SRC}.')
        )
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    if fixes.is_unattributed(record):
        return None
    out = copy.deepcopy(record)
    info = out.setdefault('model_info', {})
    raw = info.get('developer')
    developer = developer_of(str(info.get('id') or ''), raw)
    if developer and developer != raw:
        details = info.get('additional_details')
        if not isinstance(details, dict):
            details = {}
            info['additional_details'] = details
        if raw:
            details.setdefault('raw_developer', str(raw))
        info['developer'] = developer
    return fixes.map_results(out, _fix_result)

"""One-time repair of published LEXam records.

``model_info.developer`` becomes the registry org the record already carries in
``additional_details.developer_org_id``; each judge's developer becomes the
registry org of its id prefix. The ``max_attempts: 1`` older schema versions
filled in by default is dropped. Ids are unchanged.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.helpers.developer import developer_for


def _fix_judges(result: Dict[str, Any]) -> None:
    scoring = (result.get('metric_config') or {}).get('llm_scoring')
    if not isinstance(scoring, dict):
        return
    for judge in scoring.get('judges') or []:
        info = judge.get('model_info') if isinstance(judge, dict) else None
        if not isinstance(info, dict) or '/' not in str(info.get('id') or ''):
            continue
        canonical = developer_for(info['id'].split('/', 1)[0])
        if canonical:
            info['developer'] = canonical


def _drop_default_max_attempts(result: Dict[str, Any]) -> None:
    """Remove the ``max_attempts: 1`` the schema used to fill in by default."""
    args = (result.get('generation_config') or {}).get('generation_args')
    if isinstance(args, dict) and args.get('max_attempts') == 1:
        del args['max_attempts']


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    org = (info.get('additional_details') or {}).get('developer_org_id')
    if isinstance(org, str) and org.strip():
        info['developer'] = org.strip()
    for result in out.get('evaluation_results') or []:
        _drop_default_max_attempts(result)
        _fix_judges(result)
    return out

"""Repair published aiXamine records to what the fixed adapter emits."""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, Optional

from every_eval_ever.adapters.aixamine.adapter import model_identity
from every_eval_ever.helpers.run_settings import split_run_settings
from every_eval_ever.tools.repair_normalization.core import Unrepairable

#: The aiXamine model-record date the old adapter appended to API model names.
_DATE_SUFFIX = re.compile(r'^(?P<base>.+)-(?P<date>\d{4}-\d{2}-\d{2})$')
CREATED_AT_KEY = 'aixamine_model_created_at'


def _undated(value: str, date: str) -> str:
    suffix = f'-{date}'
    return value[: -len(suffix)] if value.endswith(suffix) else value


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = dict(info.get('additional_details') or {})
    model_id, name = info.get('id'), info.get('name')
    if not isinstance(model_id, str) or not model_id:
        raise Unrepairable('record has no model id')
    open_weights = details.get('model_availability') == 'open_weights'
    if details.get('model_availability') not in (
        'open_weights',
        'closed_weights',
    ):
        raise Unrepairable(
            'record does not say whether aiXamine served it by API'
        )
    if not open_weights and CREATED_AT_KEY not in details:
        match = _DATE_SUFFIX.match(model_id)
        if match is None:
            raise Unrepairable(
                f'API model id {model_id!r} carries no date suffix'
            )
        date = match.group('date')
        details[CREATED_AT_KEY] = date
        model_id = match.group('base')
        if isinstance(name, str):
            name = _undated(name, date)
    base, settings = split_run_settings(model_id)
    if settings:
        details.setdefault('raw_model_id', model_id)
        details.update(settings)
        model_id = base
    label = info.get('developer') or model_id.rpartition('/')[0]
    if not label:
        return None
    model_id, developer = model_identity(model_id, label, open_weights)
    info['id'] = model_id
    info['name'] = name
    info['developer'] = developer
    info['additional_details'] = details
    return out

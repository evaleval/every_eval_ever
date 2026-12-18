"""Correct published HELM leaderboard records to what the fixed adapter emits.

- A flat id (``Anthropic-LM-v4-s3-52B``) is filed under the org its family
  names; an unattributable one is removed.
- An id built from a display name (HELM Classic) that the old substring
  matcher gave to the wrong lab (``google/Palmyra-X-43B``,
  ``openai/GPT-J-6B``) moves to the family's org, and such ids use the
  registry org as their prefix (``aleph-alpha`` -> ``AlephAlpha``).
- ``model_info.developer`` is the registry org.
- A thinking budget glued to the id (``-thinking-10k``) moves to
  ``model_info.additional_details``.
- ``-1`` results (the old adapter's placeholder for a missing cell) are
  dropped; every result gets a ``metric_id``, and bounds from the metric's
  defined scale, or ``bounds_status: unknown`` when the scale is not known.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.helm.adapter import (
    canonical_evaluation_name,
    display_name_namespace,
    metric_id_for,
    metric_scale,
    split_thinking_settings,
)
from every_eval_ever.helpers.developer import DEVELOPER_PATTERNS, developer_for
from every_eval_ever.tools.repair_normalization import fixes

_MISSING_CELL = (-1.0,)


def _old_namespace(name: str) -> str:
    """What ``get_developer`` answered before it matched longest-first."""
    lowered = name.lower()
    for pattern, namespace in DEVELOPER_PATTERNS.items():
        if lowered.startswith(pattern) or f'-{pattern}' in lowered:
            return namespace
    return 'unknown'


def _from_display_name(info: Dict[str, Any]) -> bool:
    name = str(info.get('name') or '')
    model_id = str(info.get('id') or '')
    slug = name.replace('(', '').replace(')', '').replace(' ', '-')
    return '/' in model_id and model_id.split('/', 1)[1] == slug


def _set_id(info: Dict[str, Any], model_id: str, developer: str) -> None:
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    if info.get('id') != model_id:
        details.setdefault('raw_model_id', str(info.get('id')))
    if info.get('developer') != developer and info.get('developer'):
        details.setdefault('raw_developer', str(info.get('developer')))
    info['id'] = model_id
    info['developer'] = developer


def _fix_identity(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    out = copy.deepcopy(record)
    info = out.setdefault('model_info', {})
    model_id = str(info.get('id') or '')
    name = str(info.get('name') or model_id)
    if '/' not in model_id:
        namespace = display_name_namespace(name)
        if namespace == 'unknown':
            return None
        org = developer_for(namespace) or namespace
        _set_id(info, f'{org}/{model_id}', org)
        return out
    if _from_display_name(info):
        prefix, rest = model_id.split('/', 1)
        org = developer_for(prefix) or prefix
        fixed = display_name_namespace(name)
        if (
            fixed != 'unknown'
            and developer_for(fixed) != org
            and developer_for(_old_namespace(name)) == org
        ):
            org = developer_for(fixed) or fixed
        _set_id(info, f'{org}/{rest}', org)
    return out


def _fix_result(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    score = (result.get('score_details') or {}).get('score')
    if fixes.is_sentinel(score, _MISSING_CELL):
        return None
    config = result.setdefault('metric_config', {})
    name = str(result.get('evaluation_name') or '')
    label = config.get('metric_name') or name
    config.setdefault('metric_id', metric_id_for(label))
    scale = metric_scale(label)
    details = config.get('additional_details')
    if scale is None:
        for key in ('min_score', 'max_score', 'score_type'):
            config.pop(key, None)
        if not isinstance(details, dict):
            details = {}
            config['additional_details'] = details
        details['bounds_status'] = 'unknown'
    else:
        config['score_type'] = 'continuous'
        config['min_score'], config['max_score'] = scale
        if isinstance(details, dict):
            details.pop('bounds_status', None)
            if not details:
                config.pop('additional_details')
    if name:
        result['evaluation_name'] = canonical_evaluation_name(name)
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    fixed = _fix_identity(record)
    if fixed is None:
        return None
    fixed = fixes.canonicalize_developer(fixed)
    fixed = fixes.peel_run_settings(fixed, split=split_thinking_settings)
    return fixes.map_results(fixed, _fix_result)

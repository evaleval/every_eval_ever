"""Correct published RewardBench records to what the fixed adapter emits.

- ``unknown/`` rows: a bare model name the developer patterns attribute
  (``gemini-1.5-flash-8b``) is filed under that org; a display name that is
  not a model identifier (``Cohere March 2024``) is removed.
- ``Anthropic/`` becomes ``anthropic/``; ``ai2/<name>.json`` (an AI2 result
  file, not an HF repo) becomes ``allenai/<name>``. An id the leaderboard
  truncated (``...``) cannot be restored from the record and is left in place.
- ``model_info.developer`` is the registry org.
- RewardBench results carry the adapter's qualified metric ids; Ties has no
  stated range; a Prior Sets 0.0 (the leaderboard's value where the prior sets
  were not run) is dropped.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, Optional

from every_eval_ever.adapters.rewardbench.adapter import (
    V1_METRICS,
    V1_ZERO_MEANS_MISSING,
    V2_METRICS,
    V2_OVERALL,
)
from every_eval_ever.helpers.developer import developer_for, get_developer
from every_eval_ever.tools.repair_normalization import fixes
from every_eval_ever.tools.repair_normalization.core import Unrepairable

_SPECS = {
    'RewardBench': {spec.evaluation_name: spec for spec in V1_METRICS},
    'RewardBench 2': {
        spec.evaluation_name: spec for spec in (V2_OVERALL, *V2_METRICS)
    },
}
_ADAPTER_SOURCES = set(_SPECS)
_PREFIXES = {'Anthropic': 'anthropic'}


def _details(info: Dict[str, Any]) -> Dict[str, Any]:
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    return details


def _set_id(info: Dict[str, Any], model_id: str) -> None:
    if info.get('id') != model_id:
        _details(info).setdefault('raw_model_id', str(info.get('id')))
        info['id'] = model_id
    developer = developer_for(model_id.split('/', 1)[0])
    if developer and info.get('developer') != developer:
        if info.get('developer'):
            _details(info).setdefault(
                'raw_developer', str(info.get('developer'))
            )
        info['developer'] = developer


def _fix_identity(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    out = copy.deepcopy(record)
    info = out.setdefault('model_info', {})
    model_id = str(info.get('id') or '')
    name = model_id.split('/', 1)[-1]
    if model_id.endswith('...'):
        raise Unrepairable(
            f'model id {model_id!r} was truncated by the leaderboard; '
            'the checkpoint it names is only in the source link'
        )
    if re.search(r'\s', name):
        return None
    if '/' not in model_id or fixes.is_unattributed(out):
        namespace = get_developer(name)
        if namespace == 'unknown':
            return None
        _set_id(info, f'{developer_for(namespace) or namespace}/{name}')
        return out
    prefix = model_id.split('/', 1)[0]
    stem = re.sub(r'\.jsonl?$', '', name)
    if stem != name:
        _set_id(info, f'{developer_for(prefix) or prefix}/{stem}')
        if info.get('name') == model_id:
            info['name'] = info['id']
        return out
    if prefix in _PREFIXES:
        _set_id(info, f'{_PREFIXES[prefix]}/{name}')
        if info.get('name') == model_id:
            info['name'] = info['id']
    return out


def _result_fixer(source_name: str):
    specs = _SPECS[source_name]

    def fix(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        spec = specs.get(str(result.get('evaluation_name')))
        if spec is None:
            return result
        score = (result.get('score_details') or {}).get('score')
        if spec.source_key in V1_ZERO_MEANS_MISSING and fixes.is_sentinel(
            score
        ):
            return None
        config = result.setdefault('metric_config', {})
        config['metric_id'] = spec.metric_id
        config['metric_name'] = spec.metric_name
        config['metric_kind'] = spec.metric_kind
        if not spec.bounded:
            for key in ('min_score', 'max_score', 'score_type'):
                config.pop(key, None)
            details = config.get('additional_details')
            if not isinstance(details, dict):
                details = {}
                config['additional_details'] = details
            details['bounds_status'] = 'unknown'
        return result

    return fix


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    fixed = _fix_identity(record)
    if fixed is None:
        return None
    fixed = fixes.canonicalize_developer(fixed)
    source_name = (fixed.get('source_metadata') or {}).get('source_name')
    if source_name not in _ADAPTER_SOURCES:
        return fixed
    return fixes.map_results(fixed, _result_fixer(source_name))

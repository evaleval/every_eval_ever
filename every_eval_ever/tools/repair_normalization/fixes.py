"""Record-level building blocks for a collection's ``repair.fix_record``.

Each helper takes a record dict and returns a corrected **copy**; none mutates
its input, and each is idempotent, so a repair re-run over records it already
fixed changes nothing.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, Iterable, Optional

from every_eval_ever.helpers.developer import developer_for, get_developer
from every_eval_ever.helpers.run_settings import split_run_settings


def _details(model_info: Dict[str, Any]) -> Dict[str, Any]:
    details = model_info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        model_info['additional_details'] = details
    return details


def peel_run_settings(
    record: Dict[str, Any], split: Callable[[str], tuple] = split_run_settings
) -> Dict[str, Any]:
    """Move run settings out of ``model_info.id`` into ``additional_details``.

    The id before the split is kept as ``additional_details.raw_model_id`` and
    each setting under its own key (``reasoning_effort``, ``reasoning``,
    ``thinking_budget``, ``harness``, ...). A setting already recorded with a
    different value is left alone and the id is not changed.
    """
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    model_id = info.get('id')
    if not isinstance(model_id, str):
        return out
    base, settings = split(model_id)
    if not settings or base == model_id:
        return out
    details = _details(info)
    for key, value in settings.items():
        if key in details and str(details[key]).lower() != str(value).lower():
            return copy.deepcopy(record)
    details.setdefault('raw_model_id', model_id)
    for key, value in settings.items():
        details.setdefault(key, str(value))
    info['id'] = base
    return out


def canonicalize_developer(record: Dict[str, Any]) -> Dict[str, Any]:
    """``model_info.developer`` as the registry's org id, keeping unknowns as spelled."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    developer = info.get('developer')
    if isinstance(developer, str) and developer.strip():
        canonical = developer_for(developer)
        if canonical and canonical != developer:
            _details(info).setdefault('raw_developer', developer)
            info['developer'] = canonical
    return out


def replace_id_prefix(
    record: Dict[str, Any], mapping: Dict[str, str]
) -> Dict[str, Any]:
    """Rewrite ``model_info.id``'s org prefix by an explicit old -> new map."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    model_id = info.get('id')
    if isinstance(model_id, str) and '/' in model_id:
        prefix, rest = model_id.split('/', 1)
        if prefix in mapping and mapping[prefix] != prefix:
            _details(info).setdefault('raw_model_id', model_id)
            info['id'] = f'{mapping[prefix]}/{rest}'
    return out


def is_unattributed(record: Dict[str, Any]) -> bool:
    """True for a record filed under ``unknown`` or with no developer at all."""
    info = record.get('model_info') or {}
    model_id = str(info.get('id') or '')
    developer = info.get('developer')
    prefix = model_id.split('/', 1)[0] if '/' in model_id else None
    return (
        not developer
        or str(developer).strip().lower() in ('unknown', 'unattributed', 'none')
        or (prefix or '').lower() in ('unknown', 'unattributed')
    )


def reattribute_bare_name(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Re-derive the org of a record whose prefix came from a bare-name guess.

    Runs the fixed :func:`get_developer` on the model part of the id; when it
    names a different namespace, the id prefix and developer follow it. Returns
    ``None`` when the model is unattributable (``unknown``), so the caller can
    drop the record.
    """
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    model_id = info.get('id')
    if not isinstance(model_id, str):
        return out
    name = model_id.split('/', 1)[1] if '/' in model_id else model_id
    namespace = get_developer(name)
    if namespace == 'unknown':
        return None if is_unattributed(out) else out
    current = model_id.split('/', 1)[0] if '/' in model_id else None
    if current != namespace:
        _details(info).setdefault('raw_model_id', model_id)
        info['id'] = f'{namespace}/{name}'
        info['developer'] = developer_for(namespace) or namespace
    return out


def map_results(
    record: Dict[str, Any],
    fn: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    """Apply *fn* to every result (``None`` drops it); ``None`` if none remain."""
    out = copy.deepcopy(record)
    kept = []
    for result in out.get('evaluation_results') or []:
        fixed = fn(copy.deepcopy(result))
        if fixed is not None:
            kept.append(fixed)
    if not kept:
        return None
    out['evaluation_results'] = kept
    return out


def is_sentinel(score: Any, sentinels: Iterable[float] = (0.0,)) -> bool:
    """True when *score* is exactly one of the *sentinels* a source serves for 'missing'."""
    try:
        value = float(score)
    except (TypeError, ValueError):
        return False
    return not math.isnan(value) and value in tuple(sentinels)


def unbound_observed_max(
    result: Dict[str, Any], metric_kinds: Iterable[str]
) -> Dict[str, Any]:
    """Open the upper bound of an open-ended metric that was capped at an observed value.

    Written as the schema's ``"Infinity"``. Only results whose ``metric_kind``
    is in *metric_kinds* are touched.
    """
    config = result.get('metric_config') or {}
    if config.get('metric_kind') not in tuple(metric_kinds):
        return result
    if config.get('max_score') not in (None, 'Infinity', float('inf')):
        config['max_score'] = 'Infinity'
    details = config.get('additional_details')
    if isinstance(details, dict) and str(
        details.get('bound_strategy', '')
    ).startswith('observed'):
        details.pop('bound_strategy')
    return result


def has_invented_org(record: Dict[str, Any]) -> bool:
    """True when the id's org was cut from the model name itself (``<stem>/<stem>-<tail>``)."""
    model_id = str((record.get('model_info') or {}).get('id') or '')
    if '/' not in model_id:
        return False
    prefix, name = model_id.split('/', 1)
    prefix, name = prefix.lower(), name.lower()
    return name == prefix or name.startswith(f'{prefix}-')


def drop_or_flag(record: Dict[str, Any], reason: str) -> None:
    """For a record whose model the fixed adapter cannot attribute.

    Returns ``None`` (delete) only when the published attribution is itself
    empty or invented: an ``unknown`` developer, or an org cut from the model
    name. Otherwise the record is kept and flagged: its current org may be
    right, and deleting it would be a guess.
    """
    from every_eval_ever.tools.repair_normalization.core import LeaveInPlace

    if is_unattributed(record) or has_invented_org(record):
        return None
    raise LeaveInPlace(reason)

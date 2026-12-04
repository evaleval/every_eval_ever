"""Correct published vals-ai records to what the fixed adapter emits.

The model identity is re-derived from the record's own
``model_info.additional_details.vals_model_id`` (with ``vals_provider`` and
``vals_baseline_model``) through the adapter's route resolution, so:

- a host route (``fireworks/``, ``baseten/``, ``together/``, ``groq/``) names
  the model's developer, and the host stays in ``inference_platform``;
- ``developer`` is the registry org and the id prefix is the developer's HF
  namespace as Vals spelled it, else the org;
- a run-setting tail (``-claude-code``, ``-thinking``, an effort tier,
  ``-<tier>-reasoning``) moves into ``model_info.additional_details``.

A record whose route names no attributable developer is removed.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.vals_ai.adapter import (
    UnattributableRouteError,
    model_identity,
    stated_route_settings,
)
from every_eval_ever.tools.repair_normalization.core import (
    LeaveInPlace,
    Unrepairable,
)


def _stated_settings(record: Dict[str, Any]) -> Dict[str, set]:
    rows = []
    for result in record.get('evaluation_results') or []:
        generation = (result.get('generation_config') or {}).get(
            'additional_details'
        ) or {}
        score_details = (result.get('score_details') or {}).get('details') or {}
        rows.append({**score_details, **generation})
    return stated_route_settings(rows)


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    info = record.get('model_info') or {}
    details = info.get('additional_details') or {}
    raw_id = details.get('vals_model_id')
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise Unrepairable('no model_info.additional_details.vals_model_id')
    try:
        identity = model_identity(
            raw_id,
            details.get('vals_provider'),
            details.get('vals_baseline_model'),
            _stated_settings(record),
        )
    except UnattributableRouteError as exc:
        raise LeaveInPlace(
            f'unattributable hosted route {raw_id!r}: {exc}'
        ) from exc
    except ValueError as exc:
        raise Unrepairable(str(exc)) from exc

    out = copy.deepcopy(record)
    model_info = out['model_info']
    model_info['id'] = identity.model_id
    model_info['developer'] = identity.developer
    model_info['name'] = identity.model_name
    if identity.inference_platform:
        model_info['inference_platform'] = identity.inference_platform
    else:
        model_info.pop('inference_platform', None)
    if identity.inference_engine:
        engine = model_info.get('inference_engine')
        engine = engine if isinstance(engine, dict) else {}
        engine['name'] = identity.inference_engine
        model_info['inference_engine'] = engine
    else:
        model_info.pop('inference_engine', None)

    new_details = model_info.setdefault('additional_details', {})
    if identity.route:
        new_details['vals_route'] = identity.route
    else:
        new_details.pop('vals_route', None)
    if identity.settings:
        new_details['raw_model_id'] = identity.raw_model_id
        new_details.update(dict(identity.settings))
    return out

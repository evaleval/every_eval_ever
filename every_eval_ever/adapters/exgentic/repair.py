"""One-time repair of published Exgentic records.

- ``model_info.id`` takes the model family's publishing namespace
  (``moonshot/`` -> ``moonshotai/``, ``deepseek/`` -> ``deepseek-ai/``) and
  ``model_info.developer`` its registry org instead of a display name.
- Each result names its metric: ``exgentic.success_rate``, the source's
  ``benchmark_score``, which every published row carries.
- A result ``evaluation_timestamp`` equal to the record's
  ``retrieved_timestamp`` is the scrape time, not when the run happened, and
  is dropped; so is the ``max_attempts: 1`` older schema versions filled in
  by default. Records republished daily then say the same thing and converge.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.exgentic.adapter import (
    SUCCESS_RATE_METRIC,
    parse_model_info,
)
from every_eval_ever.tools.repair_normalization.core import Unrepairable


def _fix_result(result: Dict[str, Any], retrieved: Any) -> None:
    if result.get('evaluation_timestamp') is not None and str(
        result['evaluation_timestamp']
    ) == str(retrieved):
        del result['evaluation_timestamp']
    args = (result.get('generation_config') or {}).get('generation_args')
    if isinstance(args, dict) and args.get('max_attempts') == 1:
        del args['max_attempts']
    config = result.setdefault('metric_config', {})
    for key, value in SUCCESS_RATE_METRIC.items():
        config.setdefault(key, value)


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    model = str(info.get('id') or '').split('/')[-1]
    try:
        developer, namespace, name = parse_model_info(model)
    except ValueError as exc:
        raise Unrepairable(str(exc)) from exc
    info['id'] = f'{namespace}/{name}'
    info['developer'] = developer
    for result in out.get('evaluation_results') or []:
        _fix_result(result, out.get('retrieved_timestamp'))
    return out

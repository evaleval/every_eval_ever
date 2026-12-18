"""Correct published MT-Bench records to what the fixed adapter emits.

The id prefix becomes the namespace that publishes the FastChat model
(``thudm/chatglm-6b`` -> ``zai-org/chatglm-6b``, ``meta/Llama-2-7b-chat`` ->
``meta-llama/Llama-2-7b-chat``) and ``model_info.developer`` its registry
org. Results take the registry's metric and benchmark ids once the registry
resolves them. Records stored twice converge and are de-duplicated by the
repair tool.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.mt_bench.adapter import (
    MODEL_PUBLISHERS,
    PAPER_URL,
    REGISTRY_BENCHMARKS,
    evaluation_name_for,
    registry_metric_id,
)
from every_eval_ever.helpers.developer import developer_for
from every_eval_ever.tools.repair_normalization import fixes


def _fix_identity(record: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(record)
    info = out.setdefault('model_info', {})
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    raw = details.get('raw_model_name') or info.get('name')
    namespace = MODEL_PUBLISHERS.get(str(raw))
    if namespace is None:
        return fixes.canonicalize_developer(out)
    model_id = f'{namespace}/{raw}'
    developer = developer_for(namespace) or namespace
    if info.get('id') != model_id:
        details.setdefault('raw_model_id', str(info.get('id')))
        info['id'] = model_id
    if info.get('developer') != developer:
        if info.get('developer'):
            details.setdefault('raw_developer', str(info.get('developer')))
        info['developer'] = developer
    return out


def _drop_paper_url(result: Dict[str, Any]) -> None:
    """The paper is provenance, kept in ``additional_details``, not a data URL."""
    source = result.get('source_data') or {}
    urls = source.get('url')
    details = source.get('additional_details') or {}
    if isinstance(urls, list) and details.get('paper_url') == PAPER_URL:
        kept = [url for url in urls if url != PAPER_URL]
        if kept:
            source['url'] = kept


def _fix_result(result: Dict[str, Any]) -> Dict[str, Any]:
    _drop_paper_url(result)
    part = str(result.get('evaluation_result_id') or '').removeprefix(
        'mt_bench/'
    )
    if part not in REGISTRY_BENCHMARKS:
        return result
    metric_id = registry_metric_id()
    if metric_id:
        result.setdefault('metric_config', {})['metric_id'] = metric_id
    result['evaluation_name'] = evaluation_name_for(part)
    return result


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    if fixes.is_unattributed(record):
        return None
    return fixes.map_results(_fix_identity(record), _fix_result)

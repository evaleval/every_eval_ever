"""Repair published terminal-bench-<version> records to the adapter's conventions.

The developer becomes the registry org for the row's ``model_org`` label (kept
as ``raw_model_organization``); a ``Multiple`` label credits no single
developer, so the record is removed. The agent moves from ``model_info`` to the
accuracy result's agentic config, results take the registry benchmark id as
``evaluation_name``, and the accuracy metric gets the identity the adapter
publishes now (older runs wrote ``accuracy`` / ``Task Resolution Accuracy`` /
``percentage``, no metric id, an unsourced ``max_attempts: 1`` and the
``terminal-bench@2.0`` dataset reference).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.swe_helpers import id_prefix
from every_eval_ever.adapters.terminal_bench.adapter import (
    VERSIONS_BY_KEY,
    get_model_slug,
    get_org_slug,
)

AGENT_KEYS = ('agent_name', 'agent_organization')
COLLECTION_PREFIX = 'terminal-bench-'


def _collection(record: Dict[str, Any]) -> str:
    collection = str(record.get('evaluation_id') or '').split('/', 1)[0]
    if collection.startswith(COLLECTION_PREFIX):
        return collection
    for result in record.get('evaluation_results') or []:
        name = str((result.get('source_data') or {}).get('dataset_name') or '')
        if name.startswith(COLLECTION_PREFIX):
            return name
    raise ValueError('record names no terminal-bench collection')


def _is_accuracy(metric: Dict[str, Any], collection: str) -> bool:
    return metric.get('metric_kind') == 'accuracy' or metric.get(
        'metric_id'
    ) in ('accuracy', f'{collection}.accuracy')


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.setdefault('model_info', {})
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    label = str(details.get('raw_model_organization') or info.get('developer'))
    try:
        developer = get_org_slug(label)
    except ValueError:
        return None
    name = str(info.get('name') or '')
    info['id'] = f'{id_prefix(developer, name)}/{get_model_slug(name)}'
    info['developer'] = developer
    details['raw_model_organization'] = label
    agent = {key: details.pop(key) for key in AGENT_KEYS if key in details}

    collection = _collection(out)
    spec = VERSIONS_BY_KEY.get(collection[len(COLLECTION_PREFIX) :])
    for result in out.get('evaluation_results') or []:
        if spec is not None:
            result['evaluation_name'] = spec.evaluation_name
        metric = result.setdefault('metric_config', {})
        if not _is_accuracy(metric, collection):
            continue
        metric['metric_id'] = f'{collection}.accuracy'
        metric['metric_name'] = 'Accuracy'
        metric['metric_unit'] = 'percent'
        args = result.setdefault('generation_config', {}).setdefault(
            'generation_args', {}
        )
        if args.get('max_attempts') == 1:
            args.pop('max_attempts')
        command = args.get('execution_command')
        if spec is not None and isinstance(command, str):
            args['execution_command'] = command.replace(
                f'-d terminal-bench@{spec.version} ', f'-d {spec.run_dataset} '
            )
        if agent:
            agentic = args.setdefault('agentic_eval_config', {})
            agentic['additional_details'] = {
                **(agentic.get('additional_details') or {}),
                **agent,
            }
    return out

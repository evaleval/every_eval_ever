"""One-time repair of published ``hle`` records written by the Scale SEAL adapter.

Brings a leaderboard record to what the adapter now writes, from the record
alone (its ``raw_model_display_name``, ``leaderboard_company`` and
``contamination_message``):

- run settings in the display name leave the model id for
  ``model_info.additional_details``, the old id kept as ``raw_model_id``;
- ``developer`` and the id prefix are the registry org of the company
  (``zai``, not ``zhipu-ai``);
- the hard-coded ``temperature: 0.0`` is dropped; a temperature or top_p the
  row's message states is written instead;
- ``evaluation_name`` is the benchmark id, the metric already in ``metric_id``.

Records in the collection from other sources are returned unchanged.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.hle.adapter import (
    JUDGE_PROMPT_DESCRIPTION,
    SAMPLING_METHODOLOGY,
    benchmark_name,
    normalize_developer,
    slugify_model,
    split_display_name,
    stated_generation_args,
)

EVAL_LIBRARY = 'Scale SEAL HLE leaderboard'
RESULT_IDS = ('hle/accuracy', 'hle/calibration_error')
OLD_JUDGE_PROMPT = (
    "Scale SEAL evaluates Humanity's Last Exam at temperature 0.0. The "
    'judge model o3-mini-2025-01-31 acts as an automatic answer extractor '
    'and grader against ground-truth solutions for each of the 2,500 '
    'frozen questions.'
)


def _fix_result(result: Dict[str, Any], stated: Dict[str, float]) -> None:
    if result.get('evaluation_result_id') not in RESULT_IDS:
        return
    result['evaluation_name'] = benchmark_name()
    scoring = (result.get('metric_config') or {}).get('llm_scoring')
    if isinstance(scoring, dict):
        if scoring.get('input_prompt') == OLD_JUDGE_PROMPT:
            scoring['input_prompt'] = JUDGE_PROMPT_DESCRIPTION
        # Pre-0.3.0 judges lack the deployment axes; the cron stamps them
        # ``unknown`` on every judge it publishes.
        for judge in scoring.get('judges') or []:
            judge_info = judge.get('model_info')
            if isinstance(judge_info, dict):
                axes = judge_info.setdefault('additional_details', {})
                axes.setdefault('deployment_type', 'unknown')
                axes.setdefault('model_availability', 'unknown')
    config = result.get('generation_config')
    args = (config or {}).get('generation_args')
    if isinstance(args, dict):
        if args.get('temperature') == 0.0 and 'temperature' not in stated:
            args.pop('temperature')
        # A default the old types serialized, not something the source said.
        if args.get('max_attempts') == 1 and len(args) == 1:
            args.pop('max_attempts')
    if stated:
        config = result.setdefault('generation_config', {}) or {}
        result['generation_config'] = config
        config.setdefault('generation_args', {}).update(stated)
    elif isinstance(config, dict) and not config.get('generation_args'):
        if set(config) <= {'generation_args'}:
            result.pop('generation_config')


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    if (record.get('eval_library') or {}).get('name') != EVAL_LIBRARY:
        return record
    out = copy.deepcopy(record)
    info = out.get('model_info') or {}
    details = info.setdefault('additional_details', {})
    display = details.get('raw_model_display_name') or info.get('name')
    company = details.get('leaderboard_company')
    developer = normalize_developer(company or info.get('developer') or '')
    if not display or developer == 'unknown':
        return None

    name, settings = split_display_name(display)
    new_id = f'{developer}/{slugify_model(name)}'
    if settings and new_id != info.get('id'):
        details.setdefault('raw_model_id', info.get('id'))
        for key, value in settings.items():
            details.setdefault(key, value)
    info['id'] = new_id
    info['name'] = name
    info['developer'] = developer

    source_details = (out.get('source_metadata') or {}).get(
        'additional_details'
    )
    if isinstance(source_details, dict):
        source_details.setdefault('sampling_methodology', SAMPLING_METHODOLOGY)

    stated = stated_generation_args(details.get('contamination_message'))
    for result in out.get('evaluation_results') or []:
        _fix_result(result, stated)
    return out

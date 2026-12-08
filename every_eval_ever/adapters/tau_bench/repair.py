"""Repair published tau-bench records to the adapter's conventions.

The developer is the registry org for the submission's ``model_organization``
(kept as ``raw_model_organization``); a label naming several providers credits
no single developer, so the record is removed. The id is rebuilt from the
model name with run settings split off, under the publishing namespace when
the family has one (:func:`id_prefix`). Each result's ``evaluation_name``
becomes the registry benchmark id for its domain (no metric suffix), and the
open-ended cost metric gets its continuous ``0..Infinity`` range.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.swe_helpers import id_prefix
from every_eval_ever.adapters.tau_bench.adapter import (
    benchmark_name,
    model_settings,
    organization_slug,
    slugify,
)


def _domain(result: Dict[str, Any]) -> str:
    for section in ('source_data', 'metric_config'):
        details = (result.get(section) or {}).get('additional_details') or {}
        if details.get('domain'):
            return str(details['domain'])
    return str((result.get('score_details') or {}).get('details', {})['domain'])


def _modality(record: Dict[str, Any]) -> str:
    for details in (
        (record.get('source_metadata') or {}).get('additional_details'),
        (record.get('model_info') or {}).get('additional_details'),
    ):
        if isinstance(details, dict) and details.get('modality'):
            return str(details['modality'])
    return 'text'


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    out = copy.deepcopy(record)
    info = out.setdefault('model_info', {})
    details = info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        info['additional_details'] = details
    details.pop('is_new', None)  # volatile leaderboard flag; no longer emitted
    label = str(details.get('raw_model_organization') or info.get('developer'))
    try:
        developer = organization_slug(label)
    except ValueError:
        return None
    name = str(info.get('name') or '')
    raw_slug = slugify(name)
    model_slug, settings = model_settings(
        raw_slug, details.get('reasoning_effort')
    )
    prefix = id_prefix(developer, name)
    model_id = f'{prefix}/{model_slug}'
    info['id'] = model_id
    info['developer'] = developer
    if settings:
        details.setdefault('raw_model_id', f'{prefix}/{raw_slug}')
        for key, value in settings.items():
            details.setdefault(key, value)

    modality = _modality(out)
    for result in out.get('evaluation_results') or []:
        generation = (result.get('generation_config') or {}).get(
            'additional_details'
        ) or {}
        submission = {
            'modality': modality,
            'methodology': {
                'tau2_bench_version': generation.get('tau2_bench_version')
            },
        }
        result['evaluation_name'] = benchmark_name(submission, _domain(result))
        args = (result.get('generation_config') or {}).get('generation_args')
        if isinstance(args, dict) and args.get('max_attempts') == 1:
            args.pop('max_attempts')  # older runs wrote it without a source
        metric = result.setdefault('metric_config', {})
        if metric.get('metric_kind') == 'cost':
            metric['score_type'] = 'continuous'
            metric['min_score'] = 0.0
            metric['max_score'] = 'Infinity'
        score_details = (result.get('score_details') or {}).get('details')
        if isinstance(score_details, dict) and 'model_id' in score_details:
            score_details['model_id'] = model_id
    return out


def _without(value: Any, commits: set) -> Any:
    if isinstance(value, dict):
        return {
            k: _without(v, commits)
            for k, v in value.items()
            if k != 'submission_commit'
        }
    if isinstance(value, list):
        return [_without(v, commits) for v in value]
    if isinstance(value, str):
        for commit in commits:
            value = value.replace(commit, '')
    return value


def _commits(value: Any) -> set:
    if isinstance(value, dict):
        found = (
            {str(value['submission_commit'])}
            if value.get('submission_commit')
            else set()
        )
        for v in value.values():
            found |= _commits(v)
        return found
    if isinstance(value, list):
        return set().union(*(_commits(v) for v in value)) if value else set()
    return set()


def dedupe_view(record: Dict[str, Any]) -> Dict[str, Any]:
    """*record* without its source commit, here or inside URLs.

    The leaderboard republishes an unchanged submission (same
    ``submission_sha256``) at every new commit of its repo.
    """
    return _without(record, _commits(record))

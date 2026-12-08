"""The one-time repair of published HAL records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.hal.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'hal' / 'data'


def _records(collection: str) -> list[dict]:
    return [
        core.upgrade_legacy(json.loads(path.read_text('utf-8')))
        for path in sorted((DATA / collection).glob('*/*/*.json'))
    ]


def _by_name(name: str) -> dict:
    return next(
        r
        for c in ('hal-gaia', 'hal-usaco')
        for r in _records(c)
        if r['model_info']['name'] == name
    )


def test_deepseek_takes_its_hf_namespace_and_registry_org():
    fixed = fix_record(_by_name('DeepSeek R1 (January 2025)'))
    assert fixed['model_info']['id'] == 'deepseek-ai/deepseek-r1'
    assert fixed['model_info']['developer'] == 'deepseek'
    assert 'reasoning_effort' not in fixed['model_info']['additional_details']


@pytest.mark.parametrize(
    'name, model_id, effort',
    [
        ('o4-mini High (April 2025)', 'openai/o4-mini', 'high'),
        (
            'Claude Opus 4.1 High (August 2025)',
            'anthropic/claude-opus-4-1',
            'high',
        ),
    ],
)
def test_effort_is_recorded_as_reasoning_effort(name, model_id, effort):
    record = _by_name(name)
    fixed = fix_record(record)
    details = fixed['model_info']['additional_details']
    assert fixed['model_info']['id'] == model_id
    assert details['reasoning_effort'] == effort
    assert 'inference_effort' not in details
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_every_result_names_its_metric_and_drops_default_max_attempts():
    for record in _records('hal-gaia') + _records('hal-usaco'):
        for result in fix_record(record)['evaluation_results']:
            assert result['metric_config']['metric_id'] == 'accuracy'
            args = result['generation_config']['generation_args']
            assert 'max_attempts' not in args


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records('hal-gaia') + _records('hal-usaco'):
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        assert fix_record(once) == once


def test_republished_copies_converge_and_the_fix_validates(tmp_path):
    actions = core.plan_collection(DATA, 'hal-gaia') + core.plan_collection(
        DATA, 'hal-usaco'
    )
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    assert not [a for a in actions if a.action == 'failed'], [
        a.summary() for a in actions if a.action == 'failed'
    ]
    gaia = [a for a in actions if a.collection == 'hal-gaia']
    # Two agents, each published twice: one copy of each survives.
    assert sorted(a.action for a in gaia) == [
        'delete',
        'delete',
        'rewrite',
        'rewrite',
    ]
    assert all(
        a.new_path.startswith('data/hal-gaia/deepseek-ai/deepseek-r1/')
        for a in gaia
        if a.action == 'rewrite'
    )

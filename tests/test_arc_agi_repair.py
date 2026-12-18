"""The one-time repair of published ARC Prize records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.arc_agi.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'arc_agi' / 'data'
COLLECTION = 'arc-agi'


def _records() -> list[dict]:
    return [
        core.upgrade_legacy(json.loads(path.read_text('utf-8')))
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    ]


def _by_raw(raw: str, schema: str = '0.3.0') -> dict:
    return next(
        r
        for r in _records()
        if r['model_info']['additional_details']['raw_model_id'] == raw
        and ('source_provider_id' in r['model_info']['additional_details'])
        == (schema == '0.3.0')
    )


@pytest.mark.parametrize(
    'raw, model_id, developer, settings',
    [
        (
            'claude-opus-4-6-thinking-120K-high',
            'anthropic/claude-opus-4-6',
            'anthropic',
            {
                'reasoning': 'true',
                'reasoning_effort': 'high',
                'thinking_budget': '120k',
            },
        ),
        (
            'openai-gpt-6-sol-none-provider-adapter',
            'openai/gpt-6-sol',
            'openai',
            {'harness': 'provider-adapter', 'reasoning_effort': 'none'},
        ),
        (
            'meta-muse-spark-open-high',
            'meta/muse-spark-open',
            'meta',
            {'reasoning_effort': 'high'},
        ),
        (
            'thinky-inkling-small-low',
            'thinking-machines/inkling-small',
            'thinking-machines',
            {'reasoning_effort': 'low'},
        ),
        (
            'deepseek-v4-1-flash-low',
            'deepseek/deepseek-v4-1-flash',
            'deepseek',
            {'reasoning_effort': 'low'},
        ),
        ('glm-5', 'zai/glm-5', 'zai', {}),
    ],
)
def test_identity_without_run_settings(raw, model_id, developer, settings):
    record = _by_raw(raw)
    fixed = fix_record(record)
    info = fixed['model_info']
    assert info['id'] == model_id
    assert info['developer'] == developer
    for key, value in settings.items():
        assert info['additional_details'][key] == value
    assert info['additional_details']['raw_model_id'] == raw
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_a_record_without_provider_keeps_its_canonicalized_developer():
    fixed = fix_record(_by_raw('glm-5', schema='0.2.2'))
    assert fixed['model_info']['id'] == 'zai/glm-5'
    fixed = fix_record(
        _by_raw('claude-sonnet-4-20250514-thinking-16k-bedrock', schema='0.2.2')
    )
    info = fixed['model_info']
    assert info['id'] == 'anthropic/claude-sonnet-4-20250514'
    assert info['inference_platform'] == 'bedrock'
    assert info['additional_details']['thinking_budget'] == '16k'


def test_metric_id_is_qualified_and_cost_is_unbounded():
    for record in _records():
        for result in fix_record(record)['evaluation_results']:
            config = result['metric_config']
            assert config['metric_id'] != 'score'
            if config['metric_kind'] == 'cost':
                assert config['max_score'] == 'Infinity'
            else:
                assert config['metric_id'] == 'arc-agi.score'
                assert config['max_score'] == 1.0


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        assert fix_record(once) == once


def test_the_fixed_records_validate(tmp_path):
    actions = core.plan_collection(DATA, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    assert not [a for a in actions if a.action == 'failed'], [
        a.summary() for a in actions if a.action == 'failed'
    ]
    paths = {a.new_path.rsplit('/', 1)[0] for a in actions if a.new_path}
    assert 'data/arc-agi/anthropic/claude-opus-4-6' in paths
    assert 'data/arc-agi/zai/glm-5' in paths

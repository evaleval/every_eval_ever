"""The one-time repair of published BFCL records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.bfcl.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'bfcl' / 'data'
COLLECTION = 'bfcl'


def _records() -> dict[str, dict]:
    return {
        '/'.join(path.parts[-3:-1]): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


@pytest.mark.parametrize(
    'folder, model_id, developer',
    [
        ('qwen/qwen3-0-6b-fc', 'Qwen/Qwen3-0.6B', 'alibaba'),
        (
            'nanbeige/nanbeige4-3b-thinking-2511-fc',
            'Nanbeige/Nanbeige4-3B-Thinking-2511',
            'nanbeige',
        ),
        ('openai/gpt-4-1-2025-04-14-fc', 'openai/gpt-4.1-2025-04-14', 'openai'),
        (
            'meta/llama-3-1-8b-instruct-prompt',
            'meta/llama-3.1-8b-instruct',
            'meta',
        ),
    ],
)
def test_the_mode_leaves_the_id_and_the_developer_is_canonical(
    folder, model_id, developer
):
    record = _records()[folder]
    fixed = fix_record(record)
    info = fixed['model_info']
    assert info['id'] == model_id
    assert info['developer'] == developer
    assert (
        info['additional_details']['raw_model_id'] == record['model_info']['id']
    )
    assert info['additional_details']['mode'] in ('FC', 'Prompt')
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_open_ended_metrics_lose_their_observed_caps():
    for record in _records().values():
        for result in fix_record(record)['evaluation_results']:
            config = result['metric_config']
            assert result['evaluation_name'] == 'bfcl'
            assert config['additional_details']['raw_evaluation_name']
            if config['metric_kind'] in ('rank', 'cost', 'latency'):
                assert config['max_score'] == 'Infinity'
            if config['metric_kind'] == 'rank':
                assert config['min_score'] == 1.0
            if config['metric_kind'] == 'accuracy':
                assert config['max_score'] == 100.0


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records().values():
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
    assert 'data/bfcl/Qwen/Qwen3-0.6B' in paths
    assert 'data/bfcl/openai/gpt-4.1-2025-04-14' in paths

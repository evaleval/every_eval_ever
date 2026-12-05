"""The one-time repair of published CocoaBench records."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.cocoabench.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'cocoabench' / 'data'
COLLECTION = 'cocoabench'


def _records() -> dict[str, dict]:
    return {
        '/'.join(path.parts[-3:-1]): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


def test_an_agent_product_with_no_stated_model_is_deleted():
    assert fix_record(_records()['anthropic/claude-code']) is None


def test_the_reasoning_tier_leaves_the_id():
    record = _records()['anthropic/claude-sonnet-4.6-high']
    fixed = fix_record(record)
    info = fixed['model_info']
    assert info['id'] == 'anthropic/claude-sonnet-4.6'
    assert info['developer'] == 'anthropic'
    assert info['additional_details']['reasoning_effort'] == 'high'
    assert (
        info['additional_details']['raw_model_id']
        == 'anthropic/claude-sonnet-4.6-high'
    )
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_open_models_get_their_hf_repo_ids():
    records = _records()
    kimi = fix_record(records['moonshotai/kimi-k2.5'])['model_info']
    qwen = fix_record(records['qwen/qwen3.5-397b-a13b'])['model_info']
    assert (kimi['id'], kimi['developer']) == (
        'moonshotai/Kimi-K2.5',
        'moonshotai',
    )
    assert (qwen['id'], qwen['developer']) == (
        'Qwen/Qwen3.5-397B-A13B',
        'alibaba',
    )


def test_time_and_cost_lose_their_observed_caps():
    for record in _records().values():
        fixed = fix_record(record)
        if fixed is None:
            continue
        for result in fixed['evaluation_results']:
            config = result['metric_config']
            assert result['evaluation_name'] == 'cocoabench'
            assert config['additional_details']['raw_evaluation_name']
            if config['metric_kind'] in ('latency', 'cost'):
                assert config['max_score'] == 'Infinity'
            else:
                assert config['max_score'] == 100.0


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records().values():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        if once is not None:
            assert fix_record(once) == once


def test_the_fixed_records_validate(tmp_path):
    actions = core.plan_collection(DATA, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    assert not [a for a in actions if a.action == 'failed'], [
        a.summary() for a in actions if a.action == 'failed'
    ]
    assert [a.action for a in actions].count('delete') == 1
    paths = {a.new_path.rsplit('/', 1)[0] for a in actions if a.new_path}
    assert 'data/cocoabench/anthropic/claude-sonnet-4.6' in paths
    assert 'data/cocoabench/Qwen/Qwen3.5-397B-A13B' in paths

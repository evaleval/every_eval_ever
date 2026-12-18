"""The one-time repair of published swe-bench-verified-leaderboard records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.swe_bench_verified.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = (
    Path(__file__).parent
    / 'fixtures'
    / 'repair'
    / 'swe_bench_verified'
    / 'data'
)
COLLECTION = 'swe-bench-verified-leaderboard'


def _records() -> dict[str, dict]:
    return {
        path.parts[-3]
        + '/'
        + path.parts[-2].split(' ')[0]: core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


def test_folded_developer_folders_converge_on_one_identity():
    records = _records()
    fixed = [
        fix_record(records[folder])
        for folder in (
            'Qwen/Qwen2.5-Coder-32B-Instruct',
            'alibaba/Qwen2.5-Coder-32B-Instruct',
        )
    ]
    assert {
        (f['model_info']['id'], f['model_info']['developer']) for f in fixed
    } == {('Qwen/Qwen2.5-Coder-32B-Instruct', 'alibaba')}
    assert core.content_key(fixed[0]) == core.content_key(fixed[1])


def test_a_stated_model_filed_under_unknown_is_reattributed():
    info = fix_record(_records()['unknown/amazon.nova-premier-v1_0'])[
        'model_info'
    ]
    assert info['developer'] == 'amazon'
    assert info['id'] == 'amazon/amazon.nova-premier-v1:0'


def test_system_details_move_to_the_agentic_config():
    fixed = fix_record(_records()['openai/o3-mini'])
    details = fixed['model_info']['additional_details']
    assert 'submission_name' not in details
    assert details['submission_dir'] == '20250214_agentless_lite_o3_mini'
    (result,) = fixed['evaluation_results']
    args = result['generation_config']['generation_args']
    agentic = args['agentic_eval_config']
    assert agentic['additional_details']['submission_name'] == (
        'Agentless Lite + O3 Mini (20250214)'
    )
    assert 'available_tools' not in agentic
    assert 'max_attempts' not in args
    assert result['metric_config']['metric_id'] == (
        'swe_bench_verified.resolved_rate'
    )


def test_a_submission_under_a_real_org_that_states_no_model_is_flagged():
    with pytest.raises(core.LeaveInPlace):
        fix_record(_records()['openai/Lingma'])


def test_the_fix_is_idempotent_keeps_the_id_and_does_not_mutate():
    for name, record in _records().items():
        if name == 'openai/Lingma':
            continue
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        if once is None:
            continue
        assert once['evaluation_id'] == record['evaluation_id']
        assert fix_record(once) == once


def test_the_fixed_records_validate_and_duplicates_are_removed(tmp_path):
    actions = core.plan_collection(DATA, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    assert not [a for a in actions if a.action == 'failed'], [
        a.summary() for a in actions if a.action == 'failed'
    ]
    assert [a.action for a in actions].count('delete') == 1
    assert [a.action for a in actions].count('flagged') == 1
    paths = {a.new_path.rsplit('/', 1)[0] for a in actions if a.new_path}
    assert paths == {
        f'data/{COLLECTION}/Qwen/Qwen2.5-Coder-32B-Instruct',
        f'data/{COLLECTION}/amazon/amazon.nova-premier-v1_0',
        f'data/{COLLECTION}/openai/o3-mini',
    }

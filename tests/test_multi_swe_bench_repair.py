"""The one-time repair of published multi-swe-bench-leaderboard records."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.multi_swe_bench.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = (
    Path(__file__).parent / 'fixtures' / 'repair' / 'multi_swe_bench' / 'data'
)
COLLECTION = 'multi-swe-bench-leaderboard'


def _records() -> dict[str, dict]:
    return {
        '/'.join(path.parts[-3:-1]): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


def test_folded_developer_folders_converge_on_one_identity():
    records = _records()
    fixed = [
        fix_record(records[folder])
        for folder in (
            'Qwen/Qwen2.5-72B-Instruct',
            'alibaba/Qwen2.5-72B-Instruct',
        )
    ]
    assert {
        (f['model_info']['id'], f['model_info']['developer']) for f in fixed
    } == {('Qwen/Qwen2.5-72B-Instruct', 'alibaba')}
    assert core.content_key(fixed[0]) == core.content_key(fixed[1])


def test_the_model_comes_from_the_submission_name():
    info = fix_record(_records()['openai/GPT-5'])['model_info']
    assert (info['name'], info['id']) == ('GPT5(Sep)', 'openai/GPT5-Sep')


def test_run_settings_leave_the_id():
    info = fix_record(_records()['openai/OpenAI-o3-mini-high'])['model_info']
    assert info['id'] == 'openai/OpenAI-o3-mini'
    assert info['additional_details']['reasoning_effort'] == 'high'
    assert info['additional_details']['raw_model_id'] == 'OpenAI-o3-mini-high'


def test_the_agent_moves_and_the_metric_is_qualified():
    fixed = fix_record(_records()['alibaba/Qwen2.5-72B-Instruct'])
    assert 'agent' not in fixed['model_info']['additional_details']
    (result,) = fixed['evaluation_results']
    args = result['generation_config']['generation_args']
    assert args['agentic_eval_config'] == {
        'additional_details': {'agent': 'MagentLess'}
    }
    assert 'max_attempts' not in args
    assert result['metric_config']['metric_id'] == (
        'multi_swe_bench.resolved_rate'
    )
    assert result['metric_config']['metric_name'] == 'Resolved rate'


def test_models_nobody_can_be_credited_with_are_removed():
    records = _records()
    assert fix_record(records['unknown/Doubao-1.5-pro']) is None
    assert fix_record(records['unknown/CodeArts-MiniMax-M2.5']) is None


def test_the_fix_is_idempotent_keeps_the_id_and_does_not_mutate():
    for record in _records().values():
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
    assert [a.action for a in actions].count('delete') == 3
    paths = {a.new_path.rsplit('/', 1)[0] for a in actions if a.new_path}
    assert paths == {
        f'data/{COLLECTION}/Qwen/Qwen2.5-72B-Instruct',
        f'data/{COLLECTION}/openai/GPT5-Sep',
        f'data/{COLLECTION}/openai/OpenAI-o3-mini',
    }

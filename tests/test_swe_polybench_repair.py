"""The one-time repair of published swe-polybench-leaderboard records."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.swe_polybench.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'swe_polybench' / 'data'
COLLECTION = 'swe-polybench-leaderboard'


def _records() -> list[dict]:
    return [
        core.upgrade_legacy(json.loads(path.read_text('utf-8')))
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    ]


def _by_dir(dir_name: str) -> list[dict]:
    return [
        r
        for r in _records()
        if r['model_info']['additional_details']['submission_dir'] == dir_name
    ]


def test_runs_of_one_submission_converge():
    first, second = (
        fix_record(r) for r in _by_dir('20260623_migbot_claude-opus-4-8')
    )
    assert first['model_info']['id'] == 'anthropic/claude-opus-4-8'
    assert core.content_key(first) == core.content_key(second)


def test_the_agent_moves_and_the_metric_is_qualified():
    (record,) = _by_dir('20251130_prometheus_gpt-5')
    fixed = fix_record(record)
    assert fixed['model_info']['id'] == 'openai/gpt-5'
    assert 'agent' not in fixed['model_info']['additional_details']
    (result,) = fixed['evaluation_results']
    args = result['generation_config']['generation_args']
    assert args['agentic_eval_config'] == {
        'additional_details': {'agent': 'prometheus'}
    }
    assert 'max_attempts' not in args
    assert result['metric_config']['metric_id'] == 'swe_polybench.resolved_rate'


def test_an_agent_only_submission_is_removed():
    (record,) = _by_dir('20260201_iswe_agent')
    assert fix_record(record) is None


def test_the_fix_is_idempotent_keeps_the_id_and_does_not_mutate():
    for record in _records():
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
    assert [a.action for a in actions].count('delete') == 2
    paths = {a.new_path.rsplit('/', 1)[0] for a in actions if a.new_path}
    assert paths == {
        f'data/{COLLECTION}/anthropic/claude-opus-4-8',
        f'data/{COLLECTION}/openai/gpt-5',
    }

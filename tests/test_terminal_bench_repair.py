"""The one-time repair of published terminal-bench-<version> records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.terminal_bench.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'terminal_bench' / 'data'


def _records(collection: str) -> list[dict]:
    return [
        core.upgrade_legacy(json.loads(path.read_text('utf-8')))
        for path in sorted((DATA / collection).glob('*/*/*.json'))
    ]


def _all() -> list[dict]:
    return [
        record
        for collection in sorted(p.name for p in DATA.iterdir())
        for record in _records(collection)
    ]


def _qwen() -> list[dict]:
    return [
        r
        for r in _records('terminal-bench-2.0')
        if r['model_info']['name'] == 'Qwen 3 Coder 480B'
    ]


def test_legacy_and_current_runs_converge():
    fixed = [fix_record(r) for r in _qwen()]
    assert {core.content_key(f) for f in fixed} == {core.content_key(fixed[0])}
    info = fixed[0]['model_info']
    assert (info['id'], info['developer']) == (
        'Qwen/qwen-3-coder-480b',
        'alibaba',
    )
    assert info['additional_details']['raw_model_organization'] == 'Alibaba'


def test_the_accuracy_result_takes_the_published_identity_and_the_agent():
    legacy = next(
        r
        for r in _qwen()
        if r['evaluation_results'][0]['metric_config']['metric_id']
        == 'accuracy'
    )
    fixed = fix_record(legacy)
    assert 'agent_name' not in fixed['model_info']['additional_details']
    (result,) = fixed['evaluation_results']
    assert result['evaluation_name'] == 'terminal-bench-2'
    metric = result['metric_config']
    assert (
        metric['metric_id'],
        metric['metric_name'],
        metric['metric_unit'],
    ) == (
        'terminal-bench-2.0.accuracy',
        'Accuracy',
        'percent',
    )
    args = result['generation_config']['generation_args']
    assert 'max_attempts' not in args
    assert '-d terminal-bench/terminal-bench-2 ' in args['execution_command']
    assert args['agentic_eval_config']['additional_details'] == {
        'agent_name': 'OpenHands',
        'agent_organization': 'OpenHands',
    }


def test_versions_without_a_registry_id_keep_the_collection_name():
    (newer,) = _records('terminal-bench-4.0')
    fixed = fix_record(newer)
    assert fixed['model_info']['developer'] == 'moonshotai'
    assert {r['evaluation_name'] for r in fixed['evaluation_results']} == {
        'terminal-bench-4.0'
    }
    (current,) = _records('terminal-bench-2.1')
    names = {
        r['evaluation_name'] for r in fix_record(current)['evaluation_results']
    }
    assert names == {'terminal-bench-2-1'}


def test_a_multiple_label_is_removed():
    multiple = [
        r
        for r in _records('terminal-bench-2.0')
        if r['model_info']['developer'] == 'Multiple'
    ]
    assert multiple and all(fix_record(r) is None for r in multiple)


def test_the_fix_is_idempotent_keeps_the_id_and_does_not_mutate():
    for record in _all():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        if once is None:
            continue
        assert once['evaluation_id'] == record['evaluation_id']
        assert fix_record(once) == once


@pytest.mark.parametrize(
    ('collection', 'deletes', 'rewrites'),
    [
        ('terminal-bench-2.0', 4, 1),
        ('terminal-bench-2.1', 0, 1),
        ('terminal-bench-4.0', 0, 1),
    ],
)
def test_the_fixed_records_validate(tmp_path, collection, deletes, rewrites):
    actions = core.plan_collection(DATA, collection)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    assert not [a for a in actions if a.action == 'failed'], [
        a.summary() for a in actions if a.action == 'failed'
    ]
    kinds = [a.action for a in actions]
    assert (kinds.count('delete'), kinds.count('rewrite')) == (
        deletes,
        rewrites,
    )

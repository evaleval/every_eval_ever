"""The one-time repair of published tau-bench records."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.tau_bench.repair import dedupe_view, fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'tau_bench' / 'data'
COLLECTION = 'tau-bench'


def _records() -> dict[str, dict]:
    return {
        '/'.join(path.parts[-3:-1]): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


def _names(record: dict) -> set[str]:
    return {r['evaluation_name'] for r in record['evaluation_results']}


def test_developer_labels_resolve_to_registry_orgs():
    records = _records()
    qwen = fix_record(records['qwen/qwen-3.8-max'])['model_info']
    assert (qwen['id'], qwen['developer']) == ('Qwen/qwen-3.8-max', 'alibaba')
    assert qwen['additional_details']['raw_model_organization'] == 'Qwen'
    alibaba = fix_record(records['alibaba/qwen3.5-397b-a17b'])['model_info']
    assert alibaba['id'].startswith('Qwen/')
    zai = {
        fix_record(records[folder])['model_info']['developer']
        for folder in ('zhipu-ai/glm-5', 'zhipu-ai/glm-5.2')
    }
    assert zai == {'zai'}


def test_a_multiple_provider_label_is_removed():
    assert fix_record(_records()['multiple/cascaded-baseline']) is None


def test_evaluation_names_are_benchmark_ids_without_the_metric():
    records = _records()
    assert _names(fix_record(records['anthropic/claude-opus-4.1'])) == {
        'tau-bench-retail',
        'tau-bench-airline',
    }
    voice = fix_record(records['avartha/ava-zero'])
    assert 'tau2-retail' in _names(voice)
    assert 'tau_bench.voice.overall' in _names(voice)
    banking = fix_record(records['zhipu-ai/glm-5.2'])
    assert _names(banking) == {'tau_bench.text.banking_knowledge'}


def test_cost_is_open_ended_and_scores_cite_the_new_id():
    fixed = fix_record(_records()['anthropic/claude-opus-4.5'])
    cost = next(
        r
        for r in fixed['evaluation_results']
        if r['metric_config']['metric_kind'] == 'cost'
    )
    metric = cost['metric_config']
    assert (metric['score_type'], metric['min_score'], metric['max_score']) == (
        'continuous',
        0.0,
        'Infinity',
    )
    qwen = fix_record(_records()['qwen/qwen-3.8-max'])
    assert {
        r['score_details']['details']['model_id']
        for r in qwen['evaluation_results']
    } == {'Qwen/qwen-3.8-max'}


def test_run_settings_leave_the_id():
    info = fix_record(
        _records()['google/gemini-3.1-flash-live-preview-thinking-high']
    )['model_info']
    assert info['id'] == 'google/gemini-3.1-flash-live-preview'
    assert info['additional_details']['raw_model_id'] == (
        'google/gemini-3.1-flash-live-preview-thinking-high'
    )
    assert info['additional_details']['reasoning_effort'] == 'high'


def test_the_fix_is_idempotent_keeps_the_id_and_does_not_mutate():
    for record in _records().values():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        if once is None:
            continue
        assert once['evaluation_id'] == record['evaluation_id']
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
    assert [a.action for a in actions].count('rewrite') == 8


def test_republications_at_a_new_commit_dedupe():
    record = fix_record(next(iter(_records().values())))
    assert record is not None
    details = record['source_metadata']['additional_details']
    commit = details.get('submission_commit') or 'abc123'
    details['submission_commit'] = commit
    details['submission_source_url'] = f'https://example.org/blob/{commit}/x'
    again = json.loads(json.dumps(record).replace(commit, 'def456'))
    assert core.content_key(record) != core.content_key(again)
    assert core.content_key(dedupe_view(record)) == core.content_key(
        dedupe_view(again)
    )
    assert 'is_new' not in record['model_info'].get('additional_details', {})

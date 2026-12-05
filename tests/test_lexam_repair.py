"""The one-time repair of published LEXam records."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.lexam.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'lexam' / 'data'
COLLECTION = 'lexam'


def _records() -> list[dict]:
    return [
        core.upgrade_legacy(json.loads(path.read_text('utf-8')))
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    ]


def _judges(record: dict) -> dict:
    return {
        judge['model_info']['id']: judge['model_info']['developer']
        for result in record['evaluation_results']
        for judge in (result['metric_config'].get('llm_scoring') or {}).get(
            'judges', []
        )
    }


def test_developer_is_the_registry_org_and_the_id_keeps_the_namespace():
    for record in _records():
        fixed = fix_record(record)
        assert fixed['model_info']['id'] == 'Qwen/QwQ-32B'
        assert fixed['model_info']['developer'] == 'alibaba'
        assert fixed['evaluation_id'] == record['evaluation_id']
        judges = _judges(fixed)
        assert judges['deepseek-ai/DeepSeek-V3'] == 'deepseek'
        assert judges['Qwen/Qwen3-32B'] == 'alibaba'
        assert judges['openai/gpt-4o-2024-11-20'] == 'openai'


def test_the_schema_default_max_attempts_is_dropped():
    for record in _records():
        for result in fix_record(record)['evaluation_results']:
            args = (result.get('generation_config') or {}).get(
                'generation_args', {}
            )
            assert 'max_attempts' not in args


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        assert fix_record(once) == once


def test_republished_copies_converge_and_the_fix_validates(tmp_path):
    actions = core.plan_collection(DATA, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    assert sorted(a.action for a in actions) == ['delete', 'rewrite'], [
        a.summary() for a in actions
    ]
    [rewrite] = [a for a in actions if a.action == 'rewrite']
    assert rewrite.new_path.startswith('data/lexam/Qwen/QwQ-32B/')

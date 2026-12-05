"""The one-time repair of published mmlu-pro records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.mmlu_pro.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'mmlu_pro'
DATA = FIXTURES / 'data'
COLLECTION = 'mmlu-pro'


def _load(path: Path) -> dict:
    return core.upgrade_legacy(json.loads(path.read_text('utf-8')))


def _records() -> dict[str, dict]:
    return {
        '/'.join(path.parts[-3:-1]): _load(path)
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


def test_folded_developer_folders_converge_on_one_identity():
    records = _records()
    fixed = [
        fix_record(records[folder])['model_info']
        for folder in ('cohere/aya-expanse-32b', 'CohereForAI/aya-expanse-32b')
    ]
    assert {(i['id'], i['developer']) for i in fixed} == {
        ('CohereForAI/aya-expanse-32b', 'cohere')
    }
    qwen = fix_record(records['alibaba/qwen3-30b-a3b-thinking'])['model_info']
    assert qwen['id'] == 'Qwen/qwen3-30b-a3b'
    assert qwen['developer'] == 'alibaba'
    assert qwen['additional_details']['raw_model_id'] == (
        'Qwen/qwen3-30b-a3b-thinking'
    )


def test_run_settings_leave_the_id():
    record = _records()['openai/gpt-5-high']
    info = fix_record(record)['model_info']
    assert info['id'] == 'openai/gpt-5'
    assert info['additional_details']['reasoning_effort'] == 'high'
    assert info['additional_details']['raw_model_id'] == 'openai/gpt-5-high'


def test_registry_orgs_replace_the_override_table():
    records = _records()
    exaone = fix_record(records['lg-ai/exaone-3.5-2.4b-instruct'])['model_info']
    assert exaone['id'] == 'LGAI-EXAONE/exaone-3.5-2.4b-instruct'
    minimax = fix_record(records['unknown/minimax-m1'])['model_info']
    assert (minimax['id'], minimax['developer']) == (
        'minimax/minimax-m1',
        'minimax',
    )
    assert fix_record(records['minimax-ai/minimax-m1'])['model_info'] == minimax


def test_unattributed_names_are_removed():
    assert fix_record(_records()['unknown/llemma-7b']) is None


def test_a_family_the_shared_helper_knows_leaves_unknown():
    info = fix_record(_records()['unknown/smollm-135m'])['model_info']
    assert (info['id'], info['developer']) == (
        'huggingface/smollm-135m',
        'huggingface',
    )


def test_a_name_only_the_removed_table_attributed_is_left_for_review():
    path = next((FIXTURES / 'unrepairable').rglob('*.json'))
    with pytest.raises(core.Unrepairable, match='override table'):
        fix_record(_load(path))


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
        'data/mmlu-pro/CohereForAI/aya-expanse-32b',
        'data/mmlu-pro/Qwen/qwen3-30b-a3b',
        'data/mmlu-pro/LGAI-EXAONE/exaone-3.5-2.4b-instruct',
        'data/mmlu-pro/openai/gpt-5',
        'data/mmlu-pro/minimax/minimax-m1',
        'data/mmlu-pro/huggingface/smollm-135m',
    }

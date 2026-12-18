"""The one-time repair of published aiXamine records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.aixamine.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'aixamine' / 'data'
COLLECTION = 'aixamine_hallucination'


def _records() -> dict[str, dict]:
    return {
        '/'.join(path.parts[-3:-1]): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


@pytest.mark.parametrize(
    'folder, model_id, name, developer, created',
    [
        (
            'x-ai/grok-3-mini-2025-04-28',
            'xai/grok-3-mini',
            'x-ai/grok-3-mini',
            'xai',
            '2025-04-28',
        ),
        (
            'QCRI/Fanar-C-1-8.7B-2025-10-05',
            'QCRI/Fanar-C-1-8.7B',
            'Fanar-C-1-8.7B',
            'qcri',
            '2025-10-05',
        ),
    ],
)
def test_the_model_record_date_leaves_the_api_model_id(
    folder, model_id, name, developer, created
):
    record = _records()[folder]
    fixed = fix_record(record)
    info = fixed['model_info']
    assert (info['id'], info['name'], info['developer']) == (
        model_id,
        name,
        developer,
    )
    assert info['additional_details']['aixamine_model_created_at'] == created
    assert all(
        r.get('evaluation_timestamp') == o.get('evaluation_timestamp')
        for r, o in zip(
            fixed['evaluation_results'], record['evaluation_results']
        )
    )
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_open_weight_ids_keep_their_hf_namespace():
    records = _records()
    fanar = fix_record(records['QCRI/Fanar-1-9B-Instruct'])['model_info']
    assert (fanar['id'], fanar['developer']) == (
        'QCRI/Fanar-1-9B-Instruct',
        'qcri',
    )
    assert 'aixamine_model_created_at' not in fanar['additional_details']
    gemma = records['google/gemma-3-4b-it']
    assert fix_record(gemma) == gemma


def test_a_reasoning_switch_leaves_the_id():
    record = _records()['Qwen/Qwen3.6-35B-A3B_no_thinking']
    info = fix_record(record)['model_info']
    assert (info['id'], info['developer']) == (
        'Qwen/Qwen3.6-35B-A3B',
        'alibaba',
    )
    assert info['additional_details']['reasoning'] == 'false'
    assert (
        info['additional_details']['raw_model_id']
        == 'Qwen/Qwen3.6-35B-A3B_no_thinking'
    )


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
    assert [a.action for a in actions].count('unchanged') == 2  # gemma, ALLaM
    paths = {a.new_path.rsplit('/', 1)[0] for a in actions if a.new_path}
    assert 'data/aixamine_hallucination/xai/grok-3-mini' in paths
    assert 'data/aixamine_hallucination/QCRI/Fanar-C-1-8.7B' in paths

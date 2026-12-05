"""The one-time repair of published Global MMLU Lite records."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.adapters.global_mmlu_lite.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

# Kept outside a ``global-mmlu-lite/`` folder, which .gitignore excludes.
RECORDS = (
    Path(__file__).parent
    / 'fixtures'
    / 'repair'
    / 'global_mmlu_lite'
    / 'records'
)
COLLECTION = 'global-mmlu-lite'


def _records() -> dict[str, dict]:
    return {
        '/'.join(path.parts[-3:-1]): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted(RECORDS.glob('*/*/*.json'))
    }


def _result(record: dict, raw_name: str) -> dict:
    return next(
        r
        for r in record['evaluation_results']
        if r['metric_config']
        .get('additional_details', {})
        .get('raw_evaluation_name')
        == raw_name
    )


def test_the_default_config_label_is_peeled():
    record = _records()['anthropic/claude-opus-4-8-default']
    fixed = fix_record(record)
    info = fixed['model_info']
    assert info['id'] == 'anthropic/claude-opus-4-8'
    assert info['developer'] == 'anthropic'
    assert info['additional_details']['config_label'] == 'default'
    assert (
        info['additional_details']['raw_model_id']
        == 'anthropic/claude-opus-4-8-default'
    )
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_unknown_and_folded_developers_converge_on_one_model():
    records = _records()
    fixed = [
        fix_record(records[folder])['model_info']
        for folder in (
            'unknown/aya-expanse-32b',
            'cohere/aya-expanse-32b',
            'CohereForAI/aya-expanse-32b',
        )
    ]
    assert {(i['id'], i['developer']) for i in fixed} == {
        ('CohereForAI/aya-expanse-32b', 'cohere')
    }
    qwen = fix_record(records['Qwen/qwen3-235b-a22b-instruct-2507'])[
        'model_info'
    ]
    assert qwen['developer'] == 'alibaba'


def test_offset_intervals_become_absolute_bounds():
    record = _records()['Qwen/qwen3-235b-a22b-instruct-2507']
    raw = next(
        r
        for r in record['evaluation_results']
        if r['evaluation_name'] == 'Chinese'
    )
    assert (
        raw['score_details']['uncertainty']['confidence_interval']['lower'] < 0
    )
    result = _result(fix_record(record), 'Chinese')
    interval = result['score_details']['uncertainty']['confidence_interval']
    assert result['evaluation_name'] == 'global-mmlu-lite-chinese'
    assert (interval['lower'], interval['upper']) == (0.8454, 0.9096)
    assert (
        interval['lower'] < result['score_details']['score'] < interval['upper']
    )


def test_every_result_has_a_metric_id_and_a_registry_name():
    for record in _records().values():
        for result in fix_record(record)['evaluation_results']:
            assert result['metric_config']['metric_id'] == 'accuracy'
            assert result['evaluation_name'].startswith('global-mmlu-lite')


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records().values():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        assert fix_record(once) == once


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    root = tmp_path / 'data'
    shutil.copytree(RECORDS, root / COLLECTION)
    return root


def test_the_fixed_records_validate_and_duplicates_are_removed(
    tmp_path, data_root
):
    actions = core.plan_collection(data_root, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, data_root, staging)
    core.apply_validation(actions, staging)
    assert not [a for a in actions if a.action == 'failed'], [
        a.summary() for a in actions if a.action == 'failed'
    ]
    assert [a.action for a in actions].count('delete') == 1
    paths = {a.new_path.rsplit('/', 1)[0] for a in actions if a.new_path}
    assert 'data/global-mmlu-lite/anthropic/claude-opus-4-8' in paths
    assert 'data/global-mmlu-lite/CohereForAI/aya-expanse-32b' in paths

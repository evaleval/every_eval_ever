"""One-time repair of published HF Open LLM v2 records, on real published records."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.adapters.hfopenllm_v2.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'hfopenllm_v2'

QWEN = 'data/hfopenllm_v2/Qwen/Qwen1.5-0.5B/50422bac-d53b-4d0f-ac80-c763f5bae437.json'
TENCENT = (
    'data/hfopenllm_v2/TencentARC/LLaMA-Pro-8B/'
    'a52dd1de-6831-469c-a4b1-277caeaa5ea2.json'
)
ALL = [
    QWEN,
    TENCENT,
    'data/hfopenllm_v2/TencentARC/LLaMA-Pro-8B-Instruct/'
    '21471a5b-b20e-4aec-b413-f1787a022546.json',
]


def _load(path: str) -> dict:
    record = json.loads((FIXTURES / path).read_text(encoding='utf-8'))
    return core.upgrade_legacy(record)


def test_developer_is_the_registry_org_and_the_id_keeps_the_namespace():
    info = fix_record(_load(QWEN))['model_info']
    assert info['id'] == 'Qwen/Qwen1.5-0.5B'
    assert info['developer'] == 'alibaba'
    assert info['additional_details']['raw_developer'] == 'Qwen'


def test_a_namespace_the_registry_does_not_fold_yet_is_kept():
    # TencentARC -> tencent arrives with registry PR #113.
    info = fix_record(_load(TENCENT))['model_info']
    assert info['developer'] == 'TencentARC'


def test_metric_fields_match_what_the_adapter_emits():
    results = fix_record(_load(QWEN))['evaluation_results']
    ids = {
        r['evaluation_name']: r['metric_config']['metric_id'] for r in results
    }
    assert ids['MATH Level 5'] == 'exact_match'
    assert ids['IFEval'] == 'accuracy'


@pytest.mark.parametrize('path', ALL)
def test_the_repair_is_idempotent_and_does_not_mutate(path):
    record = _load(path)
    before = copy.deepcopy(record)
    once = fix_record(record)
    assert record == before
    assert fix_record(once) == once


def test_repaired_records_pass_validation(tmp_path):
    shutil.copytree(FIXTURES / 'data', tmp_path / 'data')
    data_root = tmp_path / 'data'
    actions = core.plan_collection(data_root, 'hfopenllm_v2', fixer=fix_record)
    staging = tmp_path / 'staging'
    core.stage(actions, data_root, staging)
    core.apply_validation(actions, staging)
    assert [a.reason for a in actions if a.action == 'failed'] == []
    assert {a.action for a in actions} == {'rewrite'}

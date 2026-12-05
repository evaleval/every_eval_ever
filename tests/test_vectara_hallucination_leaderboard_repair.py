"""One-time repair of published Vectara leaderboard records, on real published records."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.adapters.vectara_hallucination_leaderboard.repair import (
    fix_record,
)
from every_eval_ever.tools.repair_normalization import core

FIXTURES = (
    Path(__file__).parent
    / 'fixtures'
    / 'repair'
    / 'vectara_hallucination_leaderboard'
)
COLLECTION = 'vectara-hallucination-leaderboard'
GPT5_HIGH = (
    f'data/{COLLECTION}/openai/gpt-5-high-2025-08-07/'
    '57a8c655-8b56-41ae-a6ac-2b9710f2d6e7.json'
)
QWEN = (
    f'data/{COLLECTION}/qwen/qwen3-8b/889f0ec5-10e1-4620-b654-ba478a116275.json'
)
GROK = f'data/{COLLECTION}/xai-org/grok-3/1caec9bd-ed04-4f2c-9e95-4a9a54d63916.json'
ALL = [GPT5_HIGH, QWEN, GROK]


def _load(path: str) -> dict:
    return json.loads((FIXTURES / path).read_text(encoding='utf-8'))


def test_effort_tier_moves_out_of_the_id_and_the_date_stays():
    original = _load(GPT5_HIGH)
    fixed = fix_record(original)
    info = fixed['model_info']
    assert info['id'] == 'openai/gpt-5-2025-08-07'
    assert info['additional_details']['reasoning_effort'] == 'high'
    assert info['additional_details']['raw_model_id'] == (
        'openai/gpt-5-high-2025-08-07'
    )
    assert fixed['evaluation_id'] == original['evaluation_id']


def test_qwen_takes_the_hf_namespace_casing_and_the_registry_org():
    info = fix_record(_load(QWEN))['model_info']
    assert info['id'] == 'Qwen/qwen3-8b'
    assert info['developer'] == 'alibaba'


def test_developer_is_the_registry_org_and_the_id_keeps_the_namespace():
    info = fix_record(_load(GROK))['model_info']
    assert (info['id'], info['developer']) == ('xai-org/grok-3', 'xai')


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
    actions = core.plan_collection(data_root, COLLECTION, fixer=fix_record)
    staging = tmp_path / 'staging'
    core.stage(actions, data_root, staging)
    core.apply_validation(actions, staging)
    assert [a.reason for a in actions if a.action == 'failed'] == []
    assert {a.action for a in actions} == {'rewrite'}

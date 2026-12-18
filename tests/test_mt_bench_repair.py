"""One-time repair of published MT-Bench records, on real published records."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.adapters.mt_bench.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'mt_bench'

GPT4_V030 = (
    'data/mt-bench/openai/gpt-4/1891635c-21cb-4f18-9d92-7335393caa1d.json'
)
GPT4_LEGACY = (
    'data/mt-bench/openai/gpt-4/f84bb882-f104-4c15-9db7-704e4a3fe743.json'
)
CHATGLM = [
    'data/mt-bench/thudm/chatglm-6b/a647feb1-da1e-4802-8d9f-74284d7b7886.json',
    'data/mt-bench/thudm/chatglm-6b/e5adfec7-525b-43c1-b630-83d73de703ce.json',
]
ALL = [GPT4_V030, GPT4_LEGACY, *CHATGLM]


def _load(path: str) -> dict:
    record = json.loads((FIXTURES / path).read_text(encoding='utf-8'))
    return core.upgrade_legacy(record)


def test_fixtures_are_one_current_and_one_legacy_copy():
    versions = sorted(
        json.loads((FIXTURES / p).read_text())['schema_version']
        for p in (GPT4_V030, GPT4_LEGACY)
    )
    assert versions == ['0.2.2', '0.3.0']


def test_the_id_prefix_is_the_publisher_and_developer_the_registry_org():
    info = fix_record(_load(CHATGLM[0]))['model_info']
    assert info['id'] == 'zai-org/chatglm-6b'
    assert info['developer'] == 'zai'
    assert info['additional_details']['raw_model_id'] == 'thudm/chatglm-6b'


def test_a_record_that_needs_nothing_is_unchanged():
    record = json.loads((FIXTURES / GPT4_V030).read_text())
    assert fix_record(record) == record


@pytest.mark.parametrize('path', ALL)
def test_the_repair_is_idempotent_and_does_not_mutate(path):
    record = _load(path)
    before = copy.deepcopy(record)
    once = fix_record(record)
    assert record == before
    assert fix_record(once) == once


def test_copies_stored_twice_converge_and_one_is_deleted(tmp_path):
    shutil.copytree(FIXTURES / 'data', tmp_path / 'data')
    data_root = tmp_path / 'data'
    actions = {
        a.old_path: a
        for a in core.plan_collection(data_root, 'mt-bench', fixer=fix_record)
    }
    assert actions[GPT4_V030].action == 'unchanged'
    assert actions[GPT4_LEGACY].action == 'delete'
    assert 'duplicate of' in actions[GPT4_LEGACY].reason
    assert sorted(actions[p].action for p in CHATGLM) == ['delete', 'rewrite']

    staging = tmp_path / 'staging'
    core.stage(list(actions.values()), data_root, staging)
    core.apply_validation(list(actions.values()), staging)
    assert [a.reason for a in actions.values() if a.action == 'failed'] == []

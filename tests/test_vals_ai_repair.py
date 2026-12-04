"""The one-time vals-ai repair, on trimmed records published by the old adapter."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.adapters.vals_ai.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'vals_ai'
COLLECTION = 'vals-ai'
BASE = FIXTURES / 'data' / COLLECTION

FIREWORKS = (
    'fireworks/deepseek-v3p2-thinking/09389bb8-ffbb-4f9d-a04c-ce8ce352f85c.json'
)
TOGETHER = 'together/llama-2-7b/1b95f38c-44d9-49cd-9230-ce4ef7ca6a2f.json'
LEGACY_LLAMA = 'meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo/b59fb4b8-68e7-446a-a9a1-1e02c1ba3fde.json'
WHISPER = 'groq/whisper-large-v3/37bbd471-8e37-40b9-8f34-b22a9687b2d1.json'
CLAUDE_CODE = 'anthropic/claude-opus-4-8-claude-code/102b7ec6-8a41-47e4-a1a1-44e350cfce3f.json'
GROK = 'xai/grok-3-mini-fast-high-reasoning/146ac260-9cc1-477e-bd2a-2c8a58a9b1a1.json'
LANGSTON = (
    'langston/nim_nvidia_llama-3.3-nemotron-super-49b-v1-42e84561-thinking/'
    '0e597428-eb7f-4662-a8cd-60eabe5ec324.json'
)
CLEAN = 'anthropic/claude-opus-4-8/11e4753b-c9a3-4d88-a320-86a23723a4f7.json'
MISTRAL = 'mistral/voxtral-mini-2602/041a847f-167c-4222-811e-e0e7a54936a5.json'
ALL = [
    FIREWORKS,
    TOGETHER,
    LEGACY_LLAMA,
    WHISPER,
    CLAUDE_CODE,
    GROK,
    LANGSTON,
    CLEAN,
    MISTRAL,
]


def _record(rel: str) -> dict:
    return core.upgrade_legacy(json.loads((BASE / rel).read_text('utf-8')))


def test_hosted_route_names_the_developer_and_keeps_the_host():
    info = fix_record(_record(FIREWORKS))['model_info']
    assert info['id'] == 'deepseek/deepseek-v3p2'
    assert info['developer'] == 'deepseek'
    assert info['inference_platform'] == 'Fireworks AI'
    details = info['additional_details']
    assert details['vals_model_id'] == 'fireworks/deepseek-v3p2-thinking'
    assert details['vals_route'] == 'fireworks'
    assert details['reasoning'] == 'true'
    assert details['raw_model_id'] == 'deepseek/deepseek-v3p2-thinking'


def test_host_own_namespace_is_not_the_developer():
    info = fix_record(_record(TOGETHER))['model_info']
    assert info['id'] == 'meta/llama-2-7b'
    assert info['developer'] == 'meta'
    assert info['inference_platform'] == 'Together AI'


def test_hf_namespace_stays_as_the_prefix_with_the_org_as_developer():
    info = fix_record(_record(LEGACY_LLAMA))['model_info']
    assert info['id'] == 'meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo'
    assert info['developer'] == 'meta'
    assert info['inference_platform'] == 'Together AI'


def test_registry_org_replaces_route_alias():
    info = fix_record(_record(MISTRAL))['model_info']
    assert info['id'] == 'mistralai/voxtral-mini-2602'
    assert info['developer'] == 'mistralai'


def test_whisper_on_a_host_is_attributed_to_openai():
    info = fix_record(_record(WHISPER))['model_info']
    assert info['developer'] == 'openai'
    assert info['inference_platform']


def test_unattributable_hosted_route_is_kept_and_flagged():
    record = _record(WHISPER)
    record['model_info']['additional_details']['vals_model_id'] = (
        'fireworks/ember-1'
    )
    with pytest.raises(core.LeaveInPlace):
        fix_record(record)


@pytest.mark.parametrize(
    'rel,model_id,key,value',
    [
        (CLAUDE_CODE, 'anthropic/claude-opus-4-8', 'harness', 'claude-code'),
        (GROK, 'xai/grok-3-mini-fast', 'reasoning_effort', 'high'),
        (
            LANGSTON,
            'nvidia/llama-3.3-nemotron-super-49b-v1-42e84561',
            'reasoning',
            'true',
        ),
    ],
)
def test_setting_tails_move_into_additional_details(rel, model_id, key, value):
    info = fix_record(_record(rel))['model_info']
    assert info['id'] == model_id
    assert info['additional_details'][key] == value


def test_nim_route_records_the_engine():
    info = fix_record(_record(LANGSTON))['model_info']
    assert info['inference_engine'] == {'name': 'NIM'}
    assert info['additional_details']['vals_route'] == 'together/langston/nim'


def test_a_clean_record_is_unchanged():
    record = _record(CLEAN)
    assert fix_record(record) == record


@pytest.mark.parametrize('rel', ALL)
def test_fix_is_idempotent_and_does_not_mutate(rel):
    record = _record(rel)
    before = json.dumps(record, sort_keys=True)
    once = fix_record(record)
    assert json.dumps(record, sort_keys=True) == before
    if once is not None:
        assert fix_record(once) == once
        assert once['evaluation_id'] == record['evaluation_id']


def test_fixed_records_pass_the_validator(tmp_path):
    shutil.copytree(FIXTURES / 'data', tmp_path / 'data')
    actions = core.plan_collection(tmp_path / 'data', COLLECTION, fix_record)
    staging = tmp_path / 'staging'
    core.stage(actions, tmp_path / 'data', staging)
    core.apply_validation(actions, staging)

    by_old = {
        a.old_path.removeprefix(f'data/{COLLECTION}/'): a for a in actions
    }
    assert not [a for a in actions if a.action == 'failed'], [
        (a.old_path, a.reason) for a in actions if a.action == 'failed'
    ]
    assert by_old[WHISPER].action == 'rewrite'
    assert by_old[CLEAN].action == 'unchanged'
    assert by_old[FIREWORKS].new_path.startswith(
        f'data/{COLLECTION}/deepseek/deepseek-v3p2/'
    )

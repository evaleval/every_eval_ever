"""The one-time llm-stats repair, on trimmed records published by the old adapter."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.adapters.llm_stats.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'llm_stats'
COLLECTION = 'llm-stats'
BASE = FIXTURES / 'data' / COLLECTION

PRO_MAX = (
    'deepseek/deepseek-v4-pro-max/0046605f-a1e8-47d1-bd66-1ff31e899e12.json'
)
QWEN = 'qwen/qwen3-235b-a22b-thinking-2507/2981832f-c618-4fc7-8a1b-0acc9b8ed0ed.json'
GROK = (
    'xai/grok-4.1-thinking-2025-11-17/843a49b8-0cd7-40cf-a427-d9963384e9f9.json'
)
OSS_HIGH = 'openai/gpt-oss-120b-high/957feea6-d44a-4649-acac-1944cd55d2be.json'
CLEAN = 'anthropic/claude-opus-4-8/c4216773-72a1-4b83-93bf-28df57d747b8.json'


def _record(rel: str) -> dict:
    return core.upgrade_legacy(json.loads((BASE / rel).read_text('utf-8')))


def _result(record: dict, name: str) -> dict | None:
    return next(
        (
            r
            for r in record['evaluation_results']
            if r['evaluation_name'] == name
        ),
        None,
    )


def test_effort_tier_stated_by_the_display_name_leaves_the_id():
    fixed = fix_record(_record(PRO_MAX))
    info = fixed['model_info']
    assert info['id'] == 'deepseek/deepseek-v4-pro'
    assert info['additional_details']['reasoning_effort'] == 'max'
    assert info['additional_details']['raw_model_id'] == 'deepseek-v4-pro-max'
    assert fixed['evaluation_id'] == _record(PRO_MAX)['evaluation_id']

    oss = fix_record(_record(OSS_HIGH))['model_info']
    assert oss['id'] == 'openai/gpt-oss-120b'
    assert oss['additional_details']['reasoning_effort'] == 'high'


def test_thinking_tails_are_not_peeled():
    fixed = fix_record(_record(GROK))
    assert fixed['model_info']['id'] == 'xai/grok-4.1-thinking-2025-11-17'
    assert 'reasoning_effort' not in fixed['model_info']['additional_details']


def test_codeforces_value_at_most_one_keeps_its_value_without_a_scale():
    fixed = fix_record(_record(PRO_MAX))
    config = _result(fixed, 'llm_stats.codeforces')['metric_config']
    assert config.get('max_score') is None
    assert config['additional_details']['bounds_status'] == 'unknown'
    assert config.get('metric_unit') != 'elo'


def test_developer_and_prefix_follow_the_registry_org():
    fixed = fix_record(_record(QWEN))
    assert fixed['model_info']['developer'] == 'alibaba'
    assert fixed['model_info']['id'] == 'alibaba/qwen3-235b-a22b-thinking-2507'


def test_cfeval_is_an_unbounded_elo_rating():
    config = _result(fix_record(_record(QWEN)), 'llm_stats.cfeval')[
        'metric_config'
    ]
    assert config['min_score'] == '-Infinity'
    assert config['max_score'] == 'Infinity'
    assert config['metric_unit'] == 'elo'
    assert config['additional_details']['bound_strategy'] == 'elo_unbounded'


def test_observed_value_cap_becomes_unknown_bounds():
    config = _result(fix_record(_record(GROK)), 'llm_stats.lmarena-text')[
        'metric_config'
    ]
    for key in ('score_type', 'min_score', 'max_score', 'metric_unit'):
        assert key not in config
    assert config['additional_details']['bounds_status'] == 'unknown'
    assert config['additional_details']['bound_strategy'] == 'undocumented'


def test_a_clean_record_is_unchanged():
    record = _record(CLEAN)
    assert fix_record(record) == record


@pytest.mark.parametrize('rel', [PRO_MAX, QWEN, GROK, OSS_HIGH, CLEAN])
def test_fix_is_idempotent_and_does_not_mutate(rel):
    record = _record(rel)
    before = json.dumps(record, sort_keys=True)
    once = fix_record(record)
    assert json.dumps(record, sort_keys=True) == before
    assert fix_record(once) == once


def test_a_record_left_without_results_is_removed():
    record = _record(PRO_MAX)
    codeforces = _result(record, 'llm_stats.codeforces')
    codeforces['score_details']['score'] = None
    record['evaluation_results'] = [codeforces]
    assert fix_record(record) is None


def test_fixed_records_pass_the_validator(tmp_path):
    shutil.copytree(FIXTURES / 'data', tmp_path / 'data')
    actions = core.plan_collection(tmp_path / 'data', COLLECTION, fix_record)
    staging = tmp_path / 'staging'
    core.stage(actions, tmp_path / 'data', staging)
    core.apply_validation(actions, staging)

    by_old = {
        a.old_path.removeprefix(f'data/{COLLECTION}/'): a for a in actions
    }
    assert {a.action for a in actions} == {'rewrite', 'unchanged'}, [
        (a.old_path, a.reason) for a in actions if a.action == 'failed'
    ]
    assert by_old[CLEAN].action == 'unchanged'
    assert by_old[QWEN].new_path.startswith(
        f'data/{COLLECTION}/alibaba/qwen3-235b-a22b-thinking-2507/'
    )
    assert by_old[PRO_MAX].new_path.startswith(
        f'data/{COLLECTION}/deepseek/deepseek-v4-pro/'
    )

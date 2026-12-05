"""The one-time repair of published hle records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.hle import adapter
from every_eval_ever.adapters.hle.repair import fix_record
from every_eval_ever.helpers.io import datastore_path_components
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'hle'
COLLECTION = 'hle'


def _records() -> dict[str, dict]:
    return {
        path.stem: core.upgrade_legacy(json.loads(path.read_text('utf-8')))
        for path in sorted(FIXTURES.glob('*.json'))
    }


def _by_id(model_id: str, schema: str = '0.3.0') -> dict:
    return next(
        r
        for r in _records().values()
        if r['model_info']['id'] == model_id
        and r['eval_library']['name'] == 'Scale SEAL HLE leaderboard'
        and (r['source_metadata']['additional_details'].get('cron_adapter'))
        == ('hle' if schema == '0.3.0' else None)
    )


def _temperatures(record: dict) -> list:
    return [
        ((r.get('generation_config') or {}).get('generation_args') or {}).get(
            'temperature'
        )
        for r in record['evaluation_results']
    ]


def test_thinking_effort_leaves_the_id():
    record = _by_id('anthropic/claude-opus-4-6-thinking-max')
    fixed = fix_record(record)
    info = fixed['model_info']
    assert info['id'] == 'anthropic/claude-opus-4-6'
    details = info['additional_details']
    assert details['reasoning'] == 'true'
    assert details['reasoning_effort'] == 'max'
    assert details['raw_model_id'] == 'anthropic/claude-opus-4-6-thinking-max'
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_effort_before_a_display_month():
    fixed = fix_record(_by_id('openai/o3-high-april-2025'))
    info = fixed['model_info']
    assert info['id'] == 'openai/o3-april-2025'
    assert info['name'] == 'o3 (April 2025)'
    assert info['additional_details']['reasoning_effort'] == 'high'


def test_zai_is_the_registry_org_and_default_temperature_is_dropped():
    record = _by_id('zhipu-ai/glm-4p5-air')
    assert _temperatures(record) == [0.0, 0.0]
    fixed = fix_record(record)
    assert fixed['model_info']['id'] == 'zai/glm-4p5-air'
    assert fixed['model_info']['developer'] == 'zai'
    # "temp = null (default temp)": no temperature is stated
    assert all(
        'generation_config' not in r for r in fixed['evaluation_results']
    )


def test_a_stated_temperature_replaces_the_hard_coded_one():
    fixed = fix_record(_by_id('google/gemini-2.5-pro-experimental-march-2025'))
    for result in fixed['evaluation_results']:
        assert result['generation_config']['generation_args'] == {
            'temperature': 1.0,
            'top_p': 0.95,
        }


def test_evaluation_name_is_the_benchmark():
    fixed = fix_record(_by_id('openai/o3-high-april-2025'))
    assert {r['evaluation_name'] for r in fixed['evaluation_results']} == {
        'hle'
    }
    assert {
        r['metric_config']['metric_id'] for r in fixed['evaluation_results']
    } == {'hle.accuracy', 'hle.calibration_error'}
    prompt = fixed['evaluation_results'][0]['metric_config']['llm_scoring'][
        'input_prompt'
    ]
    assert prompt == adapter.JUDGE_PROMPT_DESCRIPTION


def test_repair_matches_what_the_adapter_now_writes():
    record = _by_id('anthropic/claude-opus-4-6-thinking-max')
    fixed = fix_record(record)
    details = record['model_info']['additional_details']
    row = {
        'model': details['raw_model_display_name'],
        'company': details['leaderboard_company'],
        'rank': int(details['rank']),
        'score': fixed['evaluation_results'][0]['score_details']['score'],
        'contaminationMessage': details.get('contamination_message'),
    }
    [(log, _, _)] = adapter.make_logs([row], retrieved_timestamp='1.0')
    emitted = log.model_dump(mode='json', exclude_none=True)
    assert emitted['model_info']['id'] == fixed['model_info']['id']
    for key in ('reasoning', 'reasoning_effort', 'raw_model_id'):
        assert (
            emitted['model_info']['additional_details'][key]
            == fixed['model_info']['additional_details'][key]
        )
    assert emitted['evaluation_results'][0].get('generation_config') == (
        fixed['evaluation_results'][0].get('generation_config')
    )


def test_records_from_other_sources_are_unchanged():
    other = next(
        r
        for r in _records().values()
        if r['eval_library']['name'] != 'Scale SEAL HLE leaderboard'
    )
    assert fix_record(other) == other


@pytest.mark.parametrize(
    'uuid', sorted(p.stem for p in FIXTURES.glob('*.json'))
)
def test_fix_is_idempotent_and_does_not_mutate(uuid):
    record = _records()[uuid]
    before = json.dumps(record, sort_keys=True)
    once = fix_record(record)
    assert json.dumps(record, sort_keys=True) == before
    assert fix_record(once) == once


def test_fixed_records_pass_the_validator(tmp_path):
    data_root = tmp_path / 'data'
    for uuid, record in _records().items():
        info = record['model_info']
        _, dev, model = datastore_path_components(
            COLLECTION, info['id'], info.get('developer')
        )
        target = data_root / COLLECTION / dev / model / f'{uuid}.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record), encoding='utf-8')
    actions = core.plan_collection(data_root, COLLECTION, fixer=fix_record)
    core.stage(actions, data_root, tmp_path / 'staging')
    core.apply_validation(actions, tmp_path / 'staging')
    assert 'failed' not in {a.action for a in actions}, [
        a.reason for a in actions
    ]
    assert sorted(a.action for a in actions) == ['rewrite'] * 5 + ['unchanged']

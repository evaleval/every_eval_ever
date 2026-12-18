"""The one-time repair of published OpenEval records (real, trimmed)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from every_eval_ever.adapters.openeval.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'openeval'
COLLECTION = 'openeval'
REWRITTEN = [
    'palmyra',
    'thinking_budget',
    'display_name',
    'r1_distill',
    'observed_bounds',
]


def _load(name: str) -> dict:
    record = json.loads((FIXTURES / f'{name}.json').read_text(encoding='utf-8'))
    return core.upgrade_legacy(record)


def _fixed(name: str) -> dict | None:
    return fix_record(_load(name))


@pytest.mark.parametrize(
    'name,model_id,developer',
    [
        ('palmyra', 'Writer/palmyra-x-004', 'writer'),
        ('r1_distill', 'deepseek-ai/deepseek-r1-distill-qwen-7b', 'deepseek'),
        ('display_name', 'anthropic/claude-haiku-4.5', 'anthropic'),
        (
            'observed_bounds',
            'togethercomputer/redpajama-incite-chat-3b-v1',
            'togethercomputer',
        ),
    ],
)
def test_identity_is_corrected(name, model_id, developer):
    original = _load(name)
    fixed = fix_record(original)
    assert fixed['model_info']['id'] == model_id
    assert fixed['model_info']['developer'] == developer
    assert (
        fixed['model_info']['additional_details']['raw_model_id']
        == (original['model_info']['id'])
    )
    assert fixed['evaluation_id'] == original['evaluation_id']


def test_a_thinking_budget_moves_out_of_the_id():
    fixed = _fixed('thinking_budget')
    details = fixed['model_info']['additional_details']
    assert fixed['model_info']['id'] == 'anthropic/claude-opus-4-20250514'
    assert details['thinking_budget'] == '10k'
    assert details['reasoning'] == 'true'


def test_the_stale_unknown_record_is_removed():
    assert _fixed('unknown_developer') is None


def test_bounds_come_from_the_metric_not_the_observed_values():
    original = _load('observed_bounds')
    fixed = fix_record(original)
    for before, after in zip(
        original['evaluation_results'], fixed['evaluation_results']
    ):
        config = after['metric_config']
        details = config['additional_details']
        if before['metric_config']['additional_details'].get(
            'bounds_source'
        ) == ('observed_values'):
            assert 'min_score' not in config and 'max_score' not in config
            assert details['bounds_status'] == 'unknown'
            assert details['polarity'] == 'unknown'
        assert details.get('bounds_source') != 'observed_values'


def test_a_binary_metric_stays_a_proportion():
    fixed = _fixed('palmyra')
    for result in fixed['evaluation_results']:
        config = result['metric_config']
        if config['additional_details']['score_values_are_binary'] == 'true':
            assert (config['min_score'], config['max_score']) == (0.0, 1.0)
            assert config['additional_details']['bounds_source'] in (
                'binary_values',
                'metric_definition',
            )


@pytest.mark.parametrize('name', REWRITTEN)
def test_the_fix_is_idempotent_and_does_not_mutate(name):
    original = _load(name)
    snapshot = json.loads(json.dumps(original))
    once = fix_record(original)
    assert original == snapshot
    assert fix_record(once) == once


def test_fixed_records_pass_validation(tmp_path):
    for name in REWRITTEN + ['unknown_developer']:
        record = _load(name)
        target = (
            tmp_path
            / 'data'
            / COLLECTION
            / record['model_info']['id']
            / f'{uuid.uuid4()}.json'
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record), encoding='utf-8')
    data_root = tmp_path / 'data'
    actions = core.plan_collection(data_root, COLLECTION, fixer=fix_record)
    staging = tmp_path / 'staging'
    core.stage(actions, data_root, staging)
    core.apply_validation(actions, staging)
    by_action = {}
    for action in actions:
        by_action.setdefault(action.action, []).append(action)
    assert not by_action.get('failed'), [a.reason for a in by_action['failed']]
    assert len(by_action['rewrite']) == len(REWRITTEN)
    assert len(by_action['delete']) == 1

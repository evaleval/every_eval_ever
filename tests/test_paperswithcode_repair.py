"""The one-time repair of published Papers with Code records (real, trimmed)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from every_eval_ever.adapters.paperswithcode.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'paperswithcode'
COLLECTION = 'paperswithcode'


def _load(name: str) -> dict:
    record = json.loads((FIXTURES / f'{name}.json').read_text(encoding='utf-8'))
    return core.upgrade_legacy(record)


def _fixed(name: str) -> dict | None:
    return fix_record(_load(name))


def test_a_bogus_slash_split_becomes_the_model_and_its_tool_setting():
    fixed = _fixed('bogus_split_tools')
    info = fixed['model_info']
    assert info['id'] == 'anthropic/claude-opus-4.7'
    assert info['developer'] == 'anthropic'
    assert info['additional_details']['tools'] == 'enabled'
    assert info['additional_details']['raw_model_id'] == (
        'claude-opus-4.7-w/claude-opus-4.7-w-tools'
    )


def test_an_effort_tier_moves_out_of_the_id():
    original = _load('effort_in_id')
    fixed = fix_record(original)
    info = fixed['model_info']
    assert info['id'] == 'anthropic/claude-opus-4.8'
    assert info['additional_details']['reasoning_effort'] == 'max'
    assert fixed['evaluation_id'] == original['evaluation_id']


def test_an_unresolved_metric_loses_its_observed_bounds():
    fixed = _fixed('effort_in_id')
    unresolved = [
        r['metric_config']
        for r in fixed['evaluation_results']
        if r['metric_config']['additional_details'].get('bound_source')
        == 'unresolved'
    ]
    assert unresolved
    for config in unresolved:
        assert 'min_score' not in config and 'max_score' not in config
        assert 'score_type' not in config
        assert config['additional_details']['bounds_status'] == 'unknown'
    resolved = [
        r['metric_config']
        for r in fixed['evaluation_results']
        if r['metric_config']['additional_details'].get('bound_source')
        == 'registry'
    ]
    assert all('max_score' in config for config in resolved)


def test_an_invented_org_is_removed():
    assert _fixed('method_finetune') is None


def test_an_unattributable_row_under_a_real_org_is_kept_and_flagged():
    from every_eval_ever.tools.repair_normalization.core import LeaveInPlace

    with pytest.raises(LeaveInPlace):
        _fixed('ada_misattribution')


def test_an_hf_alias_namespace_keeps_its_id_and_gets_the_canonical_developer():
    original = _load('alias_org_hf')
    fixed = fix_record(original)
    assert fixed['model_info']['id'] == original['model_info']['id']
    assert fixed['model_info']['developer'] == 'cohere'


def test_a_bare_name_takes_the_publishing_namespace():
    fixed = _fixed('lowercase_namespace')
    assert fixed['model_info']['id'] == 'Qwen/qwen3-8b'
    assert fixed['model_info']['developer'] == 'alibaba'


@pytest.mark.parametrize(
    'name',
    [
        'bogus_split_tools',
        'effort_in_id',
        'alias_org_hf',
        'lowercase_namespace',
    ],
)
def test_the_fix_is_idempotent_and_does_not_mutate(name):
    original = _load(name)
    snapshot = json.loads(json.dumps(original))
    once = fix_record(original)
    assert original == snapshot
    assert fix_record(once) == once


def test_fixed_records_pass_validation(tmp_path):
    names = [
        'bogus_split_tools',
        'effort_in_id',
        'alias_org_hf',
        'lowercase_namespace',
    ]
    for name in names + ['method_finetune']:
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
    assert len(by_action['rewrite']) == len(names)
    assert len(by_action['delete']) == 1

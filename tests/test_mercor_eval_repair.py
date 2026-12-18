"""The one-time repair of published Mercor (APEX) records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.mercor_eval.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'mercor_eval' / 'data'


def _records() -> dict[str, dict]:
    return {
        '/'.join(path.parts[-4:-1]): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted(DATA.glob('*/*/*/*.json'))
    }


@pytest.mark.parametrize(
    'folder, model_id, developer',
    [
        (
            'apex-agents/moonshot/kimi-k2-thinking',
            'moonshotai/Kimi-K2-Thinking',
            'moonshotai',
        ),
        ('apex-agents/zhipu/glm-4.6', 'zai-org/GLM-4.6', 'zai'),
        ('apex-v1/openai/gpt-5', 'openai/gpt-5', 'openai'),
        (
            'apex-agents/applied-compute/applied-compute-small',
            'applied-compute/applied-compute-small',
            'applied-compute',
        ),
    ],
)
def test_ids_have_no_spaces_and_developers_are_canonical(
    folder, model_id, developer
):
    record = _records()[folder]
    fixed = fix_record(record)
    info = fixed['model_info']
    assert info['id'] == model_id
    assert info['developer'] == developer
    assert (
        info['additional_details']['raw_model_id'] == record['model_info']['id']
    )
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_a_provider_only_attribution_says_so():
    fixed = fix_record(
        _records()['apex-agents/applied-compute/applied-compute-small']
    )
    details = fixed['model_info']['additional_details']
    assert details['developer_source'] == 'inference_provider'


def test_offset_intervals_become_absolute_bounds():
    fixed = fix_record(_records()['apex-agents/moonshot/kimi-k2-thinking'])
    pass_at_1 = fixed['evaluation_results'][0]
    interval = pass_at_1['score_details']['uncertainty']['confidence_interval']
    assert pass_at_1['score_details']['score'] == 0.04
    # Published as [-0.011, +0.012] around the score.
    assert (interval['lower'], interval['upper']) == (0.029, 0.052)


def test_mean_score_is_qualified_and_names_resolve():
    fixed = fix_record(_records()['apex-agents/moonshot/kimi-k2-thinking'])
    ids = {r['metric_config']['metric_id'] for r in fixed['evaluation_results']}
    names = {r['evaluation_name'] for r in fixed['evaluation_results']}
    assert 'mean_score' not in ids
    assert 'apex-agents.mean_score' in ids
    assert {'apex-agents', 'apex-agents-investment-banking'} <= names


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records().values():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        assert fix_record(once) == once


@pytest.mark.parametrize('collection', ['apex-agents', 'apex-v1'])
def test_the_fixed_records_validate(tmp_path, collection):
    actions = core.plan_collection(DATA, collection)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    assert actions
    assert not [a for a in actions if a.action == 'failed'], [
        a.summary() for a in actions if a.action == 'failed'
    ]

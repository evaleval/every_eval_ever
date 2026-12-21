"""One-time repair of published HELM leaderboard records, on real published records."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.adapters.helm.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'helm'

PALMYRA = (
    'data/helm_classic/google/Palmyra-X-43B/'
    'dcfa7ae8-037e-4a47-9ca2-6d289f6e1d92.json'
)
ANTHROPIC_LM = (
    'data/helm_classic/Anthropic-LM-v4-s3-52B/Anthropic-LM-v4-s3-52B/'
    'f1d899ee-4da4-4c42-8c3b-261c3a122ebf.json'
)
LUMINOUS = (
    'data/helm_classic/aleph-alpha/Luminous-Base-13B/'
    '24817e44-62f9-46d0-85bc-71e81f2d1807.json'
)
GPT_J = 'data/helm_classic/openai/GPT-J-6B/e54fa815-7873-460d-a898-4ee5711d6ac1.json'
THINKING = (
    'data/helm_capabilities/anthropic/claude-opus-4-20250514-thinking-10k/'
    'd8aaeb93-2f1e-4fb9-acd2-667f0d0e613b.json'
)
INSTRUCT = (
    'data/helm_instruct/anthropic/claude-v1.3/'
    '3213db34-21cf-434e-8ee3-5c2b3d8d4961.json'
)
ALL = [PALMYRA, ANTHROPIC_LM, LUMINOUS, GPT_J, THINKING, INSTRUCT]


def _load(path: str) -> dict:
    record = json.loads((FIXTURES / path).read_text(encoding='utf-8'))
    return core.upgrade_legacy(record)


def test_misattributed_display_names_move_to_their_family_org():
    palmyra = fix_record(_load(PALMYRA))['model_info']
    assert (palmyra['id'], palmyra['developer']) == (
        'writer/Palmyra-X-43B',
        'writer',
    )
    assert palmyra['additional_details']['raw_model_id'] == (
        'google/Palmyra-X-43B'
    )
    gpt_j = fix_record(_load(GPT_J))['model_info']
    assert (gpt_j['id'], gpt_j['developer']) == (
        'eleutherai/GPT-J-6B',
        'eleutherai',
    )


def test_a_flat_unknown_id_is_filed_under_the_org_its_name_states():
    fixed = fix_record(_load(ANTHROPIC_LM))
    info = fixed['model_info']
    assert (info['id'], info['developer']) == (
        'anthropic/Anthropic-LM-v4-s3-52B',
        'anthropic',
    )
    assert fixed['evaluation_id'] == _load(ANTHROPIC_LM)['evaluation_id']


def test_display_name_ids_use_the_registry_org_as_prefix():
    info = fix_record(_load(LUMINOUS))['model_info']
    assert (info['id'], info['developer']) == (
        'AlephAlpha/Luminous-Base-13B',
        'AlephAlpha',
    )


def test_missing_cells_published_as_minus_one_are_dropped():
    original = _load(PALMYRA)
    assert any(
        r['score_details']['score'] == -1.0
        for r in original['evaluation_results']
    )
    fixed = fix_record(original)
    scores = [r['score_details']['score'] for r in fixed['evaluation_results']]
    assert -1.0 not in scores
    assert len(scores) == 3


def test_thinking_budget_moves_out_of_the_id():
    info = fix_record(_load(THINKING))['model_info']
    assert info['id'] == 'anthropic/claude-opus-4-20250514'
    assert info['additional_details']['thinking_budget'] == '10k'
    assert info['additional_details']['reasoning'] == 'true'
    assert info['additional_details']['raw_model_id'] == (
        'anthropic/claude-opus-4-20250514-thinking-10k'
    )


def test_every_result_gets_a_metric_id_and_its_metric_scale():
    results = fix_record(_load(INSTRUCT))['evaluation_results']
    configs = {r['evaluation_name']: r['metric_config'] for r in results}
    assert configs['Mean win rate']['metric_id'] == 'helm.mean-win-rate'
    harmless = [
        c for c in configs.values() if c.get('metric_name') == 'Harmlessness'
    ]
    assert harmless
    for config in harmless:
        assert config['metric_id'] == 'helm.harmlessness'
        # A 1-5 rating, not the observed 0-5.
        assert (config['min_score'], config['max_score']) == (1.0, 5.0)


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
    actions = []
    for collection in ('helm_capabilities', 'helm_classic', 'helm_instruct'):
        actions += core.plan_collection(data_root, collection, fixer=fix_record)
    staging = tmp_path / 'staging'
    core.stage(actions, data_root, staging)
    core.apply_validation(actions, staging)
    assert [a.reason for a in actions if a.action == 'failed'] == []
    assert {a.action for a in actions} == {'rewrite'}

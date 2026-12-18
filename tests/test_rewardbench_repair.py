"""One-time repair of published RewardBench records, on real published records."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.adapters.rewardbench.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'rewardbench'

COHERE_MARCH = (
    'data/reward-bench/unknown/Cohere March 2024/'
    '5bf73fba-520f-4a2f-9296-8240847eb8ec.json'
)
GEMINI = (
    'data/reward-bench/unknown/gemini-1.5-flash-8b/'
    'ef987556-7277-48d8-ac07-532586773a3a.json'
)
AI2 = (
    'data/reward-bench/ai2/tulu-2-7b-rm-v0/'
    '5f43832f-14fa-49e1-a851-949163aec826.json'
)
TRUNCATED = (
    'data/reward-bench/ai2/tulu-2-7b-rm-v0-nectar-binarized-3.8m-check.../'
    '0ba5ce6c-f311-4b02-a67a-d49539119a8e.json'
)
PRIOR_ZERO = (
    'data/reward-bench/allenai/Llama-3.1-8B-Base-RM-RB2/'
    'e2986d78-100d-417a-9f38-9a570a335d95.json'
)
TIES = (
    'data/reward-bench/PKU-Alignment/beaver-7b-v1.0-cost/'
    'f0827b15-20d0-4986-b5a0-bb4bc9be768e.json'
)
ANTHROPIC = (
    'data/reward-bench/Anthropic/claude-3-opus-20240229/'
    'aeeca919-71a1-42a0-a6d0-6779d77750e6.json'
)
REPAIRABLE = [GEMINI, AI2, PRIOR_ZERO, TIES, ANTHROPIC]


def _load(path: str) -> dict:
    record = json.loads((FIXTURES / path).read_text(encoding='utf-8'))
    return core.upgrade_legacy(record)


def _results(record: dict) -> dict:
    return {r['evaluation_name']: r for r in record['evaluation_results']}


def test_a_display_name_that_is_not_a_model_id_is_deleted():
    assert fix_record(_load(COHERE_MARCH)) is None


def test_an_unknown_bare_name_the_patterns_attribute_is_refiled():
    info = fix_record(_load(GEMINI))['model_info']
    assert (info['id'], info['developer']) == (
        'google/gemini-1.5-flash-8b',
        'google',
    )


def test_ai2_result_file_ids_lose_the_extension_and_take_the_org():
    info = fix_record(_load(AI2))['model_info']
    assert (info['id'], info['developer']) == (
        'allenai/tulu-2-7b-rm-v0',
        'allenai',
    )
    assert info['additional_details']['raw_model_id'] == (
        'ai2/tulu-2-7b-rm-v0.json'
    )


def test_anthropic_prefix_is_lowercased():
    info = fix_record(_load(ANTHROPIC))['model_info']
    assert (info['id'], info['developer']) == (
        'anthropic/claude-3-opus-20240229',
        'anthropic',
    )


def test_a_truncated_id_is_unrepairable():
    with pytest.raises(core.Unrepairable, match='truncated'):
        fix_record(_load(TRUNCATED))


def test_prior_sets_zero_is_dropped_and_metric_ids_are_qualified():
    results = _results(fix_record(_load(PRIOR_ZERO)))
    assert 'Prior Sets (0.5 weight)' not in results
    assert results['RewardBench']['metric_config']['metric_id'] == (
        'rewardbench.score'
    )
    assert results['Chat']['metric_config']['metric_id'] == 'accuracy'


def test_rewardbench_2_ties_has_no_stated_range():
    results = _results(fix_record(_load(TIES)))
    ties = results['Ties']
    assert ties['score_details']['score'] == -0.01
    config = ties['metric_config']
    assert 'min_score' not in config and 'max_score' not in config
    assert config['additional_details']['bounds_status'] == 'unknown'
    assert config['metric_id'] == 'rewardbench-2.score'
    assert results['RewardBench']['metric_config']['metric_id'] == (
        'rewardbench-2.score'
    )
    assert results['Factuality']['metric_config']['metric_id'] == 'accuracy'


@pytest.mark.parametrize('path', REPAIRABLE)
def test_the_repair_is_idempotent_and_does_not_mutate(path):
    record = _load(path)
    before = copy.deepcopy(record)
    once = fix_record(record)
    assert record == before
    assert fix_record(once) == once


def test_repaired_records_pass_validation(tmp_path):
    shutil.copytree(FIXTURES / 'data', tmp_path / 'data')
    data_root = tmp_path / 'data'
    actions = {
        a.old_path: a
        for a in core.plan_collection(
            data_root, 'reward-bench', fixer=fix_record
        )
    }
    staging = tmp_path / 'staging'
    core.stage(list(actions.values()), data_root, staging)
    core.apply_validation(list(actions.values()), staging)
    failed = {p: a.reason for p, a in actions.items() if a.action == 'failed'}
    assert list(failed) == [TRUNCATED]
    assert actions[COHERE_MARCH].action == 'delete'
    assert all(actions[p].action == 'rewrite' for p in REPAIRABLE)

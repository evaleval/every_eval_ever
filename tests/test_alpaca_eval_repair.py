"""One-time repair of the published AlpacaEval records, on real published records."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.converters.alpaca_eval.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'alpaca_eval'

INFINITY = (
    'data/alpaca_eval_v2/01-ai/Infinity-Instruct-3M-0625-Yi-1.5-9B/'
    '03ddae28-22d8-46df-b00b-a5394de976c2.json'
)
UNKNOWN = (
    'data/alpaca_eval_v1/unknown/airoboros-33b/'
    'f2f59dcc-c4fb-4a48-a1ae-19833cd30140.json'
)
UNKNOWN_NAMED = (
    'data/alpaca_eval_v1/unknown/nous-hermes-13b/'
    'ff8bfe57-d87b-4e50-9fa2-4e38bed2c985.json'
)
SUBSTRING = (
    'data/alpaca_eval_v2/meta-llama/openbuddy-llama2-70b-v10.1/'
    '4647d022-3811-4406-9794-42e2bc258cfe.json'
)
QWEN = (
    'data/alpaca_eval_v2/Qwen/Qwen1.5-72B-Chat/'
    'a98908c7-3a87-4285-8059-f3491dafbdde.json'
)
LLAMA = (
    'data/alpaca_eval_v2/meta-llama/Meta-Llama-3-8B-Instruct/'
    '44538a63-e89b-4141-93c2-df05096e51a5.json'
)


def _load(path: str) -> dict:
    record = json.loads((FIXTURES / path).read_text(encoding='utf-8'))
    return core.upgrade_legacy(record)


def _results(record: dict) -> dict:
    return {
        r['metric_config']['metric_name']: r
        for r in record['evaluation_results']
    }


def test_a_finetune_filed_under_its_base_lab_moves_to_its_author():
    fixed = fix_record(_load(INFINITY))
    info = fixed['model_info']

    assert info['id'] == 'BAAI/Infinity-Instruct-3M-0625-Yi-1.5-9B'
    assert info['developer'] == 'BAAI'
    assert info['additional_details']['raw_model_id'] == (
        '01-ai/Infinity-Instruct-3M-0625-Yi-1.5-9B'
    )
    assert info['additional_details']['identity_source'] == 'name_pattern'
    assert fixed['evaluation_id'] == _load(INFINITY)['evaluation_id']


def test_the_developer_is_the_registry_org_and_the_id_keeps_the_hf_namespace():
    info = fix_record(_load(QWEN))['model_info']

    assert info['id'] == 'Qwen/Qwen1.5-72B-Chat'
    assert info['developer'] == 'alibaba'
    assert info['additional_details']['raw_developer'] == 'Qwen'


def test_win_rates_move_to_the_registry_scale_exactly():
    results = _results(fix_record(_load(QWEN)))
    win = results['win_rate']

    assert win['score_details']['score'] == 0.264983
    assert win['score_details']['uncertainty']['standard_error'] == {
        'value': 0.013042,
        'method': 'analytic',
    }
    assert win['metric_config']['metric_id'] == 'win-rate'
    assert win['metric_config']['metric_unit'] == 'proportion'
    assert (
        win['metric_config']['min_score'],
        win['metric_config']['max_score'],
    ) == (
        0.0,
        1.0,
    )
    assert (
        results['length_controlled_win_rate']['score_details']['score']
        == 0.365718
    )
    assert results['discrete_win_rate']['metric_config']['metric_id'] == (
        'discrete-win-rate'
    )
    assert {r['evaluation_name'] for r in results.values()} == {
        'alpacaeval-2-0'
    }


def test_average_length_is_uncapped_characters():
    length = _results(fix_record(_load(QWEN)))['avg_length']

    assert length['score_details']['score'] == 1549.0
    assert length['metric_config']['max_score'] == 'Infinity'
    assert length['metric_config']['metric_unit'] == 'characters'
    assert length['metric_config']['metric_id'] == 'alpaca_eval.avg_length'


def test_an_unattributable_unknown_record_is_deleted():
    assert fix_record(_load(UNKNOWN)) is None


def test_an_unknown_record_the_name_pattern_places_is_reattributed():
    info = fix_record(_load(UNKNOWN_NAMED))['model_info']

    assert info['id'] == 'NousResearch/nous-hermes-13b'
    assert info['developer'] == 'nous-research'


def test_a_prefix_matched_inside_the_slug_is_unrepairable():
    with pytest.raises(core.Unrepairable, match='upstream config'):
        fix_record(_load(SUBSTRING))


def test_best_of_n_is_peeled_into_the_generation_config():
    record = _load(LLAMA)
    record['model_info']['name'] = 'Meta-Llama-3-8B-Instruct-best-of-16'
    record['model_info']['id'] = (
        'meta-llama/Meta-Llama-3-8B-Instruct-best-of-16'
    )
    fixed = fix_record(record)

    assert fixed['model_info']['id'] == 'meta-llama/Meta-Llama-3-8B-Instruct'
    assert fixed['model_info']['name'] == 'Meta-Llama-3-8B-Instruct-best-of-16'
    for result in fixed['evaluation_results']:
        assert result['generation_config']['additional_details'] == {
            'best_of': '16'
        }


@pytest.mark.parametrize('path', [INFINITY, QWEN, LLAMA, UNKNOWN_NAMED])
def test_the_repair_is_idempotent_and_does_not_mutate(path):
    record = _load(path)
    before = copy.deepcopy(record)
    fixed = fix_record(record)

    assert record == before
    assert fix_record(fixed) == fixed


def test_repaired_records_pass_validation(tmp_path):
    shutil.copytree(FIXTURES / 'data', tmp_path / 'data')
    data_root = tmp_path / 'data'
    actions = []
    for collection in ('alpaca_eval_v1', 'alpaca_eval_v2'):
        actions += core.plan_collection(data_root, collection, fixer=fix_record)
    staging = tmp_path / 'staging'
    core.stage(actions, data_root, staging)
    core.apply_validation(actions, staging)

    outcome = {a.old_path: a.action for a in actions}
    assert outcome == {
        INFINITY: 'rewrite',
        QWEN: 'rewrite',
        LLAMA: 'rewrite',
        UNKNOWN_NAMED: 'rewrite',
        UNKNOWN: 'delete',
        SUBSTRING: 'failed',
    }
    new_paths = {a.old_path: a.new_path for a in actions if a.new_path}
    assert new_paths[INFINITY].startswith(
        'data/alpaca_eval_v2/BAAI/Infinity-Instruct-3M-0625-Yi-1.5-9B/'
    )

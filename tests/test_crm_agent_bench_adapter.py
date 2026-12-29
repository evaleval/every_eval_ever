"""Offline tests for the CRM-Agent-Bench leaderboard adapter.

The fixture is the site's ``data/results.json`` cut to four of its sixteen
rows (with ``systems`` lowered to match): a hosted model whose three rounds all
differ, one whose round 3 has a task without a verdict, a self-hosted model
without a cost, and one the registry only matches loosely.
"""

import json
import math
from pathlib import Path

import pytest

from every_eval_ever.adapters.crm_agent_bench import adapter
from every_eval_ever.helpers import SourceRecordsError
from every_eval_ever.validate import validate_file

FIXTURE = Path(__file__).parent / 'data' / 'crm_agent_bench' / 'results.json'
COMMIT = '0123456789abcdef0123456789abcdef01234567'
TERRA, OPUS, INKLING, NEMOTRON = range(4)


@pytest.fixture
def board() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def _convert(board, tmp_path):
    output_dir = tmp_path / 'data' / adapter.COLLECTION
    return adapter.convert_board(board, output_dir, COMMIT, '1234567890.0')


def _logs(board, tmp_path):
    result = _convert(board, tmp_path)
    assert not result.failures
    return [output.eval_log for output in result.records]


def _results(log):
    return {
        r.evaluation_result_id.split('#')[1]: r for r in log.evaluation_results
    }


def _scores(log):
    return {key: r.score_details.score for key, r in _results(log).items()}


def test_rows_convert_and_validate(board, tmp_path):
    paths = adapter.save_evaluation_logs(_convert(board, tmp_path).records)

    assert len(paths) == 4
    for path in paths:
        report = validate_file(path)
        assert report.valid, report.errors


def test_scores_are_the_published_numbers(board, tmp_path):
    log = _logs(board, tmp_path)[TERRA]

    assert log.evaluation_id == (
        f'crm-agent-bench/gpt-5.6-terra/2026-10-20@{COMMIT[:12]}'
    )
    assert _scores(log) == {
        'round_1': 0.8162162162162162,
        'round_2': 0.8054054054054054,
        'round_3': 0.8324324324324325,
        'three_round_mean': 0.818018018018018,
        'all_three_rounds': 0.7243243243243244,
        'three_round_mean.retail': 0.8666666666666667,
        'three_round_mean.customer_support': 0.608,
        'three_round_mean.field_service': 0.9565217391304348,
        'three_round_mean.itsm': 0.9343434343434344,
        'three_round_mean.payments': 0.9452054794520548,
        'three_round_mean.travel': 0.7670250896057348,
        'three_round_mean.onboarding': 0.8699186991869918,
        'three_round_mean.sales': 0.9444444444444444,
        'three_round_mean.marketing': 0.9047619047619048,
        'round_1.costUsd': 51.59,
        'round_1.latencySeconds': 26.6223,
        'round_1.tokens': 41896.92,
        'round_1.toolCalls': 5.0991,
    }


def test_only_round_1_is_labelled_official(board, tmp_path):
    results = _results(_logs(board, tmp_path)[TERRA])

    assert {
        key: r.score_details.details.get('round_status')
        for key, r in results.items()
        if '(official' in (r.metric_config.evaluation_description or '')
    } == {'round_1': 'official leaderboard run'}
    mean = results['three_round_mean'].metric_config.evaluation_description
    assert 'not the official figure' in mean
    names = {
        (r.evaluation_name, r.metric_config.metric_id) for r in results.values()
    }
    assert len(names) == len(results)


def test_only_the_mean_has_uncertainty_and_it_counts_rounds(board, tmp_path):
    results = _results(_logs(board, tmp_path)[TERRA])

    # Rounds of 453, 447 and 462 tasks out of 555: SD 7.5498 tasks.
    assert {
        key: r.score_details.uncertainty.model_dump(exclude_none=True)
        for key, r in results.items()
        if r.score_details.uncertainty
    } == {
        'three_round_mean': {
            'standard_deviation': pytest.approx(7.549834 / 555, abs=1e-7),
            'num_samples': 3,
        }
    }


def test_a_round_with_a_missing_verdict_gets_no_made_up_count(board, tmp_path):
    results = _results(_logs(board, tmp_path)[OPUS])

    round_3 = results['round_3'].score_details
    assert round_3.score == 465 / 554
    assert set(round_3.details) == {'aggregation_level', 'round_status'}
    support = results['three_round_mean.customer_support'].score_details
    assert json.loads(support.details['round_rates']) == [
        82 / 125,
        76 / 125,
        75 / 124,
    ]


def test_an_unpriced_run_has_no_cost_result(board, tmp_path):
    terra, _, inkling, _ = _logs(board, tmp_path)

    assert set(_results(terra)) - set(_results(inkling)) == {'round_1.costUsd'}
    cost = _results(terra)['round_1.costUsd'].metric_config
    assert (cost.max_score, cost.lower_is_better) == (math.inf, True)
    details = inkling.source_metadata.additional_details
    assert details['suite_cost'].startswith('not published')


def test_model_identity(board, tmp_path):
    infos = [log.model_info for log in _logs(board, tmp_path)]
    fields = ('model_id_verified', 'model_availability', 'deployment_type')

    assert [
        ' '.join(
            [i.id, i.developer, *(i.additional_details[f] for f in fields)]
        )
        for i in infos
    ] == [
        'openai/gpt-5.6-terra openai true closed_weights externally_managed',
        'anthropic/claude-opus-5 anthropic true closed_weights externally_managed',
        'thinkingmachines/inkling-small-nvfp4 thinkingmachines false open_weights self_deployed',
        'nvidia/nemotron-3-super-120b nvidia false open_weights unknown',
    ]


def test_rounds_are_read_by_number_not_position(board, tmp_path):
    before = _scores(_logs(board, tmp_path)[TERRA])
    board['models'][TERRA]['rounds'].reverse()
    board['models'][TERRA]['roundDomainRates'].reverse()

    assert _scores(_logs(board, tmp_path)[TERRA]) == before


@pytest.mark.parametrize(
    ('change', 'reason'),
    [
        (lambda r: r.update(meanRate=0.83), 'meanRate is'),
        (lambda r: r.update(sampleSdPp=0.0136), 'sampleSdPp is'),
        (lambda r: r.update(logoKey='new'), "logoKey 'new'"),
        (lambda r: r['meanDomainRates'].update(sales=0.5), 'sales mean is'),
        (lambda r: r['meanDomainRates'].pop('sales'), 'do not cover'),
        (lambda r: r['rounds'].pop(), 'once each'),
        (lambda r: r['rounds'][2].update(round=2), 'once each'),
        (lambda r: r['rounds'][0].update(rate=81.6), 'round rate must be in'),
        (lambda r: r['rounds'][0].update(rate='0.816'), 'must be a number'),
        (lambda r: r['pass3'].update(rate=72.4), 'pass3 must be in'),
        (lambda r: r['firstRound'].update(tokens=None), 'must be numeric'),
        (lambda r: r['firstRound'].pop('costUsd'), "KeyError: 'costUsd'"),
    ],
)
def test_a_malformed_row_fails_alone(board, tmp_path, change, reason):
    change(board['models'][TERRA])

    result = _convert(board, tmp_path)

    assert len(result.records) == 3
    assert [f.source_ref for f in result.failures] == ['model gpt-5.6-terra']
    assert reason in result.failures[0].reason


@pytest.mark.parametrize(
    ('change', 'reason'),
    [
        (lambda b: b.update(schemaVersion=3), 'schemaVersion 2'),
        (lambda b: b.update(updatedAt='October'), 'isoformat'),
        (lambda b: b['benchmark'].update(tasks=556), 'do not add up'),
        (lambda b: b['models'].pop(), '3 models listed'),
        (lambda b: b['models'][0].update(id='claude-opus-5'), 'listed twice'),
    ],
)
def test_a_changed_file_layout_stops_the_run(board, tmp_path, change, reason):
    change(board)

    with pytest.raises(ValueError, match=reason):
        _convert(board, tmp_path)


def test_main_keeps_good_rows_and_fails_the_command(board, tmp_path):
    board['models'][TERRA]['meanRate'] = 0.5
    source = tmp_path / 'results.json'
    source.write_text(json.dumps(board), encoding='utf-8')
    output = tmp_path / 'data' / adapter.COLLECTION
    args = ['--input-json', str(source), '--output-dir', str(output)]

    with pytest.raises(SystemExit):
        adapter.main(args)
    with pytest.raises(SourceRecordsError):
        adapter.main([*args, '--commit', COMMIT])

    assert len(list(output.rglob('*.json'))) == 3
    assert len(list(tmp_path.rglob('*_failures.json'))) == 1


def test_source_version_changes_with_the_data(board):
    token = adapter.source_version(board)
    board['models'][0]['pass3']['rate'] = 0.7

    assert token.startswith('2026-10-20:')
    assert adapter.source_version(board) != token

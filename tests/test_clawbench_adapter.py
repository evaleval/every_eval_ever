"""Offline tests for the ClawBench leaderboard adapter.

The fixture is four rows of the website payload: one V1 row (one pass rate),
two V2 rows that convert (three rates each), and the V2 row whose published
rates disagree with its counts.
"""

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.clawbench import adapter
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file

FIXTURE = Path(__file__).parent / 'data' / 'clawbench' / 'leaderboard.json'
RETRIEVED = '1234567890.0'


@pytest.fixture
def payload() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def _convert(payload, tmp_path, **kwargs):
    kwargs.setdefault('retrieved_timestamp', RETRIEVED)
    return adapter.convert_payload(
        payload, tmp_path / 'data' / adapter.COLLECTION, **kwargs
    )


def _log(result, model_name):
    for output in result.records:
        if output.eval_log.model_info.name == model_name:
            return output.eval_log
    raise AssertionError(f'no converted log for {model_name!r}')


def test_rows_convert_and_validate(payload, tmp_path):
    result = _convert(payload, tmp_path)

    assert result.total_records == 4
    assert len(result.records) == 3
    paths = adapter.save_evaluation_logs(result.records)
    for path in paths:
        report = validate_file(path)
        assert report.valid, report.errors


def test_v2_row_has_three_rates_with_counts(payload, tmp_path):
    log = _log(_convert(payload, tmp_path), 'claude-opus-4-7')

    by_name = {r.evaluation_name: r for r in log.evaluation_results}
    assert list(by_name) == [
        'clawbench-v2.interception_rate',
        'clawbench-v2.reward',
        'clawbench-v2.reward_strict',
    ]
    strict = by_name['clawbench-v2.reward_strict'].score_details
    assert strict.score == pytest.approx(32 / 130, abs=1e-4)
    assert strict.details['count'] == '32'
    assert strict.details['n'] == '130'
    assert log.evaluation_id == (
        'clawbench-v2/hermes__claude-opus-4-7/2026-05-20'
    )
    assert log.model_info.additional_details['agent_name'] == 'hermes'


def test_v1_row_has_only_the_paper_pass_rate(payload, tmp_path):
    log = _log(_convert(payload, tmp_path), 'claude-opus-4-6')

    assert [r.evaluation_name for r in log.evaluation_results] == [
        'clawbench-v1.pass_rate'
    ]
    assert log.evaluation_results[0].score_details.score == pytest.approx(
        94 / 153, abs=1e-4
    )


def test_namespaced_model_keeps_registry_developer(payload, tmp_path):
    log = _log(_convert(payload, tmp_path), 'z-ai/glm-4.5-air')

    assert log.model_info.developer == 'zai'
    assert log.model_info.id == 'zai/glm-4.5-air'


def test_rates_that_disagree_with_counts_fail_the_row(payload, tmp_path):
    result = _convert(payload, tmp_path)

    assert len(result.failures) == 1
    failure = result.failures[0]
    assert failure.source_record['model'] == 'deepseek-v4-flash'
    assert '4/130' in failure.reason
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def test_a_partial_row_is_excluded_not_failed(payload, tmp_path):
    payload['rows_v2'] = [
        dict(payload['rows_v2'][0], partial=True),
    ]
    payload['rows_v1'] = []

    result = _convert(payload, tmp_path)

    assert not result.records
    assert not result.failures
    assert [e.reason for e in result.exclusions] == ['row is marked partial']
    result.raise_if_incomplete()


def test_unknown_developer_is_a_failure_not_a_guess(payload, tmp_path):
    payload['rows_v2'][0]['model'] = 'owl-alpha'

    result = _convert(payload, tmp_path)

    assert any(f.source_record['model'] == 'owl-alpha' for f in result.failures)


def test_source_version_changes_with_the_rows(payload):
    token = adapter.source_version(payload)
    assert token.startswith('2026-05-20:4:')

    payload['rows_v2'][0]['matched'] = 59
    assert adapter.source_version(payload) != token


def test_main_replays_a_saved_file(tmp_path):
    out = tmp_path / 'data' / adapter.COLLECTION
    with pytest.raises(SourceRecordsError):
        adapter.main(['--input-json', str(FIXTURE), '--output-dir', str(out)])
    assert len(list(out.glob('*/*/*.json'))) == 3

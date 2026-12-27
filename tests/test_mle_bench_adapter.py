"""Offline tests for the MLE-bench leaderboard adapter.

The fixture is the README's leaderboard section cut to six rows: two that
convert from the main table, two from it that cannot be attributed to one
model, and both rows of the additional table (one converts, one is an
ensemble).
"""

from pathlib import Path

import pytest

from every_eval_ever.adapters.mle_bench import adapter
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file

FIXTURE = Path(__file__).parent / 'data' / 'mle_bench' / 'README.md'
COMMIT = '507f92e1138bb6e40dac5c6ee7a6758e6424bf97'
RETRIEVED = '1234567890.0'


@pytest.fixture
def readme() -> str:
    return FIXTURE.read_text(encoding='utf-8')


def _convert(readme, tmp_path, **kwargs):
    kwargs.setdefault('retrieved_timestamp', RETRIEVED)
    return adapter.convert_readme(
        readme, tmp_path / 'data' / adapter.COLLECTION, COMMIT, **kwargs
    )


def _log(result, agent):
    for output in result.records:
        if output.eval_log.model_info.additional_details['agent_name'] == agent:
            return output.eval_log
    raise AssertionError(f'no converted log for {agent!r}')


def test_rows_convert_and_validate(readme, tmp_path):
    result = _convert(readme, tmp_path)

    assert result.total_records == 6
    assert len(result.records) == 3
    for path in adapter.save_evaluation_logs(result.records):
        report = validate_file(path)
        assert report.valid, report.errors


def test_four_splits_with_standard_errors(readme, tmp_path):
    log = _log(_convert(readme, tmp_path), 'Famou-Agent 2.0')

    by_name = {r.evaluation_name: r for r in log.evaluation_results}
    assert list(by_name) == [
        'mle-bench.low',
        'mle-bench.medium',
        'mle-bench.high',
        'mle-bench.all',
    ]
    low = by_name['mle-bench.low'].score_details
    assert low.score == 80.3
    assert low.uncertainty.standard_error.value == 1.52
    assert low.details['competitions'] == '22'
    assert log.model_info.developer == 'google'
    assert log.evaluation_timestamp == '2026-02-23'


def test_bracketed_setting_is_kept_out_of_the_model_id(readme, tmp_path):
    log = _log(_convert(readme, tmp_path), 'Operand ensemble')

    assert log.model_info.id == 'openai/gpt-5'
    config = log.evaluation_results[0].generation_config.additional_details
    assert config['model_setting'] == 'low verbosity/effort'
    assert 'low-verbosity' in log.evaluation_id
    notes = log.source_metadata.additional_details['model_notes']
    assert 'ensemble of models' in notes


def test_padded_seed_footnotes_reach_the_result(readme, tmp_path):
    log = _log(_convert(readme, tmp_path), 'LoongFlow')

    assert log.source_metadata.additional_details['table'] == 'additional'
    assert log.source_metadata.additional_details['table_note'] == (
        'Test-set feedback'
    )
    notes = log.evaluation_results[0].score_details.details['notes']
    assert 'padding incomplete seeds' in notes


def test_rows_without_one_model_fail_rather_than_guess(readme, tmp_path):
    result = _convert(readme, tmp_path)

    reasons = [f.reason for f in result.failures]
    assert len(reasons) == 3
    assert any('undisclosed' in r for r in reasons)
    assert any('o3 + GPT-4.1' in r for r in reasons)
    assert any('Ensemble' in r for r in reasons)
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def test_a_cell_that_is_not_mean_and_sem_fails_its_row(readme, tmp_path):
    readme = readme.replace('80.3 ± 1.52', '80.3')

    result = _convert(readme, tmp_path)

    assert len(result.records) == 2
    assert any('mean ± SEM' in f.reason for f in result.failures)


def test_source_version_follows_the_rows(readme):
    token = adapter.source_version(readme)
    assert adapter.source_version(readme.replace('80.3', '80.4')) != token


def test_replay_needs_the_commit():
    with pytest.raises(SystemExit):
        adapter.parse_args(['--input-md', str(FIXTURE)])

"""Offline tests for the SkillsBench leaderboard adapter.

The fixture is the board's TypeScript data file cut to three rows: a paired
row, a with-Skills-only row with a review note, and a paired row with a small
interval.
"""

from pathlib import Path

import pytest

from every_eval_ever.adapters.skillsbench import adapter
from every_eval_ever.validate import validate_file

FIXTURE = Path(__file__).parent / 'data' / 'skillsbench' / 'leaderboard-data.ts'
COMMIT = '0123456789abcdef0123456789abcdef01234567'
RETRIEVED = '1234567890.0'


@pytest.fixture
def board() -> dict:
    return adapter.parse_board(FIXTURE.read_text(encoding='utf-8'))


def _convert(board, tmp_path, **kwargs):
    kwargs.setdefault('retrieved_timestamp', RETRIEVED)
    return adapter.convert_board(
        board, tmp_path / 'data' / adapter.COLLECTION, COMMIT, **kwargs
    )


def _log(result, model_name):
    for output in result.records:
        if output.eval_log.model_info.name == model_name:
            return output.eval_log
    raise AssertionError(f'no converted log for {model_name!r}')


def test_parse_board_reads_header_and_rows(board):
    assert board['dataset']['version'] == '1.1'
    assert board['dataset']['taskCount'] == 87
    assert board['dataset']['recomputedDate'] == '2026-11-24'
    assert [e['model'] for e in board['entries']] == [
        'GPT-5.5',
        'HY4',
        'Haiku 4.5',
    ]
    assert board['entries'][1]['timeout'] == {'kind': 'multiple', 'factor': 5}
    assert '(2 of 261)' in board['entries'][1]['note']


def test_js_literal_keeps_colons_and_commas_inside_strings():
    text = '[{ a: "x: y, b: z", b: { kind: "flat", seconds: 5 }, },]'
    assert adapter.js_literal_to_json(text) == (
        '[{ "a": "x: y, b: z", "b": { "kind": "flat", "seconds": 5 } }]'
    )


def test_rows_convert_and_validate(board, tmp_path):
    result = _convert(board, tmp_path)

    assert len(result.records) == 3
    assert not result.failures
    for path in adapter.save_evaluation_logs(result.records):
        report = validate_file(path)
        assert report.valid, report.errors


def test_paired_row_has_both_conditions_with_intervals(board, tmp_path):
    log = _log(_convert(board, tmp_path), 'GPT-5.5')

    with_skills, no_skills = log.evaluation_results
    assert with_skills.evaluation_name == 'skillsbench-1.1.with_skills'
    assert no_skills.evaluation_name == 'skillsbench-1.1.no_skills'
    assert with_skills.score_details.score == 67.3
    interval = with_skills.score_details.uncertainty.confidence_interval
    assert interval.lower == pytest.approx(59.1)
    assert interval.upper == pytest.approx(75.5)
    stderr = with_skills.score_details.uncertainty.standard_error.value
    assert stderr == pytest.approx(8.2 / 1.96)
    assert with_skills.score_details.details['normalized_gain'] == '32.6'
    assert log.model_info.developer == 'openai'
    assert log.evaluation_id == (
        f'skillsbench-1.1/openhands__gpt-5.5/2026-11-24@{COMMIT[:12]}'
    )


def test_one_sided_row_has_only_with_skills(board, tmp_path):
    log = _log(_convert(board, tmp_path), 'HY4')

    assert [r.evaluation_name for r in log.evaluation_results] == [
        'skillsbench-1.1.with_skills'
    ]
    assert log.model_info.developer == 'tencent'
    details = log.source_metadata.additional_details
    assert details['comparison'] == 'with-skills-only'


def test_an_incomplete_row_is_excluded(board, tmp_path):
    board['entries'][0]['complete'] = False

    result = _convert(board, tmp_path)

    assert len(result.records) == 2
    assert [e.reason for e in result.exclusions] == [
        'the board marks this run incomplete'
    ]
    result.raise_if_incomplete()


def test_a_score_off_the_scale_fails_the_row(board, tmp_path):
    board['entries'][2]['withSkills'] = 130.0

    result = _convert(board, tmp_path)

    assert [f.source_ref for f in result.failures] == ['leaderboard row 3']


def test_source_version_changes_with_the_board(board):
    token = adapter.source_version(board)
    assert token.startswith('1.1:2026-11-24:')
    board['entries'][0]['withSkills'] = 1.0
    assert adapter.source_version(board) != token


def test_replay_needs_the_commit():
    with pytest.raises(SystemExit):
        adapter.parse_args(['--input-ts', str(FIXTURE)])

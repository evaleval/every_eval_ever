"""Offline tests for the MemoryAgentBench Table 3 adapter."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import requests

from every_eval_ever.adapters.memoryagentbench import adapter
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers import raw_capture
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import main as validate_main

FIXTURE = Path(__file__).parent / 'data' / 'memoryagentbench' / 'table_3.html'
PAPER_URL = 'https://arxiv.org/html/2507.05257v4#S4.T3'
TASKS = {
    'memoryagentbench-factcon-sh': 'FC-SH',
    'memoryagentbench-factcon-mh': 'FC-MH',
}

# Table 3 scores (context window, FC-SH %, FC-MH %) and their registry models.
EXPECTED = {
    'GPT-4o (128K)': ('128K', '60.0', '5.0', 'openai/gpt-4o'),
    'GPT-4o-mini (128K)': ('128K', '45.0', '5.0', 'openai/gpt-4o-mini'),
    'Claude-3.7-Sonnet (200K)': (
        '200K',
        '43.0',
        '2.0',
        'anthropic/claude-3-7-sonnet-20250219',
    ),
    'GPT-5-mini (400K)': ('400K', '78.0', '28.0', 'openai/gpt-5-mini'),
    'GPT-4.1-mini (1M)': ('1M', '36.0', '5.0', 'openai/gpt-4.1-mini'),
    'Gemini-2.0-Flash (1M)': ('1M', '30.0', '3.0', 'google/gemini-2.0-flash'),
}


@pytest.fixture
def paper_html() -> str:
    return FIXTURE.read_text(encoding='utf-8')


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    return tmp_path / 'data' / 'memoryagentbench'


def test_published_records_match_table_3_and_validate(
    output_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = adapter.run(
        adapter.parse_args(
            ['--input-html', str(FIXTURE), '--output-dir', str(output_dir)]
        )
    )
    assert len(paths) == 6
    assert not list(output_dir.rglob('*.jsonl'))
    capsys.readouterr()
    exit_code = validate_main(
        [str(path) for path in paths] + ['--format', 'json']
    )
    assert exit_code == 0, capsys.readouterr().out

    logs = [
        EvaluationLog.model_validate_json(path.read_text(encoding='utf-8'))
        for path in paths
    ]
    assert {log.model_info.name for log in logs} == EXPECTED.keys()
    assert len({log.evaluation_id for log in logs}) == len(logs)

    for log in logs:
        context, sh, mh, model_id = EXPECTED[log.model_info.name]
        assert log.model_info.id == model_id
        assert log.eval_library.name == 'memoryagentbench'
        assert log.eval_library.version == 'unknown'
        assert log.eval_library.additional_details['code_url'] == (
            'https://github.com/HUST-AI-HYZ/MemoryAgentBench'
        )
        assert (
            log.model_info.additional_details['source_context_window']
            == context
        )

        metadata = log.source_metadata
        assert metadata.source_type.value == 'documentation'
        assert metadata.additional_details['paper_url'] == PAPER_URL
        assert metadata.additional_details['paper_table'] == '3'
        assert (
            metadata.additional_details['agent_group'] == 'Long-Context Agents'
        )

        assert len(log.evaluation_results) == 2
        results = {
            result.evaluation_name: result for result in log.evaluation_results
        }
        assert results.keys() == TASKS.keys()
        for (task, column), reported in zip(
            TASKS.items(), (sh, mh), strict=True
        ):
            result = results[task]
            assert result.evaluation_result_id == task
            assert result.source_data.hf_repo == 'ai-hyz/MemoryAgentBench'
            assert result.source_data.hf_split == 'Conflict_Resolution'
            metric = result.metric_config
            assert metric.metric_id == 'accuracy'
            assert metric.metric_kind == 'accuracy'
            # Registry ingestion extracts the metric from the name first.
            assert metric.metric_name == 'Accuracy'
            assert metric.metric_parameters == {
                'scorer': 'Substring Exact Match (SubEM)'
            }
            assert metric.metric_unit == 'proportion'
            assert (metric.min_score, metric.max_score) == (0.0, 1.0)
            assert metric.lower_is_better is False
            score = result.score_details
            assert score.score == pytest.approx(float(reported) / 100)
            assert score.details['source_column'] == column
            assert score.details['reported_score'] == reported
            assert score.details['reported_unit'] == 'percent'


def test_reference_row_is_accounted_for_and_other_groups_are_outside_scope(
    paper_html: str, output_dir: Path
) -> None:
    result = adapter.convert_html(
        paper_html, output_dir, retrieved_timestamp='1.0'
    )

    assert result.total_records == 7
    assert len(result.records) == 6
    assert not result.failures
    (exclusion,) = result.exclusions
    assert exclusion.source_ref.startswith(f'{PAPER_URL} row ')
    assert exclusion.source_record[0] == 'GPT-4o-mini'
    assert 'reference' in exclusion.reason.lower()


def test_evaluation_ids_stay_stable_across_retrievals(
    paper_html: str, output_dir: Path
) -> None:
    first = adapter.convert_html(
        paper_html, output_dir, retrieved_timestamp='1.0'
    )
    second = adapter.convert_html(
        paper_html, output_dir, retrieved_timestamp='2.0'
    )

    assert len(first.records) == len(second.records) == 6
    assert [record.eval_log.evaluation_id for record in first.records] == [
        record.eval_log.evaluation_id for record in second.records
    ]


@pytest.mark.parametrize(
    'score', ['', 'unreported', 'NaN', 'inf', '-0.1', '101.0']
)
def test_invalid_score_reports_row_and_prevents_publication(
    score: str, paper_html: str, output_dir: Path, tmp_path: Path
) -> None:
    source = tmp_path / 'bad_score.html'
    source.write_text(
        paper_html.replace('<td>60.0</td>', f'<td>{score}</td>'),
        encoding='utf-8',
    )
    report = tmp_path / 'failures.json'
    args = adapter.parse_args(
        [
            '--input-html',
            str(source),
            '--output-dir',
            str(output_dir),
            '--failure-report',
            str(report),
        ]
    )

    with pytest.raises(SourceRecordsError):
        adapter.run(args)

    assert not list(output_dir.rglob('*.json'))
    (failure,) = json.loads(report.read_text(encoding='utf-8'))[
        'failed_records'
    ]
    assert failure['source_ref'].startswith(f'{PAPER_URL} row ')
    assert failure['source_record'][0] == 'GPT-4o (128K)'
    assert 'FC-SH' in failure['reason']


@pytest.mark.parametrize(
    ('copies', 'error'),
    [(0, 'Missing'), (2, 'Duplicate')],
    ids=['missing', 'duplicate'],
)
def test_missing_or_duplicate_required_row_is_reported(
    copies: int, error: str, paper_html: str, output_dir: Path
) -> None:
    label = 'GPT-5-mini (400K)'
    row = re.search(
        rf'<tr>\s*<td>{re.escape(label)}</td>.*?</tr>', paper_html, re.DOTALL
    )
    assert row is not None
    changed = paper_html.replace(row[0], row[0] * copies)
    result = adapter.convert_html(
        changed, output_dir, retrieved_timestamp='1.0'
    )

    (failure,) = result.failures
    assert failure.source_ref.startswith(PAPER_URL)
    assert error in failure.reason
    assert label in failure.reason


@pytest.mark.parametrize(
    ('original', 'replacement', 'error'),
    [
        ('S4.T3.2.1', 'S4.T4.2.1', 'Expected one nonempty'),
        (
            '<span>FC-MH</span>',
            '<span>Different metric</span>',
            'FC-SH and FC-MH',
        ),
    ],
    ids=['wrong_table', 'missing_header'],
)
def test_invalid_table_layout_is_reported(
    original: str,
    replacement: str,
    error: str,
    paper_html: str,
    output_dir: Path,
) -> None:
    result = adapter.convert_html(
        paper_html.replace(original, replacement),
        output_dir,
        retrieved_timestamp='1.0',
    )

    assert not result.records
    (failure,) = result.failures
    assert failure.source_ref == PAPER_URL
    assert error in failure.reason


def test_pinned_fetch_is_captured_and_replayable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, output_dir: Path
) -> None:
    def fetch(url: str, **kwargs) -> requests.Response:
        assert url == 'https://arxiv.org/html/2507.05257v4'
        response = requests.Response()
        response.status_code = 200
        response.url = url
        response.headers['Content-Type'] = 'text/html'
        response._content = FIXTURE.read_bytes()
        return response

    monkeypatch.setattr(requests, 'get', fetch)
    sink = raw_capture.activate(tmp_path / 'raw')
    try:
        paths = adapter.run(
            adapter.parse_args(['--output-dir', str(output_dir)])
        )
    finally:
        raw_capture.deactivate()

    (entry,) = sink.entries()
    assert entry['url'] == 'https://arxiv.org/html/2507.05257v4'
    captured = tmp_path / 'raw' / entry['path']
    assert captured.read_bytes() == FIXTURE.read_bytes()
    monkeypatch.setattr(
        requests, 'get', lambda *a, **kw: pytest.fail('offline replay fetched')
    )
    replay = adapter.run(
        adapter.parse_args(
            [
                '--input-html',
                str(captured),
                '--output-dir',
                str(tmp_path / 'replay' / 'data' / 'memoryagentbench'),
            ]
        )
    )

    def records(files: list[Path]) -> dict:
        logs = {}
        for path in files:
            log = json.loads(path.read_text(encoding='utf-8'))
            del log['retrieved_timestamp']
            logs[log['evaluation_id']] = log
        return logs

    assert len(paths) == len(replay) == 6
    assert records(paths) == records(replay)


@pytest.mark.parametrize(
    'change', ['missing', 'duplicate', 'different', 'truncated']
)
def test_unverified_reference_stops_publication(
    change: str, paper_html: str, tmp_path: Path, output_dir: Path
) -> None:
    match = re.search(
        r'<tr>\s*<td><span>GPT-4o-mini</span>.*?</tr>', paper_html, re.DOTALL
    )
    assert match
    row = match[0]
    changed = {
        'missing': '',
        'duplicate': row * 2,
        'different': row.replace('45.0', '46.0'),
        'truncated': row.replace('<td><span>5.0</span></td>', ''),
    }[change]
    source = tmp_path / 'reference.html'
    source.write_text(paper_html.replace(row, changed), encoding='utf-8')
    args = adapter.parse_args(
        ['--input-html', str(source), '--output-dir', str(output_dir)]
    )
    with pytest.raises(SourceRecordsError, match='GPT-4o-mini'):
        adapter.run(args)
    assert not list(output_dir.rglob('*.json'))
    report = tmp_path / 'adapter_reports' / 'memoryagentbench_failures.json'
    assert (
        json.loads(report.read_text(encoding='utf-8'))['failed_record_count']
        == 1
    )


def test_failure_report_cannot_enter_the_data_tree(output_dir: Path) -> None:
    with pytest.raises(SystemExit) as error:
        adapter.parse_args(
            [
                '--output-dir',
                str(output_dir),
                '--failure-report',
                str(output_dir.parent / 'report.json'),
            ]
        )
    assert error.value.code == 2


def test_failure_report_cannot_overwrite_input(tmp_path: Path) -> None:
    source = tmp_path / 'paper.html'
    with pytest.raises(SystemExit) as error:
        adapter.parse_args(
            ['--input-html', str(source), '--failure-report', str(source)]
        )
    assert error.value.code == 2

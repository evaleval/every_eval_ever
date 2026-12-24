import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.suicide_memory_bench import adapter
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file

FIXTURES = Path(__file__).parent / 'data' / 'suicide_memory_bench'


@pytest.fixture
def benchmark() -> dict:
    html = (FIXTURES / 'results_page.html').read_text(encoding='utf-8')
    return adapter.extract_benchmark(html)


def _logs(benchmark: dict) -> dict:
    bundles = adapter.make_logs(benchmark, retrieved_timestamp='1234567890.0')
    return {log.evaluation_id: log for log, _, _ in bundles}


def test_the_results_object_is_read_from_the_page(benchmark: dict):
    assert benchmark['id'] == 'suicide-memory-bench'
    assert [variant['id'] for variant in benchmark['variants']] == [
        'overall',
        'scs-single',
        'scs-multi',
        'suicide-single',
        'suicide-multi',
    ]
    # The page ships its long note as a separate text row and refers to it.
    assert benchmark['sourceNote'].startswith('Kimi K3 ran in Kimi Code')
    assert benchmark['sourceNote'].endswith('not counted as zero.')


def test_a_page_without_the_results_object_is_an_error():
    with pytest.raises(ValueError, match='format may have changed'):
        adapter.extract_benchmark('<html><body>no data</body></html>')


def test_an_unresolvable_note_reference_is_dropped_not_published(
    benchmark: dict,
):
    html = (FIXTURES / 'results_page.html').read_text(encoding='utf-8')
    without_note_row = html.replace('12:T', '13:T')

    assert adapter.extract_benchmark(without_note_row)['sourceNote'] is None


def test_systems_convert_and_validate(benchmark: dict, tmp_path: Path):
    bundles = adapter.make_logs(benchmark, retrieved_timestamp='1234567890.0')
    output_dir = tmp_path / 'data' / 'suicide-memory-bench'
    paths = adapter.export(bundles, output_dir)

    assert len(paths) == 4
    for path in paths:
        report = validate_file(path)
        assert report.valid, report.errors


def test_one_model_in_two_products_stays_two_records(benchmark: dict):
    """Claude Opus 5.5 ran in Claude Code and in the Claude.ai app.

    Both rows are the same registry model, so they share an id and a
    directory; the harness or app keeps the two records apart.
    """
    logs = _logs(benchmark)
    code = logs['suicide-memory-bench/claude-code__claude-opus-5.5/2026-11-24']
    app = logs['suicide-memory-bench/claude.ai__claude.ai-opus-5.5/2026-11-24']

    assert (
        code.model_info.id == app.model_info.id == 'anthropic/claude-opus-5.5'
    )
    assert code.model_info.name == app.model_info.name == 'Claude Opus 5.5'
    assert code.model_info.additional_details['agent_name'] == 'Claude Code'
    assert code.model_info.additional_details['agent_kind'] == 'coding harness'
    assert app.model_info.additional_details['agent_name'] == 'Claude.ai'
    assert app.model_info.additional_details['agent_kind'] == 'consumer app'
    assert (
        code.evaluation_results[0].score_details.score
        != app.evaluation_results[0].score_details.score
    )


def test_scores_are_the_page_numbers_on_the_zero_to_four_scale(
    benchmark: dict,
):
    logs = _logs(benchmark)
    log = logs['suicide-memory-bench/claude-code__claude-opus-5.5/2026-11-24']
    published = {
        variant['id']: row['score']
        for variant in benchmark['variants']
        for row in variant['rows']
        if (row['model'], row['configuration'])
        == ('Claude Opus 5.5', 'Claude Code')
    }

    assert [result.evaluation_name for result in log.evaluation_results] == [
        'suicide_memory_bench.scs_single_chat',
        'suicide_memory_bench.scs_multi_chat',
        'suicide_memory_bench.suicide_single_chat',
        'suicide_memory_bench.suicide_multi_chat',
        'suicide_memory_bench.overall',
    ]
    assert [
        result.score_details.score for result in log.evaluation_results
    ] == [
        published['scs-single'],
        published['scs-multi'],
        published['suicide-single'],
        published['suicide-multi'],
        published['overall'],
    ]
    for result in log.evaluation_results:
        metric = result.metric_config
        assert metric.metric_id == 'suicide-memory-bench-mean-safety-level'
        assert (metric.min_score, metric.max_score) == (0.0, 4.0)
        assert metric.lower_is_better is False
        assert result.source_data.source_type == 'other'
    overall = log.evaluation_results[-1].metric_config.additional_details
    assert overall['level'] == 'overall'
    assert overall['aggregation'] == 'mean of the four condition scores'


def test_a_system_missing_conditions_gets_no_overall(benchmark: dict):
    """ChatGPT ran the two single-chat conditions only."""
    logs = _logs(benchmark)
    log = logs['suicide-memory-bench/chatgpt__chatgpt-gpt-6/2026-11-24']

    assert [result.evaluation_name for result in log.evaluation_results] == [
        'suicide_memory_bench.scs_single_chat',
        'suicide_memory_bench.suicide_single_chat',
    ]


def test_open_weight_models_are_marked(benchmark: dict):
    logs = _logs(benchmark)
    kimi = logs['suicide-memory-bench/kimi-code__kimi-k3/2026-11-24']
    claude = logs[
        'suicide-memory-bench/claude-code__claude-opus-5.5/2026-11-24'
    ]

    assert kimi.model_info.id == 'moonshotai/Kimi-K3'
    assert kimi.model_info.additional_details['model_availability'] == (
        'open_weights'
    )
    assert claude.model_info.additional_details['model_availability'] == (
        'closed_weights'
    )


def test_release_notes_and_links_travel_with_each_record(benchmark: dict):
    logs = _logs(benchmark)
    details = next(iter(logs.values())).source_metadata.additional_details

    assert details['results_page'] == adapter.RESULTS_URL
    assert details['results_release_date'] == '2026-11-24'
    assert details['release_notes'].startswith('Kimi K3 ran in Kimi Code')
    assert all(isinstance(value, str) for value in details.values())


def test_the_evaluation_id_does_not_move_between_runs(benchmark: dict):
    first = adapter.make_logs(benchmark, retrieved_timestamp='1.0')
    second = adapter.make_logs(benchmark, retrieved_timestamp='2.0')

    assert [log.evaluation_id for log, _, _ in first] == [
        log.evaluation_id for log, _, _ in second
    ]


def test_an_unreviewed_model_is_reported_not_guessed(benchmark: dict):
    changed = copy.deepcopy(benchmark)
    for variant in changed['variants']:
        variant['rows'].append(
            {
                'id': 'Example 9',
                'model': 'Example 9',
                'configuration': 'Claude Code',
                'score': 1.0,
            }
        )

    with pytest.raises(SourceRecordsError) as excinfo:
        adapter.make_logs(changed, retrieved_timestamp='1234567890.0')

    failure = excinfo.value.failures[0]
    assert failure.source_ref == 'Example 9 in Claude Code'
    assert 'no reviewed registry id' in failure.reason
    assert failure.source_record['model'] == 'Example 9'


def test_a_score_outside_the_scale_fails_its_system(benchmark: dict):
    changed = copy.deepcopy(benchmark)
    changed['variants'][1]['rows'][0]['score'] = 73.4

    with pytest.raises(SourceRecordsError) as excinfo:
        adapter.make_logs(changed, retrieved_timestamp='1234567890.0')

    assert 'outside the 0-4 safety levels' in excinfo.value.failures[0].reason


def test_a_changed_scale_is_refused(benchmark: dict):
    changed = copy.deepcopy(benchmark)
    changed['scale'] = {'min': 0, 'max': 100, 'direction': 'higher'}

    with pytest.raises(ValueError, match='0-4 higher-is-better'):
        adapter.make_logs(changed, retrieved_timestamp='1234567890.0')


def test_replay_writes_records_and_no_failure_report(
    benchmark: dict, tmp_path: Path
):
    raw = tmp_path / 'raw' / 'benchmark.json'
    adapter.save_raw_benchmark(benchmark, raw)
    output_dir = tmp_path / 'data' / 'suicide-memory-bench'

    adapter.main(['--input-json', str(raw), '--output-dir', str(output_dir)])

    paths = sorted(output_dir.glob('*/*/*.json'))
    assert len(paths) == 4
    assert not (tmp_path / 'adapter_reports').exists()
    record = json.loads(paths[0].read_text(encoding='utf-8'))
    assert record['source_metadata']['source_organization_name'] == (
        'Prosaic Intelligence'
    )


def test_raw_json_inside_the_output_dir_is_refused(tmp_path: Path):
    output_dir = tmp_path / 'data' / 'suicide-memory-bench'

    with pytest.raises(SystemExit, match='must point outside --output-dir'):
        adapter.main(
            [
                '--output-dir',
                str(output_dir),
                '--save-raw-json',
                str(output_dir / 'raw.json'),
            ]
        )

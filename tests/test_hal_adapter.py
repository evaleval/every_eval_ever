from every_eval_ever.adapters.hal.adapter import (
    BENCHMARK_BY_SLUG,
    LeaderboardRow,
    _parse_cost,
    _parse_percent,
    build_eee_record,
    get_model_id,
    parse_table_result,
    split_effort,
)
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.validator.validation_core import (
    check_model_identity_path,
)


def test_numeric_parsers_handle_grouped_costs_and_reject_malformed_percent():
    assert _parse_cost('$1,234.56 (-9.17/+9.17)') == 1234.56
    assert _parse_percent('1.2.3%') is None


def _row(rank, model, accuracy, runs='1'):
    cells = [
        str(rank),
        'Example Agent',
        model,
        '✓',
        accuracy,
        '$1.00',
        runs,
    ]
    return '<tr>' + ''.join(f'<td>{cell}</td>' for cell in cells) + '</tr>'


def test_missing_accuracy_is_reported_without_discarding_other_rows():
    benchmark = BENCHMARK_BY_SLUG['assistantbench']
    html = (
        '<table><tbody>'
        + _row(1, 'gpt-5', '50%')
        + _row(2, 'gpt-4.1', 'not available')
        + '</tbody></table>'
    )

    result = parse_table_result(html, benchmark)

    assert len(result.records) == 1
    assert result.records[0].model_raw == 'gpt-5'
    assert len(result.failures) == 1
    assert result.failures[0].source_record['cells'][2] == 'gpt-4.1'


def test_invalid_optional_runs_is_recorded_but_score_row_is_retained():
    benchmark = BENCHMARK_BY_SLUG['assistantbench']
    html = (
        '<table><tbody>'
        + _row(1, 'gpt-5', '50%', runs='many')
        + '</tbody></table>'
    )

    result = parse_table_result(html, benchmark)

    assert len(result.records) == 1
    assert result.records[0].runs is None
    assert len(result.failures) == 1
    assert 'invalid run count' in result.failures[0].reason


def test_record_directory_matches_its_model_identity():
    benchmark = BENCHMARK_BY_SLUG['gaia']
    row = LeaderboardRow(
        rank=1,
        agent_name='Example Agent',
        model_raw='GPT-4.1 (April 2025)',
        verified=True,
        is_pareto=False,
        accuracy=0.5,
        accuracy_ci=None,
        cost_usd=None,
        cost_ci=None,
        runs=1,
    )

    record, developer, model = build_eee_record(benchmark, row, '1.0')

    assert (developer, model) == ('openai', 'gpt-4.1')
    EvaluationLog.model_validate(record)
    path = (
        f'data/{benchmark.output_name}/{developer}/{model}/'
        '00000000-0000-4000-8000-000000000000.json'
    )
    assert check_model_identity_path(path, record) == []


def test_model_directory_keeps_the_dots_the_model_id_uses():
    benchmark = BENCHMARK_BY_SLUG['assistantbench']
    html = '<table><tbody>' + _row(1, 'gpt-4.1', '50%') + '</tbody></table>'

    row = parse_table_result(html, benchmark).records[0]
    record, developer, model_slug = build_eee_record(benchmark, row, '0')

    assert record['model_info']['id'] == 'openai/gpt-4.1'
    assert (developer, model_slug) == ('openai', 'gpt-4.1')


def test_an_anthropic_release_is_addressed_the_way_anthropic_spells_it():
    assert get_model_id('Claude Haiku 4.5') == 'anthropic/claude-haiku-4-5'


def test_only_a_trailing_effort_is_peeled_from_the_name():
    assert split_effort('o4-mini High (April 2025)') == ('o4-mini', 'high')
    assert split_effort('GPT-5 Medium (August 2025)') == ('gpt-5', 'medium')
    # A product whose name ends in a tier keeps it.
    assert split_effort('Mistral Medium (May 2025)') == ('mistral medium', None)
    # A tier word inside the name is not an effort.
    assert split_effort('High Model 2 (May 2025)') == ('high model 2', None)
    assert (
        get_model_id('Mistral Medium (May 2025)') == 'mistralai/mistral-medium'
    )


def test_effort_goes_in_details_and_developer_is_the_registry_org():
    benchmark = BENCHMARK_BY_SLUG['gaia']
    html = (
        '<table><tbody>'
        + _row(1, 'DeepSeek R1 High (January 2025)', '50%')
        + '</tbody></table>'
    )
    row = parse_table_result(html, benchmark).records[0]
    record, developer_dir, _ = build_eee_record(benchmark, row, '0')

    info = record['model_info']
    assert info['id'] == 'deepseek-ai/deepseek-r1'
    assert info['developer'] == 'deepseek'
    assert developer_dir == 'deepseek-ai'
    assert info['additional_details']['reasoning_effort'] == 'high'
    assert 'inference_effort' not in info['additional_details']


def test_every_result_names_its_metric():
    benchmark = BENCHMARK_BY_SLUG['gaia']
    html = '<table><tbody>' + _row(1, 'gpt-4.1', '50%') + '</tbody></table>'
    row = parse_table_result(html, benchmark).records[0]
    record, _, _ = build_eee_record(benchmark, row, '0')
    for result in record['evaluation_results']:
        assert result['metric_config']['metric_id'] == 'accuracy'
        assert result['metric_config']['metric_name'] == 'Accuracy'

"""BFCL leaderboard CSV rows to EEE records."""

from __future__ import annotations

from every_eval_ever.adapters.bfcl import adapter


def _row(model: str, organization: str, link: str = '', **values: str) -> dict:
    row = {spec.column: '' for spec in adapter.METRIC_SPECS}
    row.update(
        {
            'Model': model,
            'Organization': organization,
            'Model Link': link,
            'License': 'apache-2.0',
            'Rank': '25',
            'Overall Acc': '51.4',
            'Total Cost ($)': '400.12',
        }
    )
    row.update(values)
    return row


def test_an_hf_linked_row_uses_the_repo_id_and_keeps_the_mode_as_a_detail(
    tmp_path,
):
    row = _row(
        'Qwen3-0.6B (FC)', 'Qwen', 'https://huggingface.co/Qwen/Qwen3-0.6B'
    )
    result = adapter.convert_rows([row], tmp_path, '123')
    assert not result.failures
    record = result.records[0]
    info = record.eval_log.model_info
    assert info.id == 'Qwen/Qwen3-0.6B'
    assert info.developer == 'alibaba'
    assert info.additional_details['mode'] == 'FC'
    assert info.additional_details['raw_model_name'] == 'Qwen3-0.6B (FC)'
    assert (record.developer, record.model_name) == ('Qwen', 'Qwen3-0.6B')


def test_an_unlinked_row_is_slugged_under_the_canonical_org():
    model_id, developer = adapter.model_identity(
        'GPT-4.1-2025-04-14 (Prompt)',
        'OpenAI',
        'https://openai.com/index/gpt-4-1/',
    )
    assert (model_id, developer) == ('openai/gpt-4.1-2025-04-14', 'openai')
    model_id, _ = adapter.model_identity(
        'Nanbeige3.5-Pro-Thinking (FC)',
        'Nanbeige',
        'https://huggingface.co/Nanbeige',
    )
    assert model_id == 'Nanbeige/nanbeige3.5-pro-thinking'


def test_results_name_the_benchmark_and_open_ended_metrics_are_uncapped(
    tmp_path,
):
    log = (
        adapter.convert_rows([_row('Qwen3-0.6B (FC)', 'Qwen')], tmp_path, '123')
        .records[0]
        .eval_log
    )
    by_kind = {r.metric_config.metric_kind: r for r in log.evaluation_results}
    assert {r.evaluation_name for r in log.evaluation_results} == {'bfcl'}
    assert by_kind['rank'].metric_config.min_score == 1.0
    assert by_kind['rank'].metric_config.max_score == float('inf')
    assert by_kind['cost'].metric_config.max_score == float('inf')
    assert by_kind['accuracy'].metric_config.max_score == 100.0
    assert (
        by_kind['cost'].metric_config.additional_details['raw_evaluation_name']
        == 'bfcl.overall.total_cost_usd'
    )


def test_a_row_without_organization_is_a_failure(tmp_path):
    result = adapter.convert_rows([_row('Mystery (FC)', '')], tmp_path, '123')
    assert result.records == []
    assert len(result.failures) == 1

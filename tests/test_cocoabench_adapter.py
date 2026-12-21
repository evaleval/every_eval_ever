"""CocoaBench aggregate CSV rows to EEE records."""

from __future__ import annotations

from every_eval_ever.adapters.cocoabench import adapter


def _row(agent: str) -> dict[str, str]:
    return {
        'Agent': agent,
        'AccuracyPercent': '33.99',
        'Answered': '153',
        'Correct': '52',
        'Wrong': '101',
        'AvgTime_s': '693.7',
        'AvgCost_USD': '1.964',
        'TotalCost_USD': '300.559',
    }


def _convert(tmp_path, *agents: str):
    return adapter.convert_rows(
        [_row(agent) for agent in agents],
        adapter.DEFAULT_ROW_MAP,
        output_dir=tmp_path / 'data' / 'cocoabench',
        benchmark_version='1.0',
        eval_library_version='1.0',
        public_source_urls=[],
        benchmark_reference_urls=adapter.DEFAULT_BENCHMARK_REFERENCE_URLS,
        source_metadata_details={},
        retrieved_timestamp='123',
        evaluation_timestamp=None,
    )


def test_the_reasoning_tier_is_a_setting_not_part_of_the_id(tmp_path):
    result = _convert(tmp_path, 'OpenClaw w/ Claude-Sonnet-4.6-high')
    assert not result.failures
    record = result.records[0]
    info = record.eval_log.model_info
    assert info.id == 'anthropic/claude-sonnet-4.6'
    assert info.developer == 'anthropic'
    assert info.additional_details['reasoning_effort'] == 'high'
    assert (
        info.additional_details['raw_model_id']
        == 'anthropic/claude-sonnet-4.6-high'
    )
    assert (record.developer, record.model_name) == (
        'anthropic',
        'claude-sonnet-4.6',
    )


def test_an_agent_product_with_no_stated_model_is_a_failure(tmp_path):
    result = _convert(tmp_path, 'CodeX', 'Cocoa Agent w/ Gemini-3.1-pro')
    assert [r.eval_log.model_info.id for r in result.records] == [
        'google/gemini-3.1-pro'
    ]
    assert len(result.failures) == 1
    assert result.failures[0].source_record['Agent'] == 'CodeX'


def test_bounds_are_fixed_not_observed(tmp_path):
    log = (
        _convert(tmp_path, 'Cocoa Agent w/ Gemini-3.1-pro').records[0].eval_log
    )
    assert {r.evaluation_name for r in log.evaluation_results} == {'cocoabench'}
    for result in log.evaluation_results:
        config = result.metric_config
        if config.metric_kind == 'accuracy':
            assert config.max_score == 100.0
        else:
            assert config.max_score == float('inf')
        assert config.additional_details['raw_evaluation_name'].startswith(
            'cocoabench.overall.'
        )

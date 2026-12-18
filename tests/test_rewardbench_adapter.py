import pytest

from every_eval_ever.adapters.rewardbench.adapter import (
    V2_METRICS,
    V2_SOURCE_DATA,
    _make_eval_result,
    convert_rewardbench_v1_rows,
    extract_hf_model_id_from_html,
    model_identity,
    parse_score,
)


def test_random_baseline_is_recorded_as_non_failing_exclusion(tmp_path):
    random_row = {
        'Model': 'random',
        'Score': '50',
    }
    result = convert_rewardbench_v1_rows(
        [random_row],
        retrieved_timestamp='1234',
        output_dir=tmp_path / 'data' / 'reward-bench',
    )

    assert result.records == []
    assert result.failures == []
    assert len(result.exclusions) == 1
    assert result.exclusions[0].source_record == random_row
    result.raise_if_incomplete()


def test_invalid_metric_does_not_discard_other_model_metrics(tmp_path):
    row = {
        'Model': (
            '<a href="https://huggingface.co/example/model-a">Model A</a>'
        ),
        'Score': '75',
        'Chat': 'not-a-score',
    }
    result = convert_rewardbench_v1_rows(
        [row],
        retrieved_timestamp='1234',
        output_dir=tmp_path / 'data' / 'reward-bench',
    )

    assert len(result.records) == 1
    assert [
        metric.evaluation_name
        for metric in result.records[0].eval_log.evaluation_results
    ] == ['RewardBench']
    assert len(result.failures) == 1
    assert result.failures[0].source_record == {
        'model': row['Model'],
        'metric': 'Chat',
        'value': 'not-a-score',
    }
    assert result.records[0].developer == 'example'
    assert result.records[0].model_name == 'model-a'


def test_external_model_link_is_not_treated_as_hugging_face_id(tmp_path):
    row = {
        'Model': '<a href="https://openai.com/gpt-4">GPT-4</a>',
        'Score': '75',
    }

    result = convert_rewardbench_v1_rows(
        [row],
        retrieved_timestamp='1234',
        output_dir=tmp_path / 'data' / 'reward-bench',
    )

    assert result.failures == []
    assert result.records[0].developer == 'openai'
    assert result.records[0].model_name == 'GPT-4'
    assert result.records[0].eval_log.model_info.id == 'openai/GPT-4'


def test_closed_model_identifier_falls_back_to_display_name(tmp_path):
    row = {
        'Model': (
            '<a href="https://www.anthropic.com/claude">'
            'Anthropic/claude-3-opus</a>'
        ),
        'Score': '75',
    }

    result = convert_rewardbench_v1_rows(
        [row],
        retrieved_timestamp='1234',
        output_dir=tmp_path / 'data' / 'reward-bench',
    )

    assert result.failures == []
    assert result.records[0].developer == 'anthropic'
    assert result.records[0].model_name == 'claude-3-opus'
    assert result.records[0].eval_log.model_info.id == 'anthropic/claude-3-opus'


def test_hugging_face_id_extraction_rejects_external_and_lookalike_hosts():
    assert (
        extract_hf_model_id_from_html(
            '<a href="https://huggingface.co/example/model">Model</a>'
        )
        == 'example/model'
    )
    assert (
        extract_hf_model_id_from_html('<a href="/example/model">Model</a>')
        == 'example/model'
    )
    assert (
        extract_hf_model_id_from_html(
            '<a href="https://anthropic.com/claude">Claude</a>'
        )
        is None
    )
    assert (
        extract_hf_model_id_from_html(
            '<a href="https://huggingface.co.example.com/org/model">Model</a>'
        )
        is None
    )


def _row(model_html, **scores):
    return {'Model': model_html, 'Model Type': 'Seq. Classifier', **scores}


def _convert(rows, tmp_path):
    return convert_rewardbench_v1_rows(
        rows,
        retrieved_timestamp='1234',
        output_dir=tmp_path / 'data' / 'reward-bench',
    )


def test_v1_percentages_are_always_divided_by_100():
    assert parse_score('75') == 0.75
    # A percentage at or below 1 is still a percentage.
    assert parse_score('0.5') == 0.005
    with pytest.raises(ValueError):
        parse_score('150')


def test_metric_ids_are_qualified(tmp_path):
    row = _row(
        '<a href="https://huggingface.co/Qwen/Qwen-RM">Qwen/Qwen-RM</a>',
        Score='80',
        Chat='90',
        **{'Prior Sets (0.5 weight)': '60'},
    )
    [record] = _convert([row], tmp_path).records
    ids = {
        r.evaluation_name: r.metric_config.metric_id
        for r in record.eval_log.evaluation_results
    }
    assert ids == {
        'RewardBench': 'rewardbench.score',
        'Chat': 'accuracy',
        'Prior Sets (0.5 weight)': 'rewardbench.score',
    }
    info = record.eval_log.model_info
    assert (info.id, info.developer) == ('Qwen/Qwen-RM', 'alibaba')


def test_prior_sets_zero_is_excluded_as_not_run(tmp_path):
    row = _row(
        '<a href="https://huggingface.co/allenai/rm">allenai/rm</a>',
        Score='80',
        **{'Prior Sets (0.5 weight)': '0.0'},
    )
    result = _convert([row], tmp_path)
    assert [
        r.evaluation_name for r in result.records[0].eval_log.evaluation_results
    ] == ['RewardBench']
    assert len(result.exclusions) == 1
    assert result.failures == []


@pytest.mark.parametrize(
    'model_html',
    [
        'Cohere March 2024',
        'PoLL/gpt-3.5-turbo-0125_claude-3-sonnet-2024022...',
        'mystery-model',
    ],
)
def test_unattributable_display_names_go_to_the_failure_report(
    model_html, tmp_path
):
    result = _convert([_row(model_html, Score='80')], tmp_path)
    assert result.records == []
    assert len(result.failures) == 1


def test_ai2_result_file_links_are_filed_under_the_registry_org():
    assert model_identity(
        'ai2/tulu-2-7b-rm-v0.json...', 'ai2/tulu-2-7b-rm-v0.json'
    ) == ('allenai', 'tulu-2-7b-rm-v0')
    assert model_identity('gemini-1.5-flash-8b', None) == (
        'google',
        'gemini-1.5-flash-8b',
    )


def test_ties_has_no_stated_range():
    ties = next(spec for spec in V2_METRICS if spec.source_key == 'Ties')
    result = _make_eval_result(ties, -0.01, V2_SOURCE_DATA)
    config = result.metric_config
    assert config.min_score is None and config.max_score is None
    assert config.additional_details['bounds_status'] == 'unknown'
    assert config.metric_id == 'rewardbench-2.score'

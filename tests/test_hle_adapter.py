"""Unit tests for the Scale SEAL Humanity's Last Exam adapter."""

from __future__ import annotations

import json

from every_eval_ever.adapters.hle import adapter
from every_eval_ever.eval_types import EvaluationLog


def sample_rows() -> list[dict]:
    return [
        {
            'model': 'gemini-3.1-pro-preview (thinking high)',
            'version': '',
            'rank': 1,
            'score': 46.44,
            'confidenceInterval_upper': 1.96,
            'contaminationMessage': 'warning text',
            'company': 'google',
            'createdAt': '2026-04-10T15:51:06.000Z',
            'deprecated': False,
            'calibrationError': 51,
            'maxScore': 49.852,
        },
        {
            'model': 'claude-opus-4-7',
            'version': '',
            'rank': 6,
            'score': 36.2,
            'confidenceInterval_upper': 1.88,
            'company': 'anthropic',
            'createdAt': '2026-03-01T00:00:00.000Z',
            'deprecated': False,
            'calibrationError': 47,
            'maxScore': 49.852,
        },
        {
            'model': 'kimi-k2',
            'version': '',
            'rank': 30,
            'score': 12.0,
            'confidenceInterval_upper': 1.5,
            'company': 'moonshot',
            'createdAt': '2025-12-01T00:00:00.000Z',
            'deprecated': False,
            'calibrationError': None,
            'maxScore': 49.852,
        },
    ]


def test_missing_score_reports_failed_source_record_count():
    rows = sample_rows() + [
        {'model': 'broken-row', 'company': 'openai', 'score': None}
    ]

    try:
        adapter.make_logs(rows, retrieved_timestamp='123.0')
    except ValueError as exc:
        assert (
            'encountered 1 conversion issue(s) across 4 source record(s)'
            in str(exc)
        )
        assert 'row 3: missing score' in str(exc)
    else:
        raise AssertionError('expected an incomplete HLE row to fail')


def test_make_logs_validate_against_schema():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    assert len(bundles) == 3
    for log, _, _ in bundles:
        validated = EvaluationLog.model_validate(log.model_dump())
        assert validated.source_metadata.source_organization_name == 'Scale'
        assert validated.source_metadata.source_type.value == 'documentation'
        assert (
            validated.source_metadata.evaluator_relationship.value
            == 'third_party'
        )


def test_accuracy_confidence_interval_is_score_plus_minus_half_width():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    by_id = {b[0].model_info.id: b[0] for b in bundles}
    gemini = by_id['google/gemini-3.1-pro-preview']
    accuracy = next(
        r
        for r in gemini.evaluation_results
        if r.evaluation_result_id == 'hle/accuracy'
    )
    ci = accuracy.score_details.uncertainty.confidence_interval
    assert ci.lower == 46.44 - 1.96
    assert ci.upper == 46.44 + 1.96
    assert ci.confidence_level == 0.95


def test_calibration_error_optional_and_lower_is_better():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    by_id = {b[0].model_info.id: b[0] for b in bundles}

    claude = by_id['anthropic/claude-opus-4-7']
    calib = next(
        r
        for r in claude.evaluation_results
        if r.evaluation_result_id == 'hle/calibration_error'
    )
    assert calib.metric_config.lower_is_better is True
    assert calib.score_details.score == 47.0

    kimi = by_id['moonshotai/kimi-k2']
    calib_ids = {r.evaluation_result_id for r in kimi.evaluation_results}
    assert 'hle/calibration_error' not in calib_ids
    assert 'hle/accuracy' in calib_ids


def test_company_to_developer_mapping_is_applied():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    devs = {b[1] for b in bundles}
    assert 'moonshotai' in devs
    assert 'moonshot' not in devs


def test_evaluation_id_uses_sanitized_model_id():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    ids = {b[0].evaluation_id for b in bundles}
    assert 'hle/google_gemini-3.1-pro-preview-thinking-high/123.0' in ids


def test_duplicate_canonical_id_raises():
    rows = sample_rows() + [
        {
            'model': 'CLAUDE-OPUS-4-7',
            'company': 'anthropic',
            'score': 36.2,
            'rank': 6,
            'confidenceInterval_upper': 1.88,
        }
    ]
    try:
        adapter.make_logs(rows, retrieved_timestamp='123.0')
    except ValueError as exc:
        assert 'Duplicate model' in str(exc)
    else:
        raise AssertionError('expected duplicate-model-id failure')


def test_metric_config_uses_percent_scale_with_judge():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    log = bundles[0][0]
    accuracy = next(
        r
        for r in log.evaluation_results
        if r.evaluation_result_id == 'hle/accuracy'
    )
    assert accuracy.metric_config.min_score == 0.0
    assert accuracy.metric_config.max_score == 100.0
    assert accuracy.metric_config.metric_unit == 'percent'
    assert accuracy.metric_config.lower_is_better is False
    llm_scoring = json.loads(
        accuracy.metric_config.additional_details['llm_scoring']
    )
    judge = llm_scoring['judges'][0]
    assert judge['model_info']['id'] == adapter.JUDGE_MODEL_ID


def test_temperature_is_recorded_only_where_the_row_states_one():
    rows = sample_rows()
    rows[1]['contaminationMessage'] = (
        'Sampled at temperature = 1.0, top_p = 0.95.'
    )
    rows[2]['contaminationMessage'] = (
        'Sampled at 32K Tokens, temp = null (default temp)'
    )
    bundles = adapter.make_logs(rows, retrieved_timestamp='123.0')
    by_id = {b[0].model_info.id: b[0] for b in bundles}
    stated = by_id['anthropic/claude-opus-4-7'].evaluation_results[0]
    args = stated.generation_config.generation_args
    assert (args.temperature, args.top_p) == (1.0, 0.95)
    for model_id in ('google/gemini-3.1-pro-preview', 'moonshotai/kimi-k2'):
        for result in by_id[model_id].evaluation_results:
            assert result.generation_config is None
    methodology = bundles[0][0].source_metadata.additional_details[
        'sampling_methodology'
    ]
    assert 'temperature 0.0 when configurable' in methodology


def test_run_settings_leave_the_model_id():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    gemini = bundles[0][0]
    assert gemini.model_info.id == 'google/gemini-3.1-pro-preview'
    assert gemini.model_info.name == 'gemini-3.1-pro-preview'
    details = gemini.model_info.additional_details
    assert details['reasoning'] == 'true'
    assert details['reasoning_effort'] == 'high'
    assert details['raw_model_id'] == (
        'google/gemini-3.1-pro-preview-thinking-high'
    )
    assert details['raw_model_display_name'] == (
        'gemini-3.1-pro-preview (thinking high)'
    )


def test_display_names_split_settings_and_keep_shipped_names():
    cases = {
        'claude-opus-4-6 (Non-Thinking)': (
            'claude-opus-4-6',
            {'reasoning': 'false'},
        ),
        'claude-opus-4-6-thinking-max': (
            'claude-opus-4-6',
            {'reasoning': 'true', 'reasoning_effort': 'max'},
        ),
        'gpt-5.4-2026-03-05 (xhigh thinking)': (
            'gpt-5.4-2026-03-05',
            {'reasoning': 'true', 'reasoning_effort': 'xhigh'},
        ),
        'o3 (high) (April 2025)': (
            'o3 (April 2025)',
            {'reasoning_effort': 'high'},
        ),
        'Gemini 2.0 Flash Thinking (January 2025)': (
            'Gemini 2.0 Flash Thinking (January 2025)',
            {},
        ),
        'Claude 3.5 Sonnet (October 2024)': (
            'Claude 3.5 Sonnet (October 2024)',
            {},
        ),
        'gpt-5.1-thinking': ('gpt-5.1-thinking', {}),
        'Mistral Medium 3': ('Mistral Medium 3', {}),
    }
    for display, expected in cases.items():
        assert adapter.split_display_name(display) == expected, display


def test_two_settings_of_one_model_share_its_id():
    rows = sample_rows() + [
        {
            'model': 'claude-opus-4-7-thinking',
            'company': 'anthropic',
            'score': 40.0,
            'rank': 3,
        }
    ]
    bundles = adapter.make_logs(rows, retrieved_timestamp='123.0')
    claude = [b for b in bundles if b[0].model_info.id.startswith('anthropic')]
    assert {b[0].model_info.id for b in claude} == {'anthropic/claude-opus-4-7'}
    assert len({b[0].evaluation_id for b in claude}) == 2


def test_developer_is_the_registry_org():
    rows = sample_rows() + [
        {'model': 'glm-4p5', 'company': 'zai', 'score': 8.0, 'rank': 40}
    ]
    bundles = adapter.make_logs(rows, retrieved_timestamp='123.0')
    glm = next(b[0] for b in bundles if b[0].model_info.name == 'glm-4p5')
    assert glm.model_info.developer == 'zai'
    assert glm.model_info.id == 'zai/glm-4p5'


def test_evaluation_name_is_the_benchmark_and_metric_is_in_metric_id():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    results = bundles[0][0].evaluation_results
    assert {r.evaluation_name for r in results} == {'hle'}
    assert {r.metric_config.metric_id for r in results} == {
        'hle.accuracy',
        'hle.calibration_error',
    }


def test_judge_and_temperature_not_duplicated_in_additional_details():
    """The same reviewer asked us not to scatter judge_model/temperature
    across multiple additional_details fields. Judge info now lives only
    in metric_config.additional_details['llm_scoring']; temperature lives only in
    generation_config.generation_args.
    """
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    for log, _, _ in bundles:
        meta_extras = log.source_metadata.additional_details or {}
        assert 'judge_model' not in meta_extras
        assert 'temperature' not in meta_extras
        for result in log.evaluation_results:
            metric_extras = result.metric_config.additional_details or {}
            assert 'judge_model' not in metric_extras
            assert 'temperature' not in metric_extras
            source_extras = result.source_data.additional_details or {}
            assert 'judge_model' not in source_extras
            assert 'temperature' not in source_extras


def test_parse_rsc_payload_handles_minimal_chunk():
    rows_json = (
        '[{\\"model\\":\\"foo\\",\\"company\\":\\"openai\\",\\"rank\\":1,'
        '\\"score\\":12.3,\\"confidenceInterval_upper\\":0.5,'
        '\\"calibrationError\\":40}]'
    )
    html = (
        f'<html><script>self.__next_f.push([1,"{rows_json}"])</script></html>'
    )
    rows = adapter.parse_rsc_payload(html)
    assert rows == [
        {
            'model': 'foo',
            'company': 'openai',
            'rank': 1,
            'score': 12.3,
            'confidenceInterval_upper': 0.5,
            'calibrationError': 40,
        }
    ]


def test_parse_rsc_payload_raises_when_no_payload_present():
    try:
        adapter.parse_rsc_payload('<html><body>nothing here</body></html>')
    except ValueError as exc:
        assert 'No __next_f payload' in str(exc)
    else:
        raise AssertionError('expected ValueError for missing payload')

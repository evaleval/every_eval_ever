"""Unit tests for the MT-Bench adapter."""

from __future__ import annotations

import json

from every_eval_ever.adapters.mt_bench import adapter
from every_eval_ever.eval_types import EvaluationLog


def sample_rows() -> list[dict]:
    return [
        # Two complete sets of turn-1 + turn-2 judgments for two models.
        # gpt-4 averages: turn1=9.0, turn2=8.0, overall=8.5
        {
            'question_id': 81,
            'model': 'gpt-4',
            'judge': ['gpt-4', 'single-v1'],
            'score': 9,
            'turn': 1,
            'tstamp': 1687000000.0,
        },
        {
            'question_id': 81,
            'model': 'gpt-4',
            'judge': ['gpt-4', 'single-v1-multi-turn'],
            'score': 8,
            'turn': 2,
            'tstamp': 1687000010.0,
        },
        # vicuna-13b-v1.3 averages: turn1=6.0, turn2=4.0, overall=5.0
        {
            'question_id': 81,
            'model': 'vicuna-13b-v1.3',
            'judge': ['gpt-4', 'single-v1'],
            'score': 6,
            'turn': 1,
            'tstamp': 1687000020.0,
        },
        {
            'question_id': 81,
            'model': 'vicuna-13b-v1.3',
            'judge': ['gpt-4', 'single-v1-multi-turn'],
            'score': 4,
            'turn': 2,
            'tstamp': 1687000030.0,
        },
        # Score == -1 should be filtered (matches FastChat's show_result.py).
        {
            'question_id': 82,
            'model': 'gpt-4',
            'judge': ['gpt-4', 'single-v1'],
            'score': -1,
            'turn': 1,
            'tstamp': 1687000040.0,
        },
    ]


def test_missing_model_reports_failed_source_record_count():
    rows = sample_rows() + [{'question_id': 99, 'score': 5, 'turn': 1}]

    try:
        adapter.make_logs(rows, retrieved_timestamp='1234567890.0')
    except ValueError as exc:
        assert (
            'encountered 1 conversion issue(s) across 6 source record(s)'
            in str(exc)
        )
        assert 'JSONL row 6: missing model name' in str(exc)
    else:
        raise AssertionError('expected an incomplete MT-Bench row to fail')


def test_make_logs_validate_against_schema():
    bundles = adapter.make_logs(
        sample_rows(), retrieved_timestamp='1234567890.0'
    )
    assert len(bundles) == 2

    for log, _, _ in bundles:
        validated = EvaluationLog.model_validate(log.model_dump())
        assert validated.source_metadata.source_organization_name == 'LMSYS'
        assert validated.source_metadata.source_type.value == 'documentation'
        assert (
            validated.source_metadata.evaluator_relationship.value
            == 'third_party'
        )
        assert validated.eval_library.name == 'FastChat (llm_judge)'


def test_aggregation_matches_show_result_means():
    bundles = dict(
        (log.model_info.id, log)
        for log, _, _ in adapter.make_logs(
            sample_rows(), retrieved_timestamp='1234567890.0'
        )
    )

    gpt4 = bundles['openai/gpt-4']
    by_id = {r.evaluation_result_id: r for r in gpt4.evaluation_results}
    assert by_id['mt_bench/overall'].score_details.score == 8.5
    assert by_id['mt_bench/turn_1'].score_details.score == 9.0
    assert by_id['mt_bench/turn_2'].score_details.score == 8.0
    # The -1 score for question 82 must be filtered out.
    assert by_id['mt_bench/overall'].score_details.uncertainty.num_samples == 2


def test_metric_config_uses_one_to_ten_scale():
    bundles = adapter.make_logs(
        sample_rows(), retrieved_timestamp='1234567890.0'
    )
    log = bundles[0][0]
    overall = next(
        r
        for r in log.evaluation_results
        if r.evaluation_result_id == 'mt_bench/overall'
    )
    assert overall.metric_config.min_score == 1.0
    assert overall.metric_config.max_score == 10.0
    assert overall.metric_config.lower_is_better is False
    assert overall.metric_config.metric_kind == 'judge_score'
    assert overall.metric_config.metric_unit == 'points'
    llm_scoring = json.loads(
        overall.metric_config.additional_details['llm_scoring']
    )
    judge = llm_scoring['judges'][0]
    assert judge['model_info']['id'] == 'openai/gpt-4'


def test_fastchat_models_are_filed_under_their_publisher():
    bundles = adapter.make_logs(
        sample_rows(), retrieved_timestamp='1234567890.0'
    )
    by_id = {log.model_info.id: (log, dev) for log, dev, _ in bundles}
    vicuna, vicuna_dir = by_id['lmsys/vicuna-13b-v1.3']
    assert vicuna_dir == 'lmsys'
    assert vicuna.model_info.developer == 'lmsys'
    gpt4, gpt4_dir = by_id['openai/gpt-4']
    assert gpt4_dir == 'openai'


def test_namespace_is_the_hf_publisher_and_developer_the_registry_org():
    rows = [
        {**row, 'model': model}
        for model in ('Llama-2-7b-chat', 'chatglm-6b', 'nous-hermes-13b')
        for row in sample_rows()[:2]
    ]
    bundles = adapter.make_logs(rows, retrieved_timestamp='1')
    got = {
        log.model_info.id: (dev, log.model_info.developer)
        for log, dev, _ in bundles
    }
    assert got == {
        'meta-llama/Llama-2-7b-chat': ('meta-llama', 'meta'),
        'zai-org/chatglm-6b': ('zai-org', 'zai'),
        'NousResearch/nous-hermes-13b': ('NousResearch', 'nous-research'),
    }


def test_an_unattributable_model_is_reported_not_filed_under_unknown():
    rows = [{**row, 'model': 'mystery-model'} for row in sample_rows()[:2]]
    result = adapter.convert_logs(rows, retrieved_timestamp='1')
    assert result.records == []
    assert len(result.failures) == 1
    assert 'mystery-model' in result.failures[0].source_ref


def test_evaluation_id_is_keyed_on_source_content_not_retrieval_time():
    first = adapter.make_logs(sample_rows(), retrieved_timestamp='1')
    second = adapter.make_logs(
        list(reversed(sample_rows())), retrieved_timestamp='2'
    )
    ids = sorted(log.evaluation_id for log, _, _ in first)
    assert ids == sorted(log.evaluation_id for log, _, _ in second)
    assert all(i.startswith('mt-bench/') for i in ids)
    assert any(i.startswith('mt-bench/gpt-4/') for i in ids)

    changed = sample_rows()
    changed[0] = {**changed[0], 'score': 7}
    assert (
        sorted(
            log.evaluation_id
            for log, _, _ in adapter.make_logs(changed, retrieved_timestamp='1')
        )
        != ids
    )


def test_results_keep_source_names_until_the_registry_resolves_them():
    log = adapter.make_logs(sample_rows(), retrieved_timestamp='1')[0][0]
    names = {
        r.evaluation_result_id: r.evaluation_name
        for r in log.evaluation_results
    }
    if adapter.registry_metric_id() is None:
        assert {
            r.metric_config.metric_id for r in log.evaluation_results
        } == set(names)
    if adapter.evaluation_name_for('overall') == 'MT-Bench (overall)':
        assert names['mt_bench/overall'] == 'MT-Bench (overall)'


def test_source_data_url_contains_judgment_url():
    bundles = adapter.make_logs(
        sample_rows(), retrieved_timestamp='1234567890.0'
    )
    log = bundles[0][0]
    overall = log.evaluation_results[0]
    assert set(overall.source_data.url) == {
        adapter.JUDGMENT_URL,
        adapter.GITHUB_URL,
    }
    assert adapter.PAPER_URL not in overall.source_data.url
    assert (
        overall.source_data.additional_details['paper_url'] == adapter.PAPER_URL
    )
    assert overall.source_data.source_type == 'url'


def test_judge_model_not_duplicated_in_additional_details():
    """Per reviewer feedback on HF datastore PR (akornilo on #125): judge
    model info should live in metric_config.additional_details['llm_scoring']
    only, not be scattered across multiple additional_details bags. Mirrors
    the same guard added to the HLE adapter.
    """
    bundles = adapter.make_logs(
        sample_rows(), retrieved_timestamp='1234567890.0'
    )
    for log, _, _ in bundles:
        meta_extras = log.source_metadata.additional_details or {}
        assert 'judge_model' not in meta_extras
        assert 'judge_models_json' not in meta_extras
        for result in log.evaluation_results:
            metric_extras = result.metric_config.additional_details or {}
            assert 'judge_model' not in metric_extras
            assert 'judge_models_json' not in metric_extras
            source_extras = result.source_data.additional_details or {}
            assert 'judge_model' not in source_extras
            assert 'judge_models_json' not in source_extras
            # Sanity: judge IS in the prescribed slot.
            judges = json.loads(metric_extras['llm_scoring'])['judges']
            assert len(judges) == 1
            assert judges[0]['model_info']['id'] == 'openai/gpt-4'


def test_judge_prompt_templates_appear_only_once():
    """The verbatim FastChat template identifiers ('single-v1',
    'single-v1-multi-turn') previously appeared in BOTH source_metadata
    and metric_config additional_details. They should now appear in only
    one place — metric_config.additional_details — to avoid the same
    'scattered duplicates' issue akornilo flagged for judge_model.
    """
    bundles = adapter.make_logs(
        sample_rows(), retrieved_timestamp='1234567890.0'
    )
    for log, _, _ in bundles:
        meta_extras = log.source_metadata.additional_details or {}
        assert 'judge_prompt_templates_json' not in meta_extras
        for result in log.evaluation_results:
            metric_extras = result.metric_config.additional_details or {}
            assert 'judge_prompt_templates_json' in metric_extras

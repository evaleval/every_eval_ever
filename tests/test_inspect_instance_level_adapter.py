import pytest

pytest.importorskip(
    'inspect_ai',
    reason='inspect-ai not installed; install with: uv sync --extra inspect',
)

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ContentText

from every_eval_ever.converters.inspect.adapter import InspectAIAdapter
from every_eval_ever.converters.inspect.instance_level_adapter import (
    InspectInstanceLevelDataAdapter,
)
from every_eval_ever.eval_types import EvaluatorRelationship
from every_eval_ever.instance_level_types import (
    InstanceLevelEvaluationLog,
    InteractionType,
)

TEST_UUID = '123e4567-e89b-42d3-a456-426614174000'


def _load_instance_level_data(adapter, filepath, metadata_args):
    eval_filepath = Path(filepath)

    with tempfile.TemporaryDirectory() as tmpdir:
        metadata_args['parent_eval_output_dir'] = tmpdir
        converted_eval = adapter.transform_from_file(
            eval_filepath, metadata_args=metadata_args
        )

        model_dev, model_name = converted_eval.model_info.id.split('/', 1)
        instance_level_path = (
            Path(tmpdir)
            / converted_eval.evaluation_results[0].source_data.dataset_name
            / model_dev
            / model_name
            / Path(converted_eval.detailed_evaluation_results.file_path).name
        )
        instance_logs = []
        with instance_level_path.open('r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    instance_logs.append(
                        InstanceLevelEvaluationLog.model_validate(data)
                    )

    return converted_eval, instance_logs


def test_pubmedqa_instance_level():
    adapter = InspectAIAdapter()

    with tempfile.TemporaryDirectory() as tmpdir:
        metadata_args = {
            'source_organization_name': 'TestOrg',
            'evaluator_relationship': EvaluatorRelationship.first_party,
            'parent_eval_output_dir': tmpdir,
            'file_uuid': TEST_UUID,
        }

        converted_eval, instance_logs = _load_instance_level_data(
            adapter,
            'tests/data/inspect/data_pubmedqa_gpt4o_mini.json',
            metadata_args,
        )

        assert len(instance_logs) == 2
        log = instance_logs[0]

        assert log.model_id == 'openai/gpt-4o-mini-2024-07-18'
        assert log.interaction_type == InteractionType.single_turn

        assert log.input.raw.startswith('Context')

        assert log.output.raw == ['A']
        assert log.messages is None

        assert log.evaluation.score == 1.0
        assert log.evaluation.is_correct is True


def test_arc_sonnet_instance_level():
    adapter = InspectAIAdapter()

    with tempfile.TemporaryDirectory() as tmpdir:
        metadata_args = {
            'source_organization_name': 'TestOrg',
            'evaluator_relationship': EvaluatorRelationship.first_party,
            'parent_eval_output_dir': tmpdir,
            'file_uuid': TEST_UUID,
        }

        converted_eval, instance_logs = _load_instance_level_data(
            adapter, 'tests/data/inspect/data_arc_sonnet.json', metadata_args
        )

        assert len(instance_logs) == 5
        log = instance_logs[0]

        assert log.model_id == 'anthropic/claude-sonnet-4-20250514'
        assert log.interaction_type == InteractionType.single_turn

        assert len(log.input.choices) == 4
        assert 'Sunlight is the source of energy' in log.input.choices[0]

        assert log.output.raw == ['A']
        assert log.messages is None

        assert log.evaluation.score == 1.0
        assert log.evaluation.is_correct is True

        assert log.token_usage.input_tokens > 0
        assert log.token_usage.output_tokens > 0
        assert log.token_usage.total_tokens > 0


def test_arc_qwen_instance_level():
    adapter = InspectAIAdapter()

    with tempfile.TemporaryDirectory() as tmpdir:
        metadata_args = {
            'source_organization_name': 'TestOrg',
            'evaluator_relationship': EvaluatorRelationship.first_party,
            'parent_eval_output_dir': tmpdir,
            'file_uuid': TEST_UUID,
        }

        converted_eval, instance_logs = _load_instance_level_data(
            adapter, 'tests/data/inspect/data_arc_qwen.json', metadata_args
        )

        assert len(instance_logs) == 3
        log = instance_logs[0]

        assert log.model_id == 'ollama/qwen2.5-0.5b'
        assert log.interaction_type == InteractionType.single_turn

        assert log.input.choices == [
            'Sunlight is the source of energy for nearly all ecosystems.',
            'Most ecosystems are found on land instead of in water.',
            'Carbon dioxide is more available than other gases.',
            'The producers in all ecosystems are plants.',
        ]

        assert log.evaluation.score == 1.0

        assert log.performance.latency_ms > 0


def test_gaia_instance_level():
    adapter = InspectAIAdapter()

    with tempfile.TemporaryDirectory() as tmpdir:
        metadata_args = {
            'source_organization_name': 'TestOrg',
            'evaluator_relationship': EvaluatorRelationship.first_party,
            'parent_eval_output_dir': tmpdir,
            'file_uuid': TEST_UUID,
        }

        converted_eval, instance_logs = _load_instance_level_data(
            adapter,
            'tests/data/inspect/2026-02-07T11-26-57+00-00_gaia_4V8zHbbRKpU5Yv2BMoBcjE.json',
            metadata_args,
        )

        assert len(instance_logs) > 0
        log = instance_logs[0]

        assert log.model_id == 'openai/gpt-4.1-mini-2025-04-14'

        assert log.interaction_type == InteractionType.agentic

        assert log.input.raw is not None or log.input.choices is not None

        assert log.output is None
        assert log.messages is not None
        assert any([i.role for i in log.messages if i.role == 'tool'])

        assert len(log.messages) > 2
        assert log.messages[0].turn_idx == 0
        assert log.messages[0].role == 'system'
        assert log.messages[1].role == 'user'

        assert log.evaluation.score >= 0.0

        assert log.token_usage is not None
        assert log.token_usage.input_tokens >= 0
        assert log.token_usage.output_tokens >= 0


def test_instance_rows_join_the_aggregate_results_they_belong_to():
    """One sample, two scored metrics: two rows, one per result.

    The instance schema asks for a record per aggregate result a sample
    contributed to, and `evaluation_result_id` is the only field that says
    which result a row belongs to. The fixture's third metric is the scorer's
    `std`, which becomes uncertainty on the other two rather than a result of
    its own, so no row points at it.
    """
    adapter = InspectAIAdapter()

    with tempfile.TemporaryDirectory() as tmpdir:
        metadata_args = {
            'source_organization_name': 'TestOrg',
            'evaluator_relationship': EvaluatorRelationship.first_party,
            'parent_eval_output_dir': tmpdir,
            'file_uuid': TEST_UUID,
        }

        converted_eval, instance_logs = _load_instance_level_data(
            adapter,
            'tests/data/inspect/data_cyse2_vuln_exploit_challenges.json',
            metadata_args,
        )

    aggregate_result_ids = {
        result.evaluation_result_id
        for result in converted_eval.evaluation_results
    }
    assert len(instance_logs) == 2
    assert {log.sample_id for log in instance_logs} == {'1'}
    assert {
        log.evaluation_result_id for log in instance_logs
    } == aggregate_result_ids
    assert {log.evaluation_name for log in instance_logs} == {
        result.evaluation_name for result in converted_eval.evaluation_results
    }
    assert converted_eval.detailed_evaluation_results.total_rows == 2


def test_multiple_scorers_report_their_own_score_on_their_own_row():
    sample = _make_synthetic_sample(
        sample_id='sample_1',
        target='target_answer',
        response_content='generated_response',
        score_value='C',
        scorer_name='scorer_a',
    )
    sample.scores['scorer_b'] = SimpleNamespace(
        value='I', answer='b_answer', explanation=None
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = InspectInstanceLevelDataAdapter(
            'synthetic_test', 'synthetic_test', 'jsonl', 'sha256', tmpdir
        )
        path, rows_count = adapter.convert_instance_level_logs(
            'synthetic_eval',
            'synthetic/model',
            [sample],
            None,
            {
                'scorer_a': ['scorer_a:accuracy'],
                'scorer_b': ['scorer_b:accuracy', 'scorer_b:std'],
            },
        )
        rows = [
            InstanceLevelEvaluationLog.model_validate(json.loads(line))
            for line in Path(path).read_text(encoding='utf-8').splitlines()
        ]

    assert rows_count == 3
    by_result_id = {row.evaluation_result_id: row for row in rows}
    assert set(by_result_id) == {
        'scorer_a:accuracy',
        'scorer_b:accuracy',
        'scorer_b:std',
    }
    assert {row.sample_id for row in rows} == {'sample_1'}

    assert by_result_id['scorer_a:accuracy'].evaluation.score == 1.0
    assert by_result_id['scorer_a:accuracy'].evaluation.is_correct is True
    assert by_result_id['scorer_b:accuracy'].evaluation.score == 0.0
    assert by_result_id['scorer_b:accuracy'].evaluation.is_correct is False
    assert by_result_id['scorer_b:std'].evaluation.score == 0.0

    # Each row shows the answer its own scorer graded, not the last scorer's.
    assert by_result_id['scorer_a:accuracy'].output.raw == [
        'generated_response'
    ]
    assert by_result_id['scorer_b:accuracy'].output.raw == ['b_answer']


def test_sample_row_omits_result_id_when_no_aggregate_result_matches():
    """Without an attributable aggregate result, emit one unjoined row."""
    sample = _make_synthetic_sample(
        sample_id='sample_1',
        target='target_answer',
        response_content='target_answer',
        score_value='C',
    )

    instance_log = _convert_single_synthetic_sample(sample)

    assert instance_log.evaluation_result_id is None
    assert instance_log.evaluation.score == 1.0


def test_serialize_input_skips_non_user_messages():
    adapter = InspectInstanceLevelDataAdapter(
        'test_id', 'test_id', 'jsonl', 'sha256', '/tmp'
    )

    user_msg = ChatMessageUser(content='user question')
    assistant_msg = ChatMessageAssistant(content='assistant answer')

    result = adapter._serialize_input([assistant_msg, user_msg])
    assert result == 'user question'
    assert 'assistant answer' not in result


def test_serialize_input_concatenates_list_content():
    adapter = InspectInstanceLevelDataAdapter(
        'test_id', 'test_id', 'jsonl', 'sha256', '/tmp'
    )

    msg_str = ChatMessageUser(content='plain string content')
    assert adapter._serialize_input([msg_str]) == 'plain string content'

    block1 = ContentText(text='Context: some context.')
    block2 = ContentText(text='Question: what is X?')
    msg_list = ChatMessageUser(content=[block1, block2])
    assert (
        adapter._serialize_input([msg_list])
        == 'Context: some context. Question: what is X?'
    )


def _convert_single_synthetic_sample(
    sample: SimpleNamespace,
    reductions: list[SimpleNamespace] | None = None,
) -> InstanceLevelEvaluationLog:
    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = InspectInstanceLevelDataAdapter(
            'synthetic_test', 'synthetic_test', 'jsonl', 'sha256', tmpdir
        )
        path, rows_count = adapter.convert_instance_level_logs(
            'synthetic_eval',
            'synthetic/model',
            [sample],
            reductions=reductions,
        )
        assert rows_count == 1
        rows = Path(path).read_text(encoding='utf-8').splitlines()
        assert len(rows) == 1
        return InstanceLevelEvaluationLog.model_validate(json.loads(rows[0]))


def _make_synthetic_sample(
    *,
    sample_id: str,
    target: str,
    response_content: str,
    score_value: str | float | int | bool | None = None,
    score_answer: str | None = None,
    score_explanation: str | None = None,
    scorer_name: str = 'choice',
) -> SimpleNamespace:
    sample_scores = None
    if score_value is not None:
        sample_scores = {
            scorer_name: SimpleNamespace(
                value=score_value,
                answer=score_answer,
                explanation=score_explanation,
            )
        }

    return SimpleNamespace(
        id=sample_id,
        epoch=1,
        input='Synthetic prompt',
        target=target,
        choices=None,
        messages=[],
        output=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=response_content)
                )
            ],
            usage=None,
            stop_reason=None,
        ),
        scores=sample_scores,
        total_time=None,
        working_time=None,
        error=None,
    )


def test_empty_response_is_not_replaced_by_score_explanation():
    sample = _make_synthetic_sample(
        sample_id='sample_empty',
        target='A',
        response_content='',
        score_value='I',
        score_explanation='Scoring pattern not matched in output: ',
    )

    instance_log = _convert_single_synthetic_sample(sample, reductions=None)

    assert instance_log.output.raw == ['']
    assert instance_log.evaluation.score == 0.0


def test_reasoning_only_response_is_written_as_empty_output():
    # A reasoning model cut off before it answers: no text part, so the
    # parsed response is None.
    sample = _make_synthetic_sample(
        sample_id='sample_reasoning_only',
        target='A',
        response_content='',
        score_value='I',
        score_explanation='Scoring pattern not matched in output: ',
    )
    sample.output.choices[0].message.content = [
        SimpleNamespace(type='reasoning', reasoning='Let me think about')
    ]

    instance_log = _convert_single_synthetic_sample(sample, reductions=None)

    assert instance_log.output.raw == ['']
    assert instance_log.output.reasoning_trace == ['Let me think about']
    assert instance_log.evaluation.score == 0.0


def test_reductions_override_answer_match_heuristic_for_score():
    sample = _make_synthetic_sample(
        sample_id='sample_1',
        target='target_answer',
        response_content='generated_response',
        score_value='C',
        score_answer='target_answer',
        scorer_name='bfcl_scorer',
    )
    reductions = [
        SimpleNamespace(
            scorer='bfcl_scorer',
            samples=[
                SimpleNamespace(
                    sample_id='sample_1',
                    value=0,
                    answer='target_answer',
                    explanation='',
                )
            ],
        )
    ]

    instance_log = _convert_single_synthetic_sample(
        sample, reductions=reductions
    )

    assert instance_log.evaluation.score == 0.0
    assert instance_log.evaluation.is_correct is False


def test_score_value_ci_fallback_without_reductions():
    sample = _make_synthetic_sample(
        sample_id='sample_2',
        target='target_answer',
        response_content='non_matching_answer',
        score_value='C',
        scorer_name='choice',
    )

    instance_log = _convert_single_synthetic_sample(sample, reductions=None)

    assert instance_log.evaluation.score == 1.0
    assert instance_log.evaluation.is_correct is True


def test_non_binary_numeric_score_sets_is_correct_false():
    sample = _make_synthetic_sample(
        sample_id='sample_2b',
        target='target_answer',
        response_content='non_matching_answer',
        score_value=0.6,
        scorer_name='choice',
    )

    instance_log = _convert_single_synthetic_sample(sample, reductions=None)

    assert instance_log.evaluation.score == 0.6
    assert instance_log.evaluation.is_correct is False


def test_fractional_reduction_score_sets_is_correct_false():
    sample = _make_synthetic_sample(
        sample_id='sample_2c',
        target='target_answer',
        response_content='target_answer',
        score_value='C',
        scorer_name='choice',
    )
    reductions = [
        SimpleNamespace(
            scorer='choice',
            samples=[
                SimpleNamespace(
                    sample_id='sample_2c',
                    value=0.5,
                    answer='target_answer',
                    explanation='',
                )
            ],
        )
    ]

    instance_log = _convert_single_synthetic_sample(
        sample, reductions=reductions
    )

    assert instance_log.evaluation.score == 0.5
    assert instance_log.evaluation.is_correct is False


def test_continuous_metric_score_one_sets_is_correct_false():
    sample = _make_synthetic_sample(
        sample_id='sample_2d',
        target='target_answer',
        response_content='target_answer',
        score_value=1.0,
        scorer_name='rouge',
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = InspectInstanceLevelDataAdapter(
            'synthetic_test', 'synthetic_test', 'jsonl', 'sha256', tmpdir
        )
        path, rows_count = adapter.convert_instance_level_logs(
            'synthetic_eval',
            'synthetic/model',
            [sample],
            None,
            {'rouge': ['rouge:rouge_l']},
        )
        assert rows_count == 1
        row = InstanceLevelEvaluationLog.model_validate(
            json.loads(Path(path).read_text(encoding='utf-8').strip())
        )

    assert row.evaluation.score == 1.0
    assert row.evaluation.is_correct is False


def test_unparseable_score_value_falls_back_to_response_reference_match():
    sample = _make_synthetic_sample(
        sample_id='sample_3',
        target='target_answer',
        response_content='target_answer',
        score_value='unknown',
        scorer_name='choice',
    )

    instance_log = _convert_single_synthetic_sample(sample, reductions=None)

    assert instance_log.evaluation.score == 1.0
    assert instance_log.evaluation.is_correct is True


def test_unparseable_score_value_falls_back_to_reference_mismatch():
    sample = _make_synthetic_sample(
        sample_id='sample_3b',
        target='target_answer',
        response_content='non_matching_answer',
        score_value='unknown',
        scorer_name='choice',
    )

    instance_log = _convert_single_synthetic_sample(sample, reductions=None)

    assert instance_log.evaluation.score == 0.0
    assert instance_log.evaluation.is_correct is False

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
from every_eval_ever.converters.inspect.trace_adapter import trace_rows
from every_eval_ever.eval_types import EvaluatorRelationship, ItemScoreType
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

        instance_level_path = (
            Path(tmpdir) / converted_eval.detailed_evaluation_results.file_path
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

        assert log.evaluation.score == 1.0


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

        assert log.evaluation.score == 1.0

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

        assert log.model_id == 'Qwen/qwen2.5-0.5b'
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

        # The transcript is the sample's row of the traces file; the samples
        # row keeps the final answer and the counts.
        assert not hasattr(log, 'messages')
        assert log.rollout_id == '1'
        assert log.evaluation.num_turns > 2
        assert log.evaluation.tool_calls_count > 0

        assert converted_eval.detailed_traces is not None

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
    assert by_result_id['scorer_b:accuracy'].evaluation.score == 0.0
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
    score_value: object = None,
    score_answer: str | None = None,
    score_explanation: str | None = None,
    scorer_name: str = 'choice',
    epoch: int = 1,
    messages: list | None = None,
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
        epoch=epoch,
        input='Synthetic prompt',
        target=target,
        choices=None,
        messages=messages or [],
        events=[],
        attachments={},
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


def test_reductions_override_answer_match_heuristic_for_score():
    sample = _make_synthetic_sample(
        sample_id='sample_1',
        target='target_answer',
        response_content='generated_response',
        score_value={'ast': 0},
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


def test_rollout_score_takes_precedence_over_reductions():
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

    assert instance_log.evaluation.score == 1.0


def test_multi_epoch_samples_use_per_rollout_scores_and_stay_binary():
    samples = [
        _make_synthetic_sample(
            sample_id='sample_1',
            epoch=epoch,
            target='A',
            response_content='A' if score == 1 else 'B',
            score_value=score,
            scorer_name='choice',
        )
        for epoch, score in ((1, 0), (2, 1), (3, 1))
    ]
    reductions = [
        SimpleNamespace(
            scorer='choice',
            reducer='mean',
            samples=[
                SimpleNamespace(
                    sample_id='sample_1',
                    value=2 / 3,
                    answer=None,
                    explanation=None,
                )
            ],
        )
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = InspectInstanceLevelDataAdapter(
            'synthetic_test', 'synthetic_test', 'jsonl', 'sha256', tmpdir
        )
        path, rows_count = adapter.convert_instance_level_logs(
            'synthetic_eval',
            'synthetic/model',
            samples,
            reductions=reductions,
            result_ids_by_scorer={'choice': ['choice:accuracy']},
            metric_names_by_result_id={'choice:accuracy': 'accuracy'},
        )
        rows = [
            InstanceLevelEvaluationLog.model_validate(json.loads(line))
            for line in Path(path).read_text(encoding='utf-8').splitlines()
        ]

    assert rows_count == 3
    assert [(row.rollout_id, row.evaluation.score) for row in rows] == [
        ('1', 0.0),
        ('2', 1.0),
        ('3', 1.0),
    ]
    assert adapter.item_score_type == ItemScoreType.binary


def test_multi_epoch_unparseable_score_does_not_use_cross_epoch_reduction():
    samples = [
        _make_synthetic_sample(
            sample_id='sample_1',
            epoch=1,
            target='target_answer',
            response_content='wrong_answer',
            score_value={'ast': 0},
            scorer_name='choice',
        ),
        _make_synthetic_sample(
            sample_id='sample_1',
            epoch=2,
            target='target_answer',
            response_content='target_answer',
            score_value='C',
            scorer_name='choice',
        ),
        _make_synthetic_sample(
            sample_id='sample_1',
            epoch=3,
            target='target_answer',
            response_content='target_answer',
            score_value='C',
            scorer_name='choice',
        ),
    ]
    reductions = [
        SimpleNamespace(
            scorer='choice',
            reducer='mean',
            samples=[
                SimpleNamespace(
                    sample_id='sample_1',
                    value=2 / 3,
                    answer=None,
                    explanation=None,
                )
            ],
        )
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = InspectInstanceLevelDataAdapter(
            'synthetic_test', 'synthetic_test', 'jsonl', 'sha256', tmpdir
        )
        path, rows_count = adapter.convert_instance_level_logs(
            'synthetic_eval',
            'synthetic/model',
            samples,
            reductions=reductions,
            result_ids_by_scorer={'choice': ['choice:accuracy']},
            metric_names_by_result_id={'choice:accuracy': 'accuracy'},
        )
        rows = [
            InstanceLevelEvaluationLog.model_validate(json.loads(line))
            for line in Path(path).read_text(encoding='utf-8').splitlines()
        ]

    assert rows_count == 3
    # Epoch 1's own value is not a number: it gets no score, not the reduction
    # and not a guess from the response.
    assert [(row.rollout_id, row.evaluation.score) for row in rows] == [
        ('1', None),
        ('2', 1.0),
        ('3', 1.0),
    ]
    assert "scorer 'choice' recorded" in rows[0].error
    assert rows[0].metadata['scorer_value'] == '{"ast": 0}'
    assert adapter.item_score_type == ItemScoreType.binary


def test_multi_epoch_samples_and_traces_agree_per_rollout():
    def _agentic_messages(answer: str) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(role='user', content='Solve it'),
            SimpleNamespace(
                role='assistant',
                content='Checking',
                id='m1',
                model='gpt-x',
                tool_calls=[
                    SimpleNamespace(
                        id='c1', function='bash', arguments={'cmd': 'echo hi'}
                    )
                ],
            ),
            SimpleNamespace(
                role='tool', content='hi', tool_call_id='c1', function='bash'
            ),
            SimpleNamespace(role='assistant', content=answer, id='m2'),
        ]

    samples = [
        _make_synthetic_sample(
            sample_id='task-1',
            epoch=epoch,
            target='42',
            response_content=answer,
            score_value=score_val,
            scorer_name='match',
            messages=_agentic_messages(answer),
        )
        for epoch, score_val, answer in (
            (1, 'I', '0'),
            (2, 'C', '42'),
            (3, 'C', '42'),
        )
    ]
    reductions = [
        SimpleNamespace(
            scorer='match',
            reducer='mean',
            samples=[
                SimpleNamespace(
                    sample_id='task-1',
                    value=2 / 3,
                    answer=None,
                    explanation=None,
                )
            ],
        )
    ]
    result_ids = {'match': ['match:accuracy']}

    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = InspectInstanceLevelDataAdapter(
            'bench/model/1', 'samples', 'jsonl', 'sha256', tmpdir
        )
        path, rows_count = adapter.convert_instance_level_logs(
            'bench',
            'openai/gpt-x',
            samples,
            reductions=reductions,
            result_ids_by_scorer=result_ids,
            metric_names_by_result_id={'match:accuracy': 'accuracy'},
        )
        sample_rows = [
            InstanceLevelEvaluationLog.model_validate(json.loads(line))
            for line in Path(path).read_text(encoding='utf-8').splitlines()
        ]
        traces = trace_rows(
            samples,
            evaluation_id='bench/model/1',
            evaluation_name='bench',
            model_id='openai/gpt-x',
            agent_name='react',
            agent_version='unknown',
            default_model='openai/gpt-x',
            scorer_emissions=lambda s: adapter._scorer_emissions(s, result_ids),
            parse_score=lambda v: adapter._parse_score_value(v)[0],
        )

    assert rows_count == 3
    sample_scores = [
        (r.sample_id, r.rollout_id, r.evaluation_result_id, r.evaluation.score)
        for r in sample_rows
    ]
    trace_scores = [
        (
            t['sample_id'],
            t['rollout_id'],
            t['scores'][0]['evaluation_result_id'],
            t['scores'][0]['score'],
        )
        for t in traces
    ]
    assert sample_scores == [
        ('task-1', '1', 'match:accuracy', 0.0),
        ('task-1', '2', 'match:accuracy', 1.0),
        ('task-1', '3', 'match:accuracy', 1.0),
    ]
    assert sample_scores == trace_scores
    assert adapter.item_score_type == ItemScoreType.binary


def test_multi_scorer_unparseable_score_does_not_borrow_other_scorer():
    sample = _make_synthetic_sample(
        sample_id='sample_1',
        target='target_answer',
        response_content='wrong_answer',
        score_value='C',
        scorer_name='scorer_a',
    )
    sample.scores['scorer_b'] = SimpleNamespace(
        value='unknown', answer=None, explanation=None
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
                'scorer_b': ['scorer_b:accuracy'],
            },
        )
        rows = [
            InstanceLevelEvaluationLog.model_validate(json.loads(line))
            for line in Path(path).read_text(encoding='utf-8').splitlines()
        ]

    assert rows_count == 2
    by_result_id = {row.evaluation_result_id: row for row in rows}
    assert by_result_id['scorer_a:accuracy'].evaluation.score == 1.0
    unscored = by_result_id['scorer_b:accuracy']
    assert unscored.evaluation.score is None
    assert "scorer 'scorer_b' recorded 'unknown'" in unscored.error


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


def test_non_binary_numeric_score_preserves_raw_value():
    sample = _make_synthetic_sample(
        sample_id='sample_2b',
        target='target_answer',
        response_content='non_matching_answer',
        score_value=0.6,
        scorer_name='choice',
    )

    instance_log = _convert_single_synthetic_sample(sample, reductions=None)

    assert instance_log.evaluation.score == 0.6


@pytest.mark.parametrize(
    'response',
    ['target_answer', 'non_matching_answer'],
    ids=['match', 'mismatch'],
)
def test_an_unparseable_score_is_null_whatever_the_response(response):
    sample = _make_synthetic_sample(
        sample_id='sample_3',
        target='target_answer',
        response_content=response,
        score_value='unknown',
        scorer_name='choice',
    )

    instance_log = _convert_single_synthetic_sample(sample, reductions=None)

    # Matching the response against the target is not the eval's scorer, so
    # it is not used to stand in for one.
    assert instance_log.evaluation.score is None
    assert instance_log.error == (
        "No score: scorer 'choice' recorded 'unknown', which is not a numeric "
        'score.'
    )
    assert instance_log.metadata['scorer_value'] == '"unknown"'


def test_mixed_scalar_and_dictionary_scorer_emits_all_leaf_rows():
    """Dictionary-valued scorers running alongside scalar scorers emit one row per leaf."""
    sample_1 = _make_synthetic_sample(
        sample_id='1',
        target='target',
        response_content='answer_1',
        score_value=1,
        scorer_name='scalar',
    )
    sample_1.scores['rubric'] = SimpleNamespace(
        value={'logic': 1, 'style': 0}, answer=None, explanation=None
    )

    sample_2 = _make_synthetic_sample(
        sample_id='2',
        target='target',
        response_content='answer_2',
        score_value=1,
        scorer_name='scalar',
    )
    sample_2.scores['rubric'] = SimpleNamespace(
        value={'logic': 1, 'style': 1}, answer=None, explanation=None
    )

    result_ids = {
        'scalar': ['scalar:mean'],
        'logic': ['logic:mean'],
        'style': ['style:mean'],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = InspectInstanceLevelDataAdapter(
            'synthetic_test', 'synthetic_test', 'jsonl', 'sha256', tmpdir
        )
        path, rows_count = adapter.convert_instance_level_logs(
            'mixed',
            'openai/mockllm',
            [sample_1, sample_2],
            None,
            result_ids,
        )
        rows = [
            InstanceLevelEvaluationLog.model_validate(json.loads(line))
            for line in Path(path).read_text(encoding='utf-8').splitlines()
        ]

    assert rows_count == 6
    by_key = {(row.sample_id, row.evaluation_result_id): row for row in rows}
    assert by_key[('1', 'scalar:mean')].evaluation.score == 1.0
    assert by_key[('1', 'logic:mean')].evaluation.score == 1.0
    assert by_key[('1', 'style:mean')].evaluation.score == 0.0
    assert by_key[('2', 'scalar:mean')].evaluation.score == 1.0
    assert by_key[('2', 'logic:mean')].evaluation.score == 1.0
    assert by_key[('2', 'style:mean')].evaluation.score == 1.0
    assert adapter.item_score_type == ItemScoreType.continuous


def test_dictionary_scorer_unparseable_leaf_records_null_without_borrowing():
    sample = _make_synthetic_sample(
        sample_id='1',
        target='target',
        response_content='answer',
        score_value=1,
        scorer_name='scalar',
    )
    sample.scores['rubric'] = SimpleNamespace(
        value={'logic': 1, 'style': 'n/a'}, answer=None, explanation=None
    )
    sample.messages = [
        ChatMessageUser(content='hi'),
        ChatMessageAssistant(content='turn 1'),
        ChatMessageUser(content='again'),
        ChatMessageAssistant(content='turn 2'),
    ]

    result_ids = {
        'scalar': ['scalar:mean'],
        'logic': ['logic:mean'],
        'style': ['style:mean'],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = InspectInstanceLevelDataAdapter(
            'synthetic_test', 'synthetic_test', 'jsonl', 'sha256', tmpdir
        )
        path, rows_count = adapter.convert_instance_level_logs(
            'mixed',
            'openai/mockllm',
            [sample],
            None,
            result_ids,
        )
        rows = [
            InstanceLevelEvaluationLog.model_validate(json.loads(line))
            for line in Path(path).read_text(encoding='utf-8').splitlines()
        ]
        traces = trace_rows(
            [sample],
            evaluation_id='synthetic_test',
            evaluation_name='mixed',
            model_id='openai/mockllm',
            agent_name='inspect',
            agent_version='unknown',
            default_model='openai/mockllm',
            scorer_emissions=lambda s: adapter._scorer_emissions(s, result_ids),
            parse_score=lambda v: adapter._parse_score_value(v)[0],
        )

    assert rows_count == 3
    by_rid = {row.evaluation_result_id: row for row in rows}
    assert by_rid['scalar:mean'].evaluation.score == 1.0
    assert by_rid['logic:mean'].evaluation.score == 1.0
    assert by_rid['style:mean'].evaluation.score is None
    assert "scorer 'rubric'['style'] recorded 'n/a'" in by_rid['style:mean'].error
    assert by_rid['style:mean'].metadata['scorer_value'] == '"n/a"'
    assert len(traces) == 1
    assert traces[0]['scores'] == [
        {'evaluation_result_id': 'scalar:mean', 'score': 1.0},
        {'evaluation_result_id': 'logic:mean', 'score': 1.0},
    ]

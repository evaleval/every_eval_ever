"""How an Inspect sample's transcript becomes an ATIF trajectory."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace as NS

from every_eval_ever.converters.inspect.trace_adapter import (
    build_trace,
    interaction_type,
    is_agentic_sample,
    tool_call_count,
    trace_rows,
)
from every_eval_ever.trace_types import AtifTrajectory, TraceLog


def message(role: str, content='', **fields) -> NS:
    return NS(role=role, content=content, **fields)


def tool_call(call_id: str, function: str = 'bash', **arguments) -> NS:
    return NS(id=call_id, function=function, arguments=arguments)


def model_event(message_id: str, **usage) -> NS:
    return NS(
        event='model',
        timestamp=datetime(2026, 2, 7, 11, 27, tzinfo=timezone.utc),
        tools=[
            NS(
                name='bash',
                description='Run a shell command.',
                parameters={'type': 'object', 'properties': {'cmd': {}}},
            )
        ],
        output=NS(
            choices=[NS(message=NS(id=message_id))],
            usage=NS(**usage) if usage else None,
        ),
    )


def sample(messages: list[NS], **fields) -> NS:
    defaults = dict(id='task-1', epoch=1, events=[], attachments={}, scores={})
    return NS(messages=messages, **{**defaults, **fields})


def build(agentic_sample: NS) -> dict:
    trace = build_trace(
        agentic_sample,
        agent_name='react',
        agent_version='unknown',
        default_model='openai/gpt-x',
    )
    AtifTrajectory.model_validate(trace)
    return trace


def tool_using_sample(**fields) -> NS:
    return sample(
        [
            message('system', 'You are an agent.'),
            message('user', 'How many files are here?'),
            message(
                'assistant',
                'Listing.',
                id='m1',
                model='gpt-x-2026',
                tool_calls=[tool_call('c1', cmd='ls')],
            ),
            message('tool', 'a.txt', tool_call_id='c1', function='bash'),
            message('assistant', 'One.', id='m2', model='gpt-x-2026'),
        ],
        **fields,
    )


def test_messages_become_steps_and_tool_results_become_observations():
    trace = build(tool_using_sample())

    steps = trace['steps']
    assert [step['source'] for step in steps] == [
        'system',
        'user',
        'agent',
        'agent',
    ]
    assert [step['step_id'] for step in steps] == [1, 2, 3, 4]
    assert steps[2]['tool_calls'] == [
        {
            'tool_call_id': 'c1',
            'function_name': 'bash',
            'arguments': {'cmd': 'ls'},
        }
    ]
    assert steps[2]['observation'] == {
        'results': [{'content': 'a.txt', 'source_call_id': 'c1'}]
    }
    assert steps[3]['message'] == 'One.'
    assert trace['agent']['name'] == 'react'
    assert trace['agent']['model_name'] == 'openai/gpt-x'
    assert steps[2]['model_name'] == 'gpt-x-2026'


def test_a_tool_result_for_an_unrecorded_call_keeps_its_ids_on_a_system_step():
    trace = build(
        sample(
            [
                message('user', 'go'),
                message('tool', 'late', tool_call_id='gone', function='bash'),
            ]
        )
    )

    orphan = trace['steps'][1]
    assert orphan['source'] == 'system'
    assert orphan['observation']['results'] == [
        {
            'content': 'late',
            'extra': {'tool_call_id': 'gone', 'function_name': 'bash'},
        }
    ]


def test_a_tool_error_is_kept_beside_the_result():
    messages = tool_using_sample().messages
    messages[3].error = NS(type='timeout', message='took too long')

    result = build(sample(messages))['steps'][2]['observation']['results'][0]

    assert result['extra'] == {
        'error': {'type': 'timeout', 'message': 'took too long'}
    }


def test_step_metrics_and_tool_definitions_come_from_the_model_call():
    trace = build(
        tool_using_sample(
            events=[
                model_event(
                    'm1',
                    input_tokens=100,
                    output_tokens=10,
                    total_tokens=140,
                    input_tokens_cache_read=30,
                    input_tokens_cache_write=None,
                    reasoning_tokens=4,
                ),
                model_event(
                    'm2', input_tokens=200, output_tokens=5, total_tokens=205
                ),
            ]
        )
    )

    first, second = trace['steps'][2], trace['steps'][3]
    # The prompt is everything that was not output, whichever way the provider
    # counts cached tokens; Inspect's own figures stay in `extra`.
    assert first['metrics'] == {
        'prompt_tokens': 130,
        'completion_tokens': 10,
        'cached_tokens': 30,
        'extra': {
            'input_tokens': 100,
            'reasoning_tokens': 4,
            'total_tokens': 140,
        },
    }
    assert first['timestamp'] == '2026-02-07T11:27:00+00:00'
    assert second['metrics']['prompt_tokens'] == 200
    assert trace['final_metrics'] == {
        'total_steps': 4,
        'total_prompt_tokens': 330,
        'total_completion_tokens': 15,
        'total_cached_tokens': 30,
    }
    assert trace['agent']['tool_definitions'] == [
        {
            'type': 'function',
            'function': {
                'name': 'bash',
                'description': 'Run a shell command.',
                'parameters': {'type': 'object', 'properties': {'cmd': {}}},
            },
        }
    ]


def test_a_log_without_events_reports_no_metrics():
    trace = build(tool_using_sample())

    assert 'final_metrics' not in trace
    assert all('metrics' not in step for step in trace['steps'])
    assert 'tool_definitions' not in trace['agent']


def test_reasoning_is_separated_and_redacted_reasoning_is_not_invented():
    visible = NS(type='reasoning', reasoning='think', redacted=False, summary=None)
    hidden = NS(type='reasoning', reasoning='ENCRYPTED', redacted=True, summary=None)
    summarised = NS(type='reasoning', reasoning='ENC', redacted=True, summary='gist')
    text = NS(type='text', text='answer')

    def assistant_step(*parts: NS) -> dict:
        return build(
            sample(
                [
                    message('user', 'q'),
                    message(
                        'assistant',
                        list(parts),
                        id='m1',
                        model=None,
                        tool_calls=[tool_call('c1')],
                    ),
                ]
            )
        )['steps'][1]

    assert assistant_step(visible, text)['reasoning_content'] == 'think'
    assert assistant_step(visible, text)['message'] == 'answer'
    assert assistant_step(summarised, text)['reasoning_content'] == 'gist'
    redacted = assistant_step(hidden, text)
    assert 'reasoning_content' not in redacted
    assert redacted['extra'] == {
        'omitted_content': [{'type': 'reasoning', 'reason': 'redacted'}]
    }


def test_images_are_referenced_by_url_and_inline_data_is_not_embedded():
    def user_step(image: str) -> dict:
        return build(
            sample(
                [
                    message(
                        'user',
                        [
                            NS(type='text', text='What is this?'),
                            NS(type='image', image=image),
                        ],
                    ),
                    message(
                        'assistant',
                        'A cat.',
                        id='m1',
                        model=None,
                        tool_calls=[tool_call('c1')],
                    ),
                ]
            )
        )['steps'][0]

    linked = user_step('https://example.org/cat.png')
    assert linked['message'] == [
        {'type': 'text', 'text': 'What is this?'},
        {
            'type': 'image',
            'source': {
                'media_type': 'image/png',
                'path': 'https://example.org/cat.png',
            },
        },
    ]

    inline = user_step('data:image/png;base64,AAAA')
    assert inline['message'] == 'What is this?'
    assert inline['extra'] == {
        'omitted_content': [{'type': 'image', 'reason': 'inline data'}]
    }


def test_attachment_references_are_resolved():
    trace = build(
        sample(
            [
                message('user', 'attachment://abc'),
                message(
                    'assistant',
                    'ok',
                    id='m1',
                    model=None,
                    tool_calls=[tool_call('c1')],
                ),
                message('tool', 'attachment://missing', tool_call_id='c1'),
            ],
            attachments={'abc': 'the long prompt'},
        )
    )

    assert trace['steps'][0]['message'] == 'the long prompt'
    # A reference the log does not hold is kept as written, not dropped.
    assert (
        trace['steps'][1]['observation']['results'][0]['content']
        == 'attachment://missing'
    )


def conversation() -> NS:
    return sample(
        [
            message('user', 'Guess a word.'),
            message('assistant', 'CRANE', id='m1'),
            message('user', 'Two letters match.'),
            message('assistant', 'CLASP', id='m2'),
        ],
        id='game-1',
    )


def test_only_samples_that_used_a_tool_are_agentic():
    chat = sample([message('user', 'hi'), message('assistant', 'hello', id='m')])
    unanswered_call = sample(
        [
            message('user', 'go'),
            message('assistant', '', id='m', tool_calls=[tool_call('c1')]),
        ]
    )

    assert is_agentic_sample(tool_using_sample()) is True
    assert is_agentic_sample(chat) is False
    assert interaction_type(tool_using_sample()) == 'agentic'
    assert interaction_type(unanswered_call) == 'agentic'
    assert interaction_type(conversation()) == 'multi_turn'
    assert interaction_type(chat) == 'single_turn'
    assert tool_call_count(tool_using_sample()) == 1
    assert tool_call_count(conversation()) == 0


def test_a_conversation_without_tools_gets_a_trace_row():
    (row,) = trace_rows(
        [conversation()],
        evaluation_id='bench/model/1',
        evaluation_name='bench',
        model_id='openai/gpt-x',
        agent_name='generate',
        agent_version='unknown',
        default_model='openai/gpt-x',
    )

    TraceLog.model_validate(row)
    assert (row['sample_id'], row['rollout_id']) == ('game-1', '1')
    assert [
        (step['source'], step['message']) for step in row['trace']['steps']
    ] == [
        ('user', 'Guess a word.'),
        ('agent', 'CRANE'),
        ('user', 'Two letters match.'),
        ('agent', 'CLASP'),
    ]


def test_rows_carry_the_epoch_and_the_epochs_own_scores():
    epochs = [
        tool_using_sample(epoch=epoch, scores={'match': NS(value=value)})
        for epoch, value in ((1, 'C'), (2, 'I'))
    ]
    chat = sample([message('user', 'hi'), message('assistant', 'yo', id='m')])

    rows = trace_rows(
        [*epochs, chat],
        evaluation_id='bench/model/1',
        evaluation_name='bench',
        model_id='openai/gpt-x',
        agent_name='react',
        agent_version='unknown',
        default_model='openai/gpt-x',
        scorer_emissions=lambda s: [('match:accuracy', 'match')],
        parse_score=lambda value: {'C': 1.0, 'I': 0.0}.get(value),
    )

    assert [(row['sample_id'], row['rollout_id']) for row in rows] == [
        ('task-1', '1'),
        ('task-1', '2'),
    ]
    assert [row['scores'] for row in rows] == [
        [{'evaluation_result_id': 'match:accuracy', 'score': 1.0}],
        [{'evaluation_result_id': 'match:accuracy', 'score': 0.0}],
    ]
    for row in rows:
        TraceLog.model_validate(row)


def test_an_unparseable_score_is_left_out_rather_than_guessed():
    rows = trace_rows(
        [tool_using_sample(scores={'judge': NS(value='partially')})],
        evaluation_id='bench/model/1',
        evaluation_name='bench',
        model_id='openai/gpt-x',
        agent_name='react',
        agent_version='unknown',
        default_model=None,
        scorer_emissions=lambda s: [('judge:mean', 'judge')],
        parse_score=lambda value: None,
    )

    assert rows[0]['scores'] is None

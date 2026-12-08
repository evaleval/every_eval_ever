"""Unit tests for ``every_eval_ever.helpers.traces``."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from jsonschema import Draft7Validator

from every_eval_ever.helpers.traces import (
    steps_from_messages,
    trace_from_messages,
    write_traces,
)
from every_eval_ever.schema import get_schema_version, schema_json
from every_eval_ever.trace_types import TraceLog

TRACE_SCHEMA = Draft7Validator(schema_json('trace.schema.json'))


def _validate_trace_row(messages: list[Any]) -> dict[str, Any]:
    trace = trace_from_messages(
        messages,
        agent_name='test-agent',
        agent_version='1.0',
        model_name='dev/model',
    )
    row = {
        'schema_version': get_schema_version(),
        'run_uuid': '550e8400-e29b-41d4-a716-446655440000',
        'evaluation_id': 'bench/dev_model/123',
        'model_id': 'dev/model',
        'sample_id': 'sample-1',
        'trace': trace,
    }
    assert list(TRACE_SCHEMA.iter_errors(row)) == []
    TraceLog.model_validate(row)
    return trace


def _assistant_calls(*call_ids: str) -> dict[str, Any]:
    return {
        'role': 'assistant',
        'content': '',
        'tool_calls': [
            {'id': cid, 'name': 'bash', 'arguments': {'cmd': f'run {cid}'}}
            for cid in call_ids
        ],
    }


@pytest.mark.parametrize('tool_call_id', ['c1', ['c1'], ('c1',)])
def test_single_matched_tool_call_id_sets_source_call_id_without_extra(
    tool_call_id: Any,
):
    messages = [
        {'role': 'user', 'content': 'go'},
        _assistant_calls('c1'),
        {'role': 'tool', 'content': 'ok', 'tool_call_id': tool_call_id},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert len(step_ids) == len(messages)
    assert step_ids == [1, 2, 2]
    assert steps[1]['observation']['results'] == [
        {'content': 'ok', 'source_call_id': 'c1'}
    ]


@pytest.mark.parametrize('tool_call_id', ['missing', ['missing'], ('missing',)])
def test_single_unmatched_tool_call_id_creates_system_step_with_extra(
    tool_call_id: Any,
):
    messages = [
        {'role': 'user', 'content': 'go'},
        {'role': 'tool', 'content': 'stray', 'tool_call_id': tool_call_id},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert len(step_ids) == len(messages)
    assert step_ids == [1, 2]
    assert steps[1] == {
        'step_id': 2,
        'source': 'system',
        'message': '',
        'observation': {
            'results': [
                {'content': 'stray', 'extra': {'tool_call_id': ['missing']}}
            ]
        },
    }


@pytest.mark.parametrize('tool_call_id', [None, '', [], (), ['', None]])
def test_empty_or_absent_tool_call_id_omits_source_call_id_and_extra(
    tool_call_id: Any,
):
    messages = [
        {'role': 'user', 'content': 'go'},
        {'role': 'tool', 'content': 'output', 'tool_call_id': tool_call_id},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert len(step_ids) == len(messages)
    assert step_ids == [1, 2]
    assert steps[1]['observation']['results'] == [{'content': 'output'}]


@pytest.mark.parametrize(
    'tool_call_id',
    [['c1', 'c2'], ('c1', 'c2')],
)
def test_multiple_matched_ids_on_same_step_preserve_all_ids_in_extra(
    tool_call_id: Any,
):
    messages = [
        {'role': 'user', 'content': 'run both'},
        _assistant_calls('c1', 'c2'),
        {'role': 'tool', 'content': 'combined', 'tool_call_id': tool_call_id},
        {'role': 'assistant', 'content': 'done'},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert len(step_ids) == len(messages)
    assert step_ids == [1, 2, 2, 3]
    assert steps[1]['observation']['results'] == [
        {
            'content': 'combined',
            'source_call_id': 'c1',
            'extra': {'tool_call_id': ['c1', 'c2']},
        }
    ]


def test_multiple_ids_as_single_pass_iterator_preserve_all_ids():
    messages = [
        {'role': 'user', 'content': 'run both'},
        _assistant_calls('c1', 'c2'),
        {
            'role': 'tool',
            'content': 'combined',
            'tool_call_id': iter(['c1', 'c2']),
        },
    ]

    steps, step_ids = steps_from_messages(messages)
    assert step_ids == [1, 2, 2]
    assert steps[1]['observation']['results'] == [
        {
            'content': 'combined',
            'source_call_id': 'c1',
            'extra': {'tool_call_id': ['c1', 'c2']},
        }
    ]


def test_multiple_ids_matched_across_different_steps_attach_to_first_match():
    messages = [
        {'role': 'user', 'content': 'go'},
        _assistant_calls('c1'),
        _assistant_calls('c2'),
        {'role': 'tool', 'content': 'both', 'tool_call_id': ['c1', 'c2']},
        {'role': 'assistant', 'content': 'finished'},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert len(step_ids) == len(messages)
    assert step_ids == [1, 2, 3, 2, 4]
    assert steps[1]['observation']['results'] == [
        {
            'content': 'both',
            'source_call_id': 'c1',
            'extra': {'tool_call_id': ['c1', 'c2']},
        }
    ]
    assert 'observation' not in steps[2]


@pytest.mark.parametrize(
    ('call_ids', 'expected_source_id'),
    [
        (['c1', 'unknown'], 'c1'),
        (['unknown', 'c2'], 'c2'),
        (['unknown-1', 'c2', 'unknown-2'], 'c2'),
    ],
)
def test_partially_matched_multiple_ids_preserve_order_and_unmatched_ids(
    call_ids: list[str],
    expected_source_id: str,
):
    messages = [
        {'role': 'user', 'content': 'go'},
        _assistant_calls('c1', 'c2'),
        {'role': 'tool', 'content': 'partial', 'tool_call_id': call_ids},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert len(step_ids) == len(messages)
    assert step_ids == [1, 2, 2]
    assert steps[1]['observation']['results'] == [
        {
            'content': 'partial',
            'source_call_id': expected_source_id,
            'extra': {'tool_call_id': call_ids},
        }
    ]


def test_multiple_unmatched_ids_create_system_step_with_all_ids():
    messages = [
        {'role': 'user', 'content': 'go'},
        _assistant_calls('c1'),
        {'role': 'tool', 'content': 'orphan', 'tool_call_id': ['u1', 'u2']},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert len(step_ids) == len(messages)
    assert step_ids == [1, 2, 3]
    assert 'observation' not in steps[1]
    assert steps[2] == {
        'step_id': 3,
        'source': 'system',
        'message': '',
        'observation': {
            'results': [
                {'content': 'orphan', 'extra': {'tool_call_id': ['u1', 'u2']}}
            ]
        },
    }


@pytest.mark.parametrize(
    'duplicate_ids',
    [['c1', 'c1'], ['c1', 'c2', 'c1']],
)
def test_duplicate_tool_call_ids_are_preserved_without_loss(
    duplicate_ids: list[str],
):
    messages = [
        {'role': 'user', 'content': 'go'},
        _assistant_calls('c1', 'c2'),
        {'role': 'tool', 'content': 'dup', 'tool_call_id': duplicate_ids},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert len(step_ids) == len(messages)
    assert step_ids == [1, 2, 2]
    assert steps[1]['observation']['results'] == [
        {
            'content': 'dup',
            'source_call_id': 'c1',
            'extra': {'tool_call_id': duplicate_ids},
        }
    ]


def test_empty_entries_alongside_single_matched_id_are_dropped():
    messages = [
        {'role': 'user', 'content': 'go'},
        _assistant_calls('c1'),
        {'role': 'tool', 'content': 'ok', 'tool_call_id': ['', 'c1', None]},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert step_ids == [1, 2, 2]
    assert steps[1]['observation']['results'] == [
        {'content': 'ok', 'source_call_id': 'c1'}
    ]


@pytest.mark.parametrize(
    ('raw_ids', 'expected_extra'),
    [
        (['c1', 123], ['c1', 123]),
        ([123, 'c1'], [123, 'c1']),
        ([{'raw': 1}, 'c1'], [{'raw': 1}, 'c1']),
    ],
)
def test_non_string_ids_alongside_matched_id_do_not_crash_and_are_preserved(
    raw_ids: list[Any],
    expected_extra: list[Any],
):
    messages = [
        {'role': 'user', 'content': 'go'},
        _assistant_calls('c1'),
        {'role': 'tool', 'content': 'mixed', 'tool_call_id': raw_ids},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert step_ids == [1, 2, 2]
    assert steps[1]['observation']['results'] == [
        {
            'content': 'mixed',
            'source_call_id': 'c1',
            'extra': {'tool_call_id': expected_extra},
        }
    ]


@pytest.mark.parametrize(
    ('raw_ids', 'expected_extra'),
    [
        (123, [123]),
        ([123], [123]),
        ([{'raw': 1}], [{'raw': 1}]),
    ],
)
def test_unmatched_non_string_ids_fall_back_to_system_step_and_validate(
    raw_ids: Any,
    expected_extra: list[Any],
):
    messages = [
        {'role': 'user', 'content': 'go'},
        {'role': 'tool', 'content': 'weird', 'tool_call_id': raw_ids},
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert step_ids == [1, 2]
    assert steps[1]['observation']['results'] == [
        {'content': 'weird', 'extra': {'tool_call_id': expected_extra}}
    ]


def test_extra_tool_call_id_list_is_copied_not_aliased():
    source_ids = ['c1', 'c2']
    messages = [
        {'role': 'user', 'content': 'go'},
        _assistant_calls('c1', 'c2'),
        {'role': 'tool', 'content': 'ok', 'tool_call_id': source_ids},
    ]

    steps, _ = steps_from_messages(messages)
    source_ids.append('mutated')

    assert steps[1]['observation']['results'][0]['extra'] == {
        'tool_call_id': ['c1', 'c2']
    }


def test_object_messages_with_multiple_tool_call_ids_work():
    messages = [
        SimpleNamespace(role='user', content='go'),
        SimpleNamespace(
            role='assistant',
            content='',
            tool_calls=[
                SimpleNamespace(id='c1', name='search', arguments='{"q": "a"}'),
                SimpleNamespace(id='c2', name='search', arguments='{"q": "b"}'),
            ],
        ),
        SimpleNamespace(
            role='tool',
            content='results',
            tool_call_id=('c1', 'c2'),
        ),
    ]

    steps, step_ids = steps_from_messages(messages)
    _validate_trace_row(messages)

    assert step_ids == [1, 2, 2]
    assert steps[1]['observation']['results'] == [
        {
            'content': 'results',
            'source_call_id': 'c1',
            'extra': {'tool_call_id': ['c1', 'c2']},
        }
    ]


@pytest.mark.parametrize(
    ('arguments', 'expected_args', 'wrapped'),
    [
        ({'cmd': 'ls'}, {'cmd': 'ls'}, False),
        ('{"cmd": "ls"}', {'cmd': 'ls'}, False),
        (None, {}, False),
        ('*** Begin Patch', {'input': '*** Begin Patch'}, True),
        ('["a", "b"]', {'input': '["a", "b"]'}, True),
        (42, {'input': 42}, True),
    ],
)
def test_wrapped_and_object_tool_arguments_validate_under_trace_log(
    arguments: Any,
    expected_args: dict[str, Any],
    wrapped: bool,
):
    messages = [
        {'role': 'user', 'content': 'patch'},
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [
                {'id': 'c1', 'name': 'apply_patch', 'arguments': arguments}
            ],
        },
        {'role': 'tool', 'content': 'done', 'tool_call_id': ['c1']},
    ]

    trace = _validate_trace_row(messages)
    (tool_call,) = trace['steps'][1]['tool_calls']
    assert tool_call['arguments'] == expected_args
    if wrapped:
        assert tool_call['extra'] == {'arguments_wrapped': True}
    else:
        assert 'extra' not in tool_call


def test_multi_id_trace_round_trips_through_write_traces(tmp_path: Path):
    messages = [
        {'role': 'user', 'content': 'go'},
        _assistant_calls('c1', 'c2'),
        {'role': 'tool', 'content': 'both', 'tool_call_id': ['c1', 'c2']},
        {'role': 'tool', 'content': 'stray', 'tool_call_id': ['u1', 'u2']},
        {'role': 'assistant', 'content': 'all done'},
    ]
    row = {
        'schema_version': get_schema_version(),
        'run_uuid': '550e8400-e29b-41d4-a716-446655440000',
        'evaluation_id': 'bench/dev_model/123',
        'model_id': 'dev/model',
        'sample_id': 'sample-1',
        'trace': trace_from_messages(
            messages, agent_name='test-agent', agent_version='1.0'
        ),
    }

    output = tmp_path / 'trace.jsonl'
    digest, count = write_traces([row], output)

    assert len(digest) == 64
    assert count == 1
    written = json.loads(output.read_text(encoding='utf-8').strip())
    TraceLog.model_validate(written)
    assert written['trace']['steps'][1]['observation']['results'] == [
        {
            'content': 'both',
            'source_call_id': 'c1',
            'extra': {'tool_call_id': ['c1', 'c2']},
        }
    ]
    assert written['trace']['steps'][2]['observation']['results'] == [
        {'content': 'stray', 'extra': {'tool_call_id': ['u1', 'u2']}}
    ]

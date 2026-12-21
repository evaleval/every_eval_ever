"""Write an Inspect log's multi-call samples as rows of the traces file.

Each Inspect sample is one rollout: one epoch of one dataset sample. A sample
that took more than one model call, or used a tool, becomes one row of the
traces file, carrying its messages, tool calls and tool results as the steps
of an ATIF trajectory.

Inspect types are read by attribute so the module works across Inspect
versions without importing its event classes.
"""

from __future__ import annotations

import mimetypes
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from types import SimpleNamespace
from typing import Any

from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.helpers.traces import ATIF_VERSION, trace_provenance

_ATTACHMENT_PREFIX = 'attachment://'
_ROLE_SOURCES = {'system': 'system', 'user': 'user', 'assistant': 'agent'}
_IMAGE_MEDIA_TYPES = frozenset(
    {'image/jpeg', 'image/png', 'image/gif', 'image/webp'}
)
_URL_SCHEMES = ('http://', 'https://')

# Yields (evaluation_result_id, scorer_name[, value_key]) tuples a sample is scored under.
ScorerEmissions = Callable[
    [Any],
    Iterable[
        tuple[str | None, str | None]
        | tuple[str | None, str | None, str | None]
    ],
]
# Parses an Inspect score value to a float, or None when it is not numeric.
ScoreParser = Callable[[Any], float | None]


def is_agentic_sample(sample: Any) -> bool:
    """True when the sample's transcript contains a tool call or tool result."""
    for message in getattr(sample, 'messages', None) or []:
        if getattr(message, 'role', None) == 'tool':
            return True
        if getattr(message, 'tool_calls', None):
            return True
    return False


def sample_offered_tools(sample: Any) -> bool:
    """True when any model event on the sample offered tools to the model."""
    for event in _flat_events(getattr(sample, 'events', None) or []):
        if getattr(event, 'event', None) != 'model':
            continue
        if getattr(event, 'tools', None):
            return True
    return False


def is_multi_call_run(samples: Sequence[Any]) -> bool:
    """True when a run is multi-turn or agentic at the run level.

    Any sample that used tools, took more than one assistant turn, or was
    offered tools makes the run emit traces for every sample with messages so
    0-tool-call rollouts (direct answers, refusals, early failures) are not
    silently dropped.
    """
    return any(
        interaction_type(sample) != 'single_turn'
        or sample_offered_tools(sample)
        for sample in samples
    )


def interaction_type(sample: Any) -> str:
    """Classify a sample as ``agentic``, ``multi_turn`` or ``single_turn``.

    Tool use makes a sample agentic; otherwise more than one assistant
    message makes it multi_turn.
    """
    if is_agentic_sample(sample):
        return 'agentic'
    assistant_messages = sum(
        getattr(message, 'role', None) == 'assistant'
        for message in getattr(sample, 'messages', None) or []
    )
    return 'multi_turn' if assistant_messages > 1 else 'single_turn'


def tool_call_count(sample: Any) -> int:
    """Count the tool calls the model made across the sample's transcript."""
    return sum(
        len(getattr(message, 'tool_calls', None) or [])
        for message in getattr(sample, 'messages', None) or []
    )


def _resolve_attachment(text: str, attachments: dict[str, str]) -> str:
    if text.startswith(_ATTACHMENT_PREFIX):
        return attachments.get(text[len(_ATTACHMENT_PREFIX) :], text)
    return text


def _image_part(image: str) -> dict[str, Any] | None:
    """Return an ATIF image part for an image Inspect references by URL."""
    if not image.startswith(_URL_SCHEMES):
        return None
    media_type, _ = mimetypes.guess_type(image.split('?', 1)[0])
    if media_type not in _IMAGE_MEDIA_TYPES:
        return None
    return {
        'type': 'image',
        'source': {'media_type': media_type, 'path': image},
    }


def _convert_content(
    content: Any, attachments: dict[str, str]
) -> tuple[str | list[dict[str, Any]], str | None, list[dict[str, str]]]:
    """Split Inspect message content into ATIF message, reasoning and omissions.

    Text becomes the message. Reasoning parts are returned separately. An
    image referenced by URL becomes an image part; anything ATIF cannot
    reference by location (inline image data, audio, video, documents) is
    listed in the omissions instead of being embedded.
    """
    if content is None:
        return '', None, []
    if isinstance(content, str):
        return _resolve_attachment(content, attachments), None, []

    parts: list[dict[str, Any]] = []
    reasoning: list[str] = []
    omitted: list[dict[str, str]] = []
    for part in content:
        kind = getattr(part, 'type', None)
        if kind == 'text':
            text = _resolve_attachment(
                getattr(part, 'text', '') or '', attachments
            )
            parts.append({'type': 'text', 'text': text})
        elif kind == 'reasoning':
            if getattr(part, 'redacted', False):
                text = getattr(part, 'summary', None)
                if not text:
                    omitted.append({'type': 'reasoning', 'reason': 'redacted'})
            else:
                text = getattr(part, 'reasoning', None)
            if text:
                reasoning.append(_resolve_attachment(text, attachments))
        elif kind == 'image':
            image = _resolve_attachment(
                getattr(part, 'image', '') or '', attachments
            )
            image_part = _image_part(image)
            if image_part is not None:
                parts.append(image_part)
            else:
                omitted.append(
                    {
                        'type': 'image',
                        'reason': 'inline data'
                        if image.startswith('data:')
                        else 'not referenced by a URL of a supported type',
                    }
                )
        else:
            omitted.append(
                {'type': str(kind), 'reason': 'no ATIF content type'}
            )

    if all(part['type'] == 'text' for part in parts):
        message: str | list[dict[str, Any]] = '\n'.join(
            part['text'] for part in parts
        )
    else:
        message = parts
    return message, '\n'.join(reasoning) or None, omitted


def _model_events_by_message_id(sample: Any) -> dict[str, Any]:
    """Map each generated assistant message id to the model call that made it."""
    events: dict[str, Any] = {}
    for event in getattr(sample, 'events', None) or []:
        if getattr(event, 'event', None) != 'model':
            continue
        output = getattr(event, 'output', None)
        choices = getattr(output, 'choices', None) or []
        message_id = (
            getattr(getattr(choices[0], 'message', None), 'id', None)
            if choices
            else None
        )
        if message_id:
            events[message_id] = event
    return events


def _step_metrics(usage: Any) -> dict[str, Any] | None:
    """Convert an Inspect ``ModelUsage`` to ATIF step metrics.

    ATIF's ``prompt_tokens`` is the whole prompt, cached or not. Inspect's
    ``input_tokens`` includes cached tokens for some providers and excludes
    them for others, so the prompt size is taken as ``total_tokens`` minus
    ``output_tokens``, and Inspect's own counts are kept in ``extra``.
    """
    if usage is None:
        return None
    output_tokens = getattr(usage, 'output_tokens', None)
    total_tokens = getattr(usage, 'total_tokens', None)
    metrics: dict[str, Any] = {}
    if (
        total_tokens is not None
        and output_tokens is not None
        and output_tokens >= 0
        and total_tokens >= output_tokens
    ):
        metrics['prompt_tokens'] = total_tokens - output_tokens
    if output_tokens is not None and output_tokens >= 0:
        metrics['completion_tokens'] = output_tokens
    cache_read = getattr(usage, 'input_tokens_cache_read', None)
    if cache_read is not None and cache_read >= 0:
        metrics['cached_tokens'] = cache_read
    total_cost = getattr(usage, 'total_cost', None)
    if total_cost is not None and total_cost >= 0:
        metrics['cost_usd'] = total_cost
    extra = {
        name: value
        for name in (
            'input_tokens',
            'input_tokens_cache_write',
            'reasoning_tokens',
            'total_tokens',
        )
        if (value := getattr(usage, name, None)) is not None
    }
    if extra:
        metrics['extra'] = extra
    return metrics or None


def _tool_definitions(sample: Any) -> list[dict[str, Any]] | None:
    """Collect the tools offered to the model, in OpenAI function form."""
    definitions: dict[str, dict[str, Any]] = {}
    for event in getattr(sample, 'events', None) or []:
        if getattr(event, 'event', None) != 'model':
            continue
        for tool in getattr(event, 'tools', None) or []:
            name = getattr(tool, 'name', None)
            if not name or name in definitions:
                continue
            function: dict[str, Any] = {'name': name}
            description = getattr(tool, 'description', None)
            if description:
                function['description'] = description
            parameters = getattr(tool, 'parameters', None)
            if parameters is not None:
                function['parameters'] = (
                    parameters.model_dump(mode='json', exclude_none=True)
                    if hasattr(parameters, 'model_dump')
                    else parameters
                )
            definitions[name] = {'type': 'function', 'function': function}
    return list(definitions.values()) or None


def _timestamp(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()
    return value if isinstance(value, str) and value else None


def _sum_metric(
    steps: Sequence[dict[str, Any]], name: str
) -> int | float | None:
    values = [
        step['metrics'][name]
        for step in steps
        if step.get('metrics') and name in step['metrics']
    ]
    return sum(values) if values else None


def _build_agent_trajectory(
    sample: Any,
    *,
    agent_name: str,
    agent_version: str,
    default_model: str | None,
    agent_extra: dict[str, Any] | None = None,
    copied_message_ids: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Build the ATIF trajectory of one agent's messages.

    ``sample`` is an Inspect sample, or any object with the same
    ``messages``, ``events``, ``attachments`` and ``uuid`` attributes. A
    step made from a message whose id is in ``copied_message_ids`` is marked
    ``is_copied_context``.

    System, user and assistant messages become steps in transcript order. A
    tool message becomes an observation result on the agent step whose tool
    call it answers; one that answers no recorded call becomes a system step
    of its own. Token usage and timestamps come from the model call that
    generated each assistant message, when the log kept its events.
    """
    attachments = getattr(sample, 'attachments', None) or {}
    model_events = _model_events_by_message_id(sample)
    steps: list[dict[str, Any]] = []
    step_by_call_id: dict[str, dict[str, Any]] = {}

    def add_step(step: dict[str, Any]) -> dict[str, Any]:
        step['step_id'] = len(steps) + 1
        steps.append(step)
        return step

    for message in getattr(sample, 'messages', None) or []:
        role = getattr(message, 'role', None)
        text, reasoning, omitted = _convert_content(
            getattr(message, 'content', None), attachments
        )
        extra: dict[str, Any] = {}
        if omitted:
            extra['omitted_content'] = omitted

        if role == 'tool':
            call_id = getattr(message, 'tool_call_id', None)
            result: dict[str, Any] = {'content': text}
            result_extra = dict(extra)
            error = getattr(message, 'error', None)
            if error is not None:
                result_extra['error'] = {
                    'type': str(getattr(error, 'type', '')),
                    'message': str(getattr(error, 'message', '')),
                }
            owner = step_by_call_id.get(call_id) if call_id else None
            if owner is not None:
                result['source_call_id'] = call_id
            else:
                # The call this answers is not in the transcript, so the
                # result cannot point at one.
                function = getattr(message, 'function', None)
                if call_id:
                    result_extra['tool_call_id'] = call_id
                if function:
                    result_extra['function_name'] = function
                owner = add_step({'source': 'system', 'message': ''})
            if result_extra:
                result['extra'] = result_extra
            owner.setdefault('observation', {'results': []})['results'].append(
                result
            )
            continue

        step: dict[str, Any] = {
            'source': _ROLE_SOURCES.get(role, 'system'),
            'message': text,
        }
        if role not in _ROLE_SOURCES:
            extra['inspect_role'] = str(role)
        if role == 'assistant':
            model = getattr(message, 'model', None)
            if model and model != default_model:
                step['model_name'] = model
            if reasoning:
                step['reasoning_content'] = reasoning
            tool_calls = []
            for call in getattr(message, 'tool_calls', None) or []:
                tool_call: dict[str, Any] = {
                    'tool_call_id': call.id,
                    'function_name': call.function,
                    'arguments': dict(call.arguments or {}),
                }
                parse_error = getattr(call, 'parse_error', None)
                if parse_error:
                    tool_call['extra'] = {'parse_error': str(parse_error)}
                tool_calls.append(tool_call)
            if tool_calls:
                step['tool_calls'] = tool_calls
            event = model_events.get(getattr(message, 'id', None))
            if event is not None:
                timestamp = _timestamp(getattr(event, 'timestamp', None))
                if timestamp:
                    step['timestamp'] = timestamp
                metrics = _step_metrics(
                    getattr(getattr(event, 'output', None), 'usage', None)
                )
                if metrics:
                    step['metrics'] = metrics
        elif reasoning:
            extra['reasoning'] = reasoning
        if extra:
            step['extra'] = extra
        if getattr(message, 'id', None) in copied_message_ids:
            step['is_copied_context'] = True
        add_step(step)
        for tool_call in step.get('tool_calls', []):
            step_by_call_id[tool_call['tool_call_id']] = step

    agent: dict[str, Any] = {'name': agent_name, 'version': agent_version}
    if default_model:
        agent['model_name'] = default_model
    tool_definitions = _tool_definitions(sample)
    if tool_definitions:
        agent['tool_definitions'] = tool_definitions
    if agent_extra:
        agent['extra'] = agent_extra

    trace: dict[str, Any] = {
        'schema_version': ATIF_VERSION,
        'agent': agent,
        'steps': steps,
    }
    session_id = getattr(sample, 'uuid', None)
    if session_id:
        trace['session_id'] = str(session_id)

    final_metrics = {
        'total_prompt_tokens': _sum_metric(steps, 'prompt_tokens'),
        'total_completion_tokens': _sum_metric(steps, 'completion_tokens'),
        'total_cached_tokens': _sum_metric(steps, 'cached_tokens'),
        'total_cost_usd': _sum_metric(steps, 'cost_usd'),
    }
    if any(value is not None for value in final_metrics.values()):
        trace['final_metrics'] = {
            'total_steps': len(steps),
            **{k: v for k, v in final_metrics.items() if v is not None},
        }
    return trace


def _flat_events(events: Iterable[Any]) -> list[Any]:
    """Return a sample's events in order, with events nested in a tool or
    subtask event (older Inspect versions) inlined after it."""
    flat: list[Any] = []
    for event in events or []:
        flat.append(event)
        nested = getattr(event, 'events', None)
        if getattr(event, 'event', None) in ('tool', 'subtask') and nested:
            flat.extend(_flat_events(nested))
    return flat


def _span_parents(events: Sequence[Any]) -> dict[str, tuple[str | None, Any]]:
    """Map each span id to its parent span id and its ``span_begin`` event."""
    spans: dict[str, tuple[str | None, Any]] = {}
    for event in events:
        if getattr(event, 'event', None) == 'span_begin':
            spans[event.id] = (getattr(event, 'parent_id', None), event)
    return spans


def _agent_call_ids(
    events: Sequence[Any], spans: dict[str, tuple[str | None, Any]]
) -> dict[str, str]:
    """Map each tool span, and each agent span a tool event names, to the
    ``tool_call_id`` of the call that opened it.

    Inspect opens a ``tool`` span named after the function under the calling
    agent's span (under a ``handoff`` span for a handoff), then records the
    call's tool event in the calling agent's span.
    Newer versions also name the agent span on the event (``agent_span_id``).
    """
    pending: dict[tuple[str | None, str], list[str]] = {}
    call_ids: dict[str, str] = {}
    for event in events:
        kind = getattr(event, 'event', None)
        if kind == 'span_begin' and getattr(event, 'type', None) == 'tool':
            # A handoff's tool span sits under a handoff span, not directly
            # under the calling agent, so key it by that agent.
            key = (_nearest_agent(event.id, spans)[0], event.name)
            pending.setdefault(key, []).append(event.id)
        elif kind == 'tool':
            call_id = getattr(event, 'id', None)
            if not call_id:
                continue
            agent_span = getattr(event, 'agent_span_id', None)
            if agent_span:
                call_ids[agent_span] = call_id
            waiting = pending.get(
                (
                    getattr(event, 'span_id', None),
                    getattr(event, 'function', None),
                )
            )
            if waiting:
                call_ids[waiting.pop(0)] = call_id
    return call_ids


def _nearest_agent(
    span_id: str | None, spans: dict[str, tuple[str | None, Any]]
) -> tuple[str | None, list[str]]:
    """Return the nearest ``agent`` span above ``span_id`` and the spans
    passed on the way up."""
    passed: list[str] = []
    current = spans.get(span_id, (None, None))[0] if span_id else None
    while current is not None:
        parent, begin = spans.get(current, (None, None))
        if begin is not None and getattr(begin, 'type', None) == 'agent':
            return current, passed
        passed.append(current)
        current = parent
    return None, passed


def _agent_messages(own_events: Sequence[Any]) -> list[Any]:
    """Rebuild one agent's conversation from its own model and tool events.

    Each model call's input and output messages are taken in order, once
    each by message id; a tool result recorded after the agent's last model
    call (for example its ``submit``) is added from the tool event.
    """
    messages: list[Any] = []
    seen: set[str] = set()

    def add(message: Any) -> None:
        message_id = getattr(message, 'id', None)
        if message_id and message_id in seen:
            return
        if message_id:
            seen.add(message_id)
        messages.append(message)

    for event in own_events:
        kind = getattr(event, 'event', None)
        if kind == 'model':
            for message in getattr(event, 'input', None) or []:
                add(message)
            choices = getattr(getattr(event, 'output', None), 'choices', None)
            if choices:
                add(choices[0].message)
        elif kind == 'tool' and getattr(event, 'message_id', None):
            if event.message_id in seen:
                continue
            add(
                SimpleNamespace(
                    id=event.message_id,
                    role='tool',
                    content=getattr(event, 'result', '') or '',
                    tool_call_id=getattr(event, 'id', None),
                    function=getattr(event, 'function', None),
                    error=getattr(event, 'error', None),
                )
            )
    return messages


def _attach_subagent(
    parent: dict[str, Any],
    child: dict[str, Any],
    call_id: str | None,
    started: Any,
) -> None:
    """Embed ``child`` in ``parent`` and reference it from the step that
    started it: the result of the tool call ``call_id``, or, for an agent
    started without a tool call, a dispatch step (an agent step with
    ``llm_call_count`` 0) placed before the first step timestamped after
    ``started``."""
    reference = {'trajectory_id': child['trajectory_id']}
    steps = parent['steps']
    owner = (
        next(
            (
                step
                for step in steps
                if any(
                    call['tool_call_id'] == call_id
                    for call in step.get('tool_calls', [])
                )
            ),
            None,
        )
        if call_id
        else None
    )
    if owner is not None:
        results = owner.setdefault('observation', {'results': []})['results']
        result = next(
            (r for r in results if r.get('source_call_id') == call_id), None
        )
        if result is None:
            result = {'source_call_id': call_id}
            results.append(result)
        result.setdefault('subagent_trajectory_ref', []).append(reference)
    else:
        dispatch = {
            'source': 'agent',
            'message': '',
            'llm_call_count': 0,
            'observation': {
                'results': [{'subagent_trajectory_ref': [reference]}]
            },
        }
        started_at = _timestamp(started)
        index = next(
            (
                position
                for position, step in enumerate(steps)
                if started_at
                and step.get('timestamp')
                and step['timestamp'] > started_at
            ),
            len(steps),
        )
        steps.insert(index, dispatch)
        for number, step in enumerate(steps, start=1):
            step['step_id'] = number
        if 'final_metrics' in parent:
            parent['final_metrics']['total_steps'] = len(steps)
    parent.setdefault('subagent_trajectories', []).append(child)


def build_trace(
    sample: Any,
    *,
    agent_name: str,
    agent_version: str,
    default_model: str | None,
    agent_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ATIF trajectory of one Inspect sample, with its sub-agents.

    The sample's messages are the root trajectory. Every other agent Inspect
    ran for the sample (an ``agent`` span: ``as_tool``, ``handoff``, ``run``)
    becomes an embedded trajectory in the ``subagent_trajectories`` of the
    agent that started it, with ``trajectory_id`` its span id. Its steps come
    from its own model and tool events; steps it inherited from the agent
    that started it (a handoff shares the conversation) are marked
    ``is_copied_context``. The step that started it holds the reference: the
    result of the tool call that opened it, or a dispatch step when no tool
    call did. A log without agent spans gives the root trajectory alone.
    """
    attachments = getattr(sample, 'attachments', None) or {}
    events = _flat_events(getattr(sample, 'events', None) or [])
    spans = _span_parents(events)
    agent_spans = [
        span_id
        for span_id, (_, begin) in spans.items()
        if getattr(begin, 'type', None) == 'agent'
    ]
    own_events: dict[str, list[Any]] = {span_id: [] for span_id in agent_spans}
    for event in events:
        span_id = getattr(event, 'span_id', None)
        if span_id in own_events and getattr(event, 'event', None) in (
            'model',
            'tool',
        ):
            own_events[span_id].append(event)

    root_message_ids = {
        getattr(message, 'id', None)
        for message in getattr(sample, 'messages', None) or []
    } - {None}
    root_span = next(
        (
            span_id
            for span_id in agent_spans
            if _nearest_agent(span_id, spans)[0] is None
            and any(
                getattr(choices[0].message, 'id', None) in root_message_ids
                for event in own_events[span_id]
                if getattr(event, 'event', None) == 'model'
                and (choices := getattr(event.output, 'choices', None))
            )
        ),
        None,
    )
    root_events = own_events[root_span] if root_span else events
    trace = _build_agent_trajectory(
        SimpleNamespace(
            messages=getattr(sample, 'messages', None),
            events=root_events,
            attachments=attachments,
            uuid=getattr(sample, 'uuid', None),
        ),
        agent_name=agent_name,
        agent_version=agent_version,
        default_model=default_model,
        agent_extra=agent_extra,
    )
    if not agent_spans:
        return trace

    call_ids = _agent_call_ids(events, spans)
    children: dict[str | None, list[str]] = {}
    for span_id in agent_spans:
        if span_id == root_span:
            continue
        parent, _ = _nearest_agent(span_id, spans)
        children.setdefault(parent, []).append(span_id)

    root_messages = list(getattr(sample, 'messages', None) or [])
    messages_of: dict[str | None, list[Any]] = {root_span: root_messages}
    messages_of[None] = root_messages

    def subagent(span_id: str) -> dict[str, Any]:
        begin = spans[span_id][1]
        messages = _agent_messages(own_events[span_id])
        messages_of[span_id] = messages
        parent_ids = {
            getattr(message, 'id', None)
            for message in messages_of.get(
                _nearest_agent(span_id, spans)[0], root_messages
            )
        } - {None}
        # A handoff's own output is copied back to its parent under the same
        # id; what the agent produced itself is never inherited context.
        produced = {
            message_id
            for event in own_events[span_id]
            for message_id in (
                [getattr(event.output.choices[0].message, 'id', None)]
                if getattr(event, 'event', None) == 'model'
                and getattr(event.output, 'choices', None)
                else [getattr(event, 'message_id', None)]
            )
        }
        models = [
            event.model
            for event in own_events[span_id]
            if getattr(event, 'event', None) == 'model'
            and getattr(event, 'model', None)
        ]
        child = _build_agent_trajectory(
            SimpleNamespace(
                messages=messages,
                events=own_events[span_id],
                attachments=attachments,
                uuid=None,
            ),
            agent_name=str(getattr(begin, 'name', None) or 'unknown'),
            agent_version='unknown',
            default_model=models[0] if models else default_model,
            # A handoff shares the conversation: what it inherited is context.
            copied_message_ids=frozenset(parent_ids - produced),
        )
        child = {'trajectory_id': span_id, **child}
        attach_children(child, span_id)
        return child

    def attach_children(
        parent: dict[str, Any], *parent_spans: str | None
    ) -> None:
        spans_below = [
            span_id
            for parent_span in parent_spans
            for span_id in children.get(parent_span, [])
        ]
        for span_id in sorted(
            spans_below,
            key=lambda span: (
                _timestamp(getattr(spans[span][1], 'timestamp', None)) or ''
            ),
        ):
            child = subagent(span_id)
            if not child['steps']:
                continue
            _, passed = _nearest_agent(span_id, spans)
            call_id = next(
                (call_ids[span] for span in passed if span in call_ids),
                call_ids.get(span_id),
            )
            _attach_subagent(
                parent,
                child,
                call_id,
                getattr(spans[span_id][1], 'timestamp', None),
            )

    # Agents with no agent above them, other than the root, hang off the root.
    attach_children(trace, *dict.fromkeys((root_span, None)))
    return trace


def trace_row(
    sample: Any,
    *,
    evaluation_id: str,
    evaluation_name: str,
    model_id: str,
    agent_name: str,
    agent_version: str,
    default_model: str | None,
    run_uuid: str | None = None,
    agent_extra: dict[str, Any] | None = None,
    scorer_emissions: ScorerEmissions | None = None,
    parse_score: ScoreParser | None = None,
) -> dict[str, Any] | None:
    """Build one traces row for an Inspect sample, or None if it has no steps."""
    import uuid as _uuid

    trace = build_trace(
        sample,
        agent_name=agent_name,
        agent_version=agent_version,
        default_model=default_model,
        agent_extra=agent_extra,
    )
    if not trace['steps']:
        return None
    scores = []
    if scorer_emissions is not None and parse_score is not None:
        for emission in scorer_emissions(sample):
            if len(emission) == 3:
                result_id, scorer_name, value_key = emission
            else:
                result_id, scorer_name = emission
                value_key = None
            own = (getattr(sample, 'scores', None) or {}).get(scorer_name)
            raw_value = getattr(own, 'value', None)
            if value_key is not None:
                raw_value = (
                    raw_value.get(value_key)
                    if isinstance(raw_value, dict)
                    else None
                )
            value = parse_score(raw_value)
            if value is not None:
                scores.append(
                    {'evaluation_result_id': result_id, 'score': value}
                )
    epoch = getattr(sample, 'epoch', None)
    return {
        'schema_version': SCHEMA_VERSION,
        'run_uuid': run_uuid or str(_uuid.uuid4()),
        'evaluation_id': evaluation_id,
        'model_id': model_id,
        'evaluation_name': evaluation_name,
        'sample_id': str(sample.id),
        'rollout_id': str(epoch) if epoch is not None else None,
        'scores': scores or None,
        'trace': trace,
        'additional_details': trace_provenance(
            'converted', _omission_summary(trace)
        ),
    }


def _omission_summary(trace: dict[str, Any]) -> list[str]:
    """Count the content the trace left out, by type and reason.

    The steps say what was left out in ``extra.omitted_content``; sub-agent
    trajectories are counted too.
    """
    counts: dict[tuple[str, str], int] = {}

    def walk(trajectory: dict[str, Any]) -> None:
        for step in trajectory.get('steps', []):
            parts = [step.get('extra') or {}]
            for result in (step.get('observation') or {}).get('results', []):
                parts.append(result.get('extra') or {})
            for extra in parts:
                for item in extra.get('omitted_content') or []:
                    key = (str(item.get('type')), str(item.get('reason')))
                    counts[key] = counts.get(key, 0) + 1
        for sub in trajectory.get('subagent_trajectories') or []:
            walk(sub)

    walk(trace)
    return [
        f'{count} {kind} part(s) left out ({reason})'
        for (kind, reason), count in sorted(counts.items())
    ]


def trace_rows(
    samples: Sequence[Any],
    *,
    evaluation_id: str,
    evaluation_name: str,
    model_id: str,
    agent_name: str,
    agent_version: str,
    default_model: str | None,
    run_uuid: str | None = None,
    agent_extra: dict[str, Any] | None = None,
    scorer_emissions: ScorerEmissions | None = None,
    parse_score: ScoreParser | None = None,
) -> list[dict[str, Any]]:
    """Build traces rows for a multi-turn or agentic Inspect run.

    ``rollout_id`` is the sample's epoch. ``scores`` holds the epoch's own
    value under each scorer, before Inspect reduces epochs to one score.
    A pure single-turn run without tools produces no rows; in a multi-turn or
    agentic run, every rollout with messages is emitted so 0-tool-call
    rollouts are not silently dropped.
    """
    import uuid as _uuid

    if not is_multi_call_run(samples):
        return []
    resolved_run_uuid = run_uuid or str(_uuid.uuid4())
    rows: list[dict[str, Any]] = []
    for sample in samples:
        row = trace_row(
            sample,
            evaluation_id=evaluation_id,
            evaluation_name=evaluation_name,
            model_id=model_id,
            agent_name=agent_name,
            agent_version=agent_version,
            default_model=default_model,
            run_uuid=resolved_run_uuid,
            agent_extra=agent_extra,
            scorer_emissions=scorer_emissions,
            parse_score=parse_score,
        )
        if row is not None:
            rows.append(row)
    return rows

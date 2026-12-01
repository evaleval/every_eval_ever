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
from typing import Any

from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.helpers.traces import ATIF_VERSION

_ATTACHMENT_PREFIX = 'attachment://'
_ROLE_SOURCES = {'system': 'system', 'user': 'user', 'assistant': 'agent'}
_IMAGE_MEDIA_TYPES = frozenset(
    {'image/jpeg', 'image/png', 'image/gif', 'image/webp'}
)
_URL_SCHEMES = ('http://', 'https://')

# Yields the (evaluation_result_id, scorer_name) pairs a sample is scored under.
ScorerEmissions = Callable[[Any], Iterable[tuple[str | None, str | None]]]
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
    if total_tokens is not None and output_tokens is not None:
        metrics['prompt_tokens'] = total_tokens - output_tokens
    if output_tokens is not None:
        metrics['completion_tokens'] = output_tokens
    cache_read = getattr(usage, 'input_tokens_cache_read', None)
    if cache_read is not None:
        metrics['cached_tokens'] = cache_read
    total_cost = getattr(usage, 'total_cost', None)
    if total_cost is not None:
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


def build_trace(
    sample: Any,
    *,
    agent_name: str,
    agent_version: str,
    default_model: str | None,
    agent_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ATIF trajectory of one Inspect sample.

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


def trace_rows(
    samples: Sequence[Any],
    *,
    evaluation_id: str,
    evaluation_name: str,
    model_id: str,
    agent_name: str,
    agent_version: str,
    default_model: str | None,
    agent_extra: dict[str, Any] | None = None,
    scorer_emissions: ScorerEmissions | None = None,
    parse_score: ScoreParser | None = None,
) -> list[dict[str, Any]]:
    """Build one traces row per multi_turn or agentic sample of an Inspect log.

    ``rollout_id`` is the sample's epoch. ``scores`` holds the epoch's own
    value under each scorer, before Inspect reduces epochs to one score.
    A single_turn sample produces no row.
    """
    rows: list[dict[str, Any]] = []
    for sample in samples:
        if interaction_type(sample) == 'single_turn':
            continue
        scores = []
        if scorer_emissions is not None and parse_score is not None:
            for result_id, scorer_name in scorer_emissions(sample):
                own = (getattr(sample, 'scores', None) or {}).get(scorer_name)
                value = parse_score(getattr(own, 'value', None))
                if value is not None:
                    scores.append(
                        {'evaluation_result_id': result_id, 'score': value}
                    )
        epoch = getattr(sample, 'epoch', None)
        rows.append(
            {
                'schema_version': SCHEMA_VERSION,
                'evaluation_id': evaluation_id,
                'model_id': model_id,
                'evaluation_name': evaluation_name,
                'sample_id': str(sample.id),
                'rollout_id': str(epoch) if epoch is not None else None,
                'scores': scores or None,
                'trace': build_trace(
                    sample,
                    agent_name=agent_name,
                    agent_version=agent_version,
                    default_model=default_model,
                    agent_extra=agent_extra,
                ),
            }
        )
    return rows

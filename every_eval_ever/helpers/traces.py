"""Build and stage traces files (``<uuid>_traces.jsonl``).

A traces file holds one row per rollout: an Every Eval Ever envelope
around an ATIF trajectory (``every_eval_ever/schemas/trace.schema.json``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from every_eval_ever import io as eee_io
from every_eval_ever.eval_types import (
    DetailedTraces,
    Format,
    HashAlgorithm,
    TraceFormat,
)
from every_eval_ever.helpers.io import (
    datastore_output_dir,
    datastore_repo_file_path,
)
from every_eval_ever.trace_types import TraceLog

ATIF_VERSION = 'ATIF-v1.8'

#: ``additional_details`` keys that say where a traces row's trace came from.
TRACE_SOURCE_KEY = 'trace_source'
TRACE_OMISSIONS_KEY = 'trace_omissions'
#: ``trace_source`` values: the source wrote ATIF and the trace is that
#: document; the trace was built from the source's own log (its messages and
#: events); or it was rebuilt from the ``messages`` of a stored samples row.
TRACE_SOURCES = ('native_atif', 'converted', 'derived_from_messages')
_ROLE_SOURCES = {'system': 'system', 'user': 'user', 'assistant': 'agent'}


def _field(message: Any, name: str) -> Any:
    if isinstance(message, Mapping):
        return message.get(name)
    return getattr(message, name, None)


def _tool_call(call: Any) -> dict[str, Any]:
    """Build an ATIF tool call from a chat message's tool call.

    ATIF requires ``arguments`` to be an object. A JSON string that decodes
    to an object is decoded. Any other input that is not an object (plain
    text such as a freeform patch, or JSON that is not an object) is kept as
    written under ``arguments['input']``, and the tool call's ``extra`` says
    so with ``{'arguments_wrapped': True}``.
    """
    arguments = _field(call, 'arguments')
    tool_call: dict[str, Any] = {
        'tool_call_id': _field(call, 'id'),
        'function_name': _field(call, 'name'),
    }
    if arguments is None:
        tool_call['arguments'] = {}
    elif isinstance(arguments, Mapping):
        tool_call['arguments'] = dict(arguments)
    else:
        decoded = arguments
        if isinstance(arguments, str):
            try:
                decoded = json.loads(arguments)
            except ValueError:
                decoded = arguments
        if isinstance(decoded, dict):
            tool_call['arguments'] = decoded
        else:
            tool_call['arguments'] = {'input': arguments}
            tool_call['extra'] = {'arguments_wrapped': True}
    return tool_call


def _normalize_call_ids(raw: Any) -> list[Any]:
    """Normalize a message's ``tool_call_id`` into a list of non-empty IDs."""
    if raw is None or raw == '':
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, (bytes, Mapping)):
        return [raw] if raw else []
    if isinstance(raw, Iterable):
        return [cid for cid in raw if cid is not None and cid != '']
    return [raw]


def steps_from_messages(
    messages: Sequence[Any],
) -> tuple[list[dict[str, Any]], list[int]]:
    """Build ATIF steps from chat messages.

    Returns the steps and, for each message in order, the ``step_id`` of the
    step that holds it.

    A message is a mapping or object with ``role`` and ``content`` and
    optionally ``reasoning_trace``, ``tool_calls`` (each with ``id``, ``name``
    and ``arguments``) and ``tool_call_id``. ``arguments`` may be an object,
    a JSON string or plain text; ATIF needs an object, so text that is not a
    JSON object is kept as ``{'input': <text>}`` and the tool call's
    ``extra`` holds ``{'arguments_wrapped': True}``.

    System, user and assistant messages become steps in order. A tool message
    becomes an observation result on the agent step whose tool call its first
    matching ``tool_call_id`` names; when ``tool_call_id`` lists multiple IDs,
    all IDs are preserved in ``extra['tool_call_id']``. A tool message that
    names no recorded call becomes a system step of its own, keeping any
    ``tool_call_id`` values in ``extra['tool_call_id']``. A role ATIF has no
    source for becomes a system step that keeps the role in ``extra``.
    """
    steps: list[dict[str, Any]] = []
    step_ids: list[int] = []
    step_by_call_id: dict[str, dict[str, Any]] = {}

    def add_step(step: dict[str, Any]) -> dict[str, Any]:
        step['step_id'] = len(steps) + 1
        steps.append(step)
        return step

    for message in messages:
        role = _field(message, 'role')
        content = _field(message, 'content') or ''

        if role == 'tool':
            call_ids = _normalize_call_ids(_field(message, 'tool_call_id'))
            call_id = next(
                (
                    cid
                    for cid in call_ids
                    if isinstance(cid, str) and cid in step_by_call_id
                ),
                None,
            )
            result: dict[str, Any] = {'content': content}
            if call_id is not None:
                result['source_call_id'] = call_id
                if len(call_ids) > 1:
                    result['extra'] = {'tool_call_id': call_ids}
                owner = step_by_call_id[call_id]
            else:
                if call_ids:
                    result['extra'] = {'tool_call_id': call_ids}
                owner = add_step({'source': 'system', 'message': ''})
            owner.setdefault('observation', {'results': []})['results'].append(
                result
            )
            step_ids.append(owner['step_id'])
            continue

        step: dict[str, Any] = {
            'source': _ROLE_SOURCES.get(role, 'system'),
            'message': content,
        }
        extra: dict[str, Any] = {}
        if role not in _ROLE_SOURCES:
            extra['role'] = str(role)
        reasoning = _field(message, 'reasoning_trace')
        if role == 'assistant':
            if reasoning:
                step['reasoning_content'] = reasoning
            tool_calls = [
                _tool_call(call) for call in _field(message, 'tool_calls') or []
            ]
            if tool_calls:
                step['tool_calls'] = tool_calls
        elif reasoning:
            extra['reasoning'] = reasoning
        if extra:
            step['extra'] = extra
        add_step(step)
        step_ids.append(step['step_id'])
        for tool_call in step.get('tool_calls', []):
            tool_call_id = tool_call['tool_call_id']
            if isinstance(tool_call_id, str) and tool_call_id:
                step_by_call_id[tool_call_id] = step

    return steps, step_ids


def trace_from_messages(
    messages: Sequence[Any],
    *,
    agent_name: str,
    agent_version: str,
    model_name: str | None = None,
    tool_definitions: Sequence[Mapping[str, Any]] | None = None,
    agent_extra: Mapping[str, Any] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Build an ATIF trajectory from chat messages.

    ``messages`` and the steps they become are as in ``steps_from_messages``.
    """
    steps, _ = steps_from_messages(messages)

    agent: dict[str, Any] = {'name': agent_name, 'version': agent_version}
    if model_name:
        agent['model_name'] = model_name
    if tool_definitions:
        agent['tool_definitions'] = [dict(tool) for tool in tool_definitions]
    if agent_extra:
        agent['extra'] = dict(agent_extra)

    trace: dict[str, Any] = {
        'schema_version': ATIF_VERSION,
        'agent': agent,
        'steps': steps,
    }
    if notes:
        trace['notes'] = notes
    return trace


def trace_provenance(
    source: str, omissions: Sequence[str] = ()
) -> dict[str, str]:
    """Return the ``additional_details`` entries that describe a trace's origin.

    ``source`` is one of ``TRACE_SOURCES``. ``omissions`` names what the
    trace is known to leave out of what the source recorded (dropped inline
    images, a referenced file that was not carried); they are joined into one
    ``trace_omissions`` string, absent when there are none.
    """
    if source not in TRACE_SOURCES:
        raise ValueError(
            f'trace_source must be one of {TRACE_SOURCES!r}, got {source!r}'
        )
    details = {TRACE_SOURCE_KEY: source}
    if omissions:
        details[TRACE_OMISSIONS_KEY] = '; '.join(omissions)
    return details


def write_traces(
    rows: Iterable[TraceLog | Mapping[str, Any]], path: str | Path
) -> tuple[str, int]:
    """Validate rows and write them as JSONL; return ``(sha256, row count)``."""
    digest = hashlib.sha256()
    count = 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        for row in rows:
            validated = TraceLog.model_validate(
                row.model_dump(mode='json')
                if isinstance(row, TraceLog)
                else row
            )
            payload = (
                json.dumps(
                    validated.model_dump(mode='json', exclude_none=True),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + '\n'
            ).encode('utf-8')
            handle.write(payload)
            digest.update(payload)
            count += 1
    return digest.hexdigest(), count


def stage_traces(
    rows: Iterable[TraceLog | Mapping[str, Any]],
    *,
    staged_output_dir: str | Path,
    collection: str,
    model_id: str,
    developer: str | None,
    file_uuid: str,
) -> DetailedTraces | None:
    """Stage a traces file for ``publish_evaluation_logs``.

    Writes ``<file_uuid>_traces.jsonl`` where the publisher looks for
    it under ``staged_output_dir`` and returns the ``detailed_traces``
    block to set on the aggregate. Returns None, leaving no file, when there
    are no rows.
    """
    filename = f'{file_uuid}{eee_io.TRACES_SUFFIX}'
    path = (
        datastore_output_dir(
            Path(staged_output_dir), collection, model_id, developer
        )
        / filename
    )
    checksum, total_rows = write_traces(rows, path)
    if total_rows == 0:
        path.unlink()
        return None
    return DetailedTraces(
        format=Format.jsonl,
        file_path=datastore_repo_file_path(
            collection, model_id, developer, filename
        ),
        trace_format=TraceFormat.ATIF,
        hash_algorithm=HashAlgorithm.sha256,
        checksum=checksum,
        total_rows=total_rows,
    )

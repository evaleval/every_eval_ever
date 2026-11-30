"""Build and stage trajectories files (``<uuid>_trajectories.jsonl``).

A trajectories file holds one row per rollout: an Every Eval Ever envelope
around an ATIF trajectory (``every_eval_ever/schemas/trajectory.schema.json``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from every_eval_ever import io as eee_io
from every_eval_ever.eval_types import (
    DetailedTrajectories,
    Format,
    HashAlgorithm,
    TrajectoryFormat,
)
from every_eval_ever.helpers.io import (
    datastore_output_dir,
    datastore_repo_file_path,
)
from every_eval_ever.trajectory_types import TrajectoryLog

ATIF_VERSION = 'ATIF-v1.8'
_ROLE_SOURCES = {'system': 'system', 'user': 'user', 'assistant': 'agent'}


def _field(message: Any, name: str) -> Any:
    if isinstance(message, Mapping):
        return message.get(name)
    return getattr(message, name, None)


def trajectory_from_messages(
    messages: Sequence[Any],
    *,
    agent_name: str,
    agent_version: str,
    model_name: str | None = None,
    tool_definitions: Sequence[Mapping[str, Any]] | None = None,
    agent_extra: Mapping[str, Any] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Build an ATIF trajectory from instance-level ``messages``.

    ``messages`` are ``instance_level_types.Message`` objects or their dict
    form. System, user and assistant messages become steps in order. A tool
    message becomes an observation result on the agent step whose tool call
    its ``tool_call_id`` names; one that names no recorded call becomes a
    system step of its own. A role ATIF has no source for becomes a system
    step that keeps the role in ``extra``.
    """
    steps: list[dict[str, Any]] = []
    step_by_call_id: dict[str, dict[str, Any]] = {}

    def add_step(step: dict[str, Any]) -> dict[str, Any]:
        step['step_id'] = len(steps) + 1
        steps.append(step)
        return step

    for message in messages:
        role = _field(message, 'role')
        content = _field(message, 'content') or ''

        if role == 'tool':
            call_ids = _field(message, 'tool_call_id') or []
            if isinstance(call_ids, str):
                call_ids = [call_ids]
            call_id = next(
                (cid for cid in call_ids if cid in step_by_call_id), None
            )
            result: dict[str, Any] = {'content': content}
            if call_id is not None:
                result['source_call_id'] = call_id
                owner = step_by_call_id[call_id]
            else:
                if call_ids:
                    result['extra'] = {'tool_call_id': list(call_ids)}
                owner = add_step({'source': 'system', 'message': ''})
            owner.setdefault('observation', {'results': []})['results'].append(
                result
            )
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
                {
                    'tool_call_id': _field(call, 'id'),
                    'function_name': _field(call, 'name'),
                    'arguments': dict(_field(call, 'arguments') or {}),
                }
                for call in _field(message, 'tool_calls') or []
            ]
            if tool_calls:
                step['tool_calls'] = tool_calls
        elif reasoning:
            extra['reasoning'] = reasoning
        if extra:
            step['extra'] = extra
        add_step(step)
        for tool_call in step.get('tool_calls', []):
            step_by_call_id[tool_call['tool_call_id']] = step

    agent: dict[str, Any] = {'name': agent_name, 'version': agent_version}
    if model_name:
        agent['model_name'] = model_name
    if tool_definitions:
        agent['tool_definitions'] = [dict(tool) for tool in tool_definitions]
    if agent_extra:
        agent['extra'] = dict(agent_extra)

    trajectory: dict[str, Any] = {
        'schema_version': ATIF_VERSION,
        'agent': agent,
        'steps': steps,
    }
    if notes:
        trajectory['notes'] = notes
    return trajectory


def write_trajectories(
    rows: Iterable[TrajectoryLog | Mapping[str, Any]], path: str | Path
) -> tuple[str, int]:
    """Validate rows and write them as JSONL; return ``(sha256, row count)``."""
    digest = hashlib.sha256()
    count = 0
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        for row in rows:
            validated = TrajectoryLog.model_validate(
                row.model_dump(mode='json')
                if isinstance(row, TrajectoryLog)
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


def stage_trajectories(
    rows: Iterable[TrajectoryLog | Mapping[str, Any]],
    *,
    staged_output_dir: str | Path,
    collection: str,
    model_id: str,
    developer: str | None,
    file_uuid: str,
) -> DetailedTrajectories | None:
    """Stage a trajectories file for ``publish_evaluation_logs``.

    Writes ``<file_uuid>_trajectories.jsonl`` where the publisher looks for
    it under ``staged_output_dir`` and returns the ``detailed_trajectories``
    block to set on the aggregate. Returns None, leaving no file, when there
    are no rows.
    """
    filename = f'{file_uuid}{eee_io.TRAJECTORIES_SUFFIX}'
    path = (
        datastore_output_dir(
            Path(staged_output_dir), collection, model_id, developer
        )
        / filename
    )
    checksum, total_rows = write_trajectories(rows, path)
    if total_rows == 0:
        path.unlink()
        return None
    return DetailedTrajectories(
        format=Format.jsonl,
        file_path=datastore_repo_file_path(
            collection, model_id, developer, filename
        ),
        trajectory_format=TrajectoryFormat.ATIF,
        hash_algorithm=HashAlgorithm.sha256,
        checksum=checksum,
        total_rows=total_rows,
    )

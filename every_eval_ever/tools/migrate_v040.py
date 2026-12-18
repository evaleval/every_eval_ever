"""Rewrite stored results of an older schema version into the bundled one.

A result is one aggregate file in the datastore layout
(``data/<collection>/<developer>/<model>/<uuid>.json``) with its optional
``<uuid>_samples.jsonl`` companion; either may carry one compression suffix.
Any aggregate or samples row whose ``schema_version`` is older than the
bundled schema's is accepted; rows may spell it ``instance_level_eval_<x.y.z>``.

Aggregate changes, per evaluation result:

- ``evaluation_timestamp`` is renamed ``evaluation_results_timestamp``
- ``score_details.details`` becomes ``score_details.additional_details``
- ``metric_config.llm_scoring`` becomes the JSON string
  ``metric_config.additional_details['llm_scoring']``
- ``generation_config.generation_args.{agentic_eval_config, eval_plan,
  eval_limits}`` become JSON strings under the same keys of
  ``generation_config.additional_details``

For records stored at a schema version older than 0.3.0 (before deployment
metadata was added), a missing ``deployment_type`` or ``model_availability``
under ``model_info.additional_details`` — on the evaluated model or on an
``llm_scoring`` judge — is recorded explicitly as ``'unknown'`` and noted in
the report; existing values are never overwritten.

Samples rows lose ``evaluation.is_correct`` and ``messages``. The transcript
of every ``multi_turn`` or ``agentic`` row moves to a ``<uuid>_traces.jsonl``
companion, one row per ``(evaluation_name, sample_id, rollout_id)``, declared
under ``detailed_traces``, with the row's ``metadata.epoch`` as the trace's
``rollout_id``. The samples row itself gains no ``rollout_id``: an older
converter may have stored a score reduced across epochs there, so it stays a
sample-level row and joins every trace of its sample. Each
``answer_attribution[].turn_idx`` becomes the ``step_id``
of the trace step that holds the message it named (a ``turn_idx`` of 0 on a
row without messages is dropped). For pre-0.3.0 records whose samples rows
wrote ``<uuid>_samples`` (this result's sibling samples filename stem) or
``<aggregate evaluation_id>_samples`` as ``evaluation_id``, that mechanical
artifact is repaired to the aggregate's ``evaluation_id`` and noted in the
report; genuine cross-run mismatches still fail validation. The aggregate gains
``detailed_evaluation_results.item_score_type``, and a
``detailed_evaluation_results.file_path`` that names the sibling samples file
relatively (to the aggregate's folder or the repository root) becomes its
repository path.

No value is guessed. Every rewritten file is validated, semantic checks
included, before any original is replaced; a result that does not validate is
left untouched and reported with the validator's messages.

Usage (a dry run unless ``--write`` is given):

    uv run python -m every_eval_ever.tools.migrate_v040 'data/*/*/*/*.json'
    uv run python -m every_eval_ever.tools.migrate_v040 'data/*/*/*/*.json' --report report.json
    uv run python -m every_eval_ever.tools.migrate_v040 'data/*/*/*/*.json' --write
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import posixpath
import re
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import ValidationError

from every_eval_ever import io as eee_io
from every_eval_ever.converters.common.metrics import infer_item_score_type
from every_eval_ever.eval_types import ItemScoreType, TraceFormat
from every_eval_ever.helpers.details import (
    AGENTIC_EVAL_CONFIG_KEY,
    EVAL_LIMITS_KEY,
    EVAL_PLAN_KEY,
    LLM_SCORING_KEY,
    agentic_eval_details,
    encode_detail,
    llm_scoring_details,
)
from every_eval_ever.helpers.io import flat_object_path
from every_eval_ever.helpers.traces import (
    steps_from_messages,
    trace_from_messages,
    trace_provenance,
    write_traces,
)
from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.json_utils import (
    StrictJSONError,
    strict_json_loads,
)
from every_eval_ever.validator.validate import expand_paths
from every_eval_ever.validator.validation_core import (
    format_error,
    validate_file,
)

TARGET_SCHEMA_VERSION = get_schema_version()
LEGACY_ROW_VERSION_PREFIX = 'instance_level_eval_'

_DEPLOYMENT_AXES = ('deployment_type', 'model_availability')
_DEPLOYMENT_REQUIRED_SINCE = (0, 3, 0)
_AGENTIC_KEYS = (AGENTIC_EVAL_CONFIG_KEY, EVAL_PLAN_KEY, EVAL_LIMITS_KEY)
_LLM_SCORING_FIELDS = frozenset(
    {
        'judges',
        'input_prompt',
        'aggregation_method',
        'expert_baseline',
        'additional_details',
    }
)
_AGENTIC_EVAL_CONFIG_FIELDS = frozenset(
    {'available_tools', 'additional_details'}
)
_ROW_STYLES: tuple[dict[str, Any], ...] = tuple(
    {'ensure_ascii': ensure_ascii, 'separators': separators}
    for separators in ((', ', ': '), (',', ':'))
    for ensure_ascii in (False, True)
)
_AGGREGATE_STYLES: tuple[dict[str, Any], ...] = (
    tuple(
        {'ensure_ascii': ensure_ascii, 'indent': indent}
        for indent in (2, 4)
        for ensure_ascii in (False, True)
    )
    + _ROW_STYLES
)
_DEFAULT_AGGREGATE_STYLE = _AGGREGATE_STYLES[0]


class MigrationError(RuntimeError):
    """Raised when a record cannot be migrated without guessing."""


class MigrationRollbackError(MigrationError):
    """Raised when a failed commit could not be rolled back completely."""


@dataclass
class AggregateChanges:
    """What ``migrate_aggregate`` changed in one record.

    ``counts`` maps a change name to how many times it was applied; ``notes``
    holds one sentence per change that discarded a stored value or recorded an
    explicit ``'unknown'`` for pre-0.3.0 deployment metadata.
    """

    counts: Counter[str] = field(default_factory=Counter)
    notes: list[str] = field(default_factory=list)


@dataclass
class MigrationReport:
    """The outcome of migrating one result.

    ``status`` is ``migrated`` (files replaced), ``would_migrate`` (dry run),
    ``unchanged`` or ``failed`` (no file was replaced). For a failed result
    ``error`` is a one-line account and ``failures`` holds every message: one
    ``<aggregate|samples|traces>: <location>: <message>`` per validator
    error, or one ``migration: <message>`` when the record could not be
    rewritten at all. ``changes`` counts the aggregate changes by name.
    ``traces`` is the number of rows of the derived traces file,
    0 when none is written.
    """

    aggregate_path: Path
    status: str = 'unchanged'
    stored_schema_version: str | None = None
    changes: Counter[str] = field(default_factory=Counter)
    notes: list[str] = field(default_factory=list)
    samples_path: Path | None = None
    rows_total: int = 0
    rows_rewritten: int = 0
    item_score_type: str | None = None
    traces_path: Path | None = None
    traces: int = 0
    validation_warnings: int = 0
    error: str | None = None
    failures: list[str] = field(default_factory=list)


class _ValidationFailure(MigrationError):
    """Raised when the migrated files of a result do not validate."""

    def __init__(self, messages: list[str]) -> None:
        shown = '; '.join(messages[:5])
        if len(messages) > 5:
            shown += f'; ... {len(messages) - 5} more'
        super().__init__(f'the migrated result does not validate: {shown}')
        self.messages = messages


def _version_numbers(version: str) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in version.split('.'))
    except ValueError:
        return None


def _is_pre_030(version: str) -> bool:
    """True when ``version`` is strictly older than schema 0.3.0."""
    numbers = _version_numbers(version.strip())
    if numbers is None:
        return False
    padded = numbers + (0,) * max(
        0, len(_DEPLOYMENT_REQUIRED_SINCE) - len(numbers)
    )
    return padded < _DEPLOYMENT_REQUIRED_SINCE


def _backfill_model_deployment(
    model_info: Any,
    location: str,
    count_prefix: str,
    stored_version: str,
    changes: AggregateChanges,
) -> bool:
    """Record explicit ``'unknown'`` for missing deployment axes on pre-0.3.0 records."""
    if not isinstance(model_info, dict):
        return False
    details = model_info.get('additional_details')
    if details is None:
        details = {}
        model_info['additional_details'] = details
    elif not isinstance(details, dict):
        return False
    changed = False
    for axis in _DEPLOYMENT_AXES:
        if details.get(axis) is None:
            details[axis] = 'unknown'
            changes.counts[f'{count_prefix}.{axis} set to unknown'] += 1
            changes.notes.append(
                f'{location}.additional_details.{axis} set to '
                f"'unknown' (not recorded in {stored_version})"
            )
            changed = True
    return changed


def _backfill_llm_scoring_judges(
    scoring: dict[str, Any],
    location: str,
    stored_version: str,
    changes: AggregateChanges,
) -> bool:
    """Backfill missing judge deployment metadata inside an ``llm_scoring`` object."""
    judges = scoring.get('judges')
    if not isinstance(judges, list):
        return False
    changed = False
    for judge_index, judge in enumerate(judges):
        if not isinstance(judge, dict):
            continue
        if _backfill_model_deployment(
            judge.get('model_info'),
            f'{location}.judges[{judge_index}].model_info',
            'llm_scoring.judges.model_info.additional_details',
            stored_version,
            changes,
        ):
            changed = True
    return changed


def _stored_version(
    record: Mapping[str, Any], label: str, *, legacy_row_spelling: bool = False
) -> str:
    """Return a record's schema version as dotted numbers.

    Raises ``MigrationError`` unless ``schema_version`` is a version number no
    newer than the bundled schema's.
    """
    stated = record.get('schema_version')
    version = stated.strip() if isinstance(stated, str) else ''
    if legacy_row_spelling and version.startswith(LEGACY_ROW_VERSION_PREFIX):
        version = version[len(LEGACY_ROW_VERSION_PREFIX) :]
    numbers = _version_numbers(version)
    if numbers is None:
        raise MigrationError(
            f'{label} has schema_version {stated!r}, which is not a version '
            'number'
        )
    if numbers > (_version_numbers(TARGET_SCHEMA_VERSION) or ()):
        raise MigrationError(
            f'{label} has schema_version {stated!r}, which is newer than '
            f'{TARGET_SCHEMA_VERSION!r}'
        )
    return version


def _set_detail(
    container: dict[str, Any], key: str, value: str, location: str
) -> None:
    """Set ``container['additional_details'][key]`` without replacing a value."""
    details = container.get('additional_details')
    if details is None:
        container['additional_details'] = {key: value}
        return
    if not isinstance(details, dict):
        raise MigrationError(
            f'{location}.additional_details must be an object to receive '
            f'{key!r}'
        )
    if key in details and details[key] != value:
        raise MigrationError(
            f'{location}.additional_details[{key!r}] already holds a '
            'different value than the one being moved there'
        )
    details[key] = value


def _encode_llm_scoring(value: Any, location: str) -> str:
    if not isinstance(value, dict):
        raise MigrationError(f'{location}.llm_scoring must be an object')
    details = value.get('additional_details')
    if (
        set(value) <= _LLM_SCORING_FIELDS
        and isinstance(value.get('judges'), list)
        and value['judges']
        and (details is None or isinstance(details, dict))
    ):
        return llm_scoring_details(
            value['judges'],
            value.get('input_prompt'),
            aggregation_method=value.get('aggregation_method'),
            expert_baseline=value.get('expert_baseline'),
            additional_details=details,
        )[LLM_SCORING_KEY]
    return encode_detail(value)


def _encode_agentic(key: str, value: Any, location: str) -> str | None:
    """Return the additional_details string for one object, None when empty."""
    if not isinstance(value, dict):
        raise MigrationError(f'{location}.{key} must be an object')
    if key != AGENTIC_EVAL_CONFIG_KEY:
        return agentic_eval_details(**{key: value}).get(key)
    tools = value.get('available_tools')
    details = value.get('additional_details')
    if (
        set(value) <= _AGENTIC_EVAL_CONFIG_FIELDS
        and (tools is None or isinstance(tools, list))
        and (details is None or isinstance(details, dict))
    ):
        return agentic_eval_details(
            available_tools=tools, agentic_additional_details=details
        ).get(key)
    encoded = encode_detail(value)
    return None if encoded == '{}' else encoded


def _migrate_evaluation_result(
    result: dict[str, Any],
    location: str,
    changes: AggregateChanges,
    *,
    stored_version: str | None = None,
) -> dict[str, Any]:
    counts = changes.counts
    backfill_deployment = (
        stored_version is not None and _is_pre_030(stored_version)
    )
    old, new = 'evaluation_timestamp', 'evaluation_results_timestamp'
    if old in result:
        if new in result and result[new] != result[old]:
            raise MigrationError(
                f'{location} states both {old} and {new} with different values'
            )
        result = {
            (new if key == old else key): value
            for key, value in result.items()
            if key != new
        }
        counts['evaluation_results_timestamp'] += 1

    score_details = result.get('score_details')
    if isinstance(score_details, dict) and 'details' in score_details:
        moved = score_details.pop('details')
        kept = score_details.pop('additional_details', None)
        if moved is not None and not isinstance(moved, dict):
            raise MigrationError(
                f'{location}.score_details.details must be an object'
            )
        if kept is not None and not isinstance(kept, dict):
            raise MigrationError(
                f'{location}.score_details.additional_details must be an '
                'object'
            )
        for key in moved or {}:
            if kept and key in kept and kept[key] != moved[key]:
                counts['score_details.details keys overridden'] += 1
                changes.notes.append(
                    f'{location}.score_details: details[{key!r}] dropped; '
                    f'additional_details[{key!r}] holds a different value'
                )
        if moved is not None or kept is not None:
            score_details['additional_details'] = {
                **(moved or {}),
                **(kept or {}),
            }
        counts['score_details.additional_details'] += 1

    metric_config = result.get('metric_config')
    if isinstance(metric_config, dict):
        llm_scoring_location = (
            f'{location}.metric_config.additional_details.{LLM_SCORING_KEY}'
        )
        if LLM_SCORING_KEY in metric_config:
            scoring = metric_config.pop(LLM_SCORING_KEY)
            if scoring is not None:
                if not isinstance(scoring, dict):
                    raise MigrationError(
                        f'{location}.metric_config.llm_scoring must be an '
                        'object'
                    )
                if backfill_deployment and stored_version is not None:
                    _backfill_llm_scoring_judges(
                        scoring,
                        llm_scoring_location,
                        stored_version,
                        changes,
                    )
                _set_detail(
                    metric_config,
                    LLM_SCORING_KEY,
                    _encode_llm_scoring(scoring, f'{location}.metric_config'),
                    f'{location}.metric_config',
                )
            counts[LLM_SCORING_KEY] += 1
        elif backfill_deployment and stored_version is not None:
            metric_details = metric_config.get('additional_details')
            encoded_scoring = (
                metric_details.get(LLM_SCORING_KEY)
                if isinstance(metric_details, dict)
                else None
            )
            if isinstance(encoded_scoring, str):
                try:
                    parsed_scoring = json.loads(encoded_scoring)
                except ValueError:
                    parsed_scoring = None
                if isinstance(
                    parsed_scoring, dict
                ) and _backfill_llm_scoring_judges(
                    parsed_scoring,
                    llm_scoring_location,
                    stored_version,
                    changes,
                ):
                    metric_details[LLM_SCORING_KEY] = _encode_llm_scoring(
                        parsed_scoring, f'{location}.metric_config'
                    )

    generation_config = result.get('generation_config')
    arguments = (
        generation_config.get('generation_args')
        if isinstance(generation_config, dict)
        else None
    )
    if isinstance(arguments, dict):
        where = f'{location}.generation_config'
        removed = {
            key: arguments.pop(key) for key in _AGENTIC_KEYS if key in arguments
        }
        for key, value in removed.items():
            encoded = (
                None
                if value is None
                else _encode_agentic(key, value, f'{where}.generation_args')
            )
            if encoded is None:
                counts[f'{key} (empty, dropped)'] += 1
            else:
                _set_detail(generation_config, key, encoded, where)
                counts[key] += 1
        if removed and not arguments:
            del generation_config['generation_args']
            counts['generation_args (left empty, dropped)'] += 1
    return result


def migrate_aggregate(
    record: Mapping[str, Any], changes: AggregateChanges | None = None
) -> dict[str, Any]:
    """Return the bundled-schema form of an older aggregate record.

    ``schema_version`` becomes the bundled schema's version. In each
    evaluation result: ``evaluation_timestamp`` is renamed
    ``evaluation_results_timestamp``; ``score_details.details`` is merged into
    ``score_details.additional_details``, whose own value wins where both
    state a key; ``metric_config.llm_scoring`` and
    ``generation_args.{agentic_eval_config, eval_plan, eval_limits}`` become
    JSON strings in the neighbouring ``additional_details``, spelled as
    ``helpers.details`` spells them. As there, an agentic object with nothing
    set (an ``agentic_eval_config`` with no tools and no details counts)
    produces no entry, and ``generation_args`` is dropped when the move leaves
    it empty.

    For records stored at a schema version strictly older than 0.3.0, any
    missing ``deployment_type`` or ``model_availability`` under
    ``model_info.additional_details`` (on the evaluated model or an
    ``llm_scoring`` judge) is recorded explicitly as ``'unknown'`` and noted in
    ``changes``. Existing values are never overwritten, and records stored at
    0.3.0 or later are left strict.

    Nothing else is changed or added. The input is not modified, and a record
    already in the bundled shape comes back equal. ``changes``, when given,
    receives what was changed. Raises ``MigrationError`` when
    ``schema_version`` is missing, is not a version number or is newer than the
    bundled version, or when a move would replace a different value already
    stored under the destination key.
    """
    changes = changes if changes is not None else AggregateChanges()
    stored_version = _stored_version(record, 'aggregate')
    migrated = copy.deepcopy(dict(record))
    if migrated['schema_version'] != TARGET_SCHEMA_VERSION:
        migrated['schema_version'] = TARGET_SCHEMA_VERSION
        changes.counts['schema_version'] += 1
    if _is_pre_030(stored_version):
        _backfill_model_deployment(
            migrated.get('model_info'),
            'model_info',
            'model_info.additional_details',
            stored_version,
            changes,
        )
    results = migrated.get('evaluation_results')
    if isinstance(results, list):
        migrated['evaluation_results'] = [
            _migrate_evaluation_result(
                result,
                f'evaluation_results[{index}]',
                changes,
                stored_version=stored_version,
            )
            if isinstance(result, dict)
            else result
            for index, result in enumerate(results)
        ]
    return migrated


@dataclass(frozen=True)
class TracePlacement:
    """Where the transcript of a samples row is held in the traces file.

    ``rollout_id`` is the identifier of the trace that holds it, None when the
    row names no epoch; the samples row is not given it. ``steps_by_turn`` maps the ``turn_idx`` of a message to one
    ``(step_id, is_tool_message)`` pair per message that carries that index.
    """

    rollout_id: str | None
    steps_by_turn: Mapping[int, tuple[tuple[int, bool], ...]] = field(
        default_factory=dict
    )


def _is_index(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _migrate_attribution(
    item: Any, placement: TracePlacement | None
) -> Any:
    """Return an answer_attribution item with ``turn_idx`` replaced."""
    if not isinstance(item, dict) or 'turn_idx' not in item:
        return item
    turn = item['turn_idx']
    if placement is None:
        if not _is_index(turn) or turn != 0:
            raise MigrationError(
                f'answer_attribution turn_idx {turn!r} names a message, but '
                'the row has no messages'
            )
        return {key: value for key, value in item.items() if key != 'turn_idx'}
    if 'step_id' in item:
        raise MigrationError(
            'answer_attribution states both turn_idx and step_id'
        )
    steps = placement.steps_by_turn.get(turn, ()) if _is_index(turn) else ()
    if len(steps) != 1:
        raise MigrationError(
            f'answer_attribution turn_idx {turn!r} names {len(steps)} of '
            "the row's messages; exactly one is needed to cite its trace step"
        )
    ((step_id, is_tool_message),) = steps
    migrated = {
        ('step_id' if key == 'turn_idx' else key): (
            step_id if key == 'turn_idx' else value
        )
        for key, value in item.items()
    }
    if (
        not is_tool_message
        and item.get('source') == f'messages[{turn}].content'
    ):
        migrated['source'] = f'trace.steps[{step_id}].message'
    return migrated


def migrate_sample_row(
    row: Mapping[str, Any],
    placement: TracePlacement | None = None,
    *,
    run_uuid: str | None = None,
) -> dict[str, Any]:
    """Return the bundled-schema form of an older samples row.

    Sets ``schema_version`` to the bundled schema's version and drops
    ``evaluation.is_correct`` and ``messages``; every other value is carried
    over as stored. When ``run_uuid`` is supplied it is stamped onto the row.
    The input is not modified, and a row already in the bundled shape comes
    back equal.

    ``placement`` says where the row's ``messages`` are held in the traces
    file. With it, each ``answer_attribution[].turn_idx`` becomes the
    ``step_id`` of the step holding the one message with that ``turn_idx``; a
    ``source`` of exactly ``messages[<turn_idx>].content`` that names a
    message other than a tool message becomes
    ``trace.steps[<step_id>].message``. No ``rollout_id`` is added: a stored
    score may be reduced across epochs, so the row stays sample-level.
    Without a placement, a ``turn_idx`` of 0 is dropped.

    Raises ``MigrationError`` when ``schema_version`` is missing, is not a
    version number (``instance_level_eval_<x.y.z>`` counts as one) or is newer
    than the bundled version; when the row carries messages and no
    ``placement`` is given; and when a ``turn_idx`` cannot be restated: it is
    not 0 on a row without a placement, or it names no message or several.
    """
    _stored_version(row, 'samples row', legacy_row_spelling=True)
    if placement is None and row.get('messages'):
        raise MigrationError(
            'the row carries messages but no trace is derived for it, so '
            'migrating would discard its transcript'
        )
    migrated = {key: value for key, value in row.items() if key != 'messages'}
    migrated['schema_version'] = TARGET_SCHEMA_VERSION
    if run_uuid is not None and migrated.get('run_uuid') != run_uuid:
        migrated = _insert_after(migrated, 'schema_version', 'run_uuid', run_uuid)
    evaluation = row.get('evaluation')
    if isinstance(evaluation, dict) and 'is_correct' in evaluation:
        migrated['evaluation'] = {
            key: value
            for key, value in evaluation.items()
            if key != 'is_correct'
        }
    attribution = row.get('answer_attribution')
    if isinstance(attribution, list):
        restated = [
            _migrate_attribution(item, placement) for item in attribution
        ]
        if restated != attribution:
            migrated['answer_attribution'] = restated
    return migrated


class _ItemScoreTypeScan:
    """Accumulate what ``infer_item_score_type`` needs, one row at a time."""

    def __init__(self, aggregate: Mapping[str, Any]) -> None:
        self._metric_names: dict[str, str] = {}
        results = aggregate.get('evaluation_results')
        for result in results if isinstance(results, list) else []:
            if not isinstance(result, dict):
                continue
            result_id = result.get('evaluation_result_id')
            metric_config = result.get('metric_config')
            metric_name = (
                metric_config.get('metric_name')
                if isinstance(metric_config, dict)
                else None
            )
            if isinstance(result_id, str) and metric_name:
                self._metric_names[result_id] = metric_name
        # The verdict needs one score and, if there is one, a non-binary one.
        self._scores: list[Any] = []
        self._has_non_binary_score = False
        self._names: set[str | None] = set()

    def add(self, row: Mapping[str, Any]) -> None:
        evaluation = row.get('evaluation')
        score = evaluation.get('score') if isinstance(evaluation, dict) else None
        if not self._has_non_binary_score:
            if infer_item_score_type((score,)) is ItemScoreType.continuous:
                self._has_non_binary_score = True
                self._scores.append(score)
            elif not self._scores:
                self._scores.append(score)
        result_id = row.get('evaluation_result_id')
        if isinstance(result_id, str):
            self._names.add(self._metric_names.get(result_id, result_id))
        else:
            self._names.add(None)

    def result(self) -> str:
        return infer_item_score_type(self._scores, self._names).value


def item_score_type_for(
    rows: Iterable[Mapping[str, Any]], aggregate: Mapping[str, Any]
) -> str:
    """Return ``'binary'`` or ``'continuous'`` for a samples file.

    The answer is ``infer_item_score_type(scores, metric_names)`` over every
    row, called as the HELM and lm-eval converters call it (dispersion metrics
    are not ignored). A row's score is its ``evaluation.score``. Its metric
    name is the ``metric_config.metric_name`` of the aggregate result whose
    ``evaluation_result_id`` equals the row's; the row's
    ``evaluation_result_id`` itself when no such result states a metric name;
    None when the row has no ``evaluation_result_id``.

    So the file is ``'binary'`` only when it has at least one row, every score
    is a number equal to 0 or 1, and every row's metric name is one
    ``is_binary_item_metric`` recognises; otherwise it is ``'continuous'``.
    """
    scan = _ItemScoreTypeScan(aggregate)
    for row in rows:
        scan.add(row)
    return scan.result()


_TRACED_INTERACTION_TYPES = frozenset({'multi_turn', 'agentic'})
_RolloutKey = tuple[str | None, Any, str | None]


def _describe_rollout(rollout: _RolloutKey) -> str:
    evaluation_name, sample_id, rollout_id = rollout
    label = (
        f'sample_id {sample_id!r}'
        if rollout_id is None
        else f'sample_id {sample_id!r} (rollout {rollout_id!r})'
    )
    if evaluation_name is not None:
        return f'{label} in {evaluation_name!r}'
    return label


class _TraceDeriver:
    """Turn multi_turn and agentic samples rows into traces rows, one per rollout."""

    def __init__(
        self,
        aggregate: Mapping[str, Any],
        *,
        run_uuid: str | None = None,
    ) -> None:
        model_info = aggregate.get('model_info')
        name = model_info.get('name') if isinstance(model_info, dict) else None
        self._model_name = name if isinstance(name, str) else None
        resolved_run_uuid = (
            run_uuid if run_uuid is not None else aggregate.get('run_uuid')
        )
        self._run_uuid = (
            resolved_run_uuid
            if isinstance(resolved_run_uuid, str) and resolved_run_uuid
            else None
        )
        self._message_digests: dict[_RolloutKey, bytes] = {}
        self._placements: dict[_RolloutKey, TracePlacement] = {}
        # Rollouts a row without messages belongs to, until a row brings them.
        self._awaiting_messages: dict[_RolloutKey, None] = {}
        self.last_rollout: _RolloutKey | None = None

    def add(
        self, row: Mapping[str, Any]
    ) -> tuple[TracePlacement | None, dict[str, Any] | None]:
        """Place a samples row's transcript.

        Returns the row's placement, None for a row that is neither
        multi_turn nor agentic, and the traces row it starts, None when its
        rollout already has one or the row has no messages. Raises
        ``MigrationError`` when the row's messages differ from those its
        rollout's trace was built from.
        """
        if row.get('interaction_type') not in _TRACED_INTERACTION_TYPES:
            return None, None
        version = _stored_version(row, 'samples row', legacy_row_spelling=True)
        metadata = row.get('metadata')
        epoch = metadata.get('epoch') if isinstance(metadata, dict) else None
        if isinstance(epoch, int) and not isinstance(epoch, bool):
            epoch = str(epoch)
        rollout_id = epoch if isinstance(epoch, str) else None
        raw_evaluation_name = row.get('evaluation_name')
        evaluation_name = (
            raw_evaluation_name
            if isinstance(raw_evaluation_name, str)
            else None
        )
        sample_id = row.get('sample_id')
        rollout: _RolloutKey = (evaluation_name, sample_id, rollout_id)
        messages = row.get('messages')
        if not isinstance(messages, list) or not messages:
            if messages:
                raise MigrationError(
                    f'the messages of {_describe_rollout(rollout)} are not '
                    'a list'
                )
            placement = self._placements.get(rollout)
            if placement is None:
                self._awaiting_messages[rollout] = None
                placement = TracePlacement(rollout_id)
            return placement, None
        digest = hashlib.sha256(
            json.dumps(messages, sort_keys=True).encode('utf-8')
        ).digest()
        seen = self._message_digests.get(rollout)
        if seen is not None:
            if seen != digest:
                raise MigrationError(
                    f'rows of {_describe_rollout(rollout)} carry different '
                    'messages; one trace per rollout would discard all but '
                    'the first'
                )
            return self._placements[rollout], None
        self._message_digests[rollout] = digest
        self._awaiting_messages.pop(rollout, None)
        self.last_rollout = rollout

        steps_by_turn: dict[int, list[tuple[int, bool]]] = {}
        _steps, step_ids = steps_from_messages(messages)
        for message, step_id in zip(messages, step_ids):
            if not isinstance(message, dict):
                continue
            turn = message.get('turn_idx')
            if _is_index(turn):
                steps_by_turn.setdefault(turn, []).append(
                    (step_id, message.get('role') == 'tool')
                )
        placement = TracePlacement(
            rollout_id,
            {turn: tuple(steps) for turn, steps in steps_by_turn.items()},
        )
        self._placements[rollout] = placement

        evaluation_id = row.get('evaluation_id')
        trace_row: dict[str, Any] = {
            'schema_version': TARGET_SCHEMA_VERSION,
        }
        if self._run_uuid is not None:
            trace_row['run_uuid'] = self._run_uuid
        trace_row['evaluation_id'] = evaluation_id
        trace_row['model_id'] = row.get('model_id')
        if row.get('evaluation_name') is not None:
            trace_row['evaluation_name'] = row['evaluation_name']
        trace_row['sample_id'] = sample_id
        if row.get('sample_hash') is not None:
            trace_row['sample_hash'] = row['sample_hash']
        if rollout_id is not None:
            trace_row['rollout_id'] = rollout_id
        # The stored rows do not say which agent scaffold ran.
        trace_row['trace'] = trace_from_messages(
            messages,
            agent_name='unknown',
            agent_version='unknown',
            model_name=self._model_name,
        )
        trace_row['additional_details'] = {
            **trace_provenance(
                'derived_from_messages',
                [
                    'no timestamps, token metrics, tool definitions or '
                    'per-rollout scores: the stored messages do not record them'
                ],
            ),
            'derived_from': f'instance-level messages of a {version} record',
        }
        return placement, trace_row

    def finish(self) -> None:
        """Raise ``MigrationError`` for a rollout no row brought messages for."""
        if self._awaiting_messages:
            rollout = next(iter(self._awaiting_messages))
            raise MigrationError(
                f'{len(self._awaiting_messages)} multi_turn or agentic '
                'rollout(s) have no messages to build a trace from, e.g. '
                f'{_describe_rollout(rollout)}'
            )


def trace_rows_from_samples(
    rows: Iterable[Mapping[str, Any]],
    aggregate: Mapping[str, Any],
    *,
    run_uuid: str | None = None,
) -> list[dict[str, Any]]:
    """Derive traces rows from the multi_turn and agentic rows of a samples file.

    A rollout is ``(evaluation_name, sample_id, rollout_id)``, where
    ``rollout_id`` is the row's ``metadata['epoch']`` when that is a string or
    an integer, read as its decimal string (no rollout identifier otherwise).
    Each rollout yields one row, built from the ``messages`` of the first
    samples row that belongs to it; later rows of the same rollout, which
    differ by ``evaluation_result_id``, add nothing. ``single_turn`` rows yield
    nothing.

    A row carries ``schema_version``, optional ``run_uuid``, the samples row's
    ``evaluation_id``, ``model_id``, ``evaluation_name``, ``sample_id`` and
    ``sample_hash``, ``rollout_id`` (the epoch), ``trace`` and an
    ``additional_details`` entry ``derived_from`` naming the messages, and the
    samples row's own schema version, as its origin.
    ``trace`` is the ATIF trajectory
    ``helpers.traces.trace_from_messages`` builds from the messages,
    with agent name and version ``unknown`` and the aggregate's
    ``model_info.name`` as model name. No ``scores`` are set.

    Raises ``MigrationError`` when rows of one rollout carry different
    messages, and when a rollout has no row with messages.
    """
    deriver = _TraceDeriver(aggregate, run_uuid=run_uuid)
    trace_rows = [
        trace_row
        for row in rows
        if (trace_row := deriver.add(row)[1]) is not None
    ]
    deriver.finish()
    return trace_rows


class _RowSerializer:
    """Serialize rewritten rows the way their source lines were written."""

    def __init__(self) -> None:
        self._style = _ROW_STYLES[0]

    def dumps(self, source_text: str, source_row: Any, row: Any) -> str:
        if not _reproduces(self._style, source_text, source_row):
            self._style = next(
                (
                    style
                    for style in _ROW_STYLES
                    if _reproduces(style, source_text, source_row)
                ),
                _ROW_STYLES[0],
            )
        return json.dumps(row, allow_nan=False, **self._style)


def _reproduces(style: dict[str, Any], text: str, value: Any) -> bool:
    return json.dumps(value, allow_nan=False, **style) == text


def _aggregate_bytes(record: Any, source_text: str, source_record: Any) -> bytes:
    """Serialize an aggregate in its source file's JSON style when recognised."""
    newline = '\n' if source_text.endswith('\n') else ''
    body = source_text[: len(source_text) - len(newline)]
    style = next(
        (
            style
            for style in _AGGREGATE_STYLES
            if _reproduces(style, body, source_record)
        ),
        None,
    )
    if style is None:
        style, newline = _DEFAULT_AGGREGATE_STYLE, '\n'
    return (json.dumps(record, allow_nan=False, **style) + newline).encode(
        'utf-8'
    )


def _legacy_samples_artifact_ids(
    aggregate: Mapping[str, Any], samples_path: Path
) -> tuple[str, frozenset[str]] | None:
    """Return ``(expected_evaluation_id, artifact_ids)`` for pre-0.3.0 repair."""
    expected = aggregate.get('evaluation_id')
    if not isinstance(expected, str) or not expected:
        return None
    samples_stem = eee_io.strip_compression_suffix(samples_path).stem
    candidates = {samples_stem, f'{expected}_samples'} - {expected}
    return expected, frozenset(candidates)


_UUID_LOWER_V4_RE = re.compile(
    r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$'
)


def _stored_digest(path: Path, algorithm: str = 'sha256') -> str:
    if algorithm not in {'sha256', 'md5'}:
        raise MigrationError(
            f'unsupported stored-byte hash algorithm: {algorithm!r}'
        )
    digest = hashlib.new(algorithm)
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _single_variant(logical_path: Path, *, kind: str) -> Path | None:
    variants = eee_io.existing_local_variants(logical_path)
    if len(variants) > 1:
        rendered = ', '.join(str(path) for path in variants)
        raise MigrationError(
            f'multiple physical variants exist for one logical {kind}: '
            f'{rendered}'
        )
    return variants[0] if variants else None


def _compress_file(source: Path, target: Path) -> None:
    with eee_io.open_eee_binary(target, 'wb') as output:
        for chunk in eee_io.iter_eee_binary_chunks(source):
            output.write(chunk)


class _MigrationRepositoryFiles(Container[str]):
    """Map logical repository paths used by validation to local files."""

    def __init__(self, files: dict[str, Path]) -> None:
        self.files = files

    def __contains__(self, repo_path: object) -> bool:
        return isinstance(repo_path, str) and repo_path in self.files

    def _lookup(self, repo_path: str) -> Path:
        try:
            return self.files[repo_path]
        except KeyError as exc:
            raise OSError(f'local file is not available: {repo_path}') from exc

    def read_text(self, repo_path: str) -> str:
        return eee_io.read_eee_text(self._lookup(repo_path))

    def iter_lines(self, repo_path: str) -> Iterator[str]:
        return eee_io.iter_eee_text_lines(self._lookup(repo_path))

    def sha256_file(self, repo_path: str) -> str:
        return _stored_digest(self._lookup(repo_path), 'sha256')


def _repo_root_and_aggregate_path(aggregate_path: Path) -> tuple[Path, str]:
    absolute = aggregate_path.absolute()
    data_dir = next(
        (ancestor for ancestor in absolute.parents if ancestor.name == 'data'),
        None,
    )
    if data_dir is not None:
        root = data_dir.parent
        return root, absolute.relative_to(root).as_posix()
    return (
        absolute.parent,
        (PurePosixPath('data/local/local/local') / aggregate_path.name).as_posix(),
    )


def _rewrite_samples(
    source: Path,
    candidate: Path,
    report: MigrationReport,
    scan: _ItemScoreTypeScan,
    deriver: _TraceDeriver | None,
    *,
    aggregate: Mapping[str, Any],
    stored_aggregate_version: str,
    run_uuid: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Write the migrated samples/items file, yielding traces rows as found."""
    serializer = _RowSerializer()
    aggregate_pre_030 = _is_pre_030(stored_aggregate_version)
    artifact_info = _legacy_samples_artifact_ids(aggregate, source)
    repaired_eval_ids: Counter[str] = Counter()
    with eee_io.open_eee_binary(candidate, 'wb') as output:
        for line_number, line in enumerate(
            eee_io.iter_eee_text_lines(source), start=1
        ):
            text = line.strip()
            if not text:
                continue
            try:
                row = strict_json_loads(text)
            except (json.JSONDecodeError, StrictJSONError) as exc:
                raise MigrationError(
                    f'{source.name} line {line_number} is invalid JSON: {exc}'
                ) from exc
            if not isinstance(row, dict):
                raise MigrationError(
                    f'{source.name} line {line_number} must be a JSON object'
                )
            placement = trace_row = None
            try:
                row_version = _stored_version(
                    row, 'samples row', legacy_row_spelling=True
                )
                effective_row: Mapping[str, Any] = row
                if artifact_info is not None and (
                    aggregate_pre_030 or _is_pre_030(row_version)
                ):
                    expected_eval_id, artifact_ids = artifact_info
                    row_eval_id = row.get('evaluation_id')
                    if (
                        isinstance(row_eval_id, str)
                        and row_eval_id in artifact_ids
                    ):
                        effective_row = {
                            key: (
                                expected_eval_id
                                if key == 'evaluation_id'
                                else value
                            )
                            for key, value in row.items()
                        }
                        repaired_eval_ids[row_eval_id] += 1
                agg_eval_id = aggregate.get('evaluation_id')
                if (
                    stored_aggregate_version != TARGET_SCHEMA_VERSION
                    and isinstance(agg_eval_id, str)
                    and effective_row.get('evaluation_id') != agg_eval_id
                ):
                    raise MigrationError(
                        'samples evaluation_id '
                        f'{effective_row.get("evaluation_id")!r} does not match '
                        f'aggregate evaluation_id {agg_eval_id!r}'
                    )
                if deriver is not None:
                    placement, trace_row = deriver.add(effective_row)
                migrated = migrate_sample_row(
                    effective_row, placement, run_uuid=run_uuid
                )
            except MigrationError as exc:
                raise MigrationError(
                    f'{source.name} line {line_number}: {exc}'
                ) from exc
            report.rows_total += 1
            if migrated != row:
                report.rows_rewritten += 1
                text = serializer.dumps(text, row, migrated)
            output.write(text.encode('utf-8') + b'\n')
            scan.add(migrated)
            if trace_row is not None:
                yield trace_row
    if repaired_eval_ids and artifact_info is not None:
        expected_eval_id = artifact_info[0]
        for bad_id, count in sorted(repaired_eval_ids.items()):
            report.changes['samples evaluation_id repaired'] += 1
            report.notes.append(
                f'samples evaluation_id {bad_id!r} replaced with aggregate '
                f'evaluation_id {expected_eval_id!r} on {count} row(s)'
            )
    if deriver is not None:
        deriver.finish()


def _insert_after(
    mapping: dict[str, Any], anchor: str, key: str, value: Any
) -> dict[str, Any]:
    """Return ``mapping`` with ``key`` set, placed after ``anchor`` if new."""
    if key in mapping or anchor not in mapping:
        return {**mapping, key: value}
    placed: dict[str, Any] = {}
    for existing, item in mapping.items():
        placed[existing] = item
        if existing == anchor:
            placed[key] = value
    return placed


def _load_aggregate(path: Path) -> tuple[str, dict[str, Any]]:
    try:
        text = eee_io.read_eee_text(path)
        data = strict_json_loads(text)
    except (OSError, UnicodeError, json.JSONDecodeError, StrictJSONError) as exc:
        raise MigrationError(f'could not read aggregate {path}: {exc}') from exc
    if not isinstance(data, dict):
        raise MigrationError(f'aggregate {path} must contain a JSON object')
    return text, data


def _mkdir_tracking(directory: Path, created_dirs: list[Path]) -> None:
    missing: list[Path] = []
    cursor = directory
    while not cursor.exists() and cursor != cursor.parent:
        missing.append(cursor)
        cursor = cursor.parent
    for path in reversed(missing):
        path.mkdir()
        created_dirs.append(path)


def _commit(
    replacements: list[tuple[Path, Path]],
    staging_dir: Path,
    *,
    removals: Sequence[Path] = (),
) -> None:
    """Move each candidate onto its target and remove legacy companions atomically."""
    backups: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    created_dirs: list[Path] = []
    backed_up_paths: set[Path] = set()
    try:
        for index, (target, _candidate) in enumerate(replacements):
            if target.exists():
                backup = staging_dir / f'backup-{index}-{target.name}'
                os.replace(target, backup)
                backups.append((target, backup))
                backed_up_paths.add(target.resolve())
        for index, old_path in enumerate(removals):
            if old_path.exists() and old_path.resolve() not in backed_up_paths:
                backup = staging_dir / f'removed-{index}-{old_path.name}'
                os.replace(old_path, backup)
                backups.append((old_path, backup))
                backed_up_paths.add(old_path.resolve())
        for target, candidate in replacements:
            _mkdir_tracking(target.parent, created_dirs)
            if target.exists():
                raise FileExistsError(
                    f'refusing to overwrite file that appeared during '
                    f'migration: {target}'
                )
            os.replace(candidate, target)
            installed.append(target)
    except Exception as exc:
        rollback_errors: list[str] = []
        for target in reversed(installed):
            try:
                target.unlink(missing_ok=True)
            except OSError as rollback_exc:
                rollback_errors.append(
                    f'could not remove {target}: {rollback_exc}'
                )
        for target, backup in reversed(backups):
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(backup, target)
            except OSError as rollback_exc:
                rollback_errors.append(
                    f'could not restore {target} from {backup}: {rollback_exc}'
                )
        for directory in reversed(created_dirs):
            try:
                directory.rmdir()
            except OSError:
                pass
        if rollback_errors:
            raise MigrationRollbackError(
                'migration commit failed and rollback was incomplete; '
                f'preserving recovery files in {staging_dir}: '
                + '; '.join(rollback_errors)
            ) from exc
        raise MigrationError(f'migration commit failed: {exc}') from exc


def _stage_companions(
    report: MigrationReport,
    samples_path: Path,
    staging_dir: Path,
    items_candidate_name: str,
    traces_plain_name: str,
    aggregate: Mapping[str, Any],
    *,
    stored_aggregate_version: str,
    derive: bool,
    run_uuid: str | None = None,
    traces_compression: eee_io.Compression = eee_io.DEFAULT_COMPANION_COMPRESSION,
) -> tuple[Path, Path | None, str]:
    """Build the migrated items file and, with ``derive``, its traces.

    Returns the items candidate, the traces candidate (None when no
    row yields a trace) and the item score type of the rows. Without
    ``derive`` a row that carries messages is an error.
    """
    samples_candidate = staging_dir / items_candidate_name
    scan = _ItemScoreTypeScan(aggregate)
    deriver = _TraceDeriver(aggregate, run_uuid=run_uuid) if derive else None
    plain_traces = staging_dir / traces_plain_name
    with closing(
        _rewrite_samples(
            samples_path,
            samples_candidate,
            report,
            scan,
            deriver,
            aggregate=aggregate,
            stored_aggregate_version=stored_aggregate_version,
            run_uuid=run_uuid,
        )
    ) as trace_rows:
        if deriver is None:
            for _row in trace_rows:
                pass
        else:
            try:
                _digest, report.traces = write_traces(
                    trace_rows, plain_traces
                )
            except ValidationError as exc:
                label = (
                    _describe_rollout(deriver.last_rollout)
                    if deriver.last_rollout is not None
                    else 'sample_id None (rollout None)'
                )
                raise MigrationError(
                    f'the messages of {label} do not make a valid traces row: '
                    f'{exc}'
                ) from exc
    if not report.traces:
        return samples_candidate, None, scan.result()
    traces_candidate = eee_io.add_compression_suffix(
        plain_traces, traces_compression
    )
    if traces_candidate != plain_traces:
        _compress_file(plain_traces, traces_candidate)
        plain_traces.unlink()
    return samples_candidate, traces_candidate, scan.result()


def _rewrite_existing_traces(
    source: Path,
    candidate: Path,
    *,
    run_uuid: str,
) -> int:
    """Rewrite a legacy traces file into v0.4.0 flat/objects form with ``run_uuid``."""
    rows_count = 0
    with eee_io.open_eee_binary(candidate, 'wb') as output:
        for line_number, line in enumerate(
            eee_io.iter_eee_text_lines(source), start=1
        ):
            text = line.strip()
            if not text:
                continue
            try:
                row = strict_json_loads(text)
            except (json.JSONDecodeError, StrictJSONError) as exc:
                raise MigrationError(
                    f'{source.name} line {line_number} is invalid JSON: {exc}'
                ) from exc
            if not isinstance(row, dict):
                raise MigrationError(
                    f'{source.name} line {line_number} must be a JSON object'
                )
            row = {**row, 'schema_version': TARGET_SCHEMA_VERSION}
            if row.get('run_uuid') != run_uuid:
                row = _insert_after(row, 'schema_version', 'run_uuid', run_uuid)
            output.write(
                (json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode(
                    'utf-8'
                )
            )
            rows_count += 1
    return rows_count


def _verify_legacy_samples_reference(
    detail: Mapping[str, Any],
    aggregate_repo_path: str,
    samples_path: Path,
) -> bool:
    """Verify a legacy aggregate's ``file_path`` names its sibling samples file.

    Returns True if the declared path was non-canonical/relative and got
    canonicalized, False if it was already the canonical sibling path.
    Raises ``MigrationError`` if the declared path names a different file,
    folder, or UUID (or is empty/absolute).
    """
    declared = detail.get('file_path')
    if not isinstance(declared, str) or not declared.strip():
        raise MigrationError(
            'detailed_evaluation_results.file_path is missing or blank'
        )
    reference = declared.strip()
    if reference.startswith('/'):
        raise MigrationError(
            f'detailed_evaluation_results.file_path {declared!r} must be a '
            'repository-relative path, not an absolute path'
        )
    folder = PurePosixPath(aggregate_repo_path).parent
    canonical = (folder / samples_path.name).as_posix()
    canonical_logical = eee_io.strip_compression_suffix_text(canonical)
    resolved_relative = posixpath.normpath((folder / reference).as_posix())
    resolved_repo = posixpath.normpath(reference)
    if canonical_logical not in {
        eee_io.strip_compression_suffix_text(resolved_relative),
        eee_io.strip_compression_suffix_text(resolved_repo),
    }:
        raise MigrationError(
            f'detailed_evaluation_results.file_path {declared!r} does not '
            f'name the sibling samples file {canonical!r}'
        )
    return reference != canonical


def _migrated_samples_detail(
    detail: dict[str, Any],
    report: MigrationReport,
    samples_path: Path,
    samples_candidate: Path,
    inferred_item_score_type: str,
    *,
    target_repo_path: str,
    rewriting_target: bool,
    was_relative_reference: bool = False,
) -> dict[str, Any]:
    """Return ``detailed_evaluation_results`` describing the migrated items."""
    algorithm = detail.get('hash_algorithm')
    checksum = detail.get('checksum')
    if (
        algorithm is not None
        and checksum is not None
        and _stored_digest(samples_path, algorithm) != checksum
    ):
        report.notes.append(
            'the declared checksum did not match the stored samples file '
            'before migration'
        )
    if detail.get('file_path') != target_repo_path:
        detail = {**detail, 'file_path': target_repo_path}
        if was_relative_reference:
            report.changes[
                'detailed_evaluation_results.file_path made canonical'
            ] += 1
    if detail.get('item_score_type') is None:
        detail = _insert_after(
            detail, 'file_path', 'item_score_type', inferred_item_score_type
        )
        report.changes['item_score_type'] += 1
    report.item_score_type = detail['item_score_type']

    needs_sha256 = (
        rewriting_target
        or report.rows_rewritten > 0
        or detail.get('hash_algorithm') != 'sha256'
        or not isinstance(detail.get('checksum'), str)
        or not detail['checksum'].strip()
    )
    if not needs_sha256:
        return detail

    source_for_hash = (
        samples_candidate
        if (rewriting_target or report.rows_rewritten > 0)
        else samples_path
    )
    detail = _insert_after(detail, 'item_score_type', 'hash_algorithm', 'sha256')
    detail = _insert_after(
        detail,
        'hash_algorithm',
        'checksum',
        _stored_digest(source_for_hash, 'sha256'),
    )
    return {**detail, 'total_rows': report.rows_total}


def _validate_files(
    report: MigrationReport,
    files: dict[str, Path],
    *,
    run_uuid: str | None = None,
    aggregate_repo_path: str | None = None,
) -> None:
    """Run the datastore validator over the files a result will consist of."""
    repository = _MigrationRepositoryFiles(files)
    aggregates_by_run_uuid = (
        {run_uuid: [aggregate_repo_path]}
        if run_uuid is not None and aggregate_repo_path is not None
        else None
    )
    summary_cache: dict[str, Any] = {}
    problems: list[str] = []
    for repo_path, path in files.items():
        validation = validate_file(
            path,
            repo_path=repo_path,
            available_files=repository,
            read_repo_file=repository.read_text,
            iter_repo_file_lines=repository.iter_lines,
            hash_repo_file=repository.sha256_file,
            aggregates_by_run_uuid=aggregates_by_run_uuid,
            summary_cache=summary_cache,
            run_semantic_checks=True,
        )
        report.validation_warnings += len(validation.warnings)
        problems.extend(
            f'{eee_io.is_eee_result(path)}: {format_error(error)}'
            for error in validation.errors
        )
    if problems:
        raise _ValidationFailure(problems)


def _is_at_flat_path(path: Path, expected_logical_path: Path) -> bool:
    return (
        path.resolve().parent == expected_logical_path.resolve().parent
        and eee_io.strip_compression_suffix(path).name
        == expected_logical_path.name
    )


def _migrate_result(report: MigrationReport, *, write: bool) -> None:
    aggregate_path = report.aggregate_path
    if not aggregate_path.is_file():
        raise MigrationError(f'aggregate file does not exist: {aggregate_path}')
    if eee_io.is_eee_result(aggregate_path) != 'aggregate':
        raise MigrationError(f'not an aggregate EEE result: {aggregate_path}')
    logical_aggregate = eee_io.strip_compression_suffix(aggregate_path)
    if (
        _single_variant(logical_aggregate, kind='aggregate result')
        != aggregate_path
    ):
        raise MigrationError(
            f'{aggregate_path} is not the unique physical aggregate variant'
        )

    repo_root, aggregate_repo_path = _repo_root_and_aggregate_path(
        aggregate_path
    )
    source_text, source = _load_aggregate(aggregate_path)
    stated_version = source.get('schema_version')
    if isinstance(stated_version, str):
        report.stored_schema_version = stated_version
    candidate = migrate_aggregate(
        source, AggregateChanges(counts=report.changes, notes=report.notes)
    )
    detail = candidate.get('detailed_evaluation_results')
    if detail is not None and not isinstance(detail, dict):
        raise MigrationError('detailed_evaluation_results must be an object')
    traces_detail = candidate.get('detailed_traces')
    if traces_detail is not None and not isinstance(traces_detail, dict):
        raise MigrationError('detailed_traces must be an object')

    raw_run_uuid = source.get('run_uuid')
    stem_uuid = logical_aggregate.stem.lower()
    if isinstance(raw_run_uuid, str) and _UUID_LOWER_V4_RE.fullmatch(
        raw_run_uuid
    ):
        run_uuid: str | None = raw_run_uuid
    elif _UUID_LOWER_V4_RE.fullmatch(stem_uuid):
        run_uuid = stem_uuid
    else:
        run_uuid = None

    legacy_samples_logical = logical_aggregate.with_name(
        f'{logical_aggregate.stem}{eee_io.LEGACY_SAMPLES_SUFFIX}'
    )
    legacy_traces_logical = logical_aggregate.with_name(
        f'{logical_aggregate.stem}{eee_io.TRACES_SUFFIX}'
    )
    legacy_samples = _single_variant(
        legacy_samples_logical, kind='samples result'
    )
    legacy_traces = _single_variant(
        legacy_traces_logical, kind='traces result'
    )

    flat_items_logical = (
        repo_root / flat_object_path(run_uuid, suffix=eee_io.ITEMS_SUFFIX)
        if run_uuid is not None
        else None
    )
    flat_traces_logical = (
        repo_root / flat_object_path(run_uuid, suffix=eee_io.TRACES_SUFFIX)
        if run_uuid is not None
        else None
    )
    flat_items = (
        _single_variant(flat_items_logical, kind='items result')
        if flat_items_logical is not None
        else None
    )
    flat_traces = (
        _single_variant(flat_traces_logical, kind='traces result')
        if flat_traces_logical is not None
        else None
    )

    if flat_items is not None and legacy_samples is not None:
        raise MigrationError(
            f'both flat items ({flat_items}) and legacy samples '
            f'({legacy_samples}) exist for {aggregate_path}'
        )
    if flat_traces is not None and legacy_traces is not None:
        raise MigrationError(
            f'both flat traces ({flat_traces}) and legacy traces '
            f'({legacy_traces}) exist for {aggregate_path}'
        )
    samples_path = flat_items or legacy_samples
    stored_traces = flat_traces or legacy_traces

    if detail is not None and samples_path is None:
        raise MigrationError(
            'the aggregate declares a samples companion '
            f'({detail.get("file_path")!r}) but no companion file '
            'was found on disk'
        )
    if detail is None and samples_path is not None:
        raise MigrationError(
            f'{samples_path.name} is stored for the aggregate, which does '
            'not declare detailed_evaluation_results'
        )
    report.samples_path = samples_path
    report.traces_path = stored_traces
    if samples_path is None and stored_traces is None and candidate == source:
        return

    has_companion = (
        detail is not None
        or traces_detail is not None
        or samples_path is not None
        or stored_traces is not None
    )
    if has_companion:
        if run_uuid is None:
            raise MigrationError(
                'cannot determine lowercase UUIDv4 run_uuid for companion '
                f'migration of {aggregate_path}'
            )
        if candidate.get('run_uuid') != run_uuid:
            candidate = _insert_after(
                candidate, 'schema_version', 'run_uuid', run_uuid
            )

    staging_dir = Path(
        tempfile.mkdtemp(prefix='.eee-migrate-', dir=aggregate_path.parent)
    )
    preserve_staging = False
    try:
        files: dict[str, Path] = {aggregate_repo_path: aggregate_path}
        replacements: list[tuple[Path, Path]] = []
        removals: list[Path] = []
        traces_candidate: Path | None = None

        if samples_path is not None and detail is not None:
            assert run_uuid is not None and flat_items_logical is not None
            samples_in_flat = _is_at_flat_path(samples_path, flat_items_logical)
            if samples_in_flat:
                target_items_compression = eee_io.detect_compression(
                    samples_path
                )
                target_items_path = samples_path
            else:
                target_items_compression = eee_io.DEFAULT_COMPANION_COMPRESSION
                target_items_path = eee_io.add_compression_suffix(
                    flat_items_logical, target_items_compression
                )
            target_items_repo_path = eee_io.add_compression_suffix_text(
                flat_object_path(run_uuid, suffix=eee_io.ITEMS_SUFFIX),
                target_items_compression,
            )
            moving_samples = not samples_in_flat
            was_relative_reference = False
            if moving_samples:
                was_relative_reference = _verify_legacy_samples_reference(
                    detail, aggregate_repo_path, samples_path
                )

            traces_plain_name = f'{run_uuid}{eee_io.TRACES_SUFFIX}'
            samples_candidate, traces_candidate, inferred = _stage_companions(
                report,
                samples_path,
                staging_dir,
                target_items_path.name,
                traces_plain_name,
                candidate,
                stored_aggregate_version=report.stored_schema_version or '',
                derive=source.get('schema_version') != TARGET_SCHEMA_VERSION
                and stored_traces is None
                and candidate.get('detailed_traces') is None,
                run_uuid=run_uuid,
                traces_compression=eee_io.DEFAULT_COMPANION_COMPRESSION,
            )
            rewriting_samples = moving_samples or report.rows_rewritten > 0
            candidate['detailed_evaluation_results'] = _migrated_samples_detail(
                detail,
                report,
                samples_path,
                samples_candidate,
                inferred,
                target_repo_path=target_items_repo_path,
                rewriting_target=rewriting_samples,
                was_relative_reference=was_relative_reference,
            )
            if rewriting_samples:
                files[target_items_repo_path] = samples_candidate
                replacements.append((target_items_path, samples_candidate))
                if moving_samples:
                    removals.append(samples_path)
                report.samples_path = target_items_path
            else:
                files[target_items_repo_path] = samples_path

        if traces_candidate is not None:
            assert run_uuid is not None and flat_traces_logical is not None
            target_traces_compression = eee_io.detect_compression(
                traces_candidate
            )
            target_traces_repo_path = eee_io.add_compression_suffix_text(
                flat_object_path(run_uuid, suffix=eee_io.TRACES_SUFFIX),
                target_traces_compression,
            )
            target_traces_path = repo_root / target_traces_repo_path
            candidate['detailed_traces'] = {
                'format': 'jsonl',
                'file_path': target_traces_repo_path,
                'trace_format': TraceFormat.ATIF.value,
                'hash_algorithm': 'sha256',
                'checksum': _stored_digest(traces_candidate, 'sha256'),
                'total_rows': report.traces,
            }
            files[target_traces_repo_path] = traces_candidate
            report.traces_path = target_traces_path
            replacements.append((target_traces_path, traces_candidate))
        elif stored_traces is not None:
            assert run_uuid is not None and flat_traces_logical is not None
            traces_in_flat = _is_at_flat_path(
                stored_traces, flat_traces_logical
            )
            if traces_in_flat:
                existing_traces_repo_path = eee_io.add_compression_suffix_text(
                    flat_object_path(run_uuid, suffix=eee_io.TRACES_SUFFIX),
                    eee_io.detect_compression(stored_traces),
                )
                files[existing_traces_repo_path] = stored_traces
            else:
                target_traces_compression = eee_io.DEFAULT_COMPANION_COMPRESSION
                target_traces_repo_path = eee_io.add_compression_suffix_text(
                    flat_object_path(run_uuid, suffix=eee_io.TRACES_SUFFIX),
                    target_traces_compression,
                )
                target_traces_path = repo_root / target_traces_repo_path
                migrated_traces = staging_dir / target_traces_path.name
                traces_rows = _rewrite_existing_traces(
                    stored_traces, migrated_traces, run_uuid=run_uuid
                )
                base_traces_detail = (
                    dict(traces_detail)
                    if isinstance(traces_detail, dict)
                    else {
                        'format': 'jsonl',
                        'trace_format': TraceFormat.ATIF.value,
                    }
                )
                base_traces_detail['file_path'] = target_traces_repo_path
                base_traces_detail['hash_algorithm'] = 'sha256'
                base_traces_detail['checksum'] = _stored_digest(
                    migrated_traces, 'sha256'
                )
                base_traces_detail['total_rows'] = traces_rows
                candidate['detailed_traces'] = base_traces_detail
                files[target_traces_repo_path] = migrated_traces
                report.traces_path = target_traces_path
                replacements.append((target_traces_path, migrated_traces))
                removals.append(stored_traces)

        if candidate != source:
            aggregate_candidate = staging_dir / aggregate_path.name
            aggregate_candidate.write_bytes(
                eee_io.compress_bytes(
                    _aggregate_bytes(candidate, source_text, source),
                    eee_io.detect_compression(aggregate_path),
                )
            )
            files[aggregate_repo_path] = aggregate_candidate
            replacements.append((aggregate_path, aggregate_candidate))
        if not replacements and not removals:
            return

        _validate_files(
            report,
            files,
            run_uuid=candidate.get('run_uuid')
            if isinstance(candidate.get('run_uuid'), str)
            else None,
            aggregate_repo_path=aggregate_repo_path,
        )
        if write:
            try:
                _commit(replacements, staging_dir, removals=removals)
            except MigrationRollbackError:
                preserve_staging = True
                raise
        report.status = 'migrated' if write else 'would_migrate'
    finally:
        if not preserve_staging:
            shutil.rmtree(staging_dir, ignore_errors=True)


def migrate_result(
    aggregate_path: str | Path, *, write: bool
) -> MigrationReport:
    """Migrate one aggregate file and its companions to schema 0.4.0.

    Applies ``migrate_aggregate`` and, row by row, ``migrate_sample_row`` with
    the run's ``run_uuid``. Legacy sibling ``_samples.jsonl`` companions are
    rewritten to ``flat/objects/<aa>/<bb>/<run_uuid>_items.jsonl.zst`` (with
    ``hash_algorithm: "sha256"`` and recomputed stored-byte ``checksum``) and
    the legacy sibling is removed transactionally on commit. Derived ATIF
    traces are written to ``flat/objects/<aa>/<bb>/<run_uuid>_traces.jsonl.zst``.
    """
    report = MigrationReport(aggregate_path=Path(aggregate_path))
    try:
        _migrate_result(report, write=write)
    except MigrationRollbackError:
        raise
    except (
        MigrationError,
        eee_io.CodecUnavailableError,
        OSError,
    ) as exc:
        report.status = 'failed'
        report.error = str(exc)
        report.failures = getattr(exc, 'messages', [f'migration: {exc}'])
    except Exception as exc:
        report.status = 'failed'
        report.error = f'unexpected {type(exc).__name__}: {exc}'
        report.failures = [f'migration: {report.error}']
    return report


_UUID = re.compile(
    r'[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}'
)
_QUOTED = re.compile('\'[^\']*\'|"[^"]*"')
_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_.]*')
_FREE_FORM_KEY = re.compile(
    r'((?<![A-Za-z_])(?:additional_details|metadata|arguments|parameters|config)'
    r' -> )'
    r'[^>]+?(?= -> |: |$)'
)


def failure_reason(message: str) -> str:
    """Return the class of a failure message, for counting across results.

    Removes what varies from record to record: list indexes and line numbers,
    UUIDs, numbers, the key under a free-form mapping such as
    ``additional_details``, and quoted values other than plain names.
    """
    reason = re.sub(r'\[\d+\]', '[]', message)
    reason = re.sub(r'\bline \d+(?:, col \d+)?(?: -> |: )?', '', reason)
    reason = _FREE_FORM_KEY.sub(r'\1*', reason)
    reason = _UUID.sub('<uuid>', reason)
    reason = _QUOTED.sub(
        lambda match: match.group()
        if _NAME.fullmatch(match.group()[1:-1])
        else "'...'",
        reason,
    )
    reason = re.sub(
        r'(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', 'N', reason
    )
    return reason if len(reason) <= 240 else reason[:237] + '...'


def failure_tally(
    reports: Iterable[MigrationReport],
) -> list[tuple[str, int, Path]]:
    """Count failed results by reason, most frequent first.

    Each entry is a reason, the number of results with a failure of that
    reason, and the aggregate path of the first such result.
    """
    counts: Counter[str] = Counter()
    examples: dict[str, Path] = {}
    for report in reports:
        for reason in dict.fromkeys(map(failure_reason, report.failures)):
            counts[reason] += 1
            examples.setdefault(reason, report.aggregate_path)
    return [
        (reason, count, examples[reason])
        for reason, count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]


def report_document(
    reports: Sequence[MigrationReport], *, write: bool
) -> dict[str, Any]:
    """Return the JSON form of a run: its totals, failure tally and results."""
    statuses = Counter(report.status for report in reports)
    return {
        'target_schema_version': TARGET_SCHEMA_VERSION,
        'written': write,
        'summary': {
            'results': len(reports),
            **{
                status: statuses[status]
                for status in ('migrated', 'would_migrate', 'unchanged', 'failed')
            },
        },
        'failure_tally': [
            {'reason': reason, 'results': count, 'example': str(example)}
            for reason, count, example in failure_tally(reports)
        ],
        'results': [
            {
                'path': str(report.aggregate_path),
                'status': report.status,
                'stored_schema_version': report.stored_schema_version,
                'changes': dict(sorted(report.changes.items())),
                'notes': report.notes,
                'has_samples': report.samples_path is not None,
                'samples_rows': report.rows_total,
                'samples_rows_rewritten': report.rows_rewritten,
                'item_score_type': report.item_score_type,
                'traces': report.traces,
                'validation_warnings': report.validation_warnings,
                'failures': report.failures,
            }
            for report in reports
        ],
    }


def _describe(report: MigrationReport) -> str:
    """Return the one-line account of a result printed by the CLI."""
    label = {
        'migrated': 'migrated',
        'would_migrate': 'would migrate',
        'unchanged': 'unchanged',
        'failed': 'FAILED',
    }[report.status]
    line = f'{label}: {report.aggregate_path}'
    if report.status == 'failed':
        return f'{line}: {report.error}'
    if report.status == 'unchanged':
        return line
    parts = [
        ', '.join(
            f'{name} x{count}' for name, count in sorted(report.changes.items())
        )
        or 'no aggregate field changed'
    ]
    if report.samples_path is not None:
        parts.append(
            f'samples rows rewritten {report.rows_rewritten}/'
            f'{report.rows_total}, item_score_type {report.item_score_type}'
        )
    if report.traces:
        parts.append(f'traces {report.traces}')
    if report.validation_warnings:
        parts.append(f'{report.validation_warnings} validator warning(s)')
    parts.extend(report.notes)
    return f'{line}: ' + '; '.join(parts)


def _summarize(reports: Sequence[MigrationReport], *, write: bool) -> str:
    statuses = Counter(report.status for report in reports)
    changes: Counter[str] = Counter()
    for report in reports:
        if report.status in ('migrated', 'would_migrate'):
            changes.update(report.changes)
    done = [r for r in reports if r.status in ('migrated', 'would_migrate')]
    mode = 'migrated' if write else 'would migrate'
    line = (
        f'Summary ({"written" if write else "dry run, nothing written"}): '
        f'{len(reports)} result(s): '
        f'{statuses["migrated"] + statuses["would_migrate"]} {mode}, '
        f'{statuses["unchanged"]} unchanged, {statuses["failed"]} failed; '
        f'samples rows rewritten {sum(r.rows_rewritten for r in done)}; '
        f'traces {sum(r.traces for r in done)}'
    )
    if changes:
        line += '; aggregate changes: ' + ', '.join(
            f'{name} x{count}' for name, count in sorted(changes.items())
        )
    return line


def main(argv: Sequence[str] | None = None) -> int:
    """Run the migration CLI; return 1 when any result failed, 2 on bad usage."""
    parser = argparse.ArgumentParser(
        prog='python -m every_eval_ever.tools.migrate_v040',
        description=(
            'Rewrite stored results of an older schema version into schema '
            f'{TARGET_SCHEMA_VERSION}. For pre-0.3.0 records, missing '
            'deployment_type and model_availability are recorded explicitly '
            "as 'unknown' (0.3.0 records remain strict). Reports what would "
            'change unless --write is given.'
        ),
    )
    parser.add_argument(
        'paths',
        nargs='+',
        help=(
            'Aggregate files (<uuid>.json, optionally compressed) or glob '
            'patterns. Directory arguments are not supported; companion '
            'files matched by a glob are migrated through their aggregate.'
        ),
    )
    parser.add_argument(
        '--write',
        action='store_true',
        help='Replace the files. Without it nothing on disk changes.',
    )
    parser.add_argument(
        '--report',
        type=Path,
        metavar='PATH',
        help=(
            'Write a JSON report: per result its path, status, change '
            'counts and failure messages, plus the failure tally.'
        ),
    )
    args = parser.parse_args(argv)

    try:
        matched = expand_paths(args.paths)
    except ValueError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    explicit = {Path(value) for value in args.paths}
    aggregate_paths: list[Path] = []
    for path in matched:
        if eee_io.is_eee_result(path) == 'aggregate':
            aggregate_paths.append(path)
        elif path in explicit:
            print(f'error: not an aggregate EEE result: {path}', file=sys.stderr)
            return 2
    if not aggregate_paths:
        print('error: no aggregate EEE results were matched', file=sys.stderr)
        return 2

    reports: list[MigrationReport] = []
    rollback_error: MigrationRollbackError | None = None
    for path in aggregate_paths:
        try:
            report = migrate_result(path, write=args.write)
        except MigrationRollbackError as exc:
            print(f'FAILED: {path}: {exc}', file=sys.stderr)
            rollback_error = exc
            break
        reports.append(report)
        print(_describe(report))
    print(_summarize(reports, write=args.write))
    tally = failure_tally(reports)
    if tally:
        print('Failure reasons (results affected, reason, one example):')
        for reason, count, example in tally:
            print(f'  {count:>6}  {reason}  [{example}]')
    if args.report is not None:
        args.report.write_text(
            json.dumps(report_document(reports, write=args.write), indent=2)
            + '\n',
            encoding='utf-8',
        )
    failed = any(report.status == 'failed' for report in reports)
    return 1 if failed or rollback_error is not None else 0


if __name__ == '__main__':
    raise SystemExit(main())

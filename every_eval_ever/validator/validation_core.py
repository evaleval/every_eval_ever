"""Validation checks shared by the local command and validator bot."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Container
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import ValidationError

from every_eval_ever import io as eee_io
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.io import datastore_path_components
from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog
from every_eval_ever.schema import (
    get_schema_fingerprint as get_schema_fingerprint,
)
from every_eval_ever.schema import get_schema_version as get_schema_version
from every_eval_ever.trace_types import TraceLog
from every_eval_ever.validator.json_utils import (
    StrictJSONError,
    strict_json_loads,
)

DEFAULT_MAX_ERRORS = 50

_EXPECTED_PATH_PARTS = 5  # data / benchmark / developer / model / filename
_UUID_RE = (
    r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}'
)
_AGGREGATE_FILE_RE = re.compile(rf'{_UUID_RE}\.json$')
_INSTANCE_FILE_RE = re.compile(rf'{_UUID_RE}_samples\.jsonl$')
_TRACE_FILE_RE = re.compile(rf'{_UUID_RE}_traces\.jsonl$')
_URL_RE = re.compile(r'^[A-Za-z][A-Za-z0-9+.-]*://')
# Placeholder a secret or PII scrubber writes in place of what it matched,
# e.g. <AWS-SECRET-KEY>, <REDACTED>, <EMAIL_ADDRESS>, <TOKEN>. Require either
# a separator or at least 5 chars so short tokens/tags (<UNK>, <BOS>, <EOS>,
# <MASK>, <BR>, <H1>, <DIV>) do not false-positive.
_REDACTION_PLACEHOLDER_RE = re.compile(
    r'<[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)+>|<[A-Z][A-Z0-9]{4,}>'
)

_DEPLOYMENT_TYPES = ('self_deployed', 'externally_managed', 'unknown')
_MODEL_AVAILABILITY_TYPES = ('open_weights', 'closed_weights', 'unknown')
_INVALID_PATH_COMPONENT_CHARS = re.compile(r'[<>:"\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = {
    'CON',
    'PRN',
    'AUX',
    'NUL',
    *(f'COM{index}' for index in range(1, 10)),
    *(f'LPT{index}' for index in range(1, 10)),
}


@dataclass
class ValidationReport:
    """Result of validating a single file."""

    file_path: Path
    valid: bool
    errors: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    file_type: str = ''
    line_count: int = 0


@dataclass(frozen=True)
class ValidationContext:
    """Repository information needed by path and companion checks."""

    repo_path: str
    available_files: Container[str] = field(default_factory=frozenset)
    read_repo_file: Callable[[str], str] | None = None


# One attempt at one sample: (evaluation_name or None, sample_id, rollout_id or None).
Rollout = tuple[str | None, str, str | None]
_MULTI_CALL_INTERACTION_TYPES = frozenset({'multi_turn', 'agentic'})


def _rollout_sort_key(rollout: Rollout) -> tuple[bool, str, str, bool, str]:
    eval_name, sample_id, rollout_id = rollout
    return (
        eval_name is not None,
        eval_name or '',
        sample_id,
        rollout_id is not None,
        rollout_id or '',
    )


@dataclass(frozen=True)
class InstanceFileSummary:
    """Cross-file values collected while validating a JSONL file."""

    line_count: int
    evaluation_ids: frozenset[str]
    model_ids: frozenset[str]
    content_valid: bool = True
    redacted_sample_ids: frozenset[str] = frozenset()
    non_binary_scores_by_result: tuple[
        tuple[str | None, str | None, float], ...
    ] = ()
    rollouts: frozenset[Rollout] = frozenset()
    multi_call_rollouts: frozenset[Rollout] = frozenset()
    step_citations: frozenset[tuple[Rollout, int]] = frozenset()


@dataclass(frozen=True)
class TraceFileSummary:
    """Cross-file values collected while validating a traces file."""

    line_count: int
    evaluation_ids: frozenset[str]
    model_ids: frozenset[str]
    sample_ids: frozenset[str]
    content_valid: bool = True
    redacted_sample_ids: frozenset[str] = frozenset()
    rollouts: frozenset[Rollout] = frozenset()
    duplicate_rollouts: tuple[Rollout, ...] = ()
    local_media_paths: tuple[str, ...] = ()
    score_result_ids: frozenset[str] = frozenset()
    step_counts: tuple[tuple[Rollout, int], ...] = ()


CheckScope = Literal['aggregate', 'instance', 'trace', 'file']
CheckSeverity = Literal['error', 'warning']
ValidationPayload = (
    dict[str, Any] | InstanceFileSummary | TraceFileSummary | None
)


@dataclass(frozen=True)
class ValidationCheck:
    """A named validation check registered with the shared runner."""

    name: str
    scope: CheckScope
    severity: CheckSeverity
    run: Callable[[ValidationContext, ValidationPayload], list[str]]


class SemanticCheckError(RuntimeError):
    """Raised when a registered semantic check cannot complete."""


@dataclass
class SemanticCheckReport:
    """Blocking and advisory findings produced by registered checks."""

    errors: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)


def _format_loc(loc: tuple[Any, ...]) -> str:
    parts = []
    for part in loc:
        if isinstance(part, int):
            parts.append(f'[{part}]')
        else:
            if parts:
                parts.append(f' -> {part}')
            else:
                parts.append(str(part))
    return ''.join(parts) if parts else '(root)'


def pydantic_errors_to_dicts(exc: ValidationError) -> list[dict[str, Any]]:
    """Convert Pydantic errors to the report format used by the CLI and Space."""
    errors: list[dict[str, Any]] = []
    for err in exc.errors():
        errors.append(
            {
                'loc': _format_loc(err['loc']),
                'msg': err['msg'],
                'type': err['type'],
                'input': err.get('input'),
            }
        )
    return errors


def warning_to_dict(message: str) -> dict[str, str]:
    """Convert a grouped warning string into a structured report warning."""
    if ': ' in message:
        loc, msg = message.split(': ', 1)
        return {'loc': loc, 'msg': msg, 'type': 'semantic_warning'}
    return {'loc': '', 'msg': message, 'type': 'semantic_warning'}


def semantic_error_to_dict(message: str) -> dict[str, str]:
    """Convert a grouped semantic-rule message into a blocking error."""
    if ': ' in message:
        loc, msg = message.split(': ', 1)
        return {'loc': loc, 'msg': msg, 'type': 'semantic_rule_error'}
    return {'loc': '', 'msg': message, 'type': 'semantic_rule_error'}


def format_warning(warning: dict[str, Any]) -> str:
    """Format a warning dict as the signature used for grouping."""
    loc = warning.get('loc')
    msg = warning.get('msg', '')
    return f'{loc}: {msg}' if loc else str(msg)


def format_error(error: dict[str, Any]) -> str:
    loc = error.get('loc')
    msg = error.get('msg', '')
    return f'{loc}: {msg}' if loc else str(msg)


def _json_error_details(
    exc: json.JSONDecodeError | StrictJSONError,
    *,
    line_num: int | None = None,
) -> tuple[str, str]:
    if isinstance(exc, json.JSONDecodeError):
        source_line = line_num if line_num is not None else exc.lineno
        return f'line {source_line}, col {exc.colno}', exc.msg
    location = f'line {line_num}' if line_num is not None else '(json)'
    return location, str(exc)


def check_path_structure(repo_path: str) -> list[str]:
    """Enforce aggregate and instance datastore paths."""
    parts = repo_path.split('/')

    if len(parts) != _EXPECTED_PATH_PARTS:
        return [
            'Unexpected path depth: expected '
            "'data/benchmark/developer/model/uuid.json', "
            "'data/benchmark/developer/model/uuid_samples.jsonl' or "
            "'data/benchmark/developer/model/uuid_traces.jsonl', "
            f"got {len(parts)} components in '{repo_path}'"
        ]

    if (
        repo_path.startswith('/')
        or '\\' in repo_path
        or any(part in {'', '.', '..'} for part in parts)
    ):
        return [
            'Path must be a clean repository-relative path without empty, '
            f"current, or parent components: '{repo_path}'"
        ]

    if parts[0] != 'data':
        return [f"Path does not start with 'data/': '{repo_path}'"]

    reserved_components = [
        component for component in parts[1:4] if component == 'data'
    ]
    if reserved_components:
        return [
            'Collection, developer, and model path components cannot use '
            f"the reserved datastore name 'data': '{repo_path}'"
        ]

    for component in parts[1:4]:
        if (
            _INVALID_PATH_COMPONENT_CHARS.search(component)
            or component.endswith(('.', ' '))
            or component.split('.', 1)[0].upper() in _WINDOWS_RESERVED_NAMES
        ):
            return [
                'Collection, developer, and model path components must be '
                'portable filesystem names; got '
                f'{component!r} in {repo_path!r}'
            ]

    filename = parts[4]
    logical_filename = eee_io.strip_compression_suffix(filename).name
    if not (
        _AGGREGATE_FILE_RE.fullmatch(logical_filename)
        or _INSTANCE_FILE_RE.fullmatch(logical_filename)
        or _TRACE_FILE_RE.fullmatch(logical_filename)
    ):
        return [
            f"Filename '{filename}' does not match '{{UUID4}}.json', "
            f"'{{UUID4}}_samples.jsonl' or '{{UUID4}}_traces.jsonl', "
            f'optionally followed by a supported compression suffix, in '
            f"'{repo_path}'"
        ]

    return []


def resolve_companion_repo_path(
    repo_path: str, aggregate_data: dict[str, Any]
) -> str | None:
    """Return the declared physical companion path for an aggregate."""
    detail = aggregate_data.get('detailed_evaluation_results')
    if detail is None:
        return None
    if not isinstance(detail, dict):
        raise ValueError('detailed_evaluation_results must be an object')

    reference = detail.get('file_path')
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(
            'detailed_evaluation_results.file_path: missing or blank companion path'
        )

    aggregate_path = PurePosixPath(
        eee_io.strip_compression_suffix_text(repo_path)
    )
    expected_path = (
        aggregate_path.parent / f'{aggregate_path.stem}_samples.jsonl'
    ).as_posix()
    normalized_reference = reference.strip()
    logical_reference = eee_io.strip_compression_suffix_text(
        normalized_reference
    )
    if logical_reference != expected_path:
        raise ValueError(
            'detailed_evaluation_results.file_path: expected exactly '
            f'{expected_path!r} plus at most one supported compression suffix '
            'so the aggregate and samples share one UUID and folder, got '
            f'{reference!r}'
        )

    return normalized_reference


def _aggregate_repo_path_for_samples(repo_path: str) -> str | None:
    logical_path = eee_io.strip_compression_suffix_text(repo_path)
    suffix = '_samples.jsonl'
    if not logical_path.endswith(suffix):
        return None
    return f'{logical_path[: -len(suffix)]}.json'


def _summary_identifier(value: Any) -> str:
    return value if isinstance(value, str) else repr(value)


def _row_rollout(row: dict[str, Any]) -> Rollout:
    eval_name = row.get('evaluation_name')
    rollout_id = row.get('rollout_id')
    return (
        eval_name if isinstance(eval_name, str) else None,
        _summary_identifier(row.get('sample_id')),
        rollout_id if isinstance(rollout_id, str) else None,
    )


def _row_step_citations(row: dict[str, Any]) -> list[int]:
    """Return integer answer_attribution[].step_id values declared on a row."""
    attributions = row.get('answer_attribution')
    if not isinstance(attributions, list):
        return []
    cited: list[int] = []
    for item in attributions:
        if not isinstance(item, dict):
            continue
        step_id = item.get('step_id')
        if isinstance(step_id, int) and not isinstance(step_id, bool):
            cited.append(step_id)
    return cited


def _is_multi_call_row(row: dict[str, Any]) -> bool:
    """True for a row whose transcript must be a row of the traces file.

    A row still stamped 0.3.0 carries its transcript in ``messages``.
    """
    return row.get(
        'interaction_type'
    ) in _MULTI_CALL_INTERACTION_TYPES and not _is_legacy_030_row(row)


def _record_non_binary_score(
    row: dict[str, Any],
    non_binary_scores: dict[tuple[str | None, str | None], float],
) -> None:
    evaluation = row.get('evaluation')
    if not isinstance(evaluation, dict):
        return
    score = evaluation.get('score')
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
    ):
        return
    score_val = float(score)
    if score_val in (0.0, 1.0):
        return
    result_id = row.get('evaluation_result_id')
    eval_name = row.get('evaluation_name')
    key = (
        result_id if isinstance(result_id, str) else None,
        eval_name if isinstance(eval_name, str) else None,
    )
    non_binary_scores.setdefault(key, score_val)


def _summarize_jsonl_text(content: str) -> InstanceFileSummary:
    evaluation_ids: set[str] = set()
    model_ids: set[str] = set()
    non_binary_scores: dict[tuple[str | None, str | None], float] = {}
    rollouts: set[Rollout] = set()
    multi_call_rollouts: set[Rollout] = set()
    step_citations: set[tuple[Rollout, int]] = set()
    line_count = 0
    for source_line, line in enumerate(content.split('\n'), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        line_count += 1
        try:
            row = strict_json_loads(stripped)
        except (json.JSONDecodeError, StrictJSONError) as exc:
            _, message = _json_error_details(exc, line_num=source_line)
            raise ValueError(
                f'samples line {source_line} is invalid JSON: {message}'
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(
                f'samples line {source_line} must contain a JSON object'
            )
        evaluation_ids.add(_summary_identifier(row.get('evaluation_id')))
        model_ids.add(_summary_identifier(row.get('model_id')))
        _record_non_binary_score(row, non_binary_scores)
        rollout = _row_rollout(row)
        rollouts.add(rollout)
        if _is_multi_call_row(row):
            multi_call_rollouts.add(rollout)
        for step_id in _row_step_citations(row):
            step_citations.add((rollout, step_id))
    return InstanceFileSummary(
        line_count=line_count,
        evaluation_ids=frozenset(evaluation_ids),
        model_ids=frozenset(model_ids),
        rollouts=frozenset(rollouts),
        multi_call_rollouts=frozenset(multi_call_rollouts),
        step_citations=frozenset(step_citations),
        non_binary_scores_by_result=tuple(
            (rid, name, score)
            for (rid, name), score in sorted(
                non_binary_scores.items(),
                key=lambda item: (item[0][0] or '', item[0][1] or ''),
            )
        ),
    )


def _compare_aggregate_and_samples(
    aggregate_data: dict[str, Any],
    samples: InstanceFileSummary,
) -> list[str]:
    if not samples.content_valid:
        return []

    errors: list[str] = []
    if samples.line_count == 0:
        errors.append('samples companion must contain at least one JSONL row')
    expected_evaluation_id = aggregate_data.get('evaluation_id')
    unexpected_evaluation_ids = samples.evaluation_ids - {
        _summary_identifier(expected_evaluation_id)
    }
    if unexpected_evaluation_ids:
        errors.append(
            'samples evaluation_id values must match the aggregate '
            f'evaluation_id {expected_evaluation_id!r}; got '
            f'{sorted(unexpected_evaluation_ids)!r}'
        )

    model_info = aggregate_data.get('model_info')
    expected_model_id = (
        model_info.get('id') if isinstance(model_info, dict) else None
    )
    unexpected_model_ids = samples.model_ids - {
        _summary_identifier(expected_model_id)
    }
    if unexpected_model_ids:
        errors.append(
            'samples model_id values must match the aggregate model_info.id '
            f'{expected_model_id!r}; got {sorted(unexpected_model_ids)!r}'
        )

    detail = aggregate_data.get('detailed_evaluation_results')
    total_rows = detail.get('total_rows') if isinstance(detail, dict) else None
    if isinstance(total_rows, int) and total_rows != samples.line_count:
        errors.append(
            'detailed_evaluation_results.total_rows does not match the '
            f'companion file: declared {total_rows}, found {samples.line_count}'
        )

    if (
        samples.multi_call_rollouts
        and aggregate_data.get('detailed_traces') is None
    ):
        example = min(
            samples.multi_call_rollouts,
            key=_rollout_sort_key,
        )
        errors.append(
            f'the samples file has {len(samples.multi_call_rollouts)} '
            'multi_turn or agentic rollout(s), e.g. '
            f'{_describe_rollout(example)}, but the aggregate declares no '
            'detailed_traces; the transcript of every multi_turn or agentic '
            'sample must be a row of a traces file'
        )

    if samples.step_citations and aggregate_data.get('detailed_traces') is None:
        example_rollout, example_step = min(
            samples.step_citations,
            key=lambda item: (_rollout_sort_key(item[0]), item[1]),
        )
        errors.append(
            f'the samples file has {len(samples.step_citations)} '
            'answer_attribution.step_id reference(s), e.g. step_id '
            f'{example_step} on {_describe_rollout(example_rollout)}, but '
            'the aggregate declares no detailed_traces; step_id may only '
            'be set when a traces file holds the cited step'
        )

    item_score_type = (
        detail.get('item_score_type') if isinstance(detail, dict) else None
    )
    if item_score_type == 'binary' and samples.non_binary_scores_by_result:
        for rid, ename, bad_score in samples.non_binary_scores_by_result:
            label = rid or ename or '(binary)'
            errors.append(
                'samples evaluation.score for binary sidecar '
                f'{label!r} must be 0 or 1; got {bad_score}'
            )
    return errors


def check_companion_exists(
    repo_path: str,
    aggregate_data: dict[str, Any],
    available_files: Container[str],
    read_repo_file: Callable[[str], str] | None = None,
) -> list[str]:
    """Enforce an aggregate's forward and reverse samples relationship."""
    aggregate_path = PurePosixPath(
        eee_io.strip_compression_suffix_text(repo_path)
    )
    expected_path = (
        aggregate_path.parent / f'{aggregate_path.stem}_samples.jsonl'
    ).as_posix()
    physical_variants = eee_io.present_repo_variants(
        expected_path, available_files
    )
    detail = aggregate_data.get('detailed_evaluation_results')
    if detail is None:
        if physical_variants:
            return [
                'detailed_evaluation_results is required because sibling '
                f'samples file {physical_variants[0]!r} exists'
            ]
        return []

    try:
        resolved_text = resolve_companion_repo_path(repo_path, aggregate_data)
    except ValueError as exc:
        return [str(exc)]
    if resolved_text is None:
        return []

    errors: list[str] = []
    for path_error in check_path_structure(resolved_text):
        errors.append(
            'detailed_evaluation_results.file_path: '
            f'declared companion has invalid datastore path: {path_error}'
        )
    declared_format = detail.get('format')
    if declared_format != 'jsonl':
        errors.append(
            'detailed_evaluation_results.format must be exactly '
            f"'jsonl', got {declared_format!r}"
        )

    if resolved_text not in available_files:
        errors.append(
            'detailed_evaluation_results.file_path: referenced companion '
            f'{resolved_text!r} was not found in the dataset or this batch'
        )
        return errors
    if read_repo_file is None:
        errors.append(
            'detailed_evaluation_results.file_path: companion contents could '
            'not be checked because no repository file reader was provided'
        )
        return errors
    try:
        samples = _summarize_jsonl_text(read_repo_file(resolved_text))
    except (OSError, ValueError) as exc:
        errors.append(
            'detailed_evaluation_results.file_path: could not inspect '
            f'companion {resolved_text!r}: {exc}'
        )
        return errors
    errors.extend(_compare_aggregate_and_samples(aggregate_data, samples))
    return errors


def check_instance_companion(
    repo_path: str,
    samples: InstanceFileSummary,
    available_files: Container[str],
    read_repo_file: Callable[[str], str] | None = None,
) -> list[str]:
    """Require a samples file's aggregate to exist and point back to it."""
    aggregate_logical_path = _aggregate_repo_path_for_samples(repo_path)
    if aggregate_logical_path is None:
        return []
    aggregate_variants = eee_io.present_repo_variants(
        aggregate_logical_path, available_files
    )
    if not aggregate_variants:
        return [
            f'samples file requires sibling aggregate '
            f'{aggregate_logical_path!r}'
        ]
    if len(aggregate_variants) > 1:
        return [
            'samples file has multiple physical variants of sibling aggregate: '
            + ', '.join(repr(path) for path in aggregate_variants)
        ]
    aggregate_path = aggregate_variants[0]
    if read_repo_file is None:
        return [
            f'sibling aggregate {aggregate_path!r} could not be checked '
            'because no repository file reader was provided'
        ]

    try:
        aggregate_data = strict_json_loads(read_repo_file(aggregate_path))
    except (OSError, json.JSONDecodeError, StrictJSONError) as exc:
        return [
            f'could not inspect sibling aggregate {aggregate_path!r}: {exc}'
        ]
    if not isinstance(aggregate_data, dict):
        return [
            f'sibling aggregate {aggregate_path!r} must contain a JSON object'
        ]

    detail = aggregate_data.get('detailed_evaluation_results')
    if detail is None:
        return [
            f'sibling aggregate {aggregate_path!r} must declare '
            'detailed_evaluation_results for this samples file'
        ]
    try:
        declared_samples = resolve_companion_repo_path(
            aggregate_path, aggregate_data
        )
    except ValueError as exc:
        return [str(exc)]
    if declared_samples != repo_path:
        return [
            f'sibling aggregate {aggregate_path!r} does not point to '
            f'this samples file {repo_path!r}'
        ]

    errors: list[str] = []
    if isinstance(detail, dict) and detail.get('format') != 'jsonl':
        errors.append(
            'detailed_evaluation_results.format must be exactly '
            f"'jsonl', got {detail.get('format')!r}"
        )
    errors.extend(_compare_aggregate_and_samples(aggregate_data, samples))
    if (
        samples.content_valid
        and aggregate_data.get('detailed_traces') is not None
    ):
        try:
            traces_path = resolve_traces_repo_path(
                aggregate_path, aggregate_data
            )
        except ValueError:
            traces_path = None  # reported by the traces companion check
        if traces_path is not None and traces_path in available_files:
            try:
                traces = _summarize_traces_text(read_repo_file(traces_path))
            except (OSError, ValueError):
                traces = None  # reported by the traces companion check
            if traces is not None:
                errors.extend(
                    _compare_samples_and_traces(repo_path, samples, traces)
                )
    return errors


def resolve_traces_repo_path(
    repo_path: str, aggregate_data: dict[str, Any]
) -> str | None:
    """Return the declared physical traces path for an aggregate."""
    detail = aggregate_data.get('detailed_traces')
    if detail is None:
        return None
    if not isinstance(detail, dict):
        raise ValueError('detailed_traces must be an object')

    reference = detail.get('file_path')
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(
            'detailed_traces.file_path: missing or blank companion path'
        )

    aggregate_path = PurePosixPath(
        eee_io.strip_compression_suffix_text(repo_path)
    )
    expected_path = (
        aggregate_path.parent / f'{aggregate_path.stem}{eee_io.TRACES_SUFFIX}'
    ).as_posix()
    normalized_reference = reference.strip()
    if (
        eee_io.strip_compression_suffix_text(normalized_reference)
        != expected_path
    ):
        raise ValueError(
            'detailed_traces.file_path: expected exactly '
            f'{expected_path!r} plus at most one supported compression suffix '
            'so the aggregate and traces share one UUID and folder, got '
            f'{reference!r}'
        )
    return normalized_reference


def _aggregate_repo_path_for_traces(repo_path: str) -> str | None:
    logical_path = eee_io.strip_compression_suffix_text(repo_path)
    if not logical_path.endswith(eee_io.TRACES_SUFFIX):
        return None
    return f'{logical_path[: -len(eee_io.TRACES_SUFFIX)]}.json'


def _iter_jsonl_objects(content: str, label: str):
    for source_line, line in enumerate(content.split('\n'), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = strict_json_loads(stripped)
        except (json.JSONDecodeError, StrictJSONError) as exc:
            _, message = _json_error_details(exc, line_num=source_line)
            raise ValueError(
                f'{label} line {source_line} is invalid JSON: {message}'
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(
                f'{label} line {source_line} must contain a JSON object'
            )
        yield row


def _row_score_result_ids(row: dict[str, Any]) -> set[str]:
    result_ids: set[str] = set()
    scores = row.get('scores')
    if not isinstance(scores, list):
        return result_ids
    for entry in scores:
        if not isinstance(entry, dict):
            continue
        result_id = entry.get('evaluation_result_id')
        if isinstance(result_id, str):
            result_ids.add(result_id)
    return result_ids


def _row_step_count(row: dict[str, Any]) -> int:
    trace = row.get('trace')
    steps = trace.get('steps') if isinstance(trace, dict) else None
    return len(steps) if isinstance(steps, list) else 0


def _summarize_traces_text(content: str) -> TraceFileSummary:
    evaluation_ids: set[str] = set()
    model_ids: set[str] = set()
    seen_rollouts: set[Rollout] = set()
    duplicate_rollouts: set[Rollout] = set()
    score_result_ids: set[str] = set()
    step_counts: dict[Rollout, int] = {}
    line_count = 0
    for row in _iter_jsonl_objects(content, 'traces'):
        line_count += 1
        evaluation_ids.add(_summary_identifier(row.get('evaluation_id')))
        model_ids.add(_summary_identifier(row.get('model_id')))
        rollout = _row_rollout(row)
        if rollout in seen_rollouts:
            duplicate_rollouts.add(rollout)
        seen_rollouts.add(rollout)
        score_result_ids |= _row_score_result_ids(row)
        step_counts[rollout] = _row_step_count(row)
    return TraceFileSummary(
        line_count=line_count,
        evaluation_ids=frozenset(evaluation_ids),
        model_ids=frozenset(model_ids),
        sample_ids=frozenset(sample_id for _, sample_id, _ in seen_rollouts),
        rollouts=frozenset(seen_rollouts),
        duplicate_rollouts=tuple(
            sorted(duplicate_rollouts, key=_rollout_sort_key)
        ),
        score_result_ids=frozenset(score_result_ids),
        step_counts=tuple(
            sorted(
                step_counts.items(),
                key=lambda item: _rollout_sort_key(item[0]),
            )
        ),
    )


def _colliding_sample_eval_names(
    sample_rollouts: frozenset[Rollout],
) -> dict[str, tuple[str, ...]]:
    """Return sample_ids that appear under more than one evaluation_name."""
    by_sample: dict[str, set[str]] = {}
    for eval_name, sample_id, _ in sample_rollouts:
        if eval_name is not None:
            by_sample.setdefault(sample_id, set()).add(eval_name)
    return {
        sample_id: tuple(sorted(eval_names))
        for sample_id, eval_names in by_sample.items()
        if len(eval_names) > 1
    }


def _dangling_step_citations(
    citations: frozenset[tuple[Rollout, int]],
    step_counts: tuple[tuple[Rollout, int], ...],
    colliding_sample_ids: frozenset[str],
    duplicate_rollouts: frozenset[Rollout] = frozenset(),
) -> list[tuple[Rollout, int, str]]:
    """Return ``(rollout, step_id, reason)`` for invalid or ambiguous step citations.

    Each citation must resolve to exactly one trace row and a ``step_id`` within
    ``1..len(trace.steps)``.
    """
    by_exact = dict(step_counts)
    by_eval_sample: dict[tuple[str | None, str], list[tuple[Rollout, int]]] = {}
    for key, count in step_counts:
        t_eval, t_sample, _ = key
        by_eval_sample.setdefault((t_eval, t_sample), []).append((key, count))

    bad: list[tuple[Rollout, int, str]] = []
    for rollout, step_id in sorted(
        citations, key=lambda item: (_rollout_sort_key(item[0]), item[1])
    ):
        s_eval, s_sample, s_rollout = rollout
        candidate_evals: tuple[str | None, ...] = (
            (s_eval,)
            if s_eval is None or s_sample in colliding_sample_ids
            else (s_eval, None)
        )
        if s_rollout is not None:
            matches = [
                (
                    (cand_eval, s_sample, s_rollout),
                    by_exact[(cand_eval, s_sample, s_rollout)],
                )
                for cand_eval in candidate_evals
                if (cand_eval, s_sample, s_rollout) in by_exact
            ]
        else:
            matches = [
                entry
                for cand_eval in candidate_evals
                for entry in by_eval_sample.get((cand_eval, s_sample), ())
            ]

        if not matches:
            bad.append((rollout, step_id, 'no matching trace row exists'))
        elif len(matches) > 1:
            if s_rollout is None:
                reason = (
                    f'ambiguous across {len(matches)} trace rollouts; '
                    'set rollout_id on the samples row to disambiguate'
                )
            else:
                reason = f'ambiguous across {len(matches)} trace rows'
            bad.append((rollout, step_id, reason))
        else:
            matched_key, max_steps = matches[0]
            if matched_key in duplicate_rollouts:
                bad.append(
                    (
                        rollout,
                        step_id,
                        'ambiguous because trace rollout key is duplicated',
                    )
                )
            elif step_id < 1 or step_id > max_steps:
                bad.append((rollout, step_id, f'trace has {max_steps} step(s)'))
    return bad


def _unmatched_trace_rollouts(
    trace_rollouts: frozenset[Rollout],
    sample_rollouts: frozenset[Rollout],
) -> list[Rollout]:
    """Return trace rollouts that join no row of ``sample_rollouts``.

    A trace with an explicit ``evaluation_name`` joins only samples with that
    ``evaluation_name``; one without matches by ``sample_id`` (colliding
    ``sample_id``s across ``evaluation_name``s are rejected separately). A
    trace with an explicit ``rollout_id`` joins a sample with the same
    ``rollout_id`` or ``rollout_id=None``; a trace with ``rollout_id=None``
    joins only a sample with ``rollout_id=None``.
    """
    sample_by_sample_rollout = {
        (sample_id, rollout_id) for _, sample_id, rollout_id in sample_rollouts
    }
    unmatched: list[Rollout] = []
    for trace in trace_rollouts:
        t_eval, t_sample, t_rollout = trace
        if t_eval is not None:
            matched = (t_eval, t_sample, t_rollout) in sample_rollouts or (
                t_eval,
                t_sample,
                None,
            ) in sample_rollouts
        else:
            matched = (t_sample, t_rollout) in sample_by_sample_rollout or (
                t_sample,
                None,
            ) in sample_by_sample_rollout
        if not matched:
            unmatched.append(trace)
    return sorted(unmatched, key=_rollout_sort_key)


def _untraced_sample_rollouts(
    multi_call_rollouts: frozenset[Rollout],
    trace_rollouts: frozenset[Rollout],
    colliding_sample_ids: frozenset[str],
) -> list[Rollout]:
    """Return multi-call sample rollouts that join no row of ``trace_rollouts``.

    A sample with an explicit ``rollout_id`` requires a trace with that exact
    ``rollout_id``; a sample with ``rollout_id=None`` matches any trace for the
    same ``(evaluation_name, sample_id)``. A trace with ``evaluation_name=None``
    can satisfy a sample only when ``sample_id`` does not collide across
    ``evaluation_name``s in the samples file.
    """
    trace_eval_samples = {
        (t_eval, t_sample) for t_eval, t_sample, _ in trace_rollouts
    }
    untraced: list[Rollout] = []
    for sample in multi_call_rollouts:
        s_eval, s_sample, s_rollout = sample
        candidate_evals: tuple[str | None, ...] = (
            (s_eval,)
            if s_eval is None or s_sample in colliding_sample_ids
            else (s_eval, None)
        )
        if s_rollout is not None:
            matched = any(
                (cand_eval, s_sample, s_rollout) in trace_rollouts
                for cand_eval in candidate_evals
            )
        else:
            matched = any(
                (cand_eval, s_sample) in trace_eval_samples
                for cand_eval in candidate_evals
            )
        if not matched:
            untraced.append(sample)
    return sorted(untraced, key=_rollout_sort_key)


def _describe_sample(eval_name: str | None, sample_id: str) -> str:
    if eval_name is None:
        return f'sample_id {sample_id!r}'
    return f'sample_id {sample_id!r} in evaluation_name {eval_name!r}'


def _describe_rollout(rollout: Rollout) -> str:
    eval_name, sample_id, rollout_id = rollout
    parts = [f'sample_id {sample_id!r}']
    if rollout_id is not None:
        parts.append(f'with rollout_id {rollout_id!r}')
    if eval_name is not None:
        parts.append(f'in evaluation_name {eval_name!r}')
    return ' '.join(parts)


def _compare_samples_and_traces(
    samples_path: str,
    samples: InstanceFileSummary,
    traces: TraceFileSummary,
) -> list[str]:
    """Check bidirectional rollout joins and step_id citations between samples and traces."""
    errors: list[str] = []
    colliding = _colliding_sample_eval_names(samples.rollouts)
    colliding_ids = frozenset(colliding)

    ambiguous_eval_traces = sorted(
        (
            trace
            for trace in traces.rollouts
            if trace[0] is None and trace[1] in colliding_ids
        ),
        key=_rollout_sort_key,
    )
    if ambiguous_eval_traces:
        example = ambiguous_eval_traces[0]
        eval_names = list(colliding[example[1]])
        errors.append(
            f'{len(ambiguous_eval_traces)} trace row(s) omit evaluation_name '
            'for a sample_id that appears under multiple evaluation_name '
            f'values in {samples_path!r}, e.g. {_describe_rollout(example)} '
            f'(samples have {eval_names!r}); set evaluation_name on each '
            'trace row to disambiguate'
        )

    unmatched = _unmatched_trace_rollouts(traces.rollouts, samples.rollouts)
    if unmatched:
        errors.append(
            f'{len(unmatched)} trace row(s) join no row of the '
            f'samples file {samples_path!r}, e.g. '
            f'{_describe_rollout(unmatched[0])}; every trace must '
            'join a samples row by evaluation_name, sample_id and rollout_id'
        )
    untraced = _untraced_sample_rollouts(
        samples.multi_call_rollouts, traces.rollouts, colliding_ids
    )
    if untraced:
        errors.append(
            f'{len(untraced)} multi_turn or agentic rollout(s) in '
            f'the samples file {samples_path!r} have no trace row, '
            f'e.g. {_describe_rollout(untraced[0])}; the transcript '
            'of every multi_turn or agentic sample must be a row of '
            'the traces file'
        )
    if samples.step_citations:
        dangling = _dangling_step_citations(
            samples.step_citations,
            traces.step_counts,
            colliding_ids,
            frozenset(traces.duplicate_rollouts),
        )
        if dangling:
            bad_rollout, bad_step, detail_msg = dangling[0]
            errors.append(
                f'{len(dangling)} answer_attribution.step_id '
                f'reference(s) in {samples_path!r} do not resolve to a '
                f'unique trace step, e.g. step_id {bad_step} on '
                f'{_describe_rollout(bad_rollout)} ({detail_msg})'
            )
    return errors


def _compare_aggregate_and_traces(
    aggregate_repo_path: str,
    aggregate_data: dict[str, Any],
    traces: TraceFileSummary,
    available_files: Container[str],
    read_repo_file: Callable[[str], str] | None,
) -> list[str]:
    if not traces.content_valid:
        return []

    errors: list[str] = []
    if traces.line_count == 0:
        errors.append('traces companion must contain at least one JSONL row')
    expected_evaluation_id = aggregate_data.get('evaluation_id')
    unexpected_evaluation_ids = traces.evaluation_ids - {
        _summary_identifier(expected_evaluation_id)
    }
    if unexpected_evaluation_ids:
        errors.append(
            'traces evaluation_id values must match the aggregate '
            f'evaluation_id {expected_evaluation_id!r}; got '
            f'{sorted(unexpected_evaluation_ids)!r}'
        )

    model_info = aggregate_data.get('model_info')
    expected_model_id = (
        model_info.get('id') if isinstance(model_info, dict) else None
    )
    unexpected_model_ids = traces.model_ids - {
        _summary_identifier(expected_model_id)
    }
    if unexpected_model_ids:
        errors.append(
            'traces model_id values must match the aggregate '
            f'model_info.id {expected_model_id!r}; got '
            f'{sorted(unexpected_model_ids)!r}'
        )

    detail = aggregate_data.get('detailed_traces')
    total_rows = detail.get('total_rows') if isinstance(detail, dict) else None
    if isinstance(total_rows, int) and total_rows != traces.line_count:
        errors.append(
            'detailed_traces.total_rows does not match the companion '
            f'file: declared {total_rows}, found {traces.line_count}'
        )

    if traces.score_result_ids:
        known_result_ids = {
            result.get('evaluation_result_id')
            for result in (aggregate_data.get('evaluation_results') or [])
            if isinstance(result, dict)
            and isinstance(result.get('evaluation_result_id'), str)
        }
        unknown_result_ids = sorted(traces.score_result_ids - known_result_ids)
        if unknown_result_ids:
            errors.append(
                'traces scores reference evaluation_result_id(s) absent from '
                f'aggregate evaluation_results: {unknown_result_ids!r}'
            )

    # Where the run publishes a samples file, every trace must join a
    # samples row and every multi_turn or agentic samples row a trace.
    try:
        samples_path = resolve_companion_repo_path(
            aggregate_repo_path, aggregate_data
        )
    except ValueError:
        samples_path = None  # reported by the samples companion check
    if (
        samples_path is not None
        and samples_path in available_files
        and read_repo_file is not None
    ):
        try:
            samples = _summarize_jsonl_text(read_repo_file(samples_path))
        except (OSError, ValueError):
            samples = None  # reported by the samples companion check
        if samples is not None:
            errors.extend(
                _compare_samples_and_traces(samples_path, samples, traces)
            )
    return errors


def check_traces_companion_exists(
    repo_path: str,
    aggregate_data: dict[str, Any],
    available_files: Container[str],
    read_repo_file: Callable[[str], str] | None = None,
) -> list[str]:
    """Enforce an aggregate's forward and reverse traces relationship."""
    aggregate_path = PurePosixPath(
        eee_io.strip_compression_suffix_text(repo_path)
    )
    expected_path = (
        aggregate_path.parent / f'{aggregate_path.stem}{eee_io.TRACES_SUFFIX}'
    ).as_posix()
    physical_variants = eee_io.present_repo_variants(
        expected_path, available_files
    )
    detail = aggregate_data.get('detailed_traces')
    if detail is None:
        if physical_variants:
            return [
                'detailed_traces is required because sibling '
                f'traces file {physical_variants[0]!r} exists'
            ]
        return []

    try:
        resolved_text = resolve_traces_repo_path(repo_path, aggregate_data)
    except ValueError as exc:
        return [str(exc)]
    if resolved_text is None:
        return []

    errors: list[str] = []
    for path_error in check_path_structure(resolved_text):
        errors.append(
            'detailed_traces.file_path: declared companion has '
            f'invalid datastore path: {path_error}'
        )
    if resolved_text not in available_files:
        errors.append(
            'detailed_traces.file_path: referenced companion '
            f'{resolved_text!r} was not found in the dataset or this batch'
        )
        return errors
    if read_repo_file is None:
        errors.append(
            'detailed_traces.file_path: companion contents could not '
            'be checked because no repository file reader was provided'
        )
        return errors
    try:
        traces = _summarize_traces_text(read_repo_file(resolved_text))
    except (OSError, ValueError) as exc:
        errors.append(
            'detailed_traces.file_path: could not inspect companion '
            f'{resolved_text!r}: {exc}'
        )
        return errors
    errors.extend(check_rollout_identity(traces))
    errors.extend(
        _compare_aggregate_and_traces(
            repo_path,
            aggregate_data,
            traces,
            available_files,
            read_repo_file,
        )
    )
    return errors


def check_traces_aggregate(
    repo_path: str,
    traces: TraceFileSummary,
    available_files: Container[str],
    read_repo_file: Callable[[str], str] | None = None,
) -> list[str]:
    """Require a traces file's aggregate to exist and point back to it."""
    aggregate_logical_path = _aggregate_repo_path_for_traces(repo_path)
    if aggregate_logical_path is None:
        return []
    aggregate_variants = eee_io.present_repo_variants(
        aggregate_logical_path, available_files
    )
    if not aggregate_variants:
        return [
            f'traces file requires sibling aggregate {aggregate_logical_path!r}'
        ]
    if len(aggregate_variants) > 1:
        return [
            'traces file has multiple physical variants of sibling '
            'aggregate: ' + ', '.join(repr(path) for path in aggregate_variants)
        ]
    aggregate_path = aggregate_variants[0]
    if read_repo_file is None:
        return [
            f'sibling aggregate {aggregate_path!r} could not be checked '
            'because no repository file reader was provided'
        ]
    try:
        aggregate_data = strict_json_loads(read_repo_file(aggregate_path))
    except (OSError, json.JSONDecodeError, StrictJSONError) as exc:
        return [
            f'could not inspect sibling aggregate {aggregate_path!r}: {exc}'
        ]
    if not isinstance(aggregate_data, dict):
        return [
            f'sibling aggregate {aggregate_path!r} must contain a JSON object'
        ]
    if aggregate_data.get('detailed_traces') is None:
        return [
            f'sibling aggregate {aggregate_path!r} must declare '
            'detailed_traces for this traces file'
        ]
    try:
        declared = resolve_traces_repo_path(aggregate_path, aggregate_data)
    except ValueError as exc:
        return [str(exc)]
    if declared != repo_path:
        return [
            f'sibling aggregate {aggregate_path!r} does not point to '
            f'this traces file {repo_path!r}'
        ]
    return _compare_aggregate_and_traces(
        aggregate_path,
        aggregate_data,
        traces,
        available_files,
        read_repo_file,
    )


def check_rollout_identity(traces: TraceFileSummary) -> list[str]:
    """Require unambiguous (evaluation_name, sample_id, rollout_id) trace keys."""
    errors: list[str] = []
    if traces.duplicate_rollouts:
        errors.append(
            f'{len(traces.duplicate_rollouts)} '
            '(evaluation_name, sample_id, rollout_id) key(s) occur on more '
            f'than one row, e.g. {_describe_rollout(traces.duplicate_rollouts[0])}. '
            'Give each rollout of a sample its own rollout_id.'
        )

    rollouts_by_sample: dict[tuple[str | None, str], set[str | None]] = {}
    eval_names_by_sample_id: dict[str, set[str | None]] = {}
    for eval_name, sample_id, rollout_id in traces.rollouts:
        rollouts_by_sample.setdefault((eval_name, sample_id), set()).add(
            rollout_id
        )
        eval_names_by_sample_id.setdefault(sample_id, set()).add(eval_name)

    mixed_rollouts = sorted(
        (
            key
            for key, rollout_ids in rollouts_by_sample.items()
            if None in rollout_ids and len(rollout_ids) > 1
        ),
        key=lambda item: (item[0] is not None, item[0] or '', item[1]),
    )
    if mixed_rollouts:
        eval_name, sample_id = mixed_rollouts[0]
        errors.append(
            f'{len(mixed_rollouts)} sample(s) mix null and non-null '
            f'rollout_id values, e.g. {_describe_sample(eval_name, sample_id)}. '
            'Give every rollout of a sample an explicit rollout_id or emit '
            'a single row with rollout_id omitted.'
        )

    mixed_eval_names = sorted(
        sample_id
        for sample_id, eval_names in eval_names_by_sample_id.items()
        if None in eval_names and len(eval_names) > 1
    )
    if mixed_eval_names:
        errors.append(
            f'{len(mixed_eval_names)} sample_id(s) mix omitted and explicit '
            f'evaluation_name values, e.g. sample_id {mixed_eval_names[0]!r}. '
            'Set evaluation_name on every trace row for that sample_id or '
            'omit it on all of them.'
        )
    return errors


def check_trace_media_paths(
    traces: TraceFileSummary,
) -> list[str]:
    """Warn when a trace points at files the datastore does not hold."""
    if not traces.local_media_paths:
        return []
    paths = traces.local_media_paths
    return [
        f'{len(paths)} distinct image, audio or trace reference(s) are '
        f'file paths rather than URLs, e.g. {paths[0]!r}. The datastore '
        'stores no files beside a traces file, so a reader cannot '
        'resolve them. Carry a trajectory file the source wrote beside '
        "the main one in the row's linked_traces, keyed by the path as "
        'written; publish media elsewhere and reference it by URL.'
    ]


def _local_references_in_row(row: Any) -> set[str]:
    """Return the references of a traces row that nothing in the row resolves.

    The row's trace and every document in its ``linked_traces`` are
    scanned; a reference that names a ``linked_traces`` key is resolved.
    """
    if not isinstance(row, dict):
        return set()
    linked = row.get('linked_traces')
    linked = linked if isinstance(linked, dict) else {}
    found = _local_references_in_trace(row.get('trace'))
    for document in linked.values():
        found |= _local_references_in_trace(document)
    return found - set(linked)


def _local_references_in_trace(trace: Any) -> set[str]:
    """Return non-URL media and trace references inside one ATIF object.

    Inline ``data:`` URIs carry their content and are not references.
    """
    found: set[str] = set()
    if not isinstance(trace, dict):
        return found

    def note(value: Any) -> None:
        if (
            isinstance(value, str)
            and value
            and not _URL_RE.match(value)
            and not value.startswith('data:')
        ):
            found.add(value)

    def scan_content(content: Any) -> None:
        if not isinstance(content, list):
            return
        for part in content:
            source = part.get('source') if isinstance(part, dict) else None
            if isinstance(source, dict):
                note(source.get('path'))

    note(trace.get('continued_trajectory_ref'))
    steps = trace.get('steps')
    for step in steps if isinstance(steps, list) else []:
        if not isinstance(step, dict):
            continue
        scan_content(step.get('message'))
        observation = step.get('observation')
        results = (
            observation.get('results')
            if isinstance(observation, dict)
            else None
        )
        for result in results if isinstance(results, list) else []:
            if not isinstance(result, dict):
                continue
            scan_content(result.get('content'))
            refs = result.get('subagent_trajectory_ref')
            for ref in refs if isinstance(refs, list) else []:
                if isinstance(ref, dict):
                    note(ref.get('trajectory_path'))
    subagents = trace.get('subagent_trajectories')
    for subagent in subagents if isinstance(subagents, list) else []:
        found |= _local_references_in_trace(subagent)
    return found


def check_sample_id_redaction(
    samples: InstanceFileSummary | TraceFileSummary,
) -> list[str]:
    """Warn when sample_ids contain a scrubber's redaction placeholder."""
    if not samples.redacted_sample_ids:
        return []
    ids = sorted(samples.redacted_sample_ids)
    return [
        f'sample_id: {len(ids)} distinct sample_id(s) contain a redaction '
        f'placeholder, e.g. {ids[0]!r}. A secret or PII scrubber has '
        'rewritten the identifier, so different samples can now share one '
        'sample_id. Scrub text fields only, or restore the source ids '
        'afterwards.'
    ]


def check_score_metadata(data: dict[str, Any]) -> list[str]:
    """Validate supplied bounds and require them for continuous metrics."""
    warnings: list[str] = []
    results = data.get('evaluation_results')
    if not isinstance(results, list):
        return warnings

    for index, result in enumerate(results):
        if not isinstance(result, dict):
            continue
        metric = result.get('metric_config')
        if not isinstance(metric, dict):
            continue
        score_type = metric.get('score_type')
        if score_type is not None and (
            not isinstance(score_type, str) or not score_type.strip()
        ):
            warnings.append(
                f"evaluation_results[{index}].metric_config: invalid 'score_type'"
            )

        raw_lo = metric.get('min_score')
        raw_hi = metric.get('max_score')
        lo = _metric_bound(raw_lo)
        hi = _metric_bound(raw_hi)
        requires_bounds = score_type == 'continuous'
        for key, raw_value, value in (
            ('min_score', raw_lo, lo),
            ('max_score', raw_hi, hi),
        ):
            if value is None and (requires_bounds or raw_value is not None):
                warnings.append(
                    f'evaluation_results[{index}].metric_config: missing or '
                    f"invalid '{key}'"
                )

        score_details = result.get('score_details')
        if not isinstance(score_details, dict):
            continue
        score = score_details.get('score')
        if not _is_finite_number(score):
            warnings.append(
                f'evaluation_results[{index}].score_details.score: expected a '
                f'finite number, got {score!r}'
            )
            continue
        uncertainty = score_details.get('uncertainty')
        if isinstance(uncertainty, dict):
            finite_uncertainty_fields = {
                'standard_deviation': uncertainty.get('standard_deviation'),
            }
            standard_error = uncertainty.get('standard_error')
            if isinstance(standard_error, dict):
                finite_uncertainty_fields['standard_error.value'] = (
                    standard_error.get('value')
                )
            confidence_interval = uncertainty.get('confidence_interval')
            if isinstance(confidence_interval, dict):
                for name in ('lower', 'upper', 'confidence_level'):
                    if name in confidence_interval:
                        finite_uncertainty_fields[
                            f'confidence_interval.{name}'
                        ] = confidence_interval.get(name)
            for field_name, value in finite_uncertainty_fields.items():
                if value is not None and not _is_finite_number(value):
                    warnings.append(
                        f'evaluation_results[{index}].score_details.'
                        f'uncertainty.{field_name}: expected a finite number, '
                        f'got {value!r}'
                    )
        if lo is not None and hi is not None and lo > hi:
            warnings.append(
                f'evaluation_results[{index}].metric_config: min_score '
                f'{raw_lo} is greater than max_score {raw_hi}'
            )
            continue
        if lo is not None and hi is not None and (score < lo or score > hi):
            warnings.append(
                f'evaluation_results[{index}]: score {score} is outside '
                f'[min_score={raw_lo}, max_score={raw_hi}]'
            )
    return warnings


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _metric_bound(value: Any) -> float | None:
    """Return a comparable metric bound, including the strict-JSON infinity form."""
    if value == 'Infinity':
        return math.inf
    if value == '-Infinity':
        return -math.inf
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and not math.isnan(value)
    ):
        return float(value)
    return None


def check_model_identity_path(
    repo_path: str, data: dict[str, Any]
) -> list[str]:
    """Warn when a record's identity and its directory address different models.

    ``data/<collection>/<developer>/<model>/`` is how the datastore is queried,
    so a reader who looks up a model by path finds only the records filed under
    the spelling they guessed. When ``model_info`` addresses one directory and
    the file sits in another, the same model is two models to every consumer.
    Nothing reports it today: the path check only looks at the path's shape, and
    the record is perfectly valid where it sits.

    An identity that names no directory at all — a blank id, a flat id with no
    ``developer``, a developer of ``unknown``, a name that is not a portable
    path component — is the same disagreement seen from the other side, and is
    reported with the reason :func:`datastore_path_components` gives.

    The message names both directories and asks for agreement without saying
    which side moves: the published datastore mixes cased and lowercase
    spellings for developers and models alike, so a per-file check has no
    convention to appeal to. Warnings, not errors, because already-published
    records would fail.
    """
    if check_path_structure(repo_path):
        return []  # the path-structure check already reported this path
    model_info = data.get('model_info')
    if not isinstance(model_info, dict):
        return []
    model_id = model_info.get('id')
    if not isinstance(model_id, str):
        return []  # a non-string id is a schema error
    stated_developer = model_info.get('developer')
    if (
        '/' not in model_id
        and stated_developer is not None
        and not isinstance(stated_developer, str)
    ):
        # Only a flat id reads this field, and a non-string value is already a
        # schema error — one this check would restate as "developer is
        # required" about a populated field.
        return []

    collection, developer, model = repo_path.split('/')[1:4]
    try:
        # Ask the publisher where this identity files, so the check cannot
        # drift from datastore_output_dir. Only the developer and model
        # components are compared, so a placeholder stands in for the
        # collection: a collection directory the publisher would refuse is not
        # this check's finding, and reporting it under model_info would send
        # the reader to the wrong field.
        _, expected_developer, expected_model = datastore_path_components(
            'collection', model_id, stated_developer
        )
    except ValueError as exc:
        return [
            f'model_info: id {model_id!r} names no datastore directory — '
            f'{exc}. The datastore is queried by '
            'data/<collection>/<developer>/<model>/, so a reader who has the '
            'model and not the path cannot find this record'
        ]
    if (developer, model) == (expected_developer, expected_model):
        return []
    return [
        f'model_info: id {model_id!r} addresses '
        f'{collection}/{expected_developer}/{expected_model}/ but the file is '
        f'in {collection}/{developer}/{model}/. The datastore is queried by '
        'path, so one model under two paths is two models to every reader — '
        'make the identity and the directory agree on the spelling this '
        'collection already uses, rather than publishing under both'
    ]


def check_model_deployment(data: dict[str, Any]) -> list[str]:
    """Require independent deployment-control and weight-availability axes.

    ``deployment_type`` describes who controlled the inference deployment;
    ``model_availability`` describes whether model weights are available.
    Neither value constrains the other. This rule deliberately performs no
    provider-specific existence check.
    """
    warnings: list[str] = []

    def check_one(model_info: Any, location: str) -> None:
        if not isinstance(model_info, dict):
            return
        details = model_info.get('additional_details')
        if not isinstance(details, dict):
            details = {}
        deployment_type = details.get('deployment_type')
        if deployment_type is None:
            warnings.append(
                f"{location}.additional_details: missing 'deployment_type' "
                f'(expected {"|".join(_DEPLOYMENT_TYPES)})'
            )
        elif deployment_type not in _DEPLOYMENT_TYPES:
            warnings.append(
                f'{location}.additional_details.deployment_type: expected '
                f'one of {list(_DEPLOYMENT_TYPES)}, got '
                f'{deployment_type!r}'
            )

        availability = details.get('model_availability')
        if availability is None:
            warnings.append(
                f'{location}.additional_details: missing '
                f"'model_availability' (expected "
                f'{"|".join(_MODEL_AVAILABILITY_TYPES)})'
            )
        elif availability not in _MODEL_AVAILABILITY_TYPES:
            warnings.append(
                f'{location}.additional_details.model_availability: '
                f'expected one of {list(_MODEL_AVAILABILITY_TYPES)}, got '
                f'{availability!r}'
            )

    check_one(data.get('model_info'), 'model_info')
    results = data.get('evaluation_results')
    if isinstance(results, list):
        for result_index, result in enumerate(results):
            if not isinstance(result, dict):
                continue
            metric = result.get('metric_config')
            details = (
                metric.get('additional_details')
                if isinstance(metric, dict)
                else None
            )
            encoded = (
                details.get('llm_scoring')
                if isinstance(details, dict)
                else None
            )
            if encoded is None:
                continue
            location = (
                f'evaluation_results[{result_index}].metric_config.'
                'additional_details.llm_scoring'
            )
            try:
                scoring = json.loads(encoded)
            except (TypeError, ValueError):
                scoring = None
            if not isinstance(scoring, dict):
                warnings.append(
                    f'{location}: expected a JSON-encoded object describing '
                    'the LLM judge'
                )
                continue
            judges = scoring.get('judges')
            if not isinstance(judges, list):
                continue
            for judge_index, judge in enumerate(judges):
                if not isinstance(judge, dict):
                    continue
                check_one(
                    judge.get('model_info'),
                    f'{location}.judges[{judge_index}].model_info',
                )
    return warnings


# Aggregate keys schema 0.4.0 removed, as paths below one evaluation result,
# with where the value belongs now.
_REMOVED_RESULT_FIELDS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ('evaluation_timestamp',),
        'renamed evaluation_results_timestamp',
    ),
    (
        ('score_details', 'details'),
        'renamed score_details.additional_details',
    ),
    (
        ('metric_config', 'llm_scoring'),
        "moved to metric_config.additional_details['llm_scoring'] as a "
        'JSON string',
    ),
    *(
        (
            ('generation_config', 'generation_args', name),
            f"moved to generation_config.additional_details['{name}'] as a "
            'JSON string',
        )
        for name in ('agentic_eval_config', 'eval_plan', 'eval_limits')
    ),
)


def _schema_version_tuple(value: Any) -> tuple[int, ...] | None:
    if not isinstance(value, str):
        return None
    try:
        return tuple(int(part) for part in value.strip().split('.'))
    except ValueError:
        return None


def check_removed_fields(data: dict[str, Any]) -> list[str]:
    """Reject keys schema 0.4.0 removed from a record that claims 0.4.0 or later.

    Most aggregate objects accept unknown keys, so a record written in the
    0.3.0 shape under a newer ``schema_version`` would otherwise validate
    while its judge configuration, score details and result timestamps went
    unread. A record still stamped with an earlier version is left alone.
    """
    version = _schema_version_tuple(data.get('schema_version'))
    if version is not None and version < (0, 4, 0):
        return []
    results = data.get('evaluation_results')
    errors: list[str] = []
    for index, result in enumerate(
        results if isinstance(results, list) else []
    ):
        for path, replacement in _REMOVED_RESULT_FIELDS:
            node: Any = result
            for key in path:
                node = node.get(key) if isinstance(node, dict) else None
                if node is None:
                    break
            if node is not None:
                errors.append(
                    f'evaluation_results[{index}].{".".join(path)}: removed '
                    f'in schema 0.4.0; {replacement}'
                )
    return errors


def _file_check_path(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    return check_path_structure(context.repo_path)


def _aggregate_check_companion(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, dict):
        return []
    return check_companion_exists(
        context.repo_path,
        data,
        context.available_files,
        context.read_repo_file,
    )


def _instance_check_companion(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, InstanceFileSummary):
        return []
    return check_instance_companion(
        context.repo_path,
        data,
        context.available_files,
        context.read_repo_file,
    )


def _instance_check_sample_id_redaction(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, InstanceFileSummary):
        return []
    return check_sample_id_redaction(data)


def _aggregate_check_traces_companion(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, dict):
        return []
    return check_traces_companion_exists(
        context.repo_path,
        data,
        context.available_files,
        context.read_repo_file,
    )


def _trace_check_aggregate(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, TraceFileSummary):
        return []
    return check_traces_aggregate(
        context.repo_path,
        data,
        context.available_files,
        context.read_repo_file,
    )


def _trace_check_rollout_identity(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, TraceFileSummary):
        return []
    return check_rollout_identity(data)


def _trace_check_sample_id_redaction(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, TraceFileSummary):
        return []
    return check_sample_id_redaction(data)


def _trace_check_media_paths(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, TraceFileSummary):
        return []
    return check_trace_media_paths(data)


def _aggregate_check_score_metadata(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, dict):
        return []
    return check_score_metadata(data)


def _aggregate_check_model_deployment(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, dict):
        return []
    return check_model_deployment(data)


def _aggregate_check_removed_fields(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, dict):
        return []
    return check_removed_fields(data)


def _aggregate_check_model_identity_path(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, dict):
        return []
    return check_model_identity_path(context.repo_path, data)


REGISTERED_CHECKS: tuple[ValidationCheck, ...] = (
    ValidationCheck('path structure', 'file', 'error', _file_check_path),
    ValidationCheck(
        'companion file', 'aggregate', 'error', _aggregate_check_companion
    ),
    ValidationCheck(
        'aggregate file', 'instance', 'error', _instance_check_companion
    ),
    ValidationCheck(
        'sample id redaction',
        'instance',
        'warning',
        _instance_check_sample_id_redaction,
    ),
    ValidationCheck(
        'traces file',
        'aggregate',
        'error',
        _aggregate_check_traces_companion,
    ),
    ValidationCheck('aggregate file', 'trace', 'error', _trace_check_aggregate),
    ValidationCheck(
        'rollout identity',
        'trace',
        'error',
        _trace_check_rollout_identity,
    ),
    ValidationCheck(
        'sample id redaction',
        'trace',
        'warning',
        _trace_check_sample_id_redaction,
    ),
    ValidationCheck(
        'trace media paths',
        'trace',
        'warning',
        _trace_check_media_paths,
    ),
    ValidationCheck(
        'score metadata', 'aggregate', 'error', _aggregate_check_score_metadata
    ),
    ValidationCheck(
        'model deployment',
        'aggregate',
        'error',
        _aggregate_check_model_deployment,
    ),
    ValidationCheck(
        'removed fields', 'aggregate', 'error', _aggregate_check_removed_fields
    ),
    ValidationCheck(
        'model identity path',
        'aggregate',
        'warning',
        _aggregate_check_model_identity_path,
    ),
)


def run_registered_checks(
    context: ValidationContext,
    *,
    file_type: Literal['aggregate', 'instance', 'trace'],
    data: ValidationPayload,
    checks: tuple[ValidationCheck, ...] = REGISTERED_CHECKS,
) -> SemanticCheckReport:
    """Run registered checks and preserve their explicit severity."""
    report = SemanticCheckReport()
    for check in checks:
        if check.scope not in {'file', file_type}:
            continue
        try:
            messages = check.run(context, data)
        except Exception as exc:
            raise SemanticCheckError(
                f'{check.name} check did not complete: '
                f'{type(exc).__name__}: {exc or "<no detail>"}'
            ) from exc
        if check.severity == 'error':
            report.errors.extend(
                semantic_error_to_dict(message) for message in messages
            )
        elif check.severity == 'warning':
            report.warnings.extend(
                warning_to_dict(message) for message in messages
            )
        else:
            raise SemanticCheckError(
                f'{check.name} check has unsupported severity {check.severity!r}'
            )
    return report


def _append_file_read_error(report: ValidationReport, exc: Exception) -> None:
    if isinstance(exc, eee_io.CodecUnavailableError):
        error_type = 'codec_unavailable'
    elif isinstance(exc, eee_io.CompressedReadError):
        error_type = 'compressed_read_error'
    else:
        error_type = 'io_error'
    report.valid = False
    report.errors.append({'loc': '(file)', 'msg': str(exc), 'type': error_type})


def _append_duplicate_variant_error(
    report: ValidationReport,
    repo_path: str,
    available_files: Container[str],
) -> None:
    variants = eee_io.present_repo_variants(repo_path, available_files)
    if len(variants) <= 1:
        return
    report.valid = False
    report.errors.append(
        {
            'loc': '(file)',
            'msg': (
                'multiple physical variants exist for one logical EEE result: '
                + ', '.join(variants)
            ),
            'type': 'duplicate_variant',
        }
    )


def validate_aggregate(
    file_path: Path,
    *,
    repo_path: str | None = None,
    available_files: Container[str] | None = None,
    read_repo_file: Callable[[str], str] | None = None,
    run_semantic_checks: bool = False,
) -> ValidationReport:
    """Validate one aggregate file and its repository relationship."""
    report = ValidationReport(
        file_path=file_path, valid=True, file_type='aggregate'
    )
    try:
        raw = eee_io.read_eee_text(file_path)
    except (
        eee_io.CodecUnavailableError,
        eee_io.CompressedReadError,
        OSError,
        UnicodeError,
    ) as exc:
        _append_file_read_error(report, exc)
        return report

    try:
        loaded = strict_json_loads(raw)
    except (json.JSONDecodeError, StrictJSONError) as exc:
        location, message = _json_error_details(exc)
        report.valid = False
        report.errors.append(
            {
                'loc': location,
                'msg': message,
                'type': 'json_parse_error',
            }
        )
        return report

    data = loaded if isinstance(loaded, dict) else None
    try:
        EvaluationLog.model_validate(loaded)
    except ValidationError as exc:
        report.valid = False
        report.errors = pydantic_errors_to_dicts(exc)

    if run_semantic_checks:
        if repo_path is None:
            report.valid = False
            report.errors.append(
                {
                    'loc': '(semantic checks)',
                    'msg': 'repo_path is required for repository validation',
                    'type': 'semantic_check_error',
                }
            )
            return report
        if available_files is None:
            available_files = frozenset({repo_path})
        _append_duplicate_variant_error(report, repo_path, available_files)
        context = ValidationContext(
            repo_path=repo_path,
            available_files=available_files,
            read_repo_file=read_repo_file,
        )
        try:
            semantic_report = run_registered_checks(
                context, file_type='aggregate', data=data
            )
            report.errors.extend(semantic_report.errors)
            report.warnings.extend(semantic_report.warnings)
            if semantic_report.errors:
                report.valid = False
        except SemanticCheckError as exc:
            report.valid = False
            report.errors.append(
                {
                    'loc': '(semantic checks)',
                    'msg': str(exc),
                    'type': 'semantic_check_error',
                }
            )

    return report


def _is_legacy_030_row(row: Any) -> bool:
    """True for a samples row still stamped 0.3.0 under a newer schema."""
    return (
        get_schema_version() != '0.3.0'
        and isinstance(row, dict)
        and row.get('schema_version') == '0.3.0'
    )


def _without_030_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Return a 0.3.0 row without the fields schema 0.4.0 removed.

    A row stored before 0.4.0 is validated in the shape it was written in:
    ``evaluation.is_correct``, ``messages`` and
    ``answer_attribution[].turn_idx`` are set aside, not rejected.
    """
    payload = {key: value for key, value in row.items() if key != 'messages'}
    evaluation = row.get('evaluation')
    if isinstance(evaluation, dict) and isinstance(
        evaluation.get('is_correct'), bool
    ):
        payload['evaluation'] = {
            key: value
            for key, value in evaluation.items()
            if key != 'is_correct'
        }
    attribution = row.get('answer_attribution')
    if isinstance(attribution, list):
        payload['answer_attribution'] = [
            {key: value for key, value in item.items() if key != 'turn_idx'}
            if isinstance(item, dict) and isinstance(item.get('turn_idx'), int)
            else item
            for item in attribution
        ]
    return payload


def _validate_instance_line(
    line: str, line_num: int
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    try:
        data = strict_json_loads(line)
    except (json.JSONDecodeError, StrictJSONError) as exc:
        location, message = _json_error_details(exc, line_num=line_num)
        return (
            [
                {
                    'loc': location,
                    'msg': message,
                    'type': 'json_parse_error',
                }
            ],
            None,
        )

    payload = _without_030_fields(data) if _is_legacy_030_row(data) else data

    try:
        InstanceLevelEvaluationLog.model_validate(payload)
    except ValidationError as exc:
        errors = pydantic_errors_to_dicts(exc)
        for error in errors:
            error['loc'] = f'line {line_num} -> {error["loc"]}'
        return errors, data if isinstance(data, dict) else None

    return [], data if isinstance(data, dict) else None


def validate_instance_file(
    file_path: Path,
    max_errors: int = DEFAULT_MAX_ERRORS,
    *,
    repo_path: str | None = None,
    available_files: Container[str] | None = None,
    read_repo_file: Callable[[str], str] | None = None,
    run_semantic_checks: bool = False,
) -> ValidationReport:
    """Validate one JSONL file and its repository relationship."""
    report = ValidationReport(
        file_path=file_path, valid=True, file_type='instance'
    )

    evaluation_ids: set[str] = set()
    model_ids: set[str] = set()
    redacted_sample_ids: set[str] = set()
    non_binary_scores: dict[tuple[str | None, str | None], float] = {}
    rollouts: set[Rollout] = set()
    multi_call_rollouts: set[Rollout] = set()
    step_citations: set[tuple[Rollout, int]] = set()
    content_valid = True
    try:
        for line_num, line in enumerate(
            eee_io.iter_eee_text_lines(file_path), start=1
        ):
            stripped = line.strip()
            if not stripped:
                continue

            report.line_count += 1
            line_errors, data = _validate_instance_line(stripped, line_num)
            if data is not None:
                evaluation_ids.add(
                    _summary_identifier(data.get('evaluation_id'))
                )
                model_ids.add(_summary_identifier(data.get('model_id')))
                sample_id = data.get('sample_id')
                if isinstance(
                    sample_id, str
                ) and _REDACTION_PLACEHOLDER_RE.search(sample_id):
                    redacted_sample_ids.add(sample_id)
                _record_non_binary_score(data, non_binary_scores)
                rollout = _row_rollout(data)
                rollouts.add(rollout)
                if _is_multi_call_row(data):
                    multi_call_rollouts.add(rollout)
                for step_id in _row_step_citations(data):
                    step_citations.add((rollout, step_id))
            if not line_errors:
                continue

            report.valid = False
            content_valid = False
            remaining = max_errors - len(report.errors)
            if remaining <= 0:
                report.errors.append(
                    {
                        'loc': '(truncated)',
                        'msg': (
                            f'Error limit reached ({max_errors}). '
                            'Use --max-errors to increase.'
                        ),
                        'type': 'truncated',
                    }
                )
                break
            report.errors.extend(line_errors[:remaining])
            if len(report.errors) >= max_errors:
                report.errors.append(
                    {
                        'loc': '(truncated)',
                        'msg': (
                            f'Error limit reached ({max_errors}). '
                            'Use --max-errors to increase.'
                        ),
                        'type': 'truncated',
                    }
                )
                break
    except (
        eee_io.CodecUnavailableError,
        eee_io.CompressedReadError,
        OSError,
        UnicodeError,
    ) as exc:
        content_valid = False
        _append_file_read_error(report, exc)

    summary = InstanceFileSummary(
        line_count=report.line_count,
        evaluation_ids=frozenset(evaluation_ids),
        model_ids=frozenset(model_ids),
        content_valid=content_valid,
        redacted_sample_ids=frozenset(redacted_sample_ids),
        rollouts=frozenset(rollouts),
        multi_call_rollouts=frozenset(multi_call_rollouts),
        step_citations=frozenset(step_citations),
        non_binary_scores_by_result=tuple(
            (rid, name, score)
            for (rid, name), score in sorted(
                non_binary_scores.items(),
                key=lambda item: (item[0][0] or '', item[0][1] or ''),
            )
        ),
    )

    if run_semantic_checks:
        if repo_path is None:
            report.valid = False
            report.errors.append(
                {
                    'loc': '(semantic checks)',
                    'msg': 'repo_path is required for repository validation',
                    'type': 'semantic_check_error',
                }
            )
            return report
        if available_files is None:
            available_files = frozenset({repo_path})
        _append_duplicate_variant_error(report, repo_path, available_files)
        context = ValidationContext(
            repo_path=repo_path,
            available_files=available_files,
            read_repo_file=read_repo_file,
        )
        try:
            semantic_report = run_registered_checks(
                context, file_type='instance', data=summary
            )
            report.errors.extend(semantic_report.errors)
            report.warnings.extend(semantic_report.warnings)
            if semantic_report.errors:
                report.valid = False
        except SemanticCheckError as exc:
            report.valid = False
            report.errors.append(
                {
                    'loc': '(semantic checks)',
                    'msg': str(exc),
                    'type': 'semantic_check_error',
                }
            )

    return report


def _validate_trace_line(
    line: str, line_num: int
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    try:
        data = strict_json_loads(line)
    except (json.JSONDecodeError, StrictJSONError) as exc:
        location, message = _json_error_details(exc, line_num=line_num)
        return (
            [{'loc': location, 'msg': message, 'type': 'json_parse_error'}],
            None,
        )
    try:
        TraceLog.model_validate(data)
    except ValidationError as exc:
        errors = pydantic_errors_to_dicts(exc)
        for error in errors:
            error['loc'] = f'line {line_num} -> {error["loc"]}'
        return errors, data if isinstance(data, dict) else None
    return [], data if isinstance(data, dict) else None


def validate_trace_file(
    file_path: Path,
    max_errors: int = DEFAULT_MAX_ERRORS,
    *,
    repo_path: str | None = None,
    available_files: Container[str] | None = None,
    read_repo_file: Callable[[str], str] | None = None,
    run_semantic_checks: bool = False,
) -> ValidationReport:
    """Validate one traces JSONL file and its repository relationship."""
    report = ValidationReport(
        file_path=file_path, valid=True, file_type='trace'
    )

    evaluation_ids: set[str] = set()
    model_ids: set[str] = set()
    sample_ids: set[str] = set()
    redacted_sample_ids: set[str] = set()
    seen_rollouts: set[Rollout] = set()
    duplicate_rollouts: set[Rollout] = set()
    local_media_paths: set[str] = set()
    score_result_ids: set[str] = set()
    step_counts: dict[Rollout, int] = {}
    content_valid = True
    truncated = {
        'loc': '(truncated)',
        'msg': (
            f'Error limit reached ({max_errors}). Use --max-errors to increase.'
        ),
        'type': 'truncated',
    }
    try:
        for line_num, line in enumerate(
            eee_io.iter_eee_text_lines(file_path), start=1
        ):
            stripped = line.strip()
            if not stripped:
                continue

            report.line_count += 1
            line_errors, data = _validate_trace_line(stripped, line_num)
            if data is not None:
                evaluation_ids.add(
                    _summary_identifier(data.get('evaluation_id'))
                )
                model_ids.add(_summary_identifier(data.get('model_id')))
                sample_id = _summary_identifier(data.get('sample_id'))
                sample_ids.add(sample_id)
                if _REDACTION_PLACEHOLDER_RE.search(sample_id):
                    redacted_sample_ids.add(sample_id)
                rollout = _row_rollout(data)
                if rollout in seen_rollouts:
                    duplicate_rollouts.add(rollout)
                seen_rollouts.add(rollout)
                local_media_paths |= _local_references_in_row(data)
                score_result_ids |= _row_score_result_ids(data)
                step_counts[rollout] = _row_step_count(data)
            if not line_errors:
                continue

            report.valid = False
            content_valid = False
            remaining = max_errors - len(report.errors)
            if remaining <= 0:
                report.errors.append(truncated)
                break
            report.errors.extend(line_errors[:remaining])
            if len(report.errors) >= max_errors:
                report.errors.append(truncated)
                break
    except (
        eee_io.CodecUnavailableError,
        eee_io.CompressedReadError,
        OSError,
        UnicodeError,
    ) as exc:
        content_valid = False
        _append_file_read_error(report, exc)

    summary = TraceFileSummary(
        line_count=report.line_count,
        evaluation_ids=frozenset(evaluation_ids),
        model_ids=frozenset(model_ids),
        sample_ids=frozenset(sample_ids),
        content_valid=content_valid,
        redacted_sample_ids=frozenset(redacted_sample_ids),
        rollouts=frozenset(seen_rollouts),
        duplicate_rollouts=tuple(
            sorted(duplicate_rollouts, key=_rollout_sort_key)
        ),
        local_media_paths=tuple(sorted(local_media_paths)),
        score_result_ids=frozenset(score_result_ids),
        step_counts=tuple(
            sorted(
                step_counts.items(),
                key=lambda item: _rollout_sort_key(item[0]),
            )
        ),
    )

    if run_semantic_checks:
        if repo_path is None:
            report.valid = False
            report.errors.append(
                {
                    'loc': '(semantic checks)',
                    'msg': 'repo_path is required for repository validation',
                    'type': 'semantic_check_error',
                }
            )
            return report
        if available_files is None:
            available_files = frozenset({repo_path})
        _append_duplicate_variant_error(report, repo_path, available_files)
        context = ValidationContext(
            repo_path=repo_path,
            available_files=available_files,
            read_repo_file=read_repo_file,
        )
        try:
            semantic_report = run_registered_checks(
                context, file_type='trace', data=summary
            )
            report.errors.extend(semantic_report.errors)
            report.warnings.extend(semantic_report.warnings)
            if semantic_report.errors:
                report.valid = False
        except SemanticCheckError as exc:
            report.valid = False
            report.errors.append(
                {
                    'loc': '(semantic checks)',
                    'msg': str(exc),
                    'type': 'semantic_check_error',
                }
            )

    return report


def validate_file(
    file_path: Path,
    max_errors: int = DEFAULT_MAX_ERRORS,
    *,
    repo_path: str | None = None,
    available_files: Container[str] | None = None,
    read_repo_file: Callable[[str], str] | None = None,
    run_semantic_checks: bool = False,
) -> ValidationReport:
    """Dispatch validation by logical EEE result type."""
    kind = eee_io.is_eee_result(file_path)
    if kind == 'aggregate':
        return validate_aggregate(
            file_path,
            repo_path=repo_path,
            available_files=available_files,
            read_repo_file=read_repo_file,
            run_semantic_checks=run_semantic_checks,
        )
    if kind == 'samples':
        return validate_instance_file(
            file_path,
            max_errors=max_errors,
            repo_path=repo_path,
            available_files=available_files,
            read_repo_file=read_repo_file,
            run_semantic_checks=run_semantic_checks,
        )
    if kind == 'traces':
        return validate_trace_file(
            file_path,
            max_errors=max_errors,
            repo_path=repo_path,
            available_files=available_files,
            read_repo_file=read_repo_file,
            run_semantic_checks=run_semantic_checks,
        )

    report = ValidationReport(
        file_path=file_path, valid=False, file_type='unsupported'
    )
    suffixes = ', '.join(
        eee_io.compression_suffix(codec)
        for codec in eee_io.COMPRESSION_CHOICES
        if codec != 'none'
    )
    report.errors.append(
        {
            'loc': '(file)',
            'msg': (
                f"Unsupported file extension for '{file_path.name}'. "
                'Expected .json or .jsonl, optionally followed by '
                f'{suffixes}'
            ),
            'type': 'unsupported_extension',
        }
    )
    return report

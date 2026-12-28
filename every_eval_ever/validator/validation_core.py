"""Validation checks shared by the local command and validator bot."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Container, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import ValidationError

from every_eval_ever import io as eee_io
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.io import (
    datastore_path_components,
    flat_object_path,
)
from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog
from every_eval_ever.schema import (
    get_schema_fingerprint as get_schema_fingerprint,
)
from every_eval_ever.schema import get_schema_version as get_schema_version
from every_eval_ever.trace_types import TraceLog
from every_eval_ever.validator import peer_runs
from every_eval_ever.validator.json_utils import (
    StrictJSONError,
    strict_json_loads,
)
from every_eval_ever.validator.legacy_schemas import (
    is_legacy_aggregate_version,
    is_legacy_instance_version,
    validate_legacy_aggregate,
    validate_legacy_instance_row,
)
from every_eval_ever.validator.secret_scan import (
    scan_json_value,
    scan_string,
)

DEFAULT_MAX_ERRORS = 50

_EXPECTED_PATH_PARTS = 5  # data / benchmark / developer / model / filename
_UUID_RE = (
    r'^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}'
)
_UUID_LOWER_FULL_RE = re.compile(rf'{_UUID_RE}$')
_HEX2_RE = re.compile(r'^[0-9a-f]{2}$')
_AGGREGATE_FILE_RE = re.compile(rf'{_UUID_RE}\.json$')
_ITEMS_FILE_RE = re.compile(rf'{_UUID_RE}_items\.jsonl$')
_LEGACY_SAMPLES_FILE_RE = re.compile(rf'{_UUID_RE}_samples\.jsonl$')
_INSTANCE_FILE_RE = _ITEMS_FILE_RE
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


ValidationMode = Literal['staging', 'companion', 'aggregate-only']


@dataclass(frozen=True)
class CompanionMetadata:
    """Remote metadata for a cross-repo companion checked in aggregate-only mode."""

    exists: bool
    size: int | None = None
    lfs_sha256: str | None = None


@dataclass(frozen=True)
class ValidationContext:
    """Repository information needed by path and companion checks."""

    repo_path: str
    available_files: Container[str] = field(default_factory=frozenset)
    read_repo_file: Callable[[str], str] | None = None
    mode: ValidationMode = 'staging'
    iter_repo_file_lines: Callable[[str], Iterator[str]] | None = None
    hash_repo_file: Callable[[str], str] | None = None
    aggregates_by_run_uuid: Mapping[str, Sequence[str]] | None = None
    summary_cache: (
        dict[str, 'InstanceFileSummary | TraceFileSummary'] | None
    ) = None
    companion_metadata: (
        Callable[[Literal['items', 'traces'], str], CompanionMetadata | None]
        | None
    ) = None


# One attempt at one sample: (evaluation_name or None, sample_id, rollout_id or None).
Rollout = tuple[str | None, str, str | None]
Citation = tuple[Rollout, int, str, str]  # rollout, step, trajectory_id, agent_id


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
    step_citations: frozenset[Citation] = frozenset()
    agent_ids: frozenset[tuple[Rollout, str]] = frozenset()
    duplicate_scoped_score: bool = False
    run_uuids: frozenset[str] = frozenset()
    schema_versions: frozenset[str] = frozenset()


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
    peer_facts: peer_runs.TraceFacts = field(default_factory=peer_runs.TraceFacts)
    run_uuids: frozenset[str] = frozenset()
    schema_versions: frozenset[str] = frozenset()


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
        raw_input = err.get('input')
        entry: dict[str, Any] = {
            'loc': _format_loc(err['loc']),
            'msg': err['msg'],
            'type': err['type'],
        }
        if not scan_json_value(raw_input):
            entry['input'] = raw_input
        errors.append(entry)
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


def _is_legacy_version(version: Any) -> bool:
    return isinstance(version, str) and (
        is_legacy_aggregate_version(version)
        or is_legacy_instance_version(version)
    )


def _companion_uuid_from_filename(logical_filename: str) -> str | None:
    for suffix in (
        eee_io.ITEMS_SUFFIX,
        eee_io.LEGACY_SAMPLES_SUFFIX,
        eee_io.TRACES_SUFFIX,
    ):
        if logical_filename.endswith(suffix):
            stem = logical_filename[: -len(suffix)]
            if _UUID_LOWER_FULL_RE.fullmatch(stem):
                return stem
    return None


def check_path_structure(repo_path: str) -> list[str]:
    """Enforce aggregate (``data/``) and companion (``flat/objects/``) paths."""
    parts = repo_path.split('/')

    if len(parts) != _EXPECTED_PATH_PARTS:
        return [
            'Unexpected path depth: expected '
            "'data/benchmark/developer/model/uuid.json' or "
            "'flat/objects/aa/bb/uuid_{items|traces}.jsonl[.zst]', "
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

    filename = parts[4]
    logical_filename = eee_io.strip_compression_suffix(filename).name

    if parts[0] == 'flat':
        if parts[1] != 'objects':
            return [
                f"Companion object path must start with 'flat/objects/': '{repo_path}'"
            ]
        if _AGGREGATE_FILE_RE.fullmatch(logical_filename):
            return [
                'Aggregate .json files must be stored under '
                "'data/benchmark/developer/model/<uuid>.json', not under "
                f"'flat/objects/': '{repo_path}'"
            ]
        if not (
            _ITEMS_FILE_RE.fullmatch(logical_filename)
            or _TRACE_FILE_RE.fullmatch(logical_filename)
            or _LEGACY_SAMPLES_FILE_RE.fullmatch(logical_filename)
        ):
            return [
                f"Filename '{filename}' under 'flat/objects/' does not match "
                "'{uuid4}_items.jsonl', '{uuid4}_traces.jsonl', or legacy "
                "'{uuid4}_samples.jsonl', optionally followed by a supported "
                f"compression suffix, in '{repo_path}'"
            ]
        file_uuid = _companion_uuid_from_filename(logical_filename)
        if (
            file_uuid is None
            or not _HEX2_RE.fullmatch(parts[2])
            or not _HEX2_RE.fullmatch(parts[3])
            or parts[2] != file_uuid[:2]
            or parts[3] != file_uuid[2:4]
        ):
            expected_prefix = (
                f'flat/objects/{file_uuid[:2]}/{file_uuid[2:4]}/'
                if file_uuid
                else 'flat/objects/<uuid[:2]>/<uuid[2:4]>/'
            )
            return [
                f"Companion object shard prefix mismatch: expected '{expected_prefix}' "
                f"for '{filename}', got '{repo_path}'"
            ]
        return []

    if parts[0] != 'data':
        return [
            f"Path does not start with 'data/' or 'flat/objects/': '{repo_path}'"
        ]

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

    if _ITEMS_FILE_RE.fullmatch(logical_filename) or _TRACE_FILE_RE.fullmatch(
        logical_filename
    ):
        return [
            f"v0.4.0+ companion '{filename}' must be stored under "
            "'flat/objects/<uuid[:2]>/<uuid[2:4]>/', not under 'data/': "
            f"'{repo_path}'"
        ]

    if not (
        _AGGREGATE_FILE_RE.fullmatch(logical_filename)
        or _LEGACY_SAMPLES_FILE_RE.fullmatch(logical_filename)
    ):
        return [
            f"Filename '{filename}' does not match '{{UUID4}}.json' or "
            f"legacy '{{UUID4}}_samples.jsonl', optionally followed by a "
            f"supported compression suffix, in '{repo_path}'"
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
    normalized_reference = reference.strip()
    logical_reference = eee_io.strip_compression_suffix_text(
        normalized_reference
    )

    if _is_legacy_version(aggregate_data.get('schema_version')):
        aggregate_path = PurePosixPath(
            eee_io.strip_compression_suffix_text(repo_path)
        )
        expected_path = (
            aggregate_path.parent / f'{aggregate_path.stem}_samples.jsonl'
        ).as_posix()
        if logical_reference != expected_path:
            raise ValueError(
                'detailed_evaluation_results.file_path: expected exactly '
                f'{expected_path!r} plus at most one supported compression suffix '
                'so the aggregate and samples share one UUID and folder, got '
                f'{reference!r}'
            )
        return normalized_reference

    if logical_reference.endswith(eee_io.LEGACY_SAMPLES_SUFFIX):
        raise ValueError(
            "detailed_evaluation_results.file_path: '_samples.jsonl' is "
            'rejected on schema_version >= 0.4.0; use '
            "'flat/objects/<u[:2]>/<u[2:4]>/<run_uuid>_items.jsonl[.zst]'"
        )
    run_uuid = aggregate_data.get('run_uuid')
    if not isinstance(run_uuid, str) or not _UUID_LOWER_FULL_RE.fullmatch(
        run_uuid
    ):
        raise ValueError(
            'run_uuid: lowercase UUIDv4 is required on v0.4.0+ aggregates '
            'whenever detailed_evaluation_results is present'
        )
    expected_path = flat_object_path(run_uuid, suffix=eee_io.ITEMS_SUFFIX)
    if logical_reference != expected_path:
        raise ValueError(
            'detailed_evaluation_results.file_path: expected exactly '
            f'{expected_path!r} plus at most one supported compression suffix '
            f'matching run_uuid {run_uuid!r}, got {reference!r}'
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


def _row_step_citations(row: dict[str, Any]) -> list[tuple[int,str,str]]:
    """Return integer answer_attribution[].step_id values declared on a row."""
    attributions = row.get('answer_attribution')
    if not isinstance(attributions, list):
        return []
    cited: list[tuple[int,str,str]] = []
    for item in attributions:
        if not isinstance(item, dict):
            continue
        step_id = item.get('step_id')
        if item.get('trajectory_id') is not None and (
            type(step_id) is not int or step_id < 1
        ):
            # Even a lazily summarized companion must fail a scoped citation
            # without a positive step; zero can never resolve.
            step_id = 0
        if isinstance(step_id, int) and not isinstance(step_id, bool):
            tid = item.get('trajectory_id')
            aid = item.get('agent_id')
            cited.append((step_id, tid if isinstance(tid,str) else "", aid if isinstance(aid,str) else ""))
    return cited


def _is_legacy_instance_row(row: Any) -> bool:
    """True for a samples row stamped with a supported pre-current version."""
    return isinstance(row, dict) and is_legacy_instance_version(
        row.get('schema_version')
    )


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


def _iter_repo_lines(
    path: str,
    read_repo_file: Callable[[str], str] | None,
    iter_repo_file_lines: Callable[[str], Iterator[str]] | None = None,
) -> Iterator[str]:
    if iter_repo_file_lines is not None:
        return iter_repo_file_lines(path)
    assert read_repo_file is not None
    # Split strictly on '\n' (never .splitlines(), which splits on legal JSON
    # U+2028/U+2029 line separators).
    return iter(read_repo_file(path).split('\n'))


def _summarize_jsonl_lines(lines: Iterator[str]) -> InstanceFileSummary:
    evaluation_ids: set[str] = set()
    model_ids: set[str] = set()
    run_uuids: set[str] = set()
    schema_versions: set[str] = set()
    non_binary_scores: dict[tuple[str | None, str | None], float] = {}
    rollouts: set[Rollout] = set()
    step_citations: set[Citation] = set()
    agent_ids: set[tuple[Rollout, str]] = set()
    item_scores = peer_runs.ItemScoreIndex()
    line_count = 0
    for source_line, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        line_count += 1
        try:
            row = strict_json_loads(stripped)
        except (json.JSONDecodeError, StrictJSONError) as exc:
            _, message = _json_error_details(exc, line_num=source_line)
            raise ValueError(
                f'items line {source_line} is invalid JSON: {message}'
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(
                f'items line {source_line} must contain a JSON object'
            )
        evaluation_ids.add(_summary_identifier(row.get('evaluation_id')))
        model_ids.add(_summary_identifier(row.get('model_id')))
        if 'run_uuid' in row and row.get('run_uuid') is not None:
            run_uuids.add(_summary_identifier(row.get('run_uuid')))
        if isinstance(row.get('schema_version'), str):
            schema_versions.add(row['schema_version'])
        _record_non_binary_score(row, non_binary_scores)
        rollout = _row_rollout(row)
        rollouts.add(rollout)
        agent_ids.update((rollout, aid) for aid in peer_runs.item_agents(row))
        item_scores.add(rollout, row)
        for step_id, tid, aid in _row_step_citations(row):
            step_citations.add((rollout, step_id,tid,aid))
    return InstanceFileSummary(
        line_count=line_count,
        evaluation_ids=frozenset(evaluation_ids),
        model_ids=frozenset(model_ids),
        rollouts=frozenset(rollouts),
        step_citations=frozenset(step_citations),
        agent_ids=frozenset(agent_ids),
        duplicate_scoped_score=item_scores.duplicate(),
        non_binary_scores_by_result=tuple(
            (rid, name, score)
            for (rid, name), score in sorted(
                non_binary_scores.items(),
                key=lambda item: (item[0][0] or '', item[0][1] or ''),
            )
        ),
        run_uuids=frozenset(run_uuids),
        schema_versions=frozenset(schema_versions),
    )


def _summarize_jsonl_text(content: str) -> InstanceFileSummary:
    return _summarize_jsonl_lines(iter(content.split('\n')))


def _get_or_summarize_instance(
    path: str,
    read_repo_file: Callable[[str], str] | None,
    context: ValidationContext | None = None,
) -> InstanceFileSummary:
    cache = context.summary_cache if context is not None else None
    if cache is not None and isinstance(cache.get(path), InstanceFileSummary):
        cached = cache[path]
        assert isinstance(cached, InstanceFileSummary)
        return cached
    iter_lines = context.iter_repo_file_lines if context is not None else None
    summary = _summarize_jsonl_lines(
        _iter_repo_lines(path, read_repo_file, iter_lines)
    )
    if cache is not None:
        cache[path] = summary
    return summary


def _verify_companion_checksum(
    resolved_path: str,
    detail: dict[str, Any],
    *,
    field_name: str,
    read_repo_file: Callable[[str], str] | None,
    context: ValidationContext | None,
) -> list[str]:
    hash_alg = detail.get('hash_algorithm')
    checksum = detail.get('checksum')
    if hash_alg != 'sha256':
        return [
            f"{field_name}.hash_algorithm must be 'sha256' on v0.4.0+, got "
            f'{hash_alg!r}'
        ]
    if not isinstance(checksum, str) or not checksum.strip():
        return [f'{field_name}.checksum is required on v0.4.0+']
    hash_fn = context.hash_repo_file if context is not None else None
    if hash_fn is not None:
        try:
            actual_sha = hash_fn(resolved_path)
        except OSError as exc:
            return [
                f'{field_name}.checksum: could not hash companion '
                f'{resolved_path!r}: {exc}'
            ]
    elif (
        eee_io.detect_compression(resolved_path) == eee_io.COMPRESSION_NONE
        and read_repo_file is not None
    ):
        try:
            actual_sha = hashlib.sha256(
                read_repo_file(resolved_path).encode('utf-8')
            ).hexdigest()
        except OSError as exc:
            return [
                f'{field_name}.checksum: could not read companion '
                f'{resolved_path!r}: {exc}'
            ]
    else:
        return [
            f'{field_name}.checksum: cannot verify stored-bytes SHA-256 for '
            f'compressed companion {resolved_path!r} without hash_repo_file'
        ]
    if actual_sha.lower() != checksum.strip().lower():
        return [
            f'{field_name}.checksum mismatch for {resolved_path!r}: '
            f'declared {checksum.strip()!r}, computed {actual_sha!r}'
        ]
    return []


def _check_remote_companion_metadata(
    kind: Literal['items', 'traces'],
    lookup_path: str,
    detail: dict[str, Any],
    *,
    field_name: str,
    context: ValidationContext,
) -> list[str]:
    if context.companion_metadata is None:
        return [
            f'{field_name}.file_path: cannot verify cross-repo companion '
            f'{lookup_path!r} in aggregate-only mode without companion_metadata'
        ]
    try:
        meta = context.companion_metadata(kind, lookup_path)
    except Exception as exc:  # noqa: BLE001
        return [
            f'{field_name}.file_path: failed to query remote companion '
            f'{lookup_path!r}: {exc}'
        ]
    if meta is None or not meta.exists:
        return [
            f'{field_name}.file_path: referenced companion {lookup_path!r} '
            f'was not found in the {kind} datastore'
        ]
    errors: list[str] = []
    if meta.size is None or meta.size <= 0:
        errors.append(
            f'{field_name}.file_path: remote companion {lookup_path!r} is empty'
        )
    if not meta.lfs_sha256:
        errors.append(
            f'{field_name}.file_path: remote companion {lookup_path!r} is '
            'missing LFS sha256 metadata'
        )
    else:
        hash_alg = detail.get('hash_algorithm')
        checksum = detail.get('checksum')
        if (
            hash_alg == 'sha256'
            and isinstance(checksum, str)
            and checksum.strip()
            and meta.lfs_sha256.lower() != checksum.strip().lower()
        ):
            errors.append(
                f'{field_name}.checksum mismatch for remote companion '
                f'{lookup_path!r}: declared {checksum.strip()!r}, remote LFS '
                f'has {meta.lfs_sha256!r}'
            )
    return errors


def _compare_aggregate_and_samples(
    aggregate_data: dict[str, Any],
    samples: InstanceFileSummary,
) -> list[str]:
    if not samples.content_valid:
        return []

    errors: list[str] = []
    errors.extend(
        peer_runs.agent_errors(
            aggregate_data, {aid for _, aid in samples.agent_ids}
        )
    )
    if samples.duplicate_scoped_score:
        errors.append('duplicate items score for the same rollout, metric and agent_id/team')
    if samples.line_count == 0:
        errors.append('items companion must contain at least one JSONL row')

    agg_is_legacy = _is_legacy_version(aggregate_data.get('schema_version'))
    if samples.schema_versions:
        has_legacy_rows = any(
            _is_legacy_version(ver) for ver in samples.schema_versions
        )
        has_modern_rows = any(
            not _is_legacy_version(ver) for ver in samples.schema_versions
        )
        if agg_is_legacy and has_modern_rows:
            errors.append(
                'mixed-version pairing is not allowed: legacy aggregate '
                f'({aggregate_data.get("schema_version")!r}) cannot pair with '
                f'v0.4.0+ items rows ({sorted(samples.schema_versions)!r})'
            )
        elif not agg_is_legacy and has_legacy_rows:
            errors.append(
                'mixed-version pairing is not allowed: v0.4.0+ aggregate '
                f'({aggregate_data.get("schema_version")!r}) cannot pair with '
                f'legacy samples rows ({sorted(samples.schema_versions)!r})'
            )

    if agg_is_legacy:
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
    else:
        expected_run_uuid = aggregate_data.get('run_uuid')
        if not samples.run_uuids or samples.run_uuids != {
            _summary_identifier(expected_run_uuid)
        }:
            errors.append(
                'items run_uuid values must match the aggregate run_uuid '
                f'{expected_run_uuid!r}; got {sorted(samples.run_uuids)!r}'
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

    if samples.step_citations and aggregate_data.get('detailed_traces') is None:
        example_rollout, example_step, _, _ = min(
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
    *,
    context: ValidationContext | None = None,
) -> list[str]:
    """Enforce an aggregate's forward and reverse items/samples relationship."""
    is_legacy = _is_legacy_version(aggregate_data.get('schema_version'))
    mode = context.mode if context is not None else 'staging'
    detail = aggregate_data.get('detailed_evaluation_results')

    if detail is None:
        if is_legacy:
            aggregate_path = PurePosixPath(
                eee_io.strip_compression_suffix_text(repo_path)
            )
            expected_path = (
                aggregate_path.parent / f'{aggregate_path.stem}_samples.jsonl'
            ).as_posix()
            physical_variants = eee_io.present_repo_variants(
                expected_path, available_files
            )
            if physical_variants:
                return [
                    'detailed_evaluation_results is required because sibling '
                    f'samples file {physical_variants[0]!r} exists'
                ]
        else:
            run_uuid = aggregate_data.get('run_uuid')
            if isinstance(run_uuid, str) and _UUID_LOWER_FULL_RE.fullmatch(
                run_uuid
            ):
                expected_flat = flat_object_path(
                    run_uuid, suffix=eee_io.ITEMS_SUFFIX
                )
                physical_variants = eee_io.present_repo_variants(
                    expected_flat, available_files
                )
                if physical_variants:
                    return [
                        'detailed_evaluation_results is required because items '
                        f'companion {physical_variants[0]!r} exists'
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

    if mode == 'aggregate-only':
        if is_legacy and resolved_text in available_files:
            return errors
        lookup_path = resolved_text
        if is_legacy:
            stem = eee_io.eee_uuid_stem(resolved_text)
            if stem:
                comp = eee_io.detect_compression(resolved_text)
                lookup_path = flat_object_path(
                    stem.lower(),
                    suffix=eee_io.LEGACY_SAMPLES_SUFFIX,
                    compression=comp,
                )
        assert context is not None
        errors.extend(
            _check_remote_companion_metadata(
                'items',
                lookup_path,
                detail,
                field_name='detailed_evaluation_results',
                context=context,
            )
        )
        return errors

    if resolved_text not in available_files:
        errors.append(
            'detailed_evaluation_results.file_path: referenced companion '
            f'{resolved_text!r} was not found in the dataset or this batch'
        )
        return errors

    if not is_legacy:
        errors.extend(
            _verify_companion_checksum(
                resolved_text,
                detail,
                field_name='detailed_evaluation_results',
                read_repo_file=read_repo_file,
                context=context,
            )
        )

    iter_lines = context.iter_repo_file_lines if context is not None else None
    if read_repo_file is None and iter_lines is None:
        errors.append(
            'detailed_evaluation_results.file_path: companion contents could '
            'not be checked because no repository file reader was provided'
        )
        return errors
    try:
        samples = _get_or_summarize_instance(
            resolved_text, read_repo_file, context
        )
    except (OSError, ValueError) as exc:
        errors.append(
            'detailed_evaluation_results.file_path: could not inspect '
            f'companion {resolved_text!r}: {exc}'
        )
        return errors
    errors.extend(_compare_aggregate_and_samples(aggregate_data, samples))
    return errors


def _check_standalone_companion_run_uuid(
    repo_path: str,
    *,
    run_uuids: frozenset[str],
    schema_versions: frozenset[str],
    kind_label: str,
) -> list[str]:
    logical = eee_io.strip_compression_suffix_text(repo_path)
    errors: list[str] = []
    has_modern = any(not _is_legacy_version(v) for v in schema_versions)
    if logical.endswith(eee_io.LEGACY_SAMPLES_SUFFIX) and has_modern:
        errors.append(
            "v0.4.0+ items companions must use the '_items.jsonl' suffix under "
            f"'flat/objects/', not '_samples.jsonl': {repo_path!r}"
        )
    if has_modern or (
        repo_path.startswith('flat/objects/')
        and not logical.endswith(eee_io.LEGACY_SAMPLES_SUFFIX)
    ):
        file_uuid = eee_io.eee_uuid_stem(repo_path)
        if not run_uuids:
            errors.append(
                f'{kind_label} file {repo_path!r} is missing required run_uuid '
                'on v0.4.0+ rows'
            )
        elif len(run_uuids) != 1:
            errors.append(
                f'{kind_label} file {repo_path!r} must carry a single '
                f'run_uuid across all rows; got {sorted(run_uuids)!r}'
            )
        else:
            only_uuid = next(iter(run_uuids))
            if not _UUID_LOWER_FULL_RE.fullmatch(only_uuid):
                errors.append(
                    f'{kind_label} file {repo_path!r} run_uuid must be a '
                    f'lowercase UUIDv4; got {only_uuid!r}'
                )
            elif file_uuid and only_uuid != file_uuid:
                errors.append(
                    f'{kind_label} file {repo_path!r} row run_uuid '
                    f'{only_uuid!r} does not match filename UUID {file_uuid!r}'
                )
    return errors


def check_instance_companion(
    repo_path: str,
    samples: InstanceFileSummary,
    available_files: Container[str],
    read_repo_file: Callable[[str], str] | None = None,
    *,
    context: ValidationContext | None = None,
) -> list[str]:
    """Require an items/samples file's aggregate to exist and point back to it."""
    mode = context.mode if context is not None else 'staging'
    errors = _check_standalone_companion_run_uuid(
        repo_path,
        run_uuids=samples.run_uuids,
        schema_versions=samples.schema_versions,
        kind_label='items',
    )
    if mode == 'companion':
        return errors

    if repo_path.startswith('flat/objects/'):
        file_uuid = eee_io.eee_uuid_stem(repo_path)
        agg_index = (
            context.aggregates_by_run_uuid if context is not None else None
        )
        candidates = (
            list(agg_index.get(file_uuid, ()))
            if agg_index is not None and file_uuid
            else []
        )
        if not candidates:
            errors.append(
                f'items companion {repo_path!r} requires a referencing '
                f'aggregate with run_uuid {file_uuid!r} (pass --repo-root '
                '<dir> when validating a staging tree, or --mode companion '
                'for standalone companion files)'
            )
            return errors
        if read_repo_file is None:
            errors.append(
                f'referencing aggregate {candidates[0]!r} could not be checked '
                'because no repository file reader was provided'
            )
            return errors
        for aggregate_path in candidates:
            try:
                aggregate_data = strict_json_loads(
                    read_repo_file(aggregate_path)
                )
            except (OSError, json.JSONDecodeError, StrictJSONError) as exc:
                errors.append(
                    f'could not inspect aggregate {aggregate_path!r}: {exc}'
                )
                continue
            if not isinstance(aggregate_data, dict):
                errors.append(
                    f'aggregate {aggregate_path!r} must contain a JSON object'
                )
                continue
            detail = aggregate_data.get('detailed_evaluation_results')
            if detail is None:
                errors.append(
                    f'aggregate {aggregate_path!r} must declare '
                    'detailed_evaluation_results for this items file'
                )
                continue
            try:
                declared_samples = resolve_companion_repo_path(
                    aggregate_path, aggregate_data
                )
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if declared_samples != repo_path:
                errors.append(
                    f'aggregate {aggregate_path!r} does not point to this '
                    f'items file {repo_path!r}'
                )
                continue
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
                    traces_path = None
                if traces_path is not None and traces_path in available_files:
                    try:
                        traces = _get_or_summarize_traces(
                            traces_path, read_repo_file, context
                        )
                    except (OSError, ValueError):
                        traces = None
                    if traces is not None:
                        errors.extend(
                            peer_runs.model_errors(
                                aggregate_data, traces.peer_facts
                            )
                        )
                        if traces.peer_facts.first_error:
                            errors.append(traces.peer_facts.first_error)
                        errors.extend(
                            _compare_samples_and_traces(
                                repo_path, samples, traces
                            )
                        )
        return errors

    aggregate_logical_path = _aggregate_repo_path_for_samples(repo_path)
    if aggregate_logical_path is None:
        return errors
    aggregate_variants = eee_io.present_repo_variants(
        aggregate_logical_path, available_files
    )
    if not aggregate_variants:
        errors.append(
            f'samples file requires sibling aggregate '
            f'{aggregate_logical_path!r}'
        )
        return errors
    if len(aggregate_variants) > 1:
        errors.append(
            'samples file has multiple physical variants of sibling aggregate: '
            + ', '.join(repr(path) for path in aggregate_variants)
        )
        return errors
    aggregate_path = aggregate_variants[0]
    if read_repo_file is None:
        errors.append(
            f'sibling aggregate {aggregate_path!r} could not be checked '
            'because no repository file reader was provided'
        )
        return errors

    try:
        aggregate_data = strict_json_loads(read_repo_file(aggregate_path))
    except (OSError, json.JSONDecodeError, StrictJSONError) as exc:
        errors.append(
            f'could not inspect sibling aggregate {aggregate_path!r}: {exc}'
        )
        return errors
    if not isinstance(aggregate_data, dict):
        errors.append(
            f'sibling aggregate {aggregate_path!r} must contain a JSON object'
        )
        return errors

    detail = aggregate_data.get('detailed_evaluation_results')
    if detail is None:
        errors.append(
            f'sibling aggregate {aggregate_path!r} must declare '
            'detailed_evaluation_results for this samples file'
        )
        return errors
    try:
        declared_samples = resolve_companion_repo_path(
            aggregate_path, aggregate_data
        )
    except ValueError as exc:
        errors.append(str(exc))
        return errors
    if declared_samples != repo_path:
        errors.append(
            f'sibling aggregate {aggregate_path!r} does not point to '
            f'this samples file {repo_path!r}'
        )
        return errors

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
                traces = _get_or_summarize_traces(
                    traces_path, read_repo_file, context
                )
            except (OSError, ValueError):
                traces = None  # reported by the traces companion check
            if traces is not None:
                errors.extend(
                    peer_runs.model_errors(aggregate_data, traces.peer_facts)
                )
                if traces.peer_facts.first_error:
                    errors.append(traces.peer_facts.first_error)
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
    normalized_reference = reference.strip()
    logical_reference = eee_io.strip_compression_suffix_text(
        normalized_reference
    )

    if _is_legacy_version(aggregate_data.get('schema_version')):
        aggregate_path = PurePosixPath(
            eee_io.strip_compression_suffix_text(repo_path)
        )
        expected_path = (
            aggregate_path.parent / f'{aggregate_path.stem}{eee_io.TRACES_SUFFIX}'
        ).as_posix()
        if logical_reference != expected_path:
            raise ValueError(
                'detailed_traces.file_path: expected exactly '
                f'{expected_path!r} plus at most one supported compression suffix '
                'so the aggregate and traces share one UUID and folder, got '
                f'{reference!r}'
            )
        return normalized_reference

    run_uuid = aggregate_data.get('run_uuid')
    if not isinstance(run_uuid, str) or not _UUID_LOWER_FULL_RE.fullmatch(
        run_uuid
    ):
        raise ValueError(
            'run_uuid: lowercase UUIDv4 is required on v0.4.0+ aggregates '
            'whenever detailed_traces is present'
        )
    expected_path = flat_object_path(run_uuid, suffix=eee_io.TRACES_SUFFIX)
    if logical_reference != expected_path:
        raise ValueError(
            'detailed_traces.file_path: expected exactly '
            f'{expected_path!r} plus at most one supported compression suffix '
            f'matching run_uuid {run_uuid!r}, got {reference!r}'
        )
    return normalized_reference


def _aggregate_repo_path_for_traces(repo_path: str) -> str | None:
    logical_path = eee_io.strip_compression_suffix_text(repo_path)
    if not logical_path.endswith(eee_io.TRACES_SUFFIX):
        return None
    return f'{logical_path[: -len(eee_io.TRACES_SUFFIX)]}.json'


def _iter_jsonl_objects_from_lines(lines: Iterator[str], label: str):
    for source_line, line in enumerate(lines, start=1):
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


def _iter_jsonl_objects(content: str, label: str):
    return _iter_jsonl_objects_from_lines(iter(content.split('\n')), label)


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


def _summarize_traces_lines(lines: Iterator[str]) -> TraceFileSummary:
    evaluation_ids: set[str] = set()
    model_ids: set[str] = set()
    run_uuids: set[str] = set()
    schema_versions: set[str] = set()
    seen_rollouts: set[Rollout] = set()
    duplicate_rollouts: set[Rollout] = set()
    score_result_ids: set[str] = set()
    step_counts: dict[Rollout, int] = {}
    peer_facts = peer_runs.TraceFacts()
    line_count = 0
    for row in _iter_jsonl_objects_from_lines(lines, 'traces'):
        line_count += 1
        evaluation_ids.add(_summary_identifier(row.get('evaluation_id')))
        model_ids.add(_summary_identifier(row.get('model_id')))
        if 'run_uuid' in row and row.get('run_uuid') is not None:
            run_uuids.add(_summary_identifier(row.get('run_uuid')))
        if isinstance(row.get('schema_version'), str):
            schema_versions.add(row['schema_version'])
        rollout = _row_rollout(row)
        if rollout in seen_rollouts:
            duplicate_rollouts.add(rollout)
        seen_rollouts.add(rollout)
        score_result_ids |= _row_score_result_ids(row)
        step_counts[rollout] = _row_step_count(row)
        peer_facts.add(rollout,row)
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
        peer_facts=peer_facts,
        step_counts=tuple(
            sorted(
                step_counts.items(),
                key=lambda item: _rollout_sort_key(item[0]),
            )
        ),
        run_uuids=frozenset(run_uuids),
        schema_versions=frozenset(schema_versions),
    )


def _summarize_traces_text(content: str) -> TraceFileSummary:
    return _summarize_traces_lines(iter(content.split('\n')))


def _get_or_summarize_traces(
    path: str,
    read_repo_file: Callable[[str], str] | None,
    context: ValidationContext | None = None,
) -> TraceFileSummary:
    cache = context.summary_cache if context is not None else None
    if cache is not None and isinstance(cache.get(path), TraceFileSummary):
        cached = cache[path]
        assert isinstance(cached, TraceFileSummary)
        return cached
    iter_lines = context.iter_repo_file_lines if context is not None else None
    summary = _summarize_traces_lines(
        _iter_repo_lines(path, read_repo_file, iter_lines)
    )
    if cache is not None:
        cache[path] = summary
    return summary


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
    citations: frozenset[Citation],
    step_counts: tuple[tuple[Rollout, int], ...],
    colliding_sample_ids: frozenset[str],
    duplicate_rollouts: frozenset[Rollout],
    facts: peer_runs.TraceFacts,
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
    for rollout, step_id, tid, aid in sorted(
        citations, key=lambda item: (_rollout_sort_key(item[0]), item[1:])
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
            else:
                if tid:
                    max_steps = facts.named_counts.get((matched_key, tid), -2)
                    if max_steps < 0:
                        why = 'ambiguous' if max_steps == -1 else 'unknown'
                        bad.append(
                            (rollout, step_id, f'{why} trajectory_id {tid!r}')
                        )
                        continue
                if aid and aid != (tid or facts.root_ids.get(matched_key)):
                    bad.append(
                        (
                            rollout,
                            step_id,
                            f'agent_id {aid!r} does not own cited trajectory',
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
    if samples.duplicate_scoped_score:
        errors.append(
            'duplicate items score for the same rollout, metric and agent_id/team'
        )

    # Aggregate membership is necessary, but it cannot make a bystander an
    # active participant in this particular attempt. Reduced rows may combine
    # several attempts; check an exact or uniquely resolvable attempt only.
    if samples.agent_ids and traces.peer_facts.active:
        by_group: dict[tuple, list[Rollout]] = {}
        for key in traces.rollouts:
            by_group.setdefault(key[:2], []).append(key)
        for (ename, sample, attempt), aid in sorted(
            samples.agent_ids, key=lambda v: (_rollout_sort_key(v[0]), v[1])
        ):
            groups = (
                (ename,)
                if ename is None or sample in colliding_ids
                else (ename, None)
            )
            if attempt is None:
                hits = [
                    key for e in groups for key in by_group.get((e, sample), ())
                ]
            else:
                hits = [
                    (e, sample, attempt)
                    for e in groups
                    if (e, sample, attempt) in traces.rollouts
                ]
            if len(hits) == 1:
                active = traces.peer_facts.active.get(hits[0])
                if active is not None and aid not in active:
                    errors.append(f'agent_id {aid!r} is not active in peer {_describe_rollout(hits[0])}')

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
    if samples.step_citations:
        dangling = _dangling_step_citations(
            samples.step_citations,
            traces.step_counts,
            colliding_ids,
            frozenset(traces.duplicate_rollouts),
            traces.peer_facts,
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
    *,
    context: ValidationContext | None = None,
) -> list[str]:
    if not traces.content_valid:
        return []

    errors: list[str] = []
    errors.extend(peer_runs.model_errors(aggregate_data, traces.peer_facts))
    if traces.peer_facts.first_error:
        errors.append(traces.peer_facts.first_error)
    if traces.line_count == 0:
        errors.append('traces companion must contain at least one JSONL row')

    agg_is_legacy = _is_legacy_version(aggregate_data.get('schema_version'))
    if traces.schema_versions:
        has_legacy_rows = any(
            _is_legacy_version(ver) for ver in traces.schema_versions
        )
        has_modern_rows = any(
            not _is_legacy_version(ver) for ver in traces.schema_versions
        )
        if agg_is_legacy and has_modern_rows:
            errors.append(
                'mixed-version pairing is not allowed: legacy aggregate '
                f'({aggregate_data.get("schema_version")!r}) cannot pair with '
                f'v0.4.0+ traces rows ({sorted(traces.schema_versions)!r})'
            )
        elif not agg_is_legacy and has_legacy_rows:
            errors.append(
                'mixed-version pairing is not allowed: v0.4.0+ aggregate '
                f'({aggregate_data.get("schema_version")!r}) cannot pair with '
                f'legacy traces rows ({sorted(traces.schema_versions)!r})'
            )

    if agg_is_legacy:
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
    else:
        expected_run_uuid = aggregate_data.get('run_uuid')
        if not traces.run_uuids or traces.run_uuids != {
            _summary_identifier(expected_run_uuid)
        }:
            errors.append(
                'traces run_uuid values must match the aggregate run_uuid '
                f'{expected_run_uuid!r}; got {sorted(traces.run_uuids)!r}'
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

    # Where the run publishes an items/samples file, every trace must join an
    # items row and every multi_turn or agentic items row a trace.
    try:
        samples_path = resolve_companion_repo_path(
            aggregate_repo_path, aggregate_data
        )
    except ValueError:
        samples_path = None  # reported by the samples companion check
    iter_lines = context.iter_repo_file_lines if context is not None else None
    if (
        samples_path is not None
        and samples_path in available_files
        and (read_repo_file is not None or iter_lines is not None)
    ):
        try:
            samples = _get_or_summarize_instance(
                samples_path, read_repo_file, context
            )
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
    *,
    context: ValidationContext | None = None,
) -> list[str]:
    """Enforce an aggregate's forward and reverse traces relationship."""
    is_legacy = _is_legacy_version(aggregate_data.get('schema_version'))
    mode = context.mode if context is not None else 'staging'
    detail = aggregate_data.get('detailed_traces')
    if detail is None:
        if is_legacy:
            aggregate_path = PurePosixPath(
                eee_io.strip_compression_suffix_text(repo_path)
            )
            expected_path = (
                aggregate_path.parent
                / f'{aggregate_path.stem}{eee_io.TRACES_SUFFIX}'
            ).as_posix()
            physical_variants = eee_io.present_repo_variants(
                expected_path, available_files
            )
            if physical_variants:
                return [
                    'detailed_traces is required because sibling '
                    f'traces file {physical_variants[0]!r} exists'
                ]
        else:
            run_uuid = aggregate_data.get('run_uuid')
            if isinstance(run_uuid, str) and _UUID_LOWER_FULL_RE.fullmatch(
                run_uuid
            ):
                expected_flat = flat_object_path(
                    run_uuid, suffix=eee_io.TRACES_SUFFIX
                )
                physical_variants = eee_io.present_repo_variants(
                    expected_flat, available_files
                )
                if physical_variants:
                    return [
                        'detailed_traces is required because traces '
                        f'companion {physical_variants[0]!r} exists'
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

    if mode == 'aggregate-only':
        assert context is not None
        errors.extend(
            _check_remote_companion_metadata(
                'traces',
                resolved_text,
                detail,
                field_name='detailed_traces',
                context=context,
            )
        )
        return errors

    if resolved_text not in available_files:
        errors.append(
            'detailed_traces.file_path: referenced companion '
            f'{resolved_text!r} was not found in the dataset or this batch'
        )
        return errors

    if not is_legacy:
        errors.extend(
            _verify_companion_checksum(
                resolved_text,
                detail,
                field_name='detailed_traces',
                read_repo_file=read_repo_file,
                context=context,
            )
        )

    iter_lines = context.iter_repo_file_lines if context is not None else None
    if read_repo_file is None and iter_lines is None:
        errors.append(
            'detailed_traces.file_path: companion contents could not '
            'be checked because no repository file reader was provided'
        )
        return errors
    try:
        traces = _get_or_summarize_traces(
            resolved_text, read_repo_file, context
        )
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
            context=context,
        )
    )
    return errors


def check_traces_aggregate(
    repo_path: str,
    traces: TraceFileSummary,
    available_files: Container[str],
    read_repo_file: Callable[[str], str] | None = None,
    *,
    context: ValidationContext | None = None,
) -> list[str]:
    """Require a traces file's aggregate to exist and point back to it."""
    mode = context.mode if context is not None else 'staging'
    errors = _check_standalone_companion_run_uuid(
        repo_path,
        run_uuids=traces.run_uuids,
        schema_versions=traces.schema_versions,
        kind_label='traces',
    )
    if mode == 'companion':
        return errors

    if repo_path.startswith('flat/objects/'):
        file_uuid = eee_io.eee_uuid_stem(repo_path)
        agg_index = (
            context.aggregates_by_run_uuid if context is not None else None
        )
        candidates = (
            list(agg_index.get(file_uuid, ()))
            if agg_index is not None and file_uuid
            else []
        )
        if not candidates:
            errors.append(
                f'traces companion {repo_path!r} requires a referencing '
                f'aggregate with run_uuid {file_uuid!r} (pass --repo-root '
                '<dir> when validating a staging tree, or --mode companion '
                'for standalone companion files)'
            )
            return errors
        if read_repo_file is None:
            errors.append(
                f'referencing aggregate {candidates[0]!r} could not be checked '
                'because no repository file reader was provided'
            )
            return errors
        for aggregate_path in candidates:
            try:
                aggregate_data = strict_json_loads(
                    read_repo_file(aggregate_path)
                )
            except (OSError, json.JSONDecodeError, StrictJSONError) as exc:
                errors.append(
                    f'could not inspect aggregate {aggregate_path!r}: {exc}'
                )
                continue
            if not isinstance(aggregate_data, dict):
                errors.append(
                    f'aggregate {aggregate_path!r} must contain a JSON object'
                )
                continue
            if aggregate_data.get('detailed_traces') is None:
                errors.append(
                    f'aggregate {aggregate_path!r} must declare '
                    'detailed_traces for this traces file'
                )
                continue
            try:
                declared = resolve_traces_repo_path(
                    aggregate_path, aggregate_data
                )
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if declared != repo_path:
                errors.append(
                    f'aggregate {aggregate_path!r} does not point to this '
                    f'traces file {repo_path!r}'
                )
                continue
            errors.extend(
                _compare_aggregate_and_traces(
                    aggregate_path,
                    aggregate_data,
                    traces,
                    available_files,
                    read_repo_file,
                    context=context,
                )
            )
        return errors

    aggregate_logical_path = _aggregate_repo_path_for_traces(repo_path)
    if aggregate_logical_path is None:
        return errors
    aggregate_variants = eee_io.present_repo_variants(
        aggregate_logical_path, available_files
    )
    if not aggregate_variants:
        errors.append(
            f'traces file requires sibling aggregate {aggregate_logical_path!r}'
        )
        return errors
    if len(aggregate_variants) > 1:
        errors.append(
            'traces file has multiple physical variants of sibling '
            'aggregate: ' + ', '.join(repr(path) for path in aggregate_variants)
        )
        return errors
    aggregate_path = aggregate_variants[0]
    if read_repo_file is None:
        errors.append(
            f'sibling aggregate {aggregate_path!r} could not be checked '
            'because no repository file reader was provided'
        )
        return errors
    try:
        aggregate_data = strict_json_loads(read_repo_file(aggregate_path))
    except (OSError, json.JSONDecodeError, StrictJSONError) as exc:
        errors.append(
            f'could not inspect sibling aggregate {aggregate_path!r}: {exc}'
        )
        return errors
    if not isinstance(aggregate_data, dict):
        errors.append(
            f'sibling aggregate {aggregate_path!r} must contain a JSON object'
        )
        return errors
    if aggregate_data.get('detailed_traces') is None:
        errors.append(
            f'sibling aggregate {aggregate_path!r} must declare '
            'detailed_traces for this traces file'
        )
        return errors
    try:
        declared = resolve_traces_repo_path(aggregate_path, aggregate_data)
    except ValueError as exc:
        errors.append(str(exc))
        return errors
    if declared != repo_path:
        errors.append(
            f'sibling aggregate {aggregate_path!r} does not point to '
            f'this traces file {repo_path!r}'
        )
        return errors
    errors.extend(
        _compare_aggregate_and_traces(
            aggregate_path,
            aggregate_data,
            traces,
            available_files,
            read_repo_file,
            context=context,
        )
    )
    return errors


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
    provider-specific existence check. A record stamped with a version before
    0.3.0, which introduced both axes, is left alone; migrating it to 0.4.0
    records a missing axis as ``unknown``.
    """
    version = _schema_version_tuple(data.get('schema_version'))
    if version is not None and version < (0, 3, 0):
        return []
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
    for i, p in enumerate(data.get('participants') or []):
        if isinstance(p, dict):
            check_one(p.get('model_info'),f'participants[{i}].model_info')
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
        context=context,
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
        context=context,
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
        context=context,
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
        context=context,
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


def _aggregate_check_participants(
    context: ValidationContext, data: ValidationPayload
) -> list[str]:
    if not isinstance(data, dict):
        return []
    return peer_runs.roster_errors(data, context.repo_path)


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
    ValidationCheck('participant roster', 'aggregate', 'error', _aggregate_check_participants),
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


def _scan_jsonl_line_for_secrets(
    stripped: str,
    parsed: Any,
    *,
    line_num: int,
) -> list[dict[str, Any]]:
    """Run non-truncated secret scanning on one JSONL line."""
    if parsed is not None:
        return scan_json_value(parsed, line_num=line_num)
    try:
        fallback = json.loads(stripped)
    except json.JSONDecodeError:
        return [
            {
                'loc': f'line {line_num}',
                'msg': (
                    f'potential secret detected (rule={rule_name}, '
                    f'hash={digest}); redact or add hash to '
                    'secret_scan_allowlist.json if vetted false positive'
                ),
                'type': 'secret_detected',
            }
            for rule_name, digest in scan_string(stripped)
        ]
    return scan_json_value(fallback, line_num=line_num)


def validate_aggregate(
    file_path: Path,
    *,
    repo_path: str | None = None,
    available_files: Container[str] | None = None,
    read_repo_file: Callable[[str], str] | None = None,
    run_semantic_checks: bool = False,
    mode: ValidationMode = 'staging',
    iter_repo_file_lines: Callable[[str], Iterator[str]] | None = None,
    hash_repo_file: Callable[[str], str] | None = None,
    aggregates_by_run_uuid: Mapping[str, Sequence[str]] | None = None,
    summary_cache: (
        dict[str, InstanceFileSummary | TraceFileSummary] | None
    ) = None,
    companion_metadata: (
        Callable[[Literal['items', 'traces'], str], CompanionMetadata | None]
        | None
    ) = None,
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
    if data is not None and is_legacy_aggregate_version(
        data.get('schema_version')
    ):
        legacy_errors = validate_legacy_aggregate(data)
        if legacy_errors:
            report.valid = False
            report.errors = legacy_errors
    else:
        try:
            EvaluationLog.model_validate(loaded)
        except ValidationError as exc:
            report.valid = False
            report.errors = pydantic_errors_to_dicts(exc)

    secret_findings = scan_json_value(loaded)
    if secret_findings:
        report.valid = False
        report.errors.extend(secret_findings)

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
            mode=mode,
            iter_repo_file_lines=iter_repo_file_lines,
            hash_repo_file=hash_repo_file,
            aggregates_by_run_uuid=aggregates_by_run_uuid,
            summary_cache=summary_cache,
            companion_metadata=companion_metadata,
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

    if _is_legacy_instance_row(data):
        return validate_legacy_instance_row(data, line_num=line_num), data

    try:
        InstanceLevelEvaluationLog.model_validate(data)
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
    mode: ValidationMode = 'staging',
    iter_repo_file_lines: Callable[[str], Iterator[str]] | None = None,
    hash_repo_file: Callable[[str], str] | None = None,
    aggregates_by_run_uuid: Mapping[str, Sequence[str]] | None = None,
    summary_cache: (
        dict[str, InstanceFileSummary | TraceFileSummary] | None
    ) = None,
    companion_metadata: (
        Callable[[Literal['items', 'traces'], str], CompanionMetadata | None]
        | None
    ) = None,
) -> ValidationReport:
    """Validate one JSONL file and its repository relationship."""
    report = ValidationReport(
        file_path=file_path, valid=True, file_type='instance'
    )

    evaluation_ids: set[str] = set()
    model_ids: set[str] = set()
    run_uuids: set[str] = set()
    schema_versions: set[str] = set()
    redacted_sample_ids: set[str] = set()
    non_binary_scores: dict[tuple[str | None, str | None], float] = {}
    rollouts: set[Rollout] = set()
    step_citations: set[Citation] = set()
    agent_ids: set[tuple[Rollout, str]] = set()
    item_scores = peer_runs.ItemScoreIndex()
    secret_findings: list[dict[str, Any]] = []
    content_valid = True
    schema_truncated = False
    try:
        for line_num, line in enumerate(
            eee_io.iter_eee_text_lines(file_path), start=1
        ):
            stripped = line.strip()
            if not stripped:
                continue

            if schema_truncated:
                secret_findings.extend(
                    _scan_jsonl_line_for_secrets(
                        stripped, None, line_num=line_num
                    )
                )
                continue

            report.line_count += 1
            line_errors, data = _validate_instance_line(stripped, line_num)
            secret_findings.extend(
                _scan_jsonl_line_for_secrets(stripped, data, line_num=line_num)
            )
            if data is not None:
                evaluation_ids.add(
                    _summary_identifier(data.get('evaluation_id'))
                )
                model_ids.add(_summary_identifier(data.get('model_id')))
                if 'run_uuid' in data and data.get('run_uuid') is not None:
                    run_uuids.add(_summary_identifier(data.get('run_uuid')))
                if isinstance(data.get('schema_version'), str):
                    schema_versions.add(data['schema_version'])
                sample_id = data.get('sample_id')
                if isinstance(
                    sample_id, str
                ) and _REDACTION_PLACEHOLDER_RE.search(sample_id):
                    redacted_sample_ids.add(sample_id)
                _record_non_binary_score(data, non_binary_scores)
                rollout = _row_rollout(data)
                rollouts.add(rollout)
                agent_ids.update(
                    (rollout, aid) for aid in peer_runs.item_agents(data)
                )
                item_scores.add(rollout, data)
                for step_id, tid, aid in _row_step_citations(data):
                    step_citations.add((rollout, step_id,tid,aid))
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
                schema_truncated = True
                continue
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
                schema_truncated = True
    except (
        eee_io.CodecUnavailableError,
        eee_io.CompressedReadError,
        OSError,
        UnicodeError,
    ) as exc:
        content_valid = False
        _append_file_read_error(report, exc)

    if secret_findings:
        report.valid = False
        report.errors.extend(secret_findings)

    summary = InstanceFileSummary(
        line_count=report.line_count,
        evaluation_ids=frozenset(evaluation_ids),
        model_ids=frozenset(model_ids),
        content_valid=content_valid,
        redacted_sample_ids=frozenset(redacted_sample_ids),
        rollouts=frozenset(rollouts),
        step_citations=frozenset(step_citations),
        agent_ids=frozenset(agent_ids),
        duplicate_scoped_score=item_scores.duplicate(),
        non_binary_scores_by_result=tuple(
            (rid, name, score)
            for (rid, name), score in sorted(
                non_binary_scores.items(),
                key=lambda item: (item[0][0] or '', item[0][1] or ''),
            )
        ),
        run_uuids=frozenset(run_uuids),
        schema_versions=frozenset(schema_versions),
    )
    if (
        summary_cache is not None
        and repo_path is not None
        and content_valid
        and not schema_truncated
    ):
        summary_cache[repo_path] = summary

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
            mode=mode,
            iter_repo_file_lines=iter_repo_file_lines,
            hash_repo_file=hash_repo_file,
            aggregates_by_run_uuid=aggregates_by_run_uuid,
            summary_cache=summary_cache,
            companion_metadata=companion_metadata,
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
    mode: ValidationMode = 'staging',
    iter_repo_file_lines: Callable[[str], Iterator[str]] | None = None,
    hash_repo_file: Callable[[str], str] | None = None,
    aggregates_by_run_uuid: Mapping[str, Sequence[str]] | None = None,
    summary_cache: (
        dict[str, InstanceFileSummary | TraceFileSummary] | None
    ) = None,
    companion_metadata: (
        Callable[[Literal['items', 'traces'], str], CompanionMetadata | None]
        | None
    ) = None,
) -> ValidationReport:
    """Validate one traces JSONL file and its repository relationship."""
    report = ValidationReport(
        file_path=file_path, valid=True, file_type='trace'
    )

    evaluation_ids: set[str] = set()
    model_ids: set[str] = set()
    run_uuids: set[str] = set()
    schema_versions: set[str] = set()
    sample_ids: set[str] = set()
    redacted_sample_ids: set[str] = set()
    seen_rollouts: set[Rollout] = set()
    duplicate_rollouts: set[Rollout] = set()
    local_media_paths: set[str] = set()
    score_result_ids: set[str] = set()
    step_counts: dict[Rollout, int] = {}
    peer_facts = peer_runs.TraceFacts()
    secret_findings: list[dict[str, Any]] = []
    content_valid = True
    schema_truncated = False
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

            if schema_truncated:
                secret_findings.extend(
                    _scan_jsonl_line_for_secrets(
                        stripped, None, line_num=line_num
                    )
                )
                continue

            report.line_count += 1
            line_errors, data = _validate_trace_line(stripped, line_num)
            secret_findings.extend(
                _scan_jsonl_line_for_secrets(stripped, data, line_num=line_num)
            )
            if data is not None:
                evaluation_ids.add(
                    _summary_identifier(data.get('evaluation_id'))
                )
                model_ids.add(_summary_identifier(data.get('model_id')))
                if 'run_uuid' in data and data.get('run_uuid') is not None:
                    run_uuids.add(_summary_identifier(data.get('run_uuid')))
                if isinstance(data.get('schema_version'), str):
                    schema_versions.add(data['schema_version'])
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
                before = peer_facts.first_error
                peer_facts.add(rollout, data)
                if before is None and peer_facts.first_error:
                    line_errors.append({'loc':f'line {line_num} -> trace','type':'value_error','msg':peer_facts.first_error})
            if not line_errors:
                continue

            report.valid = False
            content_valid = False
            remaining = max_errors - len(report.errors)
            if remaining <= 0:
                report.errors.append(truncated)
                schema_truncated = True
                continue
            report.errors.extend(line_errors[:remaining])
            if len(report.errors) >= max_errors:
                report.errors.append(truncated)
                schema_truncated = True
    except (
        eee_io.CodecUnavailableError,
        eee_io.CompressedReadError,
        OSError,
        UnicodeError,
    ) as exc:
        content_valid = False
        _append_file_read_error(report, exc)

    if secret_findings:
        report.valid = False
        report.errors.extend(secret_findings)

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
        peer_facts=peer_facts,
        step_counts=tuple(
            sorted(
                step_counts.items(),
                key=lambda item: _rollout_sort_key(item[0]),
            )
        ),
        run_uuids=frozenset(run_uuids),
        schema_versions=frozenset(schema_versions),
    )
    if (
        summary_cache is not None
        and repo_path is not None
        and content_valid
        and not schema_truncated
    ):
        summary_cache[repo_path] = summary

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
            mode=mode,
            iter_repo_file_lines=iter_repo_file_lines,
            hash_repo_file=hash_repo_file,
            aggregates_by_run_uuid=aggregates_by_run_uuid,
            summary_cache=summary_cache,
            companion_metadata=companion_metadata,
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
    mode: ValidationMode = 'staging',
    iter_repo_file_lines: Callable[[str], Iterator[str]] | None = None,
    hash_repo_file: Callable[[str], str] | None = None,
    aggregates_by_run_uuid: Mapping[str, Sequence[str]] | None = None,
    summary_cache: (
        dict[str, InstanceFileSummary | TraceFileSummary] | None
    ) = None,
    companion_metadata: (
        Callable[[Literal['items', 'traces'], str], CompanionMetadata | None]
        | None
    ) = None,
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
            mode=mode,
            iter_repo_file_lines=iter_repo_file_lines,
            hash_repo_file=hash_repo_file,
            aggregates_by_run_uuid=aggregates_by_run_uuid,
            summary_cache=summary_cache,
            companion_metadata=companion_metadata,
        )
    if kind == 'samples':
        return validate_instance_file(
            file_path,
            max_errors=max_errors,
            repo_path=repo_path,
            available_files=available_files,
            read_repo_file=read_repo_file,
            run_semantic_checks=run_semantic_checks,
            mode=mode,
            iter_repo_file_lines=iter_repo_file_lines,
            hash_repo_file=hash_repo_file,
            aggregates_by_run_uuid=aggregates_by_run_uuid,
            summary_cache=summary_cache,
            companion_metadata=companion_metadata,
        )
    if kind == 'traces':
        return validate_trace_file(
            file_path,
            max_errors=max_errors,
            repo_path=repo_path,
            available_files=available_files,
            read_repo_file=read_repo_file,
            run_semantic_checks=run_semantic_checks,
            mode=mode,
            iter_repo_file_lines=iter_repo_file_lines,
            hash_repo_file=hash_repo_file,
            aggregates_by_run_uuid=aggregates_by_run_uuid,
            summary_cache=summary_cache,
            companion_metadata=companion_metadata,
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

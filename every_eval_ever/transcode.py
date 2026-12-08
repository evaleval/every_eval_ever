"""Failure-safe transcoding of existing EEE result artifacts."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Container, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from every_eval_ever import io as eee_io
from every_eval_ever.validator.json_utils import (
    StrictJSONError,
    strict_json_loads,
)
from every_eval_ever.validator.validation_core import (
    ValidationReport,
    validate_file,
)


class TranscodeError(RuntimeError):
    """Raised when an existing result cannot be transcoded safely."""


class TranscodeRollbackError(TranscodeError):
    """Raised when a failed commit could not be rolled back completely."""


@dataclass(frozen=True)
class _CompanionKind:
    """How one kind of JSONL companion is named and declared by its aggregate."""

    name: eee_io.ResultKind
    suffix: str
    detail_field: str


_SAMPLES = _CompanionKind(
    name='samples',
    suffix=eee_io.LEGACY_SAMPLES_SUFFIX,
    detail_field='detailed_evaluation_results',
)
_TRACES = _CompanionKind(
    name='traces',
    suffix=eee_io.TRACES_SUFFIX,
    detail_field='detailed_traces',
)
_COMPANION_KINDS = (_SAMPLES, _TRACES)


@dataclass(frozen=True)
class TranscodePlan:
    """A validated physical-representation change for one logical result."""

    aggregate_path: Path
    aggregate_repo_path: str
    target_aggregate_path: Path
    target_aggregate_repo_path: str
    samples_path: Path | None
    samples_repo_path: str | None
    target_samples_path: Path | None
    target_samples_repo_path: str | None
    compression: eee_io.Compression
    samples_hash_algorithm: str | None
    traces_path: Path | None = None
    traces_repo_path: str | None = None
    target_traces_path: Path | None = None
    target_traces_repo_path: str | None = None
    traces_hash_algorithm: str | None = None

    @property
    def changed(self) -> bool:
        return (
            self.aggregate_path != self.target_aggregate_path
            or self.samples_path != self.target_samples_path
            or self.traces_path != self.target_traces_path
        )


@dataclass(frozen=True)
class TranscodeResult:
    """The physical paths produced for one logical result."""

    source_aggregate_path: Path
    aggregate_path: Path
    source_samples_path: Path | None
    samples_path: Path | None
    changed: bool
    source_traces_path: Path | None = None
    traces_path: Path | None = None


@dataclass(frozen=True)
class _PlannedCompanion:
    """One companion file a plan re-encodes alongside its aggregate."""

    kind: _CompanionKind
    path: Path
    repo_path: str
    target_path: Path
    target_repo_path: str
    hash_algorithm: str | None

    @property
    def changed(self) -> bool:
        return self.path != self.target_path


def _planned_companions(plan: TranscodePlan) -> list[_PlannedCompanion]:
    """Return the companions a plan covers, in commit order."""
    fields = (
        (
            _SAMPLES,
            plan.samples_path,
            plan.samples_repo_path,
            plan.target_samples_path,
            plan.target_samples_repo_path,
            plan.samples_hash_algorithm,
        ),
        (
            _TRACES,
            plan.traces_path,
            plan.traces_repo_path,
            plan.target_traces_path,
            plan.target_traces_repo_path,
            plan.traces_hash_algorithm,
        ),
    )
    companions: list[_PlannedCompanion] = []
    for kind, source, repo_path, target, target_repo_path, algorithm in fields:
        if source is None:
            continue
        if repo_path is None or target is None or target_repo_path is None:
            raise AssertionError(f'{kind.name} target path was not prepared')
        companions.append(
            _PlannedCompanion(
                kind=kind,
                path=source,
                repo_path=repo_path,
                target_path=target,
                target_repo_path=target_repo_path,
                hash_algorithm=algorithm,
            )
        )
    return companions


class _RepositoryFiles(Container[str]):
    """Map repository paths used by semantic checks to local physical files."""

    def __init__(self, files: dict[str, Path]) -> None:
        self.files = files

    def __contains__(self, repo_path: object) -> bool:
        return isinstance(repo_path, str) and repo_path in self.files

    def read_text(self, repo_path: str) -> str:
        try:
            path = self.files[repo_path]
        except KeyError as exc:
            raise OSError(f'local file is not available: {repo_path}') from exc
        return eee_io.read_eee_text(path)

    def iter_lines(self, repo_path: str):
        try:
            path = self.files[repo_path]
        except KeyError as exc:
            raise OSError(f'local file is not available: {repo_path}') from exc
        return eee_io.iter_eee_text_lines(path)

    def sha256_file(self, repo_path: str) -> str:
        try:
            path = self.files[repo_path]
        except KeyError as exc:
            raise OSError(f'local file is not available: {repo_path}') from exc
        return _stored_digest(path, 'sha256')


def _stored_digest(path: Path, algorithm: str) -> str:
    if algorithm not in {'sha256', 'md5'}:
        raise TranscodeError(
            f'unsupported stored-byte hash algorithm: {algorithm!r}'
        )
    digest = hashlib.new(algorithm)
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_logical(path: Path) -> str:
    digest = hashlib.sha256()
    for chunk in eee_io.iter_eee_binary_chunks(path):
        digest.update(chunk)
    return digest.hexdigest()


def _validation_message(report: ValidationReport) -> str:
    details = '; '.join(
        f'{error.get("loc", "(file)")}: {error.get("msg", "validation error")}'
        for error in report.errors[:5]
    )
    if len(report.errors) > 5:
        details += f'; ... {len(report.errors) - 5} more'
    return details or 'validation failed'


def _require_valid(
    path: Path,
    *,
    repo_path: str,
    repository: _RepositoryFiles,
) -> None:
    report = validate_file(
        path,
        repo_path=repo_path,
        available_files=repository,
        read_repo_file=repository.read_text,
        iter_repo_file_lines=repository.iter_lines,
        hash_repo_file=repository.sha256_file,
        run_semantic_checks=True,
    )
    if not report.valid:
        raise TranscodeError(
            f'refusing to transcode invalid EEE result {path}: '
            f'{_validation_message(report)}'
        )


def _repo_path_under_data(path: Path) -> str | None:
    absolute = path.absolute()
    data_dir = next(
        (ancestor for ancestor in absolute.parents if ancestor.name == 'data'),
        None,
    )
    if data_dir is None:
        return None
    return absolute.relative_to(data_dir.parent).as_posix()


def _logical_companion_path(
    aggregate_path: Path, kind: _CompanionKind
) -> Path:
    logical = eee_io.strip_compression_suffix(aggregate_path)
    if not logical.name.lower().endswith('.json'):
        raise TranscodeError(f'not an aggregate EEE result: {aggregate_path}')
    stem = logical.name[: -len('.json')]
    return logical.with_name(f'{stem}{kind.suffix}')


def _logical_aggregate_path(
    companion_path: Path, kind: _CompanionKind
) -> Path:
    logical = eee_io.strip_compression_suffix(companion_path)
    if not logical.name.lower().endswith(kind.suffix):
        raise TranscodeError(
            f'not an EEE {kind.name} result: {companion_path}'
        )
    stem = logical.name[: -len(kind.suffix)]
    return logical.with_name(f'{stem}.json')


def _single_variant(logical_path: Path, *, kind: str) -> Path | None:
    variants = eee_io.existing_local_variants(logical_path)
    if len(variants) > 1:
        rendered = ', '.join(str(path) for path in variants)
        raise TranscodeError(
            f'multiple physical variants exist for one logical {kind}: '
            f'{rendered}'
        )
    return variants[0] if variants else None


def _load_aggregate(path: Path) -> dict[str, Any]:
    try:
        data = strict_json_loads(eee_io.read_eee_text(path))
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        StrictJSONError,
    ) as exc:
        raise TranscodeError(f'could not read aggregate {path}: {exc}') from exc
    if not isinstance(data, dict):
        raise TranscodeError(f'aggregate {path} must contain a JSON object')
    return data


def _declared_companion_repo_path(
    data: dict[str, Any], kind: _CompanionKind
) -> str | None:
    detail = data.get(kind.detail_field)
    if not isinstance(detail, dict):
        return None
    path = detail.get('file_path')
    if not isinstance(path, str) or not path.strip():
        return None
    return path.strip()


def _derive_repository_paths(
    aggregate_path: Path,
    companion_paths: dict[_CompanionKind, Path],
    aggregate_data: dict[str, Any],
) -> tuple[str, dict[_CompanionKind, str]]:
    """Return repository paths for an aggregate and its present companions.

    The location under a ``data`` directory decides when there is one, then the
    path a companion declaration implies, then a synthetic datastore folder.
    """

    def beside(logical_aggregate_repo: str) -> dict[_CompanionKind, str]:
        logical = PurePosixPath(logical_aggregate_repo)
        return {
            kind: eee_io.add_compression_suffix_text(
                (logical.parent / f'{logical.stem}{kind.suffix}').as_posix(),
                eee_io.detect_compression(path),
            )
            for kind, path in companion_paths.items()
        }

    aggregate_repo = _repo_path_under_data(aggregate_path)
    if aggregate_repo is not None:
        return aggregate_repo, beside(
            eee_io.strip_compression_suffix_text(aggregate_repo)
        )

    for kind in _COMPANION_KINDS:
        declared = _declared_companion_repo_path(aggregate_data, kind)
        if declared is None:
            continue
        logical_path = PurePosixPath(
            eee_io.strip_compression_suffix_text(declared)
        )
        if not logical_path.name.lower().endswith(kind.suffix):
            continue
        aggregate_name = f'{logical_path.name[: -len(kind.suffix)]}.json'
        logical_aggregate = (logical_path.parent / aggregate_name).as_posix()
        aggregate_repo = eee_io.add_compression_suffix_text(
            logical_aggregate,
            eee_io.detect_compression(aggregate_path),
        )
        return aggregate_repo, beside(logical_aggregate)

    synthetic_parent = PurePosixPath('data/local/local/local')
    return (
        (synthetic_parent / aggregate_path.name).as_posix(),
        {
            kind: (synthetic_parent / path.name).as_posix()
            for kind, path in companion_paths.items()
        },
    )


def _verify_companion_checksum(
    aggregate_path: Path,
    aggregate_data: dict[str, Any],
    kind: _CompanionKind,
    companion_path: Path,
) -> str | None:
    """Check a companion's declared stored-byte checksum; return its algorithm."""
    detail = aggregate_data.get(kind.detail_field)
    if not isinstance(detail, dict):
        raise TranscodeError(
            f'{aggregate_path} has {kind.name} but no {kind.detail_field}'
        )
    algorithm = detail.get('hash_algorithm')
    expected = detail.get('checksum')
    if algorithm is None and expected is None:
        return None
    if not isinstance(algorithm, str) or not isinstance(expected, str):
        raise TranscodeError(
            f'{aggregate_path} must declare hash_algorithm and checksum together'
        )
    actual = _stored_digest(companion_path, algorithm)
    if expected != actual:
        raise TranscodeError(
            f'{aggregate_path} {kind.name} checksum mismatch: declared '
            f'{expected!r}, stored bytes hash to {actual!r}'
        )
    return algorithm


def _target_repo_path(repo_path: str, compression: eee_io.Compression) -> str:
    logical = eee_io.strip_compression_suffix_text(repo_path)
    return eee_io.add_compression_suffix_text(logical, compression)


def _is_flat_objects_path(path: Path) -> bool:
    parts = path.parts
    return any(
        parts[idx] == 'flat' and parts[idx + 1] == 'objects'
        for idx in range(len(parts) - 1)
    )


def _schema_version_tuple(value: Any) -> tuple[int, ...] | None:
    if not isinstance(value, str):
        return None
    try:
        return tuple(int(part) for part in value.strip().split('.'))
    except ValueError:
        return None


def _require_transcodable_version(
    aggregate_path: Path,
    aggregate_data: dict[str, Any],
    *,
    compression: eee_io.Compression,
    has_companions: bool,
) -> None:
    raw_version = aggregate_data.get('schema_version')
    version = _schema_version_tuple(raw_version)
    if version is None or version >= (0, 4, 0):
        raise TranscodeError(
            f'transcode does not support schema_version {raw_version!r} '
            '(>= 0.4.0): v0.4.0+ companions live under flat/objects/ in '
            'separate write-once datastores and are compressed at publication '
            f'time ({aggregate_path})'
        )
    for kind in _COMPANION_KINDS:
        declared = _declared_companion_repo_path(aggregate_data, kind)
        if declared is not None and declared.startswith('flat/objects/'):
            raise TranscodeError(
                'transcode does not support flat/objects/ companion paths '
                f'({declared!r} in {aggregate_path})'
            )
    if (
        version >= (0, 3, 0)
        and has_companions
        and compression != eee_io.COMPRESSION_NONE
    ):
        raise TranscodeError(
            f'transcode cannot compress companions for schema_version '
            f'{raw_version!r}: archived 0.3.0 schema forbids compressed '
            f'companion suffixes ({aggregate_path})'
        )


def prepare_transcode(
    aggregate_path: str | Path,
    compression: str,
) -> TranscodePlan:
    """Validate one logical result and return its transcode plan."""
    compression = eee_io.normalize_compression(compression)
    aggregate_path = Path(aggregate_path)
    if _is_flat_objects_path(aggregate_path):
        raise TranscodeError(
            f'transcode does not support flat/objects/ paths: {aggregate_path}'
        )
    if not aggregate_path.is_file():
        raise TranscodeError(f'aggregate file does not exist: {aggregate_path}')
    if eee_io.is_eee_result(aggregate_path) != 'aggregate':
        raise TranscodeError(f'not an aggregate EEE result: {aggregate_path}')

    aggregate_logical = eee_io.strip_compression_suffix(aggregate_path)
    existing_aggregate = _single_variant(
        aggregate_logical, kind='aggregate result'
    )
    if existing_aggregate != aggregate_path:
        raise TranscodeError(
            f'{aggregate_path} is not the unique physical aggregate variant'
        )

    companion_logicals: dict[_CompanionKind, Path] = {}
    companion_paths: dict[_CompanionKind, Path] = {}
    for kind in _COMPANION_KINDS:
        logical = _logical_companion_path(aggregate_path, kind)
        existing = _single_variant(logical, kind=f'{kind.name} result')
        if existing is not None:
            companion_logicals[kind] = logical
            companion_paths[kind] = existing
    aggregate_data = _load_aggregate(aggregate_path)
    _require_transcodable_version(
        aggregate_path,
        aggregate_data,
        compression=compression,
        has_companions=bool(companion_paths),
    )
    aggregate_repo_path, companion_repo_paths = _derive_repository_paths(
        aggregate_path, companion_paths, aggregate_data
    )

    files = {aggregate_repo_path: aggregate_path}
    for kind, path in companion_paths.items():
        files[companion_repo_paths[kind]] = path
    repository = _RepositoryFiles(files)
    _require_valid(
        aggregate_path,
        repo_path=aggregate_repo_path,
        repository=repository,
    )
    for kind, path in companion_paths.items():
        _require_valid(
            path,
            repo_path=companion_repo_paths[kind],
            repository=repository,
        )
    hash_algorithms = {
        kind: _verify_companion_checksum(
            aggregate_path, aggregate_data, kind, path
        )
        for kind, path in companion_paths.items()
    }

    def target_path(kind: _CompanionKind) -> Path | None:
        if kind not in companion_paths:
            return None
        return eee_io.add_compression_suffix(
            companion_logicals[kind], compression
        )

    def target_repo_path(kind: _CompanionKind) -> str | None:
        if kind not in companion_paths:
            return None
        return _target_repo_path(companion_repo_paths[kind], compression)

    return TranscodePlan(
        aggregate_path=aggregate_path,
        aggregate_repo_path=aggregate_repo_path,
        target_aggregate_path=eee_io.add_compression_suffix(
            aggregate_logical, compression
        ),
        target_aggregate_repo_path=_target_repo_path(
            aggregate_repo_path, compression
        ),
        samples_path=companion_paths.get(_SAMPLES),
        samples_repo_path=companion_repo_paths.get(_SAMPLES),
        target_samples_path=target_path(_SAMPLES),
        target_samples_repo_path=target_repo_path(_SAMPLES),
        compression=compression,
        samples_hash_algorithm=hash_algorithms.get(_SAMPLES),
        traces_path=companion_paths.get(_TRACES),
        traces_repo_path=companion_repo_paths.get(_TRACES),
        target_traces_path=target_path(_TRACES),
        target_traces_repo_path=target_repo_path(_TRACES),
        traces_hash_algorithm=hash_algorithms.get(_TRACES),
    )


def _candidate_aggregate_bytes(
    plan: TranscodePlan,
    checksums: dict[_CompanionKind, str],
) -> bytes:
    """Return the aggregate payload that declares every re-encoded companion.

    ``checksums`` holds the stored-byte digest of each re-encoded companion
    whose aggregate declares a checksum.
    """
    source_bytes = eee_io.read_eee_bytes(plan.aggregate_path)
    changed = [
        companion
        for companion in _planned_companions(plan)
        if companion.changed
    ]
    if not changed:
        return source_bytes
    data = strict_json_loads(source_bytes)
    if not isinstance(data, dict):
        raise TranscodeError(
            f'aggregate {plan.aggregate_path} must contain a JSON object'
        )
    for companion in changed:
        kind = companion.kind
        detail = data.get(kind.detail_field)
        if not isinstance(detail, dict):
            raise TranscodeError(
                f'{plan.aggregate_path} is missing {kind.detail_field}'
            )
        detail['file_path'] = companion.target_repo_path
        if companion.hash_algorithm is not None:
            if kind not in checksums:
                raise AssertionError(f'{kind.name} checksum was not prepared')
            detail['hash_algorithm'] = companion.hash_algorithm
            detail['checksum'] = checksums[kind]
    return (
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + '\n'
    ).encode('utf-8')


def _write_companion_candidate(source: Path, target: Path) -> None:
    logical_digest = hashlib.sha256()
    with eee_io.open_eee_binary(target, 'wb') as output:
        for chunk in eee_io.iter_eee_binary_chunks(source):
            logical_digest.update(chunk)
            output.write(chunk)
    roundtrip_digest = _sha256_logical(target)
    if roundtrip_digest != logical_digest.hexdigest():
        raise TranscodeError(
            f'transcode round-trip changed the logical bytes of {source}'
        )


def _validate_candidates(
    plan: TranscodePlan,
    aggregate_candidate: Path,
    companion_candidates: dict[_CompanionKind, Path],
) -> None:
    companions = _planned_companions(plan)
    files = {plan.target_aggregate_repo_path: aggregate_candidate}
    for companion in companions:
        if companion.kind not in companion_candidates:
            raise AssertionError(
                f'{companion.kind.name} candidate path is missing'
            )
        files[companion.target_repo_path] = companion_candidates[
            companion.kind
        ]
    repository = _RepositoryFiles(files)
    _require_valid(
        aggregate_candidate,
        repo_path=plan.target_aggregate_repo_path,
        repository=repository,
    )
    for companion in companions:
        _require_valid(
            companion_candidates[companion.kind],
            repo_path=companion.target_repo_path,
            repository=repository,
        )


def _commit_candidates(
    plan: TranscodePlan,
    aggregate_candidate: Path,
    companion_candidates: dict[_CompanionKind, Path],
    staging_dir: Path,
) -> None:
    """Swap every changed file for its candidate, restoring all on failure."""
    replacements: list[tuple[Path, Path, Path]] = []
    for companion in _planned_companions(plan):
        if not companion.changed:
            continue
        if companion.kind not in companion_candidates:
            raise AssertionError(
                f'{companion.kind.name} candidate was not prepared'
            )
        replacements.append(
            (
                companion.path,
                companion.target_path,
                companion_candidates[companion.kind],
            )
        )
    if plan.changed:
        replacements.append(
            (
                plan.aggregate_path,
                plan.target_aggregate_path,
                aggregate_candidate,
            )
        )

    backups: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    try:
        for index, (source, _target, _candidate) in enumerate(replacements):
            backup = staging_dir / f'backup-{index}-{source.name}'
            os.replace(source, backup)
            backups.append((source, backup))
        for _source, target, candidate in replacements:
            if target.exists():
                raise FileExistsError(
                    f'refusing to overwrite file that appeared during '
                    f'transcode: {target}'
                )
            os.replace(candidate, target)
            installed.append(target)
    except Exception as exc:
        rollback_errors: list[str] = []
        for target in reversed(installed):
            try:
                target.unlink(missing_ok=True)
            except OSError as rollback_exc:
                rollback_errors.append(f'could not remove {target}: {rollback_exc}')
        for source, backup in reversed(backups):
            try:
                os.replace(backup, source)
            except OSError as rollback_exc:
                rollback_errors.append(
                    f'could not restore {source} from {backup}: {rollback_exc}'
                )
        if rollback_errors:
            raise TranscodeRollbackError(
                'transcode commit failed and rollback was incomplete; '
                f'preserving recovery files in {staging_dir}: '
                + '; '.join(rollback_errors)
            ) from exc
        raise TranscodeError(f'transcode commit failed: {exc}') from exc


def execute_transcode(
    plan: TranscodePlan, *, dry_run: bool = False
) -> TranscodeResult:
    """Build and validate a target representation, then optionally commit it."""
    if not plan.changed:
        return TranscodeResult(
            source_aggregate_path=plan.aggregate_path,
            aggregate_path=plan.aggregate_path,
            source_samples_path=plan.samples_path,
            samples_path=plan.samples_path,
            changed=False,
            source_traces_path=plan.traces_path,
            traces_path=plan.traces_path,
        )

    companions = _planned_companions(plan)
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix='.eee-transcode-',
            dir=plan.aggregate_path.parent,
        )
    )
    preserve_staging = False
    try:
        companion_candidates: dict[_CompanionKind, Path] = {}
        checksums: dict[_CompanionKind, str] = {}
        for companion in companions:
            if not companion.changed:
                companion_candidates[companion.kind] = companion.path
                continue
            candidate = staging_dir / companion.target_path.name
            _write_companion_candidate(companion.path, candidate)
            companion_candidates[companion.kind] = candidate
            if companion.hash_algorithm is not None:
                checksums[companion.kind] = _stored_digest(
                    candidate, companion.hash_algorithm
                )

        aggregate_payload = _candidate_aggregate_bytes(plan, checksums)
        aggregate_candidate = staging_dir / plan.target_aggregate_path.name
        aggregate_candidate.write_bytes(
            eee_io.compress_bytes(aggregate_payload, plan.compression)
        )
        if eee_io.read_eee_bytes(aggregate_candidate) != aggregate_payload:
            raise TranscodeError(
                f'transcode round-trip changed aggregate bytes for '
                f'{plan.aggregate_path}'
            )

        _validate_candidates(plan, aggregate_candidate, companion_candidates)
        if companions:
            candidate_data = _load_aggregate(aggregate_candidate)
            for companion in companions:
                _verify_companion_checksum(
                    aggregate_candidate,
                    candidate_data,
                    companion.kind,
                    companion_candidates[companion.kind],
                )

        if not dry_run:
            try:
                _commit_candidates(
                    plan,
                    aggregate_candidate,
                    companion_candidates,
                    staging_dir,
                )
            except TranscodeRollbackError:
                preserve_staging = True
                raise
    finally:
        if not preserve_staging:
            shutil.rmtree(staging_dir, ignore_errors=True)

    return TranscodeResult(
        source_aggregate_path=plan.aggregate_path,
        aggregate_path=plan.target_aggregate_path,
        source_samples_path=plan.samples_path,
        samples_path=plan.target_samples_path,
        changed=True,
        source_traces_path=plan.traces_path,
        traces_path=plan.target_traces_path,
    )


def _expand_input(value: str) -> list[Path]:
    matches = (
        [Path(match) for match in sorted(glob.glob(value, recursive='**' in value))]
        if glob.has_magic(value)
        else [Path(value)]
    )
    if not matches:
        raise TranscodeError(f'file pattern matched no files: {value!r}')
    result: list[Path] = []
    for path in matches:
        if _is_flat_objects_path(path):
            raise TranscodeError(
                f'transcode does not support flat/objects/ paths: {path}'
            )
        if path.is_dir():
            result.extend(eee_io.iter_eee_results([path]))
        elif path.is_file():
            if eee_io.is_eee_result(path) is None:
                raise TranscodeError(f'not an EEE result file: {path}')
            result.append(path)
        else:
            raise TranscodeError(f'file or directory does not exist: {path}')
    return result


def expand_transcode_inputs(values: Iterable[str]) -> list[Path]:
    """Resolve files/directories/globs to unique aggregate result paths."""
    physical: list[Path] = []
    seen: set[Path] = set()
    for value in values:
        for path in _expand_input(value):
            identity = path.absolute()
            if identity not in seen:
                physical.append(path)
                seen.add(identity)

    duplicate_variants = eee_io.find_duplicate_variants(physical)
    if duplicate_variants:
        variants = duplicate_variants[0][3]
        raise TranscodeError(
            'multiple physical variants exist for one logical result: '
            + ', '.join(str(path) for path in variants)
        )

    companion_kinds = {kind.name: kind for kind in _COMPANION_KINDS}
    aggregates: dict[Path, Path] = {}
    companions: list[tuple[_CompanionKind, Path]] = []
    for path in physical:
        if _is_flat_objects_path(path):
            raise TranscodeError(
                f'transcode does not support flat/objects/ paths: {path}'
            )
        result_kind = eee_io.is_eee_result(path)
        if result_kind == 'aggregate':
            aggregates[eee_io.strip_compression_suffix(path)] = path
        elif result_kind in companion_kinds:
            companions.append((companion_kinds[result_kind], path))

    for kind, companion in companions:
        aggregate_logical = _logical_aggregate_path(companion, kind)
        aggregate = _single_variant(
            aggregate_logical, kind='aggregate result'
        )
        if aggregate is None:
            raise TranscodeError(
                f'{kind.name} file has no sibling aggregate: {companion}'
            )
        aggregates[aggregate_logical] = aggregate

    if not aggregates:
        raise TranscodeError('no aggregate EEE results were found')
    return [aggregates[key] for key in sorted(aggregates, key=str)]


def transcode_paths(
    values: Iterable[str],
    compression: str,
    *,
    dry_run: bool = False,
) -> list[TranscodeResult]:
    """Transcode selected logical records, preflighting all before mutation."""
    compression = eee_io.normalize_compression(compression)
    aggregate_paths = expand_transcode_inputs(values)

    # Fail before touching any result if the requested optional codec is absent.
    eee_io.compress_bytes(b'', compression)
    plans = [prepare_transcode(path, compression) for path in aggregate_paths]
    return [
        execute_transcode(plan, dry_run=dry_run)
        for plan in plans
    ]

"""Failure-safe publication for converter aggregate, sample and trace artifacts."""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from every_eval_ever import io as eee_io
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.io import (
    _create_parent_directories,
    _remove_empty_directories,
    datastore_output_dir,
    flat_object_path,
    require_uuid4,
)
from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog
from every_eval_ever.trace_types import TraceLog

_COPY_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class _PreparedArtifact:
    path: Path
    content: bytes | None = None
    source_path: Path | None = None


@dataclass(frozen=True)
class _CompanionKind:
    """How one kind of JSONL companion is named, referenced and validated."""

    field: str
    suffix: str
    label: str
    staged_as: str
    hash_label: str
    row_model: type[InstanceLevelEvaluationLog] | type[TraceLog]


_SAMPLES = _CompanionKind(
    field='detailed_evaluation_results',
    suffix=eee_io.ITEMS_SUFFIX,
    label='item',
    staged_as='instance-level data',
    hash_label='detailed-results',
    row_model=InstanceLevelEvaluationLog,
)
_TRACES = _CompanionKind(
    field='detailed_traces',
    suffix=eee_io.TRACES_SUFFIX,
    label='trace',
    staged_as='traces',
    hash_label='detailed-traces',
    row_model=TraceLog,
)


def _output_dir(
    base_dir: Path,
    log: EvaluationLog,
    collection_override: str | None = None,
) -> Path:
    if not log.evaluation_results:
        raise ValueError(
            'evaluation_results must contain at least one result so the '
            'output collection can be determined'
        )
    source_data = log.evaluation_results[0].source_data
    if source_data is None:
        raise ValueError(
            'evaluation_results[0].source_data is required for the output path'
        )
    return datastore_output_dir(
        base_dir,
        collection_override or source_data.dataset_name,
        log.model_info.id,
        log.model_info.developer,
    )


def _reject_base_below_data(base_dir: Path, output_dir: Path) -> None:
    """Refuse a *base_dir* that is a child of a ``data`` directory.

    Every path this publisher writes is ``data/<collection>/<dev>/<model>/``, so
    a base one level inside ``data`` publishes one level too deep whatever it is
    named — the caller having passed ``data/<collection>``, the convention
    ``EvaluationLogOutput`` uses, or a directory whose name is not the
    collection being published at all. A scratch root outside ``data`` still
    publishes, even one that shares a collection's name.
    """
    if base_dir.parent.name == 'data':
        raise ValueError(
            f'base_output_dir {base_dir}/ is inside a datastore data/ '
            "directory; pass the 'data' directory itself, or this batch "
            f'publishes one level too deep at {output_dir}/'
        )


def _reject_existing_variant(path: Path) -> None:
    variants = eee_io.existing_local_variants(path)
    if variants:
        rendered = ', '.join(str(variant) for variant in variants)
        raise FileExistsError(
            'refusing to create another physical variant of one logical '
            f'EEE result: {rendered}'
        )


def _prepare_companion_artifact(
    kind: _CompanionKind,
    log: EvaluationLog,
    file_uuid: str,
    repo_root: Path,
    staged_output_dir: Path | None,
    compression: eee_io.Compression,
    compress_scratch: Path | None,
) -> _PreparedArtifact | None:
    detailed = getattr(log, kind.field)
    if detailed is None:
        return None
    if staged_output_dir is None:
        raise ValueError(
            f'staged_output_dir is required when publishing {kind.staged_as}'
        )
    if log.run_uuid != file_uuid:
        raise ValueError(
            f'aggregate run_uuid must match file_uuid when publishing '
            f'{kind.staged_as}: expected {file_uuid!r}, got {log.run_uuid!r}'
        )

    expected_repo_path = flat_object_path(file_uuid, suffix=kind.suffix)
    if detailed.file_path != expected_repo_path:
        raise ValueError(
            f'{kind.field}.file_path must match the canonical flat/objects/ '
            f'path and UUID before publication: expected '
            f'{expected_repo_path!r}, got {detailed.file_path!r}'
        )
    source_path = staged_output_dir / expected_repo_path
    if not source_path.is_file():
        raise FileNotFoundError(
            f'converter {kind.label} artifact was not staged at {source_path}'
        )

    algorithm = getattr(
        detailed.hash_algorithm, 'value', detailed.hash_algorithm
    )
    if algorithm != 'sha256':
        raise ValueError(
            f'unsupported {kind.hash_label} hash algorithm: {algorithm!r}'
        )

    staged_digest = hashlib.sha256()
    line_count = 0
    with source_path.open('rb') as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            staged_digest.update(raw_line)
            line_count = line_number
            line = raw_line.rstrip(b'\r\n')
            if not line.strip():
                raise ValueError(
                    f'staged {kind.label} artifact contains a blank row at '
                    f'{line_number}'
                )
            row = kind.row_model.model_validate_json(line)
            if row.run_uuid != log.run_uuid or row.run_uuid != file_uuid:
                raise ValueError(
                    f'{kind.label} row {line_number} run_uuid does not match '
                    'the aggregate run_uuid / file_uuid'
                )
            if row.model_id != log.model_info.id:
                raise ValueError(
                    f'{kind.label} row {line_number} model_id does not match '
                    'the aggregate'
                )

    if detailed.total_rows is not None and line_count != detailed.total_rows:
        raise ValueError(
            f'staged {kind.label} row count is {line_count}, expected '
            f'{detailed.total_rows}'
        )

    staged_checksum = staged_digest.hexdigest()
    if staged_checksum != detailed.checksum:
        raise ValueError(
            f'staged {kind.label} checksum does not match '
            f'{kind.field}.checksum'
        )

    physical_repo_path = flat_object_path(
        file_uuid, suffix=kind.suffix, compression=compression
    )
    physical_name = Path(physical_repo_path).name
    if compression == eee_io.COMPRESSION_NONE:
        published_source = source_path
        published_checksum = staged_checksum
    else:
        assert compress_scratch is not None
        compressed_path = (
            compress_scratch / f'{uuid.uuid4().hex}_{physical_name}'
        )
        with (
            source_path.open('rb') as src,
            eee_io.open_eee_binary(compressed_path, 'wb') as dst,
        ):
            shutil.copyfileobj(src, dst, length=_COPY_CHUNK_BYTES)
        with compressed_path.open('rb') as compressed_handle:
            published_checksum = hashlib.file_digest(
                compressed_handle, 'sha256'
            ).hexdigest()
        published_source = compressed_path

    detailed.file_path = physical_repo_path
    detailed.checksum = published_checksum

    return _PreparedArtifact(
        path=repo_root / physical_repo_path,
        source_path=published_source,
    )


def publish_evaluation_logs(
    logs: Iterable[EvaluationLog],
    base_output_dir: str | Path,
    file_uuids: Iterable[str],
    *,
    staged_output_dir: str | Path | None = None,
    collection_override: str | None = None,
    flat_root: str | Path | None = None,
    aggregate_compression: eee_io.Compression = eee_io.COMPRESSION_NONE,
    samples_compression: eee_io.Compression = eee_io.DEFAULT_COMPANION_COMPRESSION,
    traces_compression: eee_io.Compression = eee_io.DEFAULT_COMPANION_COMPRESSION,
) -> list[Path]:
    """Validate and atomically publish a converter batch.

    All aggregate, instance-level and trace artifacts are prepared and
    preflighted before any destination file is created. Any publication failure removes
    only files successfully created by this call.

    ``base_output_dir`` is the **``data``** directory, not a collection
    directory: the collection comes from ``collection_override`` or from
    ``evaluation_results[0].source_data.dataset_name``, and the final path is
    ``base_output_dir/<collection>/<developer>/<model>/<uuid>.json``.
    Companion files (``_items.jsonl*`` and ``_traces.jsonl*``) are published
    under ``<repo_root>/flat/objects/<u[:2]>/<u[2:4]>/`` where ``repo_root``
    is ``flat_root`` if provided, else ``base_output_dir.parent`` when
    ``base_output_dir.name == 'data'`` and ``base_output_dir`` otherwise.

    Converter adapters always stage ordinary UTF-8 JSON/JSONL. Compression is
    a publication concern: this function compresses companions with Zstandard
    by default, updates the aggregate's companion paths/checksums to describe
    those stored bytes, then preflights and writes the whole batch atomically.

    Raises:
        ValueError: If *base_output_dir* is a child of a ``data`` directory,
            which would publish one level too deep whatever it is named.
    """
    aggregate_compression = eee_io.normalize_compression(
        aggregate_compression
    )
    samples_compression = eee_io.normalize_compression(samples_compression)
    traces_compression = eee_io.normalize_compression(
        traces_compression
    )

    logs = list(logs)
    file_uuids = [require_uuid4(value) for value in file_uuids]
    if len(logs) != len(file_uuids):
        raise ValueError(
            'converter log count must match the generated UUID count'
        )

    base_output_dir = Path(base_output_dir)
    repo_root = (
        Path(flat_root)
        if flat_root is not None
        else (
            base_output_dir.parent
            if base_output_dir.name == 'data'
            else base_output_dir
        )
    )
    staged_root = (
        Path(staged_output_dir) if staged_output_dir is not None else None
    )
    prepared: list[_PreparedArtifact] = []
    aggregate_paths: list[Path] = []
    planned_keys: set[eee_io.ResultKey] = set()
    route_owners: dict[Path, tuple[str, str]] = {}

    has_any_samples = any(
        log.detailed_evaluation_results is not None for log in logs
    )
    has_any_traces = any(log.detailed_traces is not None for log in logs)
    needs_compress_scratch = (
        has_any_samples and samples_compression != eee_io.COMPRESSION_NONE
    ) or (has_any_traces and traces_compression != eee_io.COMPRESSION_NONE)
    scratch_ctx = (
        tempfile.TemporaryDirectory()
        if needs_compress_scratch
        else contextlib.nullcontext(None)
    )
    with scratch_ctx as compress_scratch_str:
        compress_scratch = (
            Path(compress_scratch_str)
            if compress_scratch_str is not None
            else None
        )
        for raw_log, file_uuid in zip(logs, file_uuids):
            log = EvaluationLog.model_validate(raw_log.model_dump())
            output_dir = _output_dir(base_output_dir, log, collection_override)
            _reject_base_below_data(base_output_dir, output_dir)
            source_data = log.evaluation_results[0].source_data
            route_owner = (
                collection_override or source_data.dataset_name,
                log.model_info.id,
            )
            existing_owner = route_owners.get(output_dir)
            if existing_owner is not None and existing_owner != route_owner:
                raise ValueError(
                    'distinct collection/model identities resolve to the same '
                    f'datastore directory {output_dir}: {existing_owner!r} and '
                    f'{route_owner!r}'
                )
            route_owners[output_dir] = route_owner

            companions = [
                companion
                for companion in (
                    _prepare_companion_artifact(
                        kind,
                        log,
                        file_uuid,
                        repo_root,
                        staged_root,
                        compression,
                        compress_scratch,
                    )
                    for kind, compression in (
                        (_SAMPLES, samples_compression),
                        (_TRACES, traces_compression),
                    )
                )
                if companion is not None
            ]
            aggregate_base = output_dir / f'{file_uuid}.json'
            aggregate_path = eee_io.add_compression_suffix(
                aggregate_base, aggregate_compression
            )
            aggregate_bytes = (
                json.dumps(
                    log.model_dump(mode='json', exclude_none=True),
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + '\n'
            ).encode('utf-8')
            aggregate = _PreparedArtifact(
                path=aggregate_path,
                content=eee_io.compress_bytes(
                    aggregate_bytes, aggregate_compression
                ),
            )

            artifacts = [*companions, aggregate]
            for artifact in artifacts:
                key = eee_io.logical_result_key(artifact.path)
                if key is None:
                    raise AssertionError(
                        f'not an EEE result path: {artifact.path}'
                    )
                if key in planned_keys:
                    raise FileExistsError(
                        'batch would create multiple physical variants of one '
                        f'logical EEE result: {artifact.path}'
                    )
                _reject_existing_variant(artifact.path)
                planned_keys.add(key)
                prepared.append(artifact)
            aggregate_paths.append(aggregate_path)

        created: list[Path] = []
        created_dirs: list[Path] = []
        try:
            for artifact in prepared:
                created_dirs.extend(
                    _create_parent_directories(artifact.path.parent)
                )
                with artifact.path.open('xb') as handle:
                    created.append(artifact.path)
                    if artifact.source_path is not None:
                        with artifact.source_path.open('rb') as src:
                            shutil.copyfileobj(
                                src, handle, length=_COPY_CHUNK_BYTES
                            )
                    elif artifact.content is not None:
                        handle.write(artifact.content)
        except Exception:
            for path in reversed(created):
                path.unlink(missing_ok=True)
            _remove_empty_directories(created_dirs)
            raise

    return aggregate_paths

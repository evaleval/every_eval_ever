"""Resolve and stream Every Eval Ever records across the three HF datastores.

Every Eval Ever splits its Hugging Face datastore into three repositories:

- ``evaleval/EEE_datastore`` — aggregate scores and the master ``flat/`` index
- ``evaleval/EEE_datastore_items`` — per-item evaluation JSONL (``gated: auto``)
- ``evaleval/EEE_datastore_traces`` — per-rollout ATIF traces (``gated: auto``)

Consumers resolve a run from ``EEE_datastore``'s ``flat/latest_manifest.json``
and ``entries.jsonl`` (or ``flat/indexes/by_collection/<collection>.jsonl``),
then fetch item and trace files from the companion repository recorded on each
row (falling back to ``EEE_datastore`` for pre-move legacy rows).

Null-safe DuckDB / SQL join between items and traces (matching
``trace.schema.json`` and ``validation_core.py``)::

    SELECT ...
    FROM items i
    LEFT JOIN traces t
      ON i.run_uuid = t.run_uuid
     AND i.sample_id = t.sample_id
     AND (t.evaluation_name IS NULL OR i.evaluation_name = t.evaluation_name)
     AND (i.rollout_id IS NULL OR i.rollout_id = t.rollout_id)
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, GatedRepoError

from every_eval_ever import io as eee_io

DEFAULT_DATASTORE_REPO = 'evaleval/EEE_datastore'
DEFAULT_ITEMS_REPO = 'evaleval/EEE_datastore_items'
DEFAULT_TRACES_REPO = 'evaleval/EEE_datastore_traces'
LATEST_MANIFEST_PATH = 'flat/latest_manifest.json'
COLLECTION_INDEX_PREFIX = 'flat/indexes/by_collection'


class DatastoreAccessError(RuntimeError):
    """Raised when a gated companion datastore cannot be accessed."""


@dataclass(frozen=True)
class CompanionRef:
    """Physical location and verified integrity metadata for one companion."""

    repo_id: str
    path: str
    sha256: str
    size_bytes: int
    compression: str | None = None
    total_rows: int | None = None


@dataclass(frozen=True)
class RunArtifacts:
    """Resolved locations for one run's aggregate, item, and trace files."""

    run_uuid: str
    object_uuid: str
    benchmark: str
    aggregate_repo: str
    aggregate_path: str
    aggregate_sha256: str
    legacy_path: str
    eval_schema_version: str
    items: CompanionRef | None = None
    traces: CompanionRef | None = None

    @classmethod
    def from_index_row(
        cls,
        row: dict[str, Any],
        *,
        datastore_repo: str = DEFAULT_DATASTORE_REPO,
    ) -> 'RunArtifacts':
        object_uuid = str(row['object_uuid'])
        run_uuid = str(row.get('run_uuid') or object_uuid)

        items: CompanionRef | None = None
        if row.get('instance_level_available'):
            items = CompanionRef(
                repo_id=str(row.get('instance_level_repo') or datastore_repo),
                path=str(row['instance_level_path']),
                sha256=str(row['instance_sha']),
                size_bytes=int(row['instance_level_size_bytes']),
                compression=row.get('instance_level_compression'),
                total_rows=row.get('instance_level_total_rows'),
            )

        traces: CompanionRef | None = None
        if row.get('traces_available'):
            traces = CompanionRef(
                repo_id=str(row.get('traces_repo') or DEFAULT_TRACES_REPO),
                path=str(row['traces_path']),
                sha256=str(row['traces_sha']),
                size_bytes=int(row['traces_size_bytes']),
                compression=row.get('traces_compression'),
                total_rows=row.get('traces_total_rows'),
            )

        return cls(
            run_uuid=run_uuid,
            object_uuid=object_uuid,
            benchmark=str(row['benchmark']),
            aggregate_repo=datastore_repo,
            aggregate_path=str(row['object_path']),
            aggregate_sha256=str(row['sha256']),
            legacy_path=str(row['legacy_path']),
            eval_schema_version=str(row['eval_schema_version']),
            items=items,
            traces=traces,
        )


def _download_dataset_file(
    repo_id: str,
    path_in_repo: str,
    *,
    revision: str = 'main',
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    try:
        local = hf_hub_download(
            repo_id=repo_id,
            filename=path_in_repo,
            repo_type='dataset',
            revision=revision,
            token=token,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
    except GatedRepoError as exc:
        gate_url = f'https://huggingface.co/datasets/{repo_id}'
        raise DatastoreAccessError(
            f'Access to gated dataset {repo_id!r} was denied. '
            f'Accept the terms at {gate_url} and supply an HF_TOKEN '
            f'(or pass token=...) before downloading {path_in_repo}.'
        ) from exc
    return Path(local)


def read_latest_manifest(
    *,
    datastore_repo: str = DEFAULT_DATASTORE_REPO,
    revision: str = 'main',
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Download and parse ``flat/latest_manifest.json``."""
    local = _download_dataset_file(
        datastore_repo,
        LATEST_MANIFEST_PATH,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
    )
    return json.loads(local.read_text(encoding='utf-8'))


def iter_collection_entries(
    collection: str,
    *,
    datastore_repo: str = DEFAULT_DATASTORE_REPO,
    revision: str = 'main',
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> Iterator[RunArtifacts]:
    """Yield every :class:`RunArtifacts` row in one collection's flat index."""
    index_path = f'{COLLECTION_INDEX_PREFIX}/{collection}.jsonl'
    local = _download_dataset_file(
        datastore_repo,
        index_path,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
    )
    with local.open('r', encoding='utf-8') as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            yield RunArtifacts.from_index_row(
                json.loads(line), datastore_repo=datastore_repo
            )


def resolve_run(
    run_or_object_uuid: str,
    *,
    collection: str | None = None,
    datastore_repo: str = DEFAULT_DATASTORE_REPO,
    revision: str = 'main',
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> RunArtifacts:
    """Resolve one run by ``run_uuid`` or ``object_uuid`` from the flat index.

    Passing ``collection`` reads only ``flat/indexes/by_collection/<collection>.jsonl``
    instead of the full ``entries.jsonl``.
    """
    target = run_or_object_uuid.strip().lower()
    if collection is not None:
        for entry in iter_collection_entries(
            collection,
            datastore_repo=datastore_repo,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
        ):
            if (
                entry.run_uuid.lower() == target
                or entry.object_uuid.lower() == target
            ):
                return entry
        raise KeyError(
            f'run {run_or_object_uuid!r} not found in collection {collection!r}'
        )

    manifest = read_latest_manifest(
        datastore_repo=datastore_repo,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
    )
    entries_path = str(manifest['entries_path'])
    local = _download_dataset_file(
        datastore_repo,
        entries_path,
        revision=revision,
        token=token,
        cache_dir=cache_dir,
    )
    with local.open('r', encoding='utf-8') as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if (
                str(row.get('run_uuid') or '').lower() == target
                or str(row.get('object_uuid') or '').lower() == target
            ):
                return RunArtifacts.from_index_row(
                    row, datastore_repo=datastore_repo
                )
    raise KeyError(
        f'run {run_or_object_uuid!r} not found in {datastore_repo}@{revision}'
    )


def _iter_companion_rows(
    ref: CompanionRef | None,
    *,
    revision: str = 'main',
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    if ref is None:
        return
    try:
        local = _download_dataset_file(
            ref.repo_id,
            ref.path,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
        )
    except EntryNotFoundError as exc:
        raise FileNotFoundError(
            f'{ref.path} not found in {ref.repo_id}@{revision}'
        ) from exc
    for raw_line in eee_io.iter_eee_text_lines(local):
        line = raw_line.strip()
        if not line:
            continue
        yield json.loads(line)


def iter_items(
    run: RunArtifacts,
    *,
    revision: str = 'main',
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream decompressed item-level JSON objects for a resolved run."""
    return _iter_companion_rows(
        run.items, revision=revision, token=token, cache_dir=cache_dir
    )


def iter_traces(
    run: RunArtifacts,
    *,
    revision: str = 'main',
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream decompressed trace JSON objects for a resolved run."""
    return _iter_companion_rows(
        run.traces, revision=revision, token=token, cache_dir=cache_dir
    )

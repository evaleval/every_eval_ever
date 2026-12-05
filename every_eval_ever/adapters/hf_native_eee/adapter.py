"""Mirror EEE records that publishers host on the Hugging Face Hub themselves.

Some organizations publish Every Eval Ever records in their own model or
dataset repositories instead of opening a pull request to the datastore. This
adapter copies those records into the datastore layout: for every source in
``sources.json`` it resolves the repository's current commit, downloads the
matching aggregates and their ``_samples.jsonl`` / ``_traces.jsonl``
companions at that commit, stages them at
``data/<collection>/<developer>/<model>/<uuid>.json``, upgrades them with
``every_eval_ever.tools.migrate_v040``, validates them with the datastore's
semantic checks and publishes them with ``publish_evaluation_logs``.

What changes in a mirrored record, and nothing else:

- the file name, when the publisher's is not a UUID4 (see
  :func:`mirror_file_uuid`); a UUID4 name is kept;
- what ``migrate_v040`` changes when upgrading an older schema version;
- identity join keys the eval-card-registry resolves to a different canonical
  id (``model_info.id``, ``model_info.developer``, ``evaluation_name``,
  ``metric_config.metric_id``, ``eval_library.name``), with the publisher's
  spelling kept beside it under ``publisher_*`` and the resolution under
  ``*_registry_*`` in the neighbouring ``additional_details``; samples and
  traces rows follow the same renames, and the declared companion checksum is
  recomputed when they do;
- ``detailed_evaluation_results.file_path`` / ``detailed_traces.file_path``,
  which name the companion's datastore path;
- ``source_metadata.additional_details`` gains ``mirror_*`` keys naming the
  repository, commit and path the record was copied from;
- for a model repository's own record, ``model_info.additional_details``
  gains ``base_model`` from the repository's model card unless already set.

Scores, metadata and every other publisher value are copied as published.
Registry resolutions are read from the pinned ``registry_snapshot.json``
(refresh with ``--refresh-registry-snapshot``), so a run does not depend on
the registry being reachable.

Usage:

    uv run python -m every_eval_ever.adapters.hf_native_eee.adapter \\
        --output-dir /tmp/hf-native-eee/data
    uv run python -m every_eval_ever.adapters.hf_native_eee.adapter \\
        --output-dir /tmp/hf-native-eee/data --source RedHatAI/Kimi-K2.6-NVFP4
    uv run python -m every_eval_ever.adapters.hf_native_eee.adapter \\
        --discover-author RedHatAI --discover-collection redhat-ai
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import tempfile
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, NamedTuple, Protocol, Sequence

from every_eval_ever import io as eee_io
from every_eval_ever.converters.common.publication import (
    publish_evaluation_logs,
)
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers import raw_capture
from every_eval_ever.helpers.eval_card_registry import (
    REGISTRY_BASE_URL,
    Registry,
)
from every_eval_ever.helpers.io import (
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    datastore_output_dir,
    datastore_repo_file_path,
    default_failure_report_path,
    require_uuid4,
    save_failure_report,
)
from every_eval_ever.tools.migrate_v040 import migrate_result
from every_eval_ever.validator.json_utils import (
    StrictJSONError,
    strict_json_loads,
)
from every_eval_ever.validator.validation_core import (
    format_error,
    validate_file,
)

ADAPTER_NAME = 'hf_native_eee'
SOURCES_PATH = Path(__file__).with_name('sources.json')
REGISTRY_SNAPSHOT_PATH = Path(__file__).with_name('registry_snapshot.json')
HUB_URL = 'https://huggingface.co'
REPO_TYPES = ('model', 'dataset')
#: Fixed namespace of :func:`mirror_file_uuid`. Changing it renames every
#: mirrored record whose publisher did not name it by UUID4.
MIRROR_NAMESPACE = uuid.UUID('0b1c5e4e-6f2d-4c39-9a51-7d0f3b8e2a61')
#: Registry strategies accepted for a pinned resolution; fuzzy matches are not.
ACCEPTED_STRATEGIES = frozenset({'exact', 'normalized'})
ENTITY_KINDS = ('model', 'org', 'benchmark', 'metric', 'harness')
_REGISTRY_TIMEOUT = 120
_UUID4_NAME = re.compile(
    r'[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}'
)
_HYGIENE = re.compile(r'(^|/)\.ipynb_checkpoints/|-checkpoint\.json$')
_COMPANIONS = (
    ('detailed_evaluation_results', eee_io.SAMPLES_SUFFIX, 'samples'),
    ('detailed_traces', eee_io.TRACES_SUFFIX, 'traces'),
)


class MirrorError(ValueError):
    """Raised when one source record cannot be mirrored."""


# -- sources ------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """One Hub repository whose EEE files are mirrored.

    ``collections`` is the closed set of datastore collections the source may
    write. With ``collection_from_path_under`` the collection is the first
    path component below that prefix and must be one of ``collections``;
    without it ``collections`` holds exactly one collection.
    """

    repo_type: str
    repo_id: str
    paths: tuple[str, ...]
    collections: tuple[str, ...]
    collection_from_path_under: str | None = None
    publisher: str = ''
    publisher_url: str | None = None
    enabled: bool = True
    disabled_reason: str | None = None
    notes: str = ''

    def __post_init__(self) -> None:
        if self.repo_type not in REPO_TYPES:
            raise ValueError(
                f'{self.repo_id}: repo_type must be one of {REPO_TYPES}, got '
                f'{self.repo_type!r}'
            )
        if not self.paths or not self.collections:
            raise ValueError(f'{self.repo_id}: paths and collections required')
        if (
            self.collection_from_path_under is None
            and len(self.collections) != 1
        ):
            raise ValueError(
                f'{self.repo_id}: several collections need '
                'collection_from_path_under'
            )
        if self.enabled == (self.disabled_reason is not None):
            raise ValueError(
                f'{self.repo_id}: set disabled_reason if and only if the '
                'source is disabled'
            )

    @property
    def key(self) -> str:
        return f'{self.repo_type}:{self.repo_id}'

    @property
    def url(self) -> str:
        prefix = '' if self.repo_type == 'model' else f'{self.repo_type}s/'
        return f'{HUB_URL}/{prefix}{self.repo_id}'

    def collection_for(self, path: str) -> str:
        """Return the datastore collection of a repository file."""
        if self.collection_from_path_under is None:
            return self.collections[0]
        prefix = self.collection_from_path_under
        if not path.startswith(prefix) or '/' not in path[len(prefix) :]:
            raise MirrorError(
                f'{path} is not inside a collection directory under {prefix}'
            )
        collection = path[len(prefix) :].split('/', 1)[0]
        if collection not in self.collections:
            raise MirrorError(
                f'collection {collection!r} is not declared for '
                f'{self.repo_id} in sources.json'
            )
        return collection


def load_sources(path: Path = SOURCES_PATH) -> list[Source]:
    """Read the shipped source list."""
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    sources = []
    for entry in document['sources']:
        publisher = entry.get('publisher') or {}
        sources.append(
            Source(
                repo_type=entry['repo_type'],
                repo_id=entry['repo_id'],
                paths=tuple(entry['paths']),
                collections=tuple(entry['collections']),
                collection_from_path_under=entry.get(
                    'collection_from_path_under'
                ),
                publisher=publisher.get('name', ''),
                publisher_url=publisher.get('url'),
                enabled=entry.get('enabled', True),
                disabled_reason=entry.get('disabled_reason'),
                notes=entry.get('notes', ''),
            )
        )
    keys = [source.key for source in sources]
    if len(set(keys)) != len(keys):
        raise ValueError('sources.json lists a repository twice')
    return sources


def all_collections(sources: Iterable[Source]) -> tuple[str, ...]:
    """Every collection the sources may write, sorted."""
    return tuple(
        sorted({collection for s in sources for collection in s.collections})
    )


def select_sources(
    sources: Sequence[Source], repo_ids: Sequence[str] | None
) -> list[Source]:
    """Enabled sources, or exactly the named ones (disabled included)."""
    if not repo_ids:
        return [source for source in sources if source.enabled]
    by_id = {source.repo_id: source for source in sources}
    unknown = sorted(set(repo_ids) - set(by_id))
    if unknown:
        raise SystemExit(f'not in sources.json: {", ".join(unknown)}')
    return [by_id[repo_id] for repo_id in dict.fromkeys(repo_ids)]


def _glob_regex(pattern: str) -> re.Pattern[str]:
    parts = []
    index = 0
    while index < len(pattern):
        if pattern.startswith('**', index):
            parts.append('.*')
            index += 2
        elif pattern[index] == '*':
            parts.append('[^/]*')
            index += 1
        elif pattern[index] == '?':
            parts.append('[^/]')
            index += 1
        else:
            parts.append(re.escape(pattern[index]))
            index += 1
    return re.compile(''.join(parts))


def path_matches(path: str, patterns: Iterable[str]) -> bool:
    """Glob match where ``*`` stays inside one directory and ``**`` does not."""
    return any(_glob_regex(pattern).fullmatch(path) for pattern in patterns)


def mirror_file_uuid(repo_type: str, repo_id: str, path: str) -> str:
    """Return the datastore UUID of a mirrored aggregate.

    A file the publisher already named ``<uuid4>.json`` keeps that UUID.
    Otherwise the UUID is a UUID5 of ``<repo_type>:<repo_id>:<path>`` under
    :data:`MIRROR_NAMESPACE` with its version and variant bits set to those of
    a UUID4, which is the form the datastore accepts. It does not depend on
    the revision, so a re-published file keeps its datastore name.
    """
    stem = PurePosixPath(path).name.removesuffix('.json')
    if _UUID4_NAME.fullmatch(stem):
        return stem
    digest = uuid.uuid5(MIRROR_NAMESPACE, f'{repo_type}:{repo_id}:{path}')
    return require_uuid4(str(uuid.UUID(bytes=digest.bytes, version=4)))


# -- the Hub ------------------------------------------------------------------


class RepoState(NamedTuple):
    """A repository at one commit."""

    sha: str
    card_data: dict[str, Any]


class HubClient(Protocol):
    def resolve(self, source: Source) -> RepoState: ...

    def list_files(self, source: Source, sha: str) -> list[str]: ...

    def download(self, source: Source, path: str, sha: str) -> Path: ...


class LiveHub:
    """The Hugging Face Hub, through ``huggingface_hub`` (ambient login)."""

    def __init__(self, token: str | None = None) -> None:
        from huggingface_hub import HfApi

        self.api = HfApi(token=token)
        self.token = token

    def resolve(self, source: Source) -> RepoState:
        info = self.api.repo_info(source.repo_id, repo_type=source.repo_type)
        if not info.sha:
            raise MirrorError(f'the Hub returned no commit for {source.key}')
        card = info.card_data.to_dict() if info.card_data else {}
        return RepoState(info.sha, card)

    def list_files(self, source: Source, sha: str) -> list[str]:
        return list(
            self.api.list_repo_files(
                source.repo_id, repo_type=source.repo_type, revision=sha
            )
        )

    def download(self, source: Source, path: str, sha: str) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                source.repo_id,
                path,
                repo_type=source.repo_type,
                revision=sha,
                token=self.token,
            )
        )


# -- registry -----------------------------------------------------------------


class Resolved(NamedTuple):
    canonical_id: str
    strategy: str
    review_status: str | None


@dataclass
class IdentityResolver:
    """Canonical ids from the shared org snapshot and the pinned map.

    Organizations resolve through :class:`Registry` (the vendored registry
    snapshot) first, then through the pinned map; the other kinds through the
    pinned map only. A pinned entry counts when its strategy is in
    :data:`ACCEPTED_STRATEGIES` and it created nothing. ``tally`` records each
    raw value asked about per kind, resolved or not.
    """

    pinned: dict[str, Any] | None
    registry: Registry | None = None
    tally: dict[str, dict[str, set[str]]] = field(
        default_factory=lambda: {
            kind: {'resolved': set(), 'unresolved': set()}
            for kind in ENTITY_KINDS
        }
    )

    @property
    def enabled(self) -> bool:
        return self.pinned is not None

    def resolve(self, kind: str, raw: Any) -> Resolved | None:
        if not isinstance(raw, str) or not raw.strip() or not self.enabled:
            return None
        found = None
        if kind == 'org' and self.registry is not None:
            org = self.registry.org(raw)
            if org.resolved:
                found = Resolved(
                    org.canonical_id, org.strategy, org.review_status
                )
        if found is None:
            entry = (self.pinned or {}).get(kind, {}).get(raw)
            if (
                isinstance(entry, dict)
                and entry.get('canonical_id')
                and not entry.get('created_new')
                and entry.get('strategy') in ACCEPTED_STRATEGIES
                and (kind != 'model' or '/' in entry['canonical_id'])
            ):
                found = Resolved(
                    entry['canonical_id'],
                    entry['strategy'],
                    entry.get('review_status'),
                )
        self.tally[kind]['resolved' if found else 'unresolved'].add(raw)
        return found

    def summary(self) -> dict[str, dict[str, Any]]:
        return {
            kind: {
                'resolved': len(values['resolved']),
                'unresolved': sorted(values['unresolved']),
            }
            for kind, values in self.tally.items()
        }


def load_pinned(path: Path = REGISTRY_SNAPSHOT_PATH) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def _put_detail(
    container: dict[str, Any], key: str, value: str | None, where: str
) -> None:
    """Set ``container['additional_details'][key]`` without overwriting."""
    if value is None:
        return
    details = container.get('additional_details')
    if details is None:
        details = container['additional_details'] = {}
    if not isinstance(details, dict):
        raise MirrorError(f'{where}.additional_details is not an object')
    if key in details and details[key] != value:
        raise MirrorError(
            f'{where}.additional_details[{key!r}] already holds a different '
            'value'
        )
    details[key] = value


def _provenance(
    container: dict[str, Any],
    prefix: str,
    raw: Any,
    found: Resolved | None,
    resolver: IdentityResolver,
    where: str,
) -> None:
    if not isinstance(raw, str) or not raw:
        return
    if found is None:
        strategy = 'no_canonical' if resolver.enabled else 'registry_disabled'
        _put_detail(container, f'{prefix}_registry_strategy', strategy, where)
        return
    _put_detail(container, f'{prefix}_registry_id', found.canonical_id, where)
    _put_detail(container, f'{prefix}_registry_strategy', found.strategy, where)
    _put_detail(
        container,
        f'{prefix}_registry_review_status',
        found.review_status,
        where,
    )


def normalize_identity(
    record: dict[str, Any], resolver: IdentityResolver
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    """Return the record with registry-canonical join keys.

    Also returns the model id and evaluation name renames, for the companion
    rows. Evaluation names are left as published when two of them would
    resolve to one canonical id, since rows keyed by name would then collide.
    """
    record = copy.deepcopy(record)
    model_map: dict[str, str] = {}
    name_map: dict[str, str] = {}

    model_info = record.get('model_info')
    if isinstance(model_info, dict):
        raw_id = model_info.get('id')
        found = resolver.resolve('model', raw_id)
        if found and found.canonical_id != raw_id:
            model_info['id'] = found.canonical_id
            model_map[raw_id] = found.canonical_id
            _put_detail(model_info, 'publisher_model_id', raw_id, 'model_info')
        _provenance(model_info, 'model', raw_id, found, resolver, 'model_info')
        raw_developer = model_info.get('developer')
        found = resolver.resolve('org', raw_developer)
        if found and found.canonical_id != raw_developer:
            model_info['developer'] = found.canonical_id
            _put_detail(
                model_info, 'publisher_developer', raw_developer, 'model_info'
            )
        _provenance(
            model_info,
            'developer',
            raw_developer,
            found,
            resolver,
            'model_info',
        )

    library = record.get('eval_library')
    if isinstance(library, dict):
        raw_name = library.get('name')
        found = resolver.resolve('harness', raw_name)
        if found and found.canonical_id != raw_name:
            library['name'] = found.canonical_id
            _put_detail(
                library,
                'publisher_eval_library_name',
                raw_name,
                'eval_library',
            )
        _provenance(
            library, 'harness', raw_name, found, resolver, 'eval_library'
        )

    results = record.get('evaluation_results')
    results = results if isinstance(results, list) else []
    names = {
        result.get('evaluation_name')
        for result in results
        if isinstance(result, dict)
        and isinstance(result.get('evaluation_name'), str)
    }
    benchmarks = {name: resolver.resolve('benchmark', name) for name in names}
    renamed = {
        name: (found.canonical_id if found else name)
        for name, found in benchmarks.items()
    }
    if len(set(renamed.values())) == len(renamed):
        name_map = {old: new for old, new in renamed.items() if old != new}
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            continue
        where = f'evaluation_results[{index}].metric_config'
        metric_config = result.get('metric_config')
        if not isinstance(metric_config, dict):
            continue
        name = result.get('evaluation_name')
        if name in name_map:
            result['evaluation_name'] = name_map[name]
            _put_detail(metric_config, 'publisher_evaluation_name', name, where)
        _provenance(
            metric_config,
            'benchmark',
            name,
            benchmarks.get(name),
            resolver,
            where,
        )
        raw_metric = metric_config.get('metric_id')
        found = resolver.resolve('metric', raw_metric)
        if found and found.canonical_id != raw_metric:
            metric_config['metric_id'] = found.canonical_id
            _put_detail(metric_config, 'publisher_metric_id', raw_metric, where)
        _provenance(metric_config, 'metric', raw_metric, found, resolver, where)
    return record, model_map, name_map


def identity_queries(record: dict[str, Any]) -> set[tuple[str, str]]:
    """The ``(entity_type, raw value)`` pairs a record asks the registry."""
    queries: set[tuple[str, str]] = set()

    def add(kind: str, value: Any) -> None:
        if isinstance(value, str) and value.strip():
            queries.add((kind, value))

    model_info = record.get('model_info')
    if isinstance(model_info, dict):
        add('model', model_info.get('id'))
        add('org', model_info.get('developer'))
    library = record.get('eval_library')
    if isinstance(library, dict):
        add('harness', library.get('name'))
    for result in record.get('evaluation_results') or []:
        if isinstance(result, dict):
            add('benchmark', result.get('evaluation_name'))
            metric_config = result.get('metric_config')
            if isinstance(metric_config, dict):
                add('metric', metric_config.get('metric_id'))
    return queries


def resolve_live(
    queries: Iterable[tuple[str, str]], base_url: str = REGISTRY_BASE_URL
) -> dict[str, Any]:
    """Resolve queries in the registry's side-effect-free ``exact`` mode.

    Returns the pinned-map document: per kind, raw value to its resolution,
    or ``None`` where the registry has no canonical id.
    """
    import requests

    ordered = sorted(set(queries))
    response = requests.post(
        f'{base_url.rstrip("/")}/api/v1/resolve/batch',
        json=[
            {'raw_value': value, 'entity_type': kind, 'mode': 'exact'}
            for kind, value in ordered
        ],
        timeout=_REGISTRY_TIMEOUT,
    )
    response.raise_for_status()
    document: dict[str, Any] = {kind: {} for kind in ENTITY_KINDS}
    resolved = 0
    for (kind, value), answer in zip(ordered, response.json(), strict=True):
        if answer.get('canonical_id') and not answer.get('created_new'):
            resolved += 1
            document[kind][value] = {
                key: answer.get(key)
                for key in (
                    'canonical_id',
                    'strategy',
                    'confidence',
                    'review_status',
                )
            }
        else:
            document[kind][value] = None
    document['_meta'] = {
        'endpoint': f'{base_url.rstrip("/")}/api/v1/resolve/batch',
        'mode': 'exact',
        'refreshed': time.strftime('%Y-%m-%d', time.gmtime()),
        'n_queried': len(ordered),
        'n_resolved': resolved,
    }
    return {key: document[key] for key in ('_meta', *ENTITY_KINDS)}


# -- mirroring ----------------------------------------------------------------


@dataclass(frozen=True)
class ResultFiles:
    """One aggregate in a source repository and its companions."""

    aggregate: str
    samples: str | None = None
    traces: str | None = None


def plan_results(
    source: Source, files: Iterable[str]
) -> tuple[list[ResultFiles], list[str], list[str]]:
    """Group a repository's matching files into results.

    Returns the results, the companion files that have no aggregate beside
    them, and the matching files that are neither (hygiene files included).
    """
    available = set(files)
    matched = sorted(f for f in available if path_matches(f, source.paths))
    results: list[ResultFiles] = []
    paired: set[str] = set()
    others: list[str] = []
    for path in matched:
        if _HYGIENE.search(path):
            others.append(path)
            continue
        if eee_io.is_eee_result(path) in ('samples', 'traces'):
            continue
        if not path.endswith('.json'):
            others.append(path)
            continue
        stem = path.removesuffix('.json')
        companions = {}
        for _field, suffix, kind in _COMPANIONS:
            candidate = f'{stem}{suffix}'
            if candidate in available:
                companions[kind] = candidate
                paired.add(candidate)
        results.append(ResultFiles(path, **companions))
    orphans = [
        path
        for path in matched
        if eee_io.is_eee_result(path) in ('samples', 'traces')
        and path not in paired
        and not _HYGIENE.search(path)
    ]
    return results, orphans, others


def _rewrite_rows(
    content: bytes, model_map: dict[str, str], name_map: dict[str, str]
) -> bytes:
    """Apply the identity renames to companion rows; unchanged bytes if none."""
    if not model_map and not name_map:
        return content
    lines = []
    changed = False
    for number, line in enumerate(content.decode('utf-8').splitlines(), 1):
        if not line.strip():
            lines.append(line)
            continue
        try:
            row = strict_json_loads(line)
        except (json.JSONDecodeError, StrictJSONError) as exc:
            raise MirrorError(f'companion line {number}: {exc}') from exc
        if not isinstance(row, dict):
            raise MirrorError(f'companion line {number} is not an object')
        for key, renames in (
            ('model_id', model_map),
            ('evaluation_name', name_map),
        ):
            value = row.get(key)
            if isinstance(value, str) and value in renames:
                row[key] = renames[value]
                changed = True
        lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False))
    if not changed:
        return content
    return ('\n'.join(lines) + '\n').encode('utf-8')


def _base_model(card_data: dict[str, Any]) -> str | None:
    value = card_data.get('base_model')
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, list) and value:
        values = [v for v in value if isinstance(v, str) and v.strip()]
        if len(values) == 1:
            return values[0]
        if values:
            return json.dumps(values)
    return None


def _validate_staged(aggregate_path: Path, stage_data: Path) -> None:
    """Run the datastore validator, semantic checks included, on one result."""
    root = stage_data.parent
    folder = aggregate_path.parent
    repo_files = {
        path.relative_to(root).as_posix(): path
        for path in folder.iterdir()
        if path.is_file()
    }
    file_uuid = aggregate_path.name.removesuffix('.json')
    problems: list[str] = []
    for repo_path, path in sorted(repo_files.items()):
        if not path.name.startswith(file_uuid):
            continue
        report = validate_file(
            path,
            repo_path=repo_path,
            available_files=set(repo_files),
            read_repo_file=lambda p: (root / p).read_text(encoding='utf-8'),
            run_semantic_checks=True,
        )
        problems += [
            f'{path.name}: {format_error(error)}' for error in report.errors
        ]
        problems += [
            f'{path.name}: warning: {format_error(warning)}'
            for warning in report.warnings
        ]
    if problems:
        raise MirrorError('; '.join(problems))


def _leaves(value: Any, path: str = '') -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out.update(_leaves(item, f'{path}.{key}' if path else key))
        return out
    if isinstance(value, list):
        out = {}
        for index, item in enumerate(value):
            out.update(_leaves(item, f'{path}[{index}]'))
        return out
    return {} if value is None else {path: value}


def _values_dropped_by_model(
    record: dict[str, Any], log: EvaluationLog
) -> list[str]:
    """Paths of non-null values in *record* that *log* no longer carries.

    ``publish_evaluation_logs`` writes ``log.model_dump()``, so these are the
    values publication would lose; list indexes are folded to ``[]``.
    """
    kept = _leaves(log.model_dump(mode='json', exclude_none=True))
    return sorted(
        {
            re.sub(r'\[\d+\]', '[]', path)
            for path in _leaves(record)
            if path not in kept
        }
    )


@dataclass
class Mirrored:
    log: EvaluationLog
    file_uuid: str
    collection: str
    source_ref: str
    notes: list[str]


def stage_result(
    source: Source,
    state: RepoState,
    files: ResultFiles,
    hub: HubClient,
    stage_data: Path,
    resolver: IdentityResolver,
) -> Mirrored:
    """Stage, migrate and validate one source result; raise ``MirrorError``."""
    source_ref = f'{source.key}@{state.sha}:{files.aggregate}'
    collection = source.collection_for(files.aggregate)
    try:
        record = strict_json_loads(
            hub.download(source, files.aggregate, state.sha).read_bytes()
        )
    except (json.JSONDecodeError, StrictJSONError, UnicodeError) as exc:
        raise MirrorError(f'not valid JSON: {exc}') from exc
    if not isinstance(record, dict):
        raise MirrorError('the file does not hold a JSON object')
    publisher_model_id = (record.get('model_info') or {}).get('id')
    record, model_map, name_map = normalize_identity(record, resolver)
    model_info = record.get('model_info')
    if not isinstance(model_info, dict):
        raise MirrorError('model_info is missing')
    base_model = _base_model(state.card_data)
    if (
        source.repo_type == 'model'
        and isinstance(publisher_model_id, str)
        and publisher_model_id.lower() == source.repo_id.lower()
        and base_model is not None
    ):
        details = model_info.setdefault('additional_details', {})
        if isinstance(details, dict):
            details.setdefault('base_model', base_model)

    file_uuid = mirror_file_uuid(
        source.repo_type, source.repo_id, files.aggregate
    )
    model_id, developer = model_info.get('id'), model_info.get('developer')
    out_dir = datastore_output_dir(stage_data, collection, model_id, developer)
    aggregate_path = out_dir / f'{file_uuid}.json'
    if eee_io.existing_local_variants(aggregate_path):
        raise MirrorError(
            f'another source file was already staged as {file_uuid}'
        )

    metadata = record.get('source_metadata')
    if not isinstance(metadata, dict):
        raise MirrorError('source_metadata is missing')
    provenance = {
        'mirror_adapter': ADAPTER_NAME,
        'mirror_hf_repo_type': source.repo_type,
        'mirror_hf_repo_id': source.repo_id,
        'mirror_hf_revision': state.sha,
        'mirror_hf_path': files.aggregate,
        'mirror_hf_url': f'{source.url}/blob/{state.sha}/{files.aggregate}',
    }
    staged: list[Path] = []
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        for field_name, suffix, kind in _COMPANIONS:
            path = getattr(files, kind)
            if path is None:
                continue
            original = hub.download(source, path, state.sha).read_bytes()
            content = _rewrite_rows(original, model_map, name_map)
            target = out_dir / f'{file_uuid}{suffix}'
            target.write_bytes(content)
            staged.append(target)
            provenance[f'mirror_hf_{kind}_path'] = path
            detail = record.get(field_name)
            if not isinstance(detail, dict):
                continue
            detail['file_path'] = datastore_repo_file_path(
                collection, model_id, developer, target.name
            )
            if content != original:
                provenance[f'mirror_hf_{kind}_sha256'] = hashlib.sha256(
                    original
                ).hexdigest()
                if detail.get('hash_algorithm') == 'sha256':
                    detail['checksum'] = hashlib.sha256(content).hexdigest()
        for key, value in provenance.items():
            _put_detail(metadata, key, value, 'source_metadata')
        aggregate_path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)
            + '\n',
            encoding='utf-8',
        )
        staged.append(aggregate_path)

        report = migrate_result(aggregate_path, write=True)
        if report.status == 'failed':
            raise MirrorError('migration failed: ' + '; '.join(report.failures))
        if report.traces_path is not None:
            staged.append(report.traces_path)
        _validate_staged(aggregate_path, stage_data)
        staged_record = json.loads(aggregate_path.read_bytes())
        log = EvaluationLog.model_validate(staged_record)
        dropped = _values_dropped_by_model(staged_record, log)
        if dropped:
            raise MirrorError(
                'publishing would drop field(s) the schema does not declare '
                f'(EvaluationLog ignores them): {", ".join(dropped)}'
            )
    except Exception:
        for path in staged:
            path.unlink(missing_ok=True)
        raise
    return Mirrored(log, file_uuid, collection, source_ref, report.notes)


def mirror_source(
    source: Source,
    hub: HubClient,
    stage_data: Path,
    resolver: IdentityResolver,
) -> tuple[
    list[Mirrored], list[SourceRecordFailure], list[SourceRecordExclusion], int
]:
    """Stage every result of one source; return them with what was dropped."""
    try:
        state = hub.resolve(source)
        raw_capture.record_pointer(
            kind=f'hf_{source.repo_type}',
            reference=source.repo_id,
            revision=state.sha,
            url=source.url,
            label=ADAPTER_NAME,
            revision_required=True,
        )
        files = hub.list_files(source, state.sha)
    except Exception as exc:  # noqa: BLE001 - one source must not stop the rest
        failure = SourceRecordFailure(
            source_ref=source.key,
            reason=f'repository not readable: {type(exc).__name__}: {exc}',
        )
        return [], [failure], [], 1

    results, orphans, others = plan_results(source, files)
    mirrored: list[Mirrored] = []
    failures = [
        SourceRecordFailure(
            source_ref=f'{source.key}@{state.sha}:{path}',
            reason='companion file has no aggregate beside it',
        )
        for path in orphans
    ]
    exclusions = [
        SourceRecordExclusion(
            source_ref=f'{source.key}@{state.sha}:{path}',
            reason='matches the source paths but is not an EEE aggregate '
            'or companion',
        )
        for path in others
    ]
    if not results and not orphans:
        failures.append(
            SourceRecordFailure(
                source_ref=f'{source.key}@{state.sha}',
                reason=f'no EEE aggregate matches {list(source.paths)}',
            )
        )
    for result in results:
        try:
            mirrored.append(
                stage_result(source, state, result, hub, stage_data, resolver)
            )
        except Exception as exc:  # noqa: BLE001 - accounted for below
            failures.append(
                SourceRecordFailure(
                    source_ref=f'{source.key}@{state.sha}:{result.aggregate}',
                    reason=f'{type(exc).__name__}: {exc}',
                )
            )
    total = len(results) + len(orphans) + (0 if results or orphans else 1)
    return mirrored, failures, exclusions, total


def publish(
    mirrored: Sequence[Mirrored], output_dir: Path, stage_data: Path
) -> tuple[list[Path], list[SourceRecordFailure]]:
    """Publish staged records, one batch per collection.

    A batch the publisher rejects is retried record by record, so one record
    cannot hold back the rest of its collection.
    """
    by_collection: dict[str, list[Mirrored]] = defaultdict(list)
    for item in mirrored:
        by_collection[item.collection].append(item)
    paths: list[Path] = []
    failures: list[SourceRecordFailure] = []
    for collection, items in sorted(by_collection.items()):
        try:
            paths += _publish_batch(items, output_dir, stage_data, collection)
            continue
        except Exception:  # noqa: BLE001 - retried one by one
            pass
        for item in items:
            try:
                paths += _publish_batch(
                    [item], output_dir, stage_data, collection
                )
            except Exception as exc:  # noqa: BLE001 - accounted for
                failures.append(
                    SourceRecordFailure(
                        source_ref=item.source_ref,
                        reason=f'publication: {type(exc).__name__}: {exc}',
                    )
                )
    return paths, failures


def _publish_batch(
    items: Sequence[Mirrored],
    output_dir: Path,
    stage_data: Path,
    collection: str,
) -> list[Path]:
    return publish_evaluation_logs(
        [item.log for item in items],
        output_dir,
        [item.file_uuid for item in items],
        staged_output_dir=stage_data,
        collection_override=collection,
    )


def mirror(
    sources: Sequence[Source],
    output_dir: Path,
    hub: HubClient,
    resolver: IdentityResolver,
) -> tuple[SourceConversionResult[Path], list[Mirrored]]:
    """Mirror *sources* into the datastore ``data`` directory *output_dir*."""
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    staged: list[Mirrored] = []
    total = 0
    with tempfile.TemporaryDirectory(prefix='hf-native-eee-') as scratch:
        stage_data = Path(scratch) / 'data'
        stage_data.mkdir()
        for source in sources:
            items, dropped, excluded, count = mirror_source(
                source, hub, stage_data, resolver
            )
            staged += items
            failures += dropped
            exclusions += excluded
            total += count
        paths, publish_failures = publish(staged, output_dir, stage_data)
    failures += publish_failures
    result = SourceConversionResult(
        source_name=ADAPTER_NAME,
        total_records=total,
        records=paths,
        failures=failures,
        exclusions=exclusions,
    )
    return result, staged


# -- discovery and source version ---------------------------------------------


def discover_author(
    author: str,
    collection: str,
    known: Iterable[Source],
    limit: int = 5000,
) -> list[dict[str, Any]]:
    """Return ``sources.json`` entries for an author's unlisted model repos.

    A repository qualifies when it has a JSON file directly under
    ``every_eval_ever/``. Not part of a scheduled run.
    """
    from huggingface_hub import HfApi

    known_ids = {source.repo_id for source in known}
    entries = []
    for model in HfApi().list_models(
        author=author, expand=['siblings'], limit=limit
    ):
        names = [sibling.rfilename for sibling in model.siblings or []]
        if model.id in known_ids or not any(
            path_matches(name, ['every_eval_ever/*.json']) for name in names
        ):
            continue
        entries.append(
            {
                'repo_type': 'model',
                'repo_id': model.id,
                'paths': ['every_eval_ever/*.json'],
                'collections': [collection],
                'publisher': {
                    'name': author,
                    'url': f'{HUB_URL}/{author}',
                },
                'notes': f'found by --discover-author {author} on '
                f'{time.strftime("%Y-%m-%d", time.gmtime())}.',
            }
        )
    return sorted(entries, key=lambda entry: entry['repo_id'].lower())


def source_version(sources: Sequence[Source], hub: HubClient) -> str:
    """One line naming every source's commit and this adapter's config files.

    The config digest covers ``sources.json`` and ``registry_snapshot.json``,
    which the scheduler's code digest (``*.py`` only) does not see.
    """
    config = hashlib.sha256()
    for path in (SOURCES_PATH, REGISTRY_SNAPSHOT_PATH):
        if path.is_file():
            config.update(path.read_bytes())
    revisions = sorted(
        f'{source.key}@{hub.resolve(source).sha}' for source in sources
    )
    return json.dumps(
        {'config': config.hexdigest()[:16], 'sources': revisions},
        separators=(',', ':'),
    )


# -- command line -------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Mirror EEE records that publishers host on the '
        'Hugging Face Hub into the datastore layout.'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        help="The datastore 'data' directory; records land in "
        'data/<collection>/<developer>/<model>/.',
    )
    parser.add_argument(
        '--source',
        action='append',
        metavar='REPO_ID',
        help='Mirror only this repository (repeatable); selects disabled '
        'sources too.',
    )
    parser.add_argument(
        '--sources-file',
        type=Path,
        default=SOURCES_PATH,
        help='Source list to read (default: the shipped sources.json).',
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Keep every identity as published (provenance records '
        'registry_disabled).',
    )
    parser.add_argument(
        '--refresh-registry-snapshot',
        action='store_true',
        help='Resolve every identity of the selected sources live (exact '
        'mode) and rewrite registry_snapshot.json; publishes nothing.',
    )
    parser.add_argument(
        '--discover-author',
        metavar='AUTHOR',
        help="Print sources.json entries for AUTHOR's model repos with an "
        'every_eval_ever/ folder that sources.json does not list.',
    )
    parser.add_argument(
        '--discover-collection',
        default='redhat-ai',
        help='Collection for discovered entries (default: redhat-ai).',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the commit of every selected source and exit.',
    )
    args = parser.parse_args(argv)
    if not (
        args.emit_source_version
        or args.discover_author
        or args.refresh_registry_snapshot
        or args.output_dir
    ):
        parser.error('--output-dir is required')
    return args


def refresh_registry_snapshot(
    sources: Sequence[Source], hub: HubClient
) -> dict[str, Any]:
    """Re-resolve the identities of every readable source record."""
    queries: set[tuple[str, str]] = set()
    for source in sources:
        try:
            state = hub.resolve(source)
            results, _orphans, _others = plan_results(
                source, hub.list_files(source, state.sha)
            )
        except Exception as exc:  # noqa: BLE001 - reported, not fatal
            print(f'skipped {source.key}: {exc}', file=sys.stderr)
            continue
        for result in results:
            try:
                record = strict_json_loads(
                    hub.download(
                        source, result.aggregate, state.sha
                    ).read_bytes()
                )
            except Exception as exc:  # noqa: BLE001 - reported, not fatal
                print(f'skipped {result.aggregate}: {exc}', file=sys.stderr)
                continue
            if isinstance(record, dict):
                queries |= identity_queries(record)
    document = resolve_live(queries)
    REGISTRY_SNAPSHOT_PATH.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    return document


def run(args: argparse.Namespace, hub: HubClient | None = None) -> int:
    known = load_sources(args.sources_file)
    if args.discover_author:
        entries = discover_author(
            args.discover_author, args.discover_collection, known
        )
        print(json.dumps(entries, indent=2))
        print(f'{len(entries)} new repository(ies)', file=sys.stderr)
        return 0
    sources = select_sources(known, args.source)
    hub = hub or LiveHub()
    if args.emit_source_version:
        print(source_version(sources, hub))
        return 0
    if args.refresh_registry_snapshot:
        meta = refresh_registry_snapshot(sources, hub)['_meta']
        print(
            f'{meta["n_resolved"]}/{meta["n_queried"]} identities resolved; '
            f'wrote {REGISTRY_SNAPSHOT_PATH}'
        )
        return 0

    resolver = IdentityResolver(
        pinned=None if args.no_registry_resolve else load_pinned(),
        registry=None if args.no_registry_resolve else Registry(),
    )
    output_dir = Path(args.output_dir)
    result, staged = mirror(sources, output_dir, hub, resolver)
    for item in staged:
        for note in item.notes:
            print(f'{item.source_ref}: {note}', file=sys.stderr)
    for path in result.records:
        print(path)
    print(
        'registry: ' + json.dumps(resolver.summary(), sort_keys=True),
        file=sys.stderr,
    )
    print(
        f'{result.total_records} source result(s) -> {len(result.records)} '
        f'record(s), {len(result.failures)} failure(s), '
        f'{len(result.exclusions)} exclusion(s)',
        file=sys.stderr,
    )
    if result.failures or result.exclusions:
        report = save_failure_report(
            result, default_failure_report_path(output_dir / ADAPTER_NAME)
        )
        print(f'Failure report: {report}', file=sys.stderr)
    result.raise_if_incomplete()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())

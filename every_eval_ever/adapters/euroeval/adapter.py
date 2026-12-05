#!/usr/bin/env python3
"""Ingest EuroEval's own EEE result records and upgrade them to the current schema.

Data source:
- EuroEval (https://euroeval.com, code MIT: https://github.com/EuroEval/EuroEval)
  writes one EEE ``EvaluationLog`` (schema 0.2.1, ``src/euroeval/eee_utils.py``)
  per model x dataset x split x shot setting, and publishes them to the public
  Hugging Face bucket ``EuroEval/results``. That bucket is the source of truth
  its leaderboards (``https://euroeval.com/leaderboards``) are generated from.
- Layout: ``<model dir>/<dataset>__<test|val|none>__<fewshot|zeroshot|none>.json``,
  where the model dir is the EuroEval model id with ``/`` replaced by ``_``.

Each bucket file becomes one EEE record in the ``euroeval`` collection,
built field by field by ``build_log`` (EuroEval writes schema 0.2.1). A field
the mapping does not know fails the record rather than being dropped.
EuroEval's timestamps, scores, uncertainties, per-iteration results and model
metadata are kept. What changes:

- ``schema_version`` becomes the packaged schema version;
- ``evaluation_id`` is EuroEval's id suffixed with the split and shot labels
  of the bucket path (EuroEval's own id repeats across a test and a validation
  run written in the same second); EuroEval's id is kept in
  ``source_metadata.additional_details``;
- ``additional_details`` values that are not strings are JSON-encoded, nulls
  are dropped, and the ``-1`` EuroEval stores for an unknown model size is
  dropped;
- MCC and ``bias_ambig`` results stored with ``min_score: 0`` get
  ``min_score: -100``, the bound EuroEval states for these signed metrics
  (``SIGNED_PERCENT_METRICS``); the stored bound is kept in
  ``metric_config.additional_details``;
- each result's stored ``evaluation_name`` (``test_mcc``) becomes its
  ``evaluation_result_id``; ``evaluation_name`` becomes EuroEval's dataset
  name, or ``euroeval.<dataset>`` for a dataset the registry places on a
  canonical benchmark, which is recorded as ``variant_of_benchmark`` in
  ``source_data.additional_details``; ``metric_name`` and
  ``metric_id`` (the registry id, else ``euroeval.<metric>``) are added;
- ``model_info.id`` is the registry id of the model without EuroEval's
  ``@revision``/``#parameter`` suffixes (else EuroEval's id without them);
  the raw id stays in ``model_info.name``; ``developer`` is the registry org;
- the run settings (few-shot, validation split, model parameter) are
  repeated in each result's ``generation_config``;
- the deployment axes come from the stored inference engine and EuroEval's
  ``open`` flag;
- registry outcomes and bucket provenance are added as ``additional_details``.

Archived predecessors under ``_history/`` (not downloaded), EuroEval's
freshly initialised baselines and contamination-canary results are reported
as exclusions.

Registry lookups use the vendored snapshot for organizations and the hosted
batch resolver in ``exact`` mode (which creates nothing) for everything else.
A model id that is malformed, or that the registry cannot place and that names
no organization (or only a LiteLLM provider), is reported as a failure.

Usage:
    uv run python -m every_eval_ever.adapters.euroeval.adapter --output-dir data/euroeval
    uv run python -m every_eval_ever.adapters.euroeval.adapter \\
        --model 01-ai/Yi-1.5-34B --output-dir /tmp/euroeval-smoke/data/euroeval
    uv run python -m every_eval_ever.adapters.euroeval.adapter \\
        --input-dir /tmp/euroeval-mirror --output-dir /tmp/euroeval-smoke/data/euroeval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Sequence
from urllib.parse import quote

import requests
from pydantic import BaseModel

from every_eval_ever.eval_types import (
    ConfidenceInterval,
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    GenerationConfig,
    InferenceEngine,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataHf,
    SourceDataPrivate,
    SourceDataUrl,
    SourceMetadata,
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    raw_capture,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.helpers.fetch import FetchError
from every_eval_ever.helpers.io import datastore_path_components
from every_eval_ever.validator.json_utils import (
    StrictJSONError,
    strict_json_loads,
)

SOURCE_NAME = 'euroeval'
COLLECTION = 'euroeval'
DEFAULT_OUTPUT_DIR = Path('data') / COLLECTION
BUCKET_ID = 'EuroEval/results'
BUCKET_API_URL = f'https://huggingface.co/api/buckets/{BUCKET_ID}'
BUCKET_TREE_URL = f'{BUCKET_API_URL}/tree'
BUCKET_RESOLVE_URL = f'https://huggingface.co/buckets/{BUCKET_ID}/resolve/'
RESOLVER_BATCH_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)

TREE_PAGE_LIMIT = 1000
CHUNK_SIZE = 2000
DEFAULT_WORKERS = 16
RESOLVER_BATCH_SIZE = 200
HTTP_TIMEOUT = 60
MAX_ATTEMPTS = 6

#: EuroEval's leaderboard drops these auxiliary contamination-canary results
#: (``src/leaderboards/contamination_canary.py``).
CANARY_DATASET = 'contamination-canary'

#: EuroEval's freshly initialised (untrained) encoder baselines
#: (``src/euroeval/benchmark_modules/fresh.py``).
FRESH_MODELS = frozenset({'fresh-electra-small', 'fresh-xlm-roberta-base'})

#: Where EuroEval's publisher archives a record it overwrote
#: (``src/leaderboards/canonical_publication.py``).
HISTORY_PREFIX = '_history/'

#: Schema versions of the records EuroEval writes that ``build_log`` maps.
SUPPORTED_SCHEMA_VERSIONS = frozenset({'0.2.1'})

SOURCE_DATA_MODELS: dict[str, type[BaseModel]] = {
    'hf_dataset': SourceDataHf,
    'url': SourceDataUrl,
    'other': SourceDataPrivate,
}

#: Signed metrics EuroEval reports in [-100, 100], and where it says so.
#: Records written before the exporter fixed MCC store ``min_score: 0``;
#: the exporter still writes 0 for ``bias_ambig``.
SIGNED_PERCENT_METRICS: dict[str, str] = {
    'mcc': 'src/euroeval/eee_utils.py',
    'bias_ambig': 'src/leaderboards/score_extraction.py',
}

#: LiteLLM provider prefixes that name an API, not a model publisher.
LITELLM_API_PROVIDERS = frozenset(
    {
        # The Alexandra Institute's hosted API (records store its pricing page
        # as `model_url`), not the publisher of the models it serves.
        'alx',
        'anthropic',
        'azure',
        'cohere',
        'deepseek',
        'gemini',
        'groq',
        'mistral',
        'openai',
        'together_ai',
        'vertex_ai',
        'xai',
    }
)
#: LiteLLM provider prefixes that call a server on the evaluator's machine.
LOCAL_LITELLM_PROVIDERS = frozenset(
    {'ollama', 'ollama_chat', 'hosted_vllm', 'lm_studio'}
)
#: Inference engines that load the weights in the evaluator's own process.
LOCAL_ENGINES = frozenset({'vllm', 'transformers'})

#: A EuroEval model id: ``org/name``, an API name, optionally with
#: ``@revision`` and ``#parameter``. Anything with whitespace, quotes or angle
#: brackets (an HTML anchor stored as the id) is malformed.
MODEL_ID_PATTERN = re.compile(r'[^\s<>"\']+')

#: Model sizes EuroEval stores as ``"-1"`` when unknown.
SIZE_FIELDS = ('num_model_parameters', 'vocabulary_size', 'max_sequence_length')

#: ``eval_library.additional_details`` keys that are run settings, repeated
#: in each result's ``generation_config``.
RUN_SETTING_KEYS = ('few_shot', 'validation_split', 'use_bits_per_character')


@dataclass(frozen=True)
class BucketEntry:
    """One file of the results bucket, as its tree listing describes it."""

    path: str
    size: int | None = None
    xet_hash: str | None = None
    uploaded_at: str | None = None

    @property
    def url(self) -> str:
        return BUCKET_RESOLVE_URL + quote(self.path, safe='/')

    def as_json(self) -> dict[str, Any]:
        return {
            'path': self.path,
            'size': self.size,
            'xet_hash': self.xet_hash,
            'uploaded_at': self.uploaded_at,
        }


@dataclass(frozen=True)
class ModelIdentity:
    model_id: str
    developer: str
    details: dict[str, str]


# -- fetching -----------------------------------------------------------------


def _session(workers: int) -> requests.Session:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(
        pool_connections=workers, pool_maxsize=workers
    )
    session.mount('https://', adapter)
    session.headers['User-Agent'] = 'every-eval-ever-adapter'
    return session


def _get(
    session: requests.Session, url: str, params: dict | None = None
) -> requests.Response:
    """GET with retries on rate limits, server errors and dropped connections."""
    delay = 2.0
    last_error = ''
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = session.get(url, params=params, timeout=HTTP_TIMEOUT)
        except requests.exceptions.RequestException as error:
            last_error = f'{type(error).__name__}: {error}'
        else:
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f'HTTP {response.status_code}'
                retry_after = response.headers.get('Retry-After', '')
                if retry_after.isdigit():
                    delay = max(delay, float(retry_after))
            else:
                try:
                    response.raise_for_status()
                except requests.exceptions.HTTPError as error:
                    raise FetchError(
                        f'Failed to fetch {url}: {error}'
                    ) from error
                return response
        if attempt + 1 < MAX_ATTEMPTS:
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise FetchError(f'Failed to fetch {url}: {last_error}')


def bucket_model_dir(model: str) -> str:
    """Return the bucket directory EuroEval files a model id under."""
    return model.replace('/', '_')


def list_bucket(
    session: requests.Session, prefix: str | None = None
) -> list[BucketEntry]:
    """List every file of the bucket, or of one model directory, page by page."""
    url = BUCKET_TREE_URL
    if prefix:
        url = f'{url}/{quote(prefix, safe="")}'
    params: dict | None = {'recursive': 'true', 'limit': str(TREE_PAGE_LIMIT)}
    entries: list[BucketEntry] = []
    while url:
        response = _get(session, url, params=params)
        raw_capture.record(
            url=response.url,
            content=response.content,
            content_type=response.headers.get('Content-Type'),
            label='euroeval bucket tree',
        )
        for item in response.json():
            if not isinstance(item, dict) or item.get('type') != 'file':
                continue
            entries.append(
                BucketEntry(
                    path=str(item['path']),
                    size=item.get('size'),
                    xet_hash=item.get('xetHash'),
                    uploaded_at=item.get('uploadedAt'),
                )
            )
        url = response.links.get('next', {}).get('url')
        params = None  # the next link carries the cursor and the parameters
    return sorted(entries, key=lambda entry: entry.path)


def bucket_version(session: requests.Session) -> str:
    """One line naming the bucket's current state, from its metadata endpoint."""
    response = _get(session, BUCKET_API_URL)
    info = response.json()
    return (
        f'{BUCKET_ID} updatedAt={info.get("updatedAt")} '
        f'totalFiles={info.get("totalFiles")} size={info.get("size")}'
    )


def _download_one(
    session: requests.Session, entry: BucketEntry
) -> tuple[BucketEntry, bytes | None, str | None, str | None]:
    try:
        response = _get(session, entry.url)
    except FetchError as error:
        return entry, None, None, str(error)
    return entry, response.content, response.headers.get('Content-Type'), None


def download_entries(
    session: requests.Session,
    entries: Sequence[BucketEntry],
    workers: int,
) -> Iterator[tuple[BucketEntry, bytes | None, str | None]]:
    """Yield ``(entry, content, error)`` in input order.

    Downloads run on a thread pool; raw capture happens here, on the calling
    thread, because the capture sink is not thread-safe.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for entry, content, content_type, error in pool.map(
            lambda item: _download_one(session, item), entries
        ):
            if content is not None:
                raw_capture.record(
                    url=entry.url,
                    content=content,
                    content_type=content_type or 'application/json',
                    label='euroeval result record',
                )
            yield entry, content, error


def _safe_relative(path: str) -> PurePosixPath:
    relative = PurePosixPath(path)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError(f'unsafe bucket path {path!r}')
    return relative


def list_local(
    input_dir: Path, model_dirs: set[str] | None
) -> list[BucketEntry]:
    """List a local mirror laid out like the bucket (``<model dir>/<file>``)."""
    entries = []
    for path in sorted(input_dir.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(input_dir).as_posix()
        if (
            model_dirs is not None
            and relative.split('/', 1)[0] not in model_dirs
        ):
            continue
        entries.append(BucketEntry(path=relative, size=path.stat().st_size))
    return entries


def read_local(
    input_dir: Path, entries: Sequence[BucketEntry]
) -> Iterator[tuple[BucketEntry, bytes | None, str | None]]:
    for entry in entries:
        yield entry, (input_dir / _safe_relative(entry.path)).read_bytes(), None


def local_version(input_dir: Path) -> str:
    digest = hashlib.sha256()
    for entry in list_local(input_dir, None):
        digest.update(entry.path.encode('utf-8') + b'\0')
        digest.update(
            hashlib.sha256((input_dir / entry.path).read_bytes()).digest()
        )
    return f'local-mirror sha256={digest.hexdigest()}'


# -- registry -------------------------------------------------------------------


def _registry_details(prefix: str, outcome: dict[str, Any]) -> dict[str, str]:
    details = {f'{prefix}_registry_strategy': str(outcome['strategy'])}
    if outcome.get('canonical_id'):
        details[f'{prefix}_registry_id'] = str(outcome['canonical_id'])
        details[f'{prefix}_registry_review_status'] = str(
            outcome.get('review_status') or 'unknown'
        )
    return details


@dataclass
class EntityResolver:
    """eval-card-registry lookups for every entity kind; never fatal.

    Organizations are tried against the vendored snapshot first. Everything
    else, and organizations the snapshot cannot place, goes to the hosted
    batch resolver in ``exact`` mode, the one mode that creates no canonical.
    """

    session: requests.Session | None
    enabled: bool = True
    snapshot: Registry = field(default_factory=Registry)
    cache: dict[tuple[str, str], dict[str, Any] | None] = field(
        default_factory=dict
    )
    #: kind -> raw value -> whether it resolved, for the run summary.
    outcomes: dict[str, dict[str, bool]] = field(default_factory=dict)

    def prefetch(self, pairs: Iterable[tuple[str, str]]) -> None:
        if not self.enabled or self.session is None:
            return
        pending = sorted(
            {
                pair
                for pair in pairs
                if pair not in self.cache
                and not (pair[0] == 'org' and self._snapshot_org(pair[1]))
            }
        )
        for start in range(0, len(pending), RESOLVER_BATCH_SIZE):
            batch = pending[start : start + RESOLVER_BATCH_SIZE]
            try:
                response = self.session.post(
                    RESOLVER_BATCH_URL,
                    json=[
                        {
                            'raw_value': value,
                            'entity_type': kind,
                            'mode': 'exact',
                        }
                        for kind, value in batch
                    ],
                    timeout=HTTP_TIMEOUT,
                )
                response.raise_for_status()
                payloads = response.json()
                if not isinstance(payloads, list) or len(payloads) != len(
                    batch
                ):
                    raise ValueError('unexpected resolver response shape')
            except Exception as error:  # identity falls back to the raw value
                print(f'registry resolve failed: {error}', file=sys.stderr)
                for pair in batch:
                    self.cache[pair] = None
                continue
            for pair, payload in zip(batch, payloads):
                # mode=exact must never create; a created draft is no match.
                if not isinstance(payload, dict) or payload.get('created_new'):
                    payload = {'canonical_id': None, 'strategy': 'no_match'}
                self.cache[pair] = payload

    def _snapshot_org(self, value: str) -> dict[str, Any] | None:
        resolution = self.snapshot.org(value)
        if not resolution.resolved:
            return None
        return {
            'canonical_id': resolution.canonical_id,
            'strategy': resolution.strategy,
            'review_status': resolution.review_status,
        }

    def lookup(self, kind: str, value: str) -> dict[str, Any]:
        """Return ``{'canonical_id', 'strategy', ...}`` for one raw value."""
        if not self.enabled:
            outcome: dict[str, Any] = {
                'canonical_id': None,
                'strategy': 'registry_disabled',
            }
        else:
            outcome = (kind == 'org' and self._snapshot_org(value)) or {}
            if not outcome:
                if (kind, value) not in self.cache:
                    outcome = {'canonical_id': None, 'strategy': 'not_queried'}
                elif self.cache[(kind, value)] is None:
                    outcome = {
                        'canonical_id': None,
                        'strategy': 'registry_unavailable',
                    }
                else:
                    outcome = dict(self.cache[(kind, value)])
                    outcome.setdefault('strategy', 'exact')
        self.outcomes.setdefault(kind, {})[value] = bool(
            outcome.get('canonical_id')
        )
        return outcome

    def summary(self) -> dict[str, dict[str, int]]:
        return {
            kind: {
                'resolved': sum(values.values()),
                'unresolved': sum(not ok for ok in values.values()),
            }
            for kind, values in sorted(self.outcomes.items())
        }

    def unresolved(self, kind: str) -> list[str]:
        return sorted(
            v for v, ok in self.outcomes.get(kind, {}).items() if not ok
        )


# -- model identity -------------------------------------------------------------


def split_model_id(raw_id: str) -> tuple[str, str | None, str | None]:
    """Split ``org/name@revision#parameter`` into its three parts."""
    base, _, parameter = raw_id.partition('#')
    base, _, revision = base.partition('@')
    return base.strip(), revision or None, parameter or None


def model_queries(base_id: str) -> list[str]:
    """The spellings to ask the registry for, most literal first.

    A LiteLLM id (``gemini/gemini-2.5-flash``) is also asked without its
    provider prefix, which names an API rather than a publisher.
    """
    prefix, sep, rest = base_id.partition('/')
    if sep and rest and prefix.lower() in LITELLM_API_PROVIDERS:
        return [base_id, rest]
    return [base_id]


def model_identity(raw_id: str, resolver: EntityResolver) -> ModelIdentity:
    """Return the datastore identity of a EuroEval model id.

    Raises ``ValueError`` for a malformed id, or one the registry cannot place
    that names no organization.
    """
    if not raw_id or not MODEL_ID_PATTERN.fullmatch(raw_id):
        raise ValueError(f'malformed EuroEval model id {raw_id!r}')
    base_id, revision, parameter = split_model_id(raw_id)
    details: dict[str, str] = {'euroeval_model_id': raw_id}
    if revision:
        details['euroeval_model_revision'] = revision
    if parameter:
        details['euroeval_model_parameter'] = parameter

    model_id = None
    outcome: dict[str, Any] = {}
    for query in model_queries(base_id):
        outcome = resolver.lookup('model', query)
        if outcome.get('canonical_id'):
            model_id = str(outcome['canonical_id'])
            details['model_registry_query'] = query
            break
    details.update(_registry_details('model', outcome))
    if model_id is None:
        if '/' not in base_id:
            raise ValueError(
                f'cannot attribute model {raw_id!r}: the registry has no '
                'match and the id names no organization'
            )
        model_id = base_id
        details['model_id_verified'] = 'false'

    prefix = model_id.split('/', 1)[0]
    org = resolver.lookup('org', prefix)
    if (
        details.get('model_id_verified') == 'false'
        and not org.get('canonical_id')
        and prefix.lower() in LITELLM_API_PROVIDERS | LOCAL_LITELLM_PROVIDERS
    ):
        raise ValueError(
            f'cannot attribute model {raw_id!r}: the registry has no match '
            f'and {prefix!r} names a LiteLLM provider, not an organization'
        )
    details.update(_registry_details('developer', org))
    developer = str(org.get('canonical_id') or prefix)
    return ModelIdentity(
        model_id=model_id, developer=developer, details=details
    )


# -- record mapping -------------------------------------------------------------


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ('true', 'false'):
        return value.lower() == 'true'
    return None


def deployment_axes(raw_id: str, model_info: dict[str, Any]) -> dict[str, str]:
    """Deployment axes from the stored inference engine and ``open`` flag.

    ``open`` is EuroEval's own open-weight flag (true when the model id is a
    Hugging Face Hub repo). A model run by an in-process engine (vLLM,
    transformers) was self-deployed. A LiteLLM call is externally managed
    only for a closed model; an open model behind LiteLLM may be a hosted
    endpoint or a local server, so it stays unknown.
    """
    details = model_info.get('additional_details')
    details = details if isinstance(details, dict) else {}
    is_open = _as_bool(details.get('open'))
    availability = {True: 'open_weights', False: 'closed_weights'}.get(
        is_open, 'unknown'
    )
    engine = model_info.get('inference_engine')
    engine_name = engine.get('name') if isinstance(engine, dict) else None
    provider = raw_id.split('/', 1)[0].lower() if '/' in raw_id else None
    if engine_name in LOCAL_ENGINES:
        deployment = 'self_deployed'
    elif engine_name == 'litellm' and provider in LOCAL_LITELLM_PROVIDERS:
        deployment = 'self_deployed'
    elif engine_name == 'litellm' and availability == 'closed_weights':
        deployment = 'externally_managed'
    else:
        deployment = 'unknown'
    return {'deployment_type': deployment, 'model_availability': availability}


def _check_keys(obj: Any, model: type[BaseModel], location: str) -> dict:
    """Require ``obj`` to be an object whose keys ``model`` declares.

    The typed models other than ``EvaluationLog`` ignore unknown keys, so a
    field EuroEval adds would otherwise vanish without a trace.
    """
    if not isinstance(obj, dict):
        raise ValueError(f'{location} must be an object')
    unknown = sorted(set(obj) - set(model.model_fields))
    if unknown:
        raise ValueError(
            f'{location} has unmapped field(s): {", ".join(unknown)}'
        )
    return obj


def string_map(
    value: Any, location: str, changes: Counter
) -> dict[str, str] | None:
    """Return a ``dict[str, str]``: nulls dropped, other non-strings JSON-encoded."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f'{location} must be an object')
    out: dict[str, str] = {}
    for key, item in value.items():
        if item is None:
            changes[f'{location}: null dropped'] += 1
        elif isinstance(item, str):
            out[str(key)] = item
        else:
            out[str(key)] = json.dumps(item, ensure_ascii=False)
            changes[f'{location}: {type(item).__name__} encoded'] += 1
    return out


def _is_negative_number(value: str) -> bool:
    try:
        return float(value) < 0
    except ValueError:
        return False


def metric_slug(evaluation_name: str) -> str:
    """EuroEval names a result ``test_<metric>``; return the metric slug."""
    return evaluation_name.removeprefix('test_')


def build_metric_config(
    raw: Any, slug: str, resolver: EntityResolver, changes: Counter
) -> MetricConfig:
    config = dict(_check_keys(raw, MetricConfig, 'metric_config'))
    details = (
        string_map(
            config.pop('additional_details', None),
            'evaluation_results[].metric_config.additional_details',
            changes,
        )
        or {}
    )
    outcome = resolver.lookup('metric', slug)
    details.update(_registry_details('metric', outcome))
    if 'metric_name' not in config:
        config['metric_name'] = slug
        changes['metric_config.metric_name added'] += 1
    if 'metric_id' not in config:
        config['metric_id'] = str(
            outcome.get('canonical_id') or f'euroeval.{slug}'
        )
        changes['metric_config.metric_id added'] += 1
    if slug in SIGNED_PERCENT_METRICS and config.get('min_score') == 0:
        details['euroeval_stored_min_score'] = '0'
        details['bounds_note'] = (
            f'stored min_score 0 replaced by -100, the {slug} bound EuroEval '
            f'states in {SIGNED_PERCENT_METRICS[slug]}'
        )
        config['min_score'] = -100
        changes[f'metric_config.min_score 0 -> -100 ({slug})'] += 1
    return MetricConfig.model_validate(
        {**config, 'additional_details': details}
    )


def build_score_details(raw: Any, changes: Counter) -> ScoreDetails:
    score = dict(_check_keys(raw, ScoreDetails, 'score_details'))
    uncertainty = score.get('uncertainty')
    if uncertainty is not None:
        _check_keys(uncertainty, Uncertainty, 'score_details.uncertainty')
        for key, model in (
            ('confidence_interval', ConfidenceInterval),
            ('standard_error', StandardError),
        ):
            if uncertainty.get(key) is not None:
                _check_keys(uncertainty[key], model, f'uncertainty.{key}')
    score['details'] = string_map(
        score.get('details'),
        'evaluation_results[].score_details.details',
        changes,
    )
    return ScoreDetails.model_validate(score)


def scoped_evaluation_name(
    dataset: str, benchmark: dict[str, Any], source_details: dict[str, str]
) -> str:
    """The ``evaluation_name`` of a result on EuroEval dataset ``dataset``.

    A dataset the registry places on a canonical benchmark is EuroEval's own
    version of it (its own sample, translation, prompts and metrics), so it is
    named ``euroeval.<dataset>`` and the canonical is recorded in
    ``source_details`` as ``variant_of_benchmark`` rather than used as the
    join key. Any other dataset keeps EuroEval's name.
    """
    canonical = benchmark.get('canonical_id')
    if not canonical:
        return dataset
    source_details['variant_of_benchmark'] = str(canonical)
    return f'{SOURCE_NAME}.{dataset}'


def build_result(
    raw: Any,
    run_settings: dict[str, str],
    resolver: EntityResolver,
    changes: Counter,
) -> EvaluationResult:
    result = _check_keys(raw, EvaluationResult, 'evaluation_results[]')
    stored_name = result.get('evaluation_name')
    if not isinstance(stored_name, str) or not stored_name:
        raise ValueError('evaluation_results[].evaluation_name is missing')
    if result.get('evaluation_result_id') is not None:
        raise ValueError(
            'evaluation_results[].evaluation_result_id is not mapped'
        )
    if result.get('generation_config') is not None:
        raise ValueError('evaluation_results[].generation_config is not mapped')
    source_data = result.get('source_data')
    if not isinstance(source_data, dict):
        raise ValueError('evaluation_results[].source_data must be an object')
    source_model = SOURCE_DATA_MODELS.get(source_data.get('source_type'))
    if source_model is None:
        raise ValueError(
            'unknown source_data.source_type '
            f'{source_data.get("source_type")!r}'
        )
    source_data = dict(
        _check_keys(
            source_data, source_model, 'evaluation_results[].source_data'
        )
    )
    dataset = source_data.get('dataset_name')
    if not isinstance(dataset, str) or not dataset:
        raise ValueError(
            'evaluation_results[].source_data.dataset_name missing'
        )
    benchmark = resolver.lookup('benchmark', dataset)
    source_details = (
        string_map(
            source_data.get('additional_details'),
            'evaluation_results[].source_data.additional_details',
            changes,
        )
        or {}
    )
    source_details.update(_registry_details('benchmark', benchmark))
    name = scoped_evaluation_name(dataset, benchmark, source_details)
    source_data['additional_details'] = source_details
    changes[
        'evaluation_name -> benchmark, stored name -> evaluation_result_id'
    ] += 1
    if name != dataset:
        changes['evaluation_name scoped to euroeval (registry variant)'] += 1
    return EvaluationResult(
        evaluation_result_id=stored_name,
        evaluation_name=name,
        source_data=source_model.model_validate(source_data),
        evaluation_timestamp=result.get('evaluation_timestamp'),
        metric_config=build_metric_config(
            result.get('metric_config'),
            metric_slug(stored_name),
            resolver,
            changes,
        ),
        score_details=build_score_details(result.get('score_details'), changes),
        generation_config=GenerationConfig(additional_details=run_settings)
        if run_settings
        else None,
    )


def build_log(
    raw: dict[str, Any],
    entry: BucketEntry,
    resolver: EntityResolver,
    changes: Counter,
) -> EvaluationLog:
    """Map one EuroEval record onto the current schema, field by field.

    Every value EuroEval stored is kept, except the size sentinels named in
    ``SIZE_FIELDS`` and the MCC lower bound. Renamed: each result's stored
    ``evaluation_name`` becomes its ``evaluation_result_id`` and
    ``evaluation_name`` names the dataset (see
    :func:`scoped_evaluation_name`); ``model_info.revision`` becomes
    ``euroeval_model_revision``; ``evaluation_id`` gains the split and shot
    labels (see :func:`evaluation_id`). Added: ``metric_name``/
    ``metric_id``, ``model_info.developer``, the deployment axes, the run
    settings as ``generation_config``, registry and bucket provenance.
    ``model_info.id`` becomes the resolved identity.
    """
    _check_keys(raw, EvaluationLog, 'record')
    stored_version = raw.get('schema_version')
    if stored_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f'schema_version {stored_version!r} is not one this adapter maps '
            f'({", ".join(sorted(SUPPORTED_SCHEMA_VERSIONS))})'
        )
    if raw.get('detailed_evaluation_results') is not None:
        raise ValueError('detailed_evaluation_results is not mapped')
    changes[f'schema_version {stored_version} -> {SCHEMA_VERSION}'] += 1

    source_metadata = dict(
        _check_keys(
            raw.get('source_metadata'), SourceMetadata, 'source_metadata'
        )
    )
    provenance = (
        string_map(
            source_metadata.get('additional_details'),
            'source_metadata.additional_details',
            changes,
        )
        or {}
    )
    provenance.update(
        {
            'euroeval_bucket': BUCKET_ID,
            'euroeval_bucket_path': entry.path,
            'euroeval_bucket_url': entry.url,
            'euroeval_stored_schema_version': str(stored_version),
            'euroeval_evaluation_id': str(raw.get('evaluation_id')),
        }
    )
    if entry.xet_hash:
        provenance['euroeval_bucket_xet_hash'] = entry.xet_hash
    if entry.uploaded_at:
        provenance['euroeval_bucket_uploaded_at'] = entry.uploaded_at
    source_metadata['additional_details'] = provenance

    eval_library = dict(
        _check_keys(raw.get('eval_library'), EvalLibrary, 'eval_library')
    )
    library_details = (
        string_map(
            eval_library.get('additional_details'),
            'eval_library.additional_details',
            changes,
        )
        or {}
    )
    harness = resolver.lookup('harness', str(eval_library.get('name')))
    library_details.update(_registry_details('harness', harness))
    eval_library['additional_details'] = library_details
    if harness.get('canonical_id'):
        eval_library['name'] = str(harness['canonical_id'])

    model_info = dict(raw.get('model_info') or {})
    # EuroEval writes the revision of an ``@revision`` model here too.
    stored_revision = model_info.pop('revision', None)
    _check_keys(model_info, ModelInfo, 'model_info')
    if model_info.get('inference_engine') is not None:
        _check_keys(
            model_info['inference_engine'], InferenceEngine, 'inference_engine'
        )
    raw_id = model_info.get('id') or model_info.get('name')
    if not isinstance(raw_id, str):
        raise ValueError('model_info.id is missing')
    identity = model_identity(raw_id, resolver)
    if stored_revision is not None:
        revision = identity.details.setdefault(
            'euroeval_model_revision', str(stored_revision)
        )
        if revision != str(stored_revision):
            raise ValueError(
                f'model_info.revision {stored_revision!r} disagrees with '
                f'the id revision {revision!r}'
            )
    model_details = (
        string_map(
            model_info.get('additional_details'),
            'model_info.additional_details',
            changes,
        )
        or {}
    )
    for key in SIZE_FIELDS:
        if key in model_details and _is_negative_number(model_details[key]):
            # EuroEval writes -1 for "unknown"; its leaderboard reads it as NaN.
            del model_details[key]
            changes[f'model_info.additional_details.{key}: -1 dropped'] += 1
    for axis, value in deployment_axes(raw_id, raw['model_info']).items():
        if axis not in model_details:
            model_details[axis] = value
            changes[f'model_info.additional_details.{axis} added'] += 1
    model_details.update(identity.details)
    model_info.update(
        {
            'name': str(model_info.get('name') or raw_id),
            'id': identity.model_id,
            'developer': identity.developer,
            'additional_details': model_details,
        }
    )

    run_settings = {
        key: library_details[key]
        for key in RUN_SETTING_KEYS
        if key in library_details
    }
    if 'euroeval_model_parameter' in identity.details:
        run_settings['euroeval_model_parameter'] = identity.details[
            'euroeval_model_parameter'
        ]

    results = raw.get('evaluation_results')
    if not isinstance(results, list):
        raise ValueError('evaluation_results must be a list')
    return EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id(raw),
        evaluation_timestamp=raw.get('evaluation_timestamp'),
        retrieved_timestamp=raw.get('retrieved_timestamp'),
        source_metadata=SourceMetadata.model_validate(source_metadata),
        eval_library=EvalLibrary.model_validate(eval_library),
        model_info=ModelInfo.model_validate(model_info),
        evaluation_results=[
            build_result(result, run_settings, resolver, changes)
            for result in results
        ],
    )


def _bool_label(value: Any, true: str, false: str) -> str:
    flag = _as_bool(value)
    return {True: true, False: false}.get(flag, 'none')


def evaluation_id(raw: dict[str, Any]) -> str:
    """EuroEval's id, suffixed with the split and shot labels of its bucket path.

    EuroEval's ``<dataset>/<model>/<timestamp>`` repeats when a test and a
    validation run are written in the same second.
    """
    stored = raw.get('evaluation_id')
    if not isinstance(stored, str) or not stored:
        raise ValueError('evaluation_id is missing')
    details = (raw.get('eval_library') or {}).get('additional_details') or {}
    split = _bool_label(details.get('validation_split'), 'val', 'test')
    shot = _bool_label(details.get('few_shot'), 'fewshot', 'zeroshot')
    return f'{stored}/{split}/{shot}'


def record_languages(record: dict[str, Any]) -> set[str]:
    details = (record.get('eval_library') or {}).get('additional_details') or {}
    raw = details.get('languages')
    try:
        languages = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return set()
    if not isinstance(languages, list):
        return set()
    return {str(code) for code in languages}


def _dataset(record: dict[str, Any]) -> str | None:
    details = (record.get('eval_library') or {}).get('additional_details') or {}
    dataset = details.get('dataset')
    return dataset if isinstance(dataset, str) else None


def registry_queries(record: dict[str, Any]) -> list[tuple[str, str]]:
    """Every (entity kind, raw value) a record will look up, except orgs."""
    pairs: list[tuple[str, str]] = []
    info = record.get('model_info')
    if isinstance(info, dict) and isinstance(info.get('id'), str):
        base_id = split_model_id(info['id'])[0]
        pairs.extend(('model', query) for query in model_queries(base_id))
    library = record.get('eval_library')
    if isinstance(library, dict) and isinstance(library.get('name'), str):
        pairs.append(('harness', library['name']))
    for result in record.get('evaluation_results') or []:
        if not isinstance(result, dict):
            continue
        name = result.get('evaluation_name')
        if isinstance(name, str):
            pairs.append(('metric', metric_slug(name)))
        source = result.get('source_data')
        if isinstance(source, dict) and isinstance(
            source.get('dataset_name'), str
        ):
            pairs.append(('benchmark', source['dataset_name']))
    return pairs


# -- conversion -----------------------------------------------------------------


@dataclass
class Converter:
    """Converts bucket files chunk by chunk, keeping run-wide identity checks."""

    output_dir: Path
    resolver: EntityResolver
    languages: set[str] | None = None
    changes: Counter = field(default_factory=Counter)
    language_filtered: int = 0
    evaluation_ids: dict[str, str] = field(default_factory=dict)
    route_owners: dict[tuple[str, str], str] = field(default_factory=dict)
    total: int = 0
    written: list[Path] = field(default_factory=list)
    failures: list[SourceRecordFailure] = field(default_factory=list)
    exclusions: list[SourceRecordExclusion] = field(default_factory=list)

    def _fail(
        self, entry: BucketEntry, reason: str, record: Any = None
    ) -> None:
        self.failures.append(
            SourceRecordFailure(
                source_ref=entry.path,
                reason=reason,
                source_record=record if record is not None else entry.as_json(),
            )
        )

    def exclude_history(self, entries: Iterable[BucketEntry]) -> None:
        """Account for archived predecessors without downloading them."""
        for entry in entries:
            self.total += 1
            self._exclude(
                entry,
                'superseded record EuroEval archived under _history/',
                entry.as_json(),
            )

    def _exclude(self, entry: BucketEntry, reason: str, record: Any) -> None:
        self.exclusions.append(
            SourceRecordExclusion(
                source_ref=entry.path, reason=reason, source_record=record
            )
        )

    def _parse(
        self, items: Iterable[tuple[BucketEntry, bytes | None, str | None]]
    ) -> list[tuple[BucketEntry, dict[str, Any]]]:
        parsed = []
        for entry, content, error in items:
            if error is not None or content is None:
                self.total += 1
                self._fail(entry, error or 'download failed')
                continue
            if not entry.path.endswith('.json'):
                self.total += 1
                self._exclude(
                    entry,
                    'not a result record (not a .json file)',
                    entry.as_json(),
                )
                continue
            try:
                record = strict_json_loads(content)
            except (StrictJSONError, ValueError, UnicodeDecodeError) as exc:
                self.total += 1
                self._fail(entry, f'not strict JSON: {exc}')
                continue
            if not isinstance(record, dict):
                self.total += 1
                self._fail(entry, 'record is not a JSON object')
                continue
            if self.languages is not None and not (
                record_languages(record) & self.languages
            ):
                self.language_filtered += 1
                continue
            self.total += 1
            parsed.append((entry, record))
        return parsed

    def convert_chunk(
        self, items: Iterable[tuple[BucketEntry, bytes | None, str | None]]
    ) -> list[EvaluationLogOutput]:
        parsed = self._parse(items)
        self.resolver.prefetch(
            pair for _, record in parsed for pair in registry_queries(record)
        )
        # Organizations come from resolved model ids, so they are a second pass.
        orgs = []
        for _, record in parsed:
            info = record.get('model_info')
            raw_id = info.get('id') if isinstance(info, dict) else None
            if isinstance(raw_id, str) and MODEL_ID_PATTERN.fullmatch(raw_id):
                base_id = split_model_id(raw_id)[0]
                for query in model_queries(base_id):
                    outcome = self.resolver.cache.get(('model', query)) or {}
                    if outcome.get('canonical_id'):
                        base_id = str(outcome['canonical_id'])
                        break
                if '/' in base_id:
                    orgs.append(('org', base_id.split('/', 1)[0]))
        self.resolver.prefetch(orgs)

        outputs = []
        for entry, record in parsed:
            output = self._convert_one(entry, record)
            if output is not None:
                outputs.append(output)
        return outputs

    def _convert_one(
        self, entry: BucketEntry, record: dict[str, Any]
    ) -> EvaluationLogOutput | None:
        dataset = _dataset(record)
        if dataset is not None and (
            dataset == CANARY_DATASET
            or dataset.startswith(f'{CANARY_DATASET}-')
        ):
            self._exclude(
                entry,
                'contamination-canary result (not a benchmark score)',
                record,
            )
            return None
        if not record.get('evaluation_results'):
            self._exclude(entry, 'record has no evaluation_results', record)
            return None
        info = record.get('model_info')
        if isinstance(info, dict) and info.get('id') in FRESH_MODELS:
            self._exclude(
                entry,
                'EuroEval randomly initialised baseline (fresh model)',
                record,
            )
            return None
        try:
            log = build_log(record, entry, self.resolver, self.changes)
            _, developer_dir, model_dir = datastore_path_components(
                self.output_dir.name,
                log.model_info.id,
                log.model_info.developer,
            )
        except (ValueError, TypeError) as exc:
            self._fail(entry, str(exc), record)
            return None

        route = (developer_dir, model_dir)
        owner = self.route_owners.setdefault(route, log.model_info.id)
        if owner != log.model_info.id:
            self._fail(
                entry,
                f'model id {log.model_info.id!r} routes to the same directory '
                f'as {owner!r}',
                record,
            )
            return None
        first = self.evaluation_ids.setdefault(log.evaluation_id, entry.path)
        if first != entry.path:
            self._fail(
                entry,
                f'evaluation_id {log.evaluation_id!r} also in {first}',
                record,
            )
            return None
        return EvaluationLogOutput(
            eval_log=log,
            base_dir=self.output_dir,
            developer=developer_dir,
            model_name=model_dir,
        )

    def publish(self, outputs: list[EvaluationLogOutput]) -> None:
        if outputs:
            self.written.extend(save_evaluation_logs(outputs))

    def result(self) -> SourceConversionResult[Path]:
        return SourceConversionResult(
            source_name=SOURCE_NAME,
            total_records=self.total,
            records=self.written,
            failures=self.failures,
            exclusions=self.exclusions,
        )


def _chunks(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Ingest EuroEval's EEE result records from the EuroEval/results "
            'bucket and map them onto the current schema.'
        )
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f'Collection directory to write into (default: {DEFAULT_OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--model',
        action='append',
        default=None,
        help=(
            'Only this EuroEval model id (e.g. 01-ai/Yi-1.5-34B, or with its '
            '#parameter / @revision suffix). Repeatable.'
        ),
    )
    parser.add_argument(
        '--language',
        action='append',
        default=None,
        help=(
            'Only records evaluated in this language code (e.g. da). '
            'Repeatable. Applied after download.'
        ),
    )
    parser.add_argument(
        '--input-dir',
        type=Path,
        help='Read a local mirror laid out like the bucket instead of fetching.',
    )
    parser.add_argument(
        '--save-raw-dir',
        type=Path,
        help='Also save every fetched bucket file here, laid out like the bucket.',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=DEFAULT_WORKERS,
        help=f'Parallel downloads (default: {DEFAULT_WORKERS}).',
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Skip eval-card-registry lookups; ids stay as EuroEval spells them.',
    )
    parser.add_argument(
        '--failure-report',
        type=Path,
        help='Where to write rejected records (default: beside --output-dir).',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the bucket state (updatedAt, file count, size) and exit.',
    )
    return parser.parse_args(argv)


def _report_entities(resolver: EntityResolver) -> None:
    for kind, counts in resolver.summary().items():
        print(
            f'  registry {kind}: {counts["resolved"]} resolved, '
            f'{counts["unresolved"]} unresolved',
            file=sys.stderr,
        )


def run(args: argparse.Namespace) -> SourceConversionResult[Path]:
    workers = max(1, args.workers)
    session = _session(workers)
    model_dirs = (
        {bucket_model_dir(model) for model in args.model}
        if args.model
        else None
    )
    if args.input_dir is not None:
        entries = list_local(args.input_dir, model_dirs)
    elif model_dirs is not None:
        entries = sorted(
            (
                entry
                for prefix in sorted(model_dirs)
                for entry in list_bucket(session, prefix)
            ),
            key=lambda entry: entry.path,
        )
    else:
        entries = list_bucket(session)
    print(f'{len(entries)} bucket files listed', file=sys.stderr)

    enabled = not args.no_registry_resolve
    converter = Converter(
        output_dir=args.output_dir,
        resolver=EntityResolver(
            session=session if enabled else None,
            enabled=enabled,
            snapshot=Registry(enabled=enabled),
        ),
        languages=set(args.language) if args.language else None,
    )
    history = [e for e in entries if e.path.startswith(HISTORY_PREFIX)]
    entries = [e for e in entries if not e.path.startswith(HISTORY_PREFIX)]
    converter.exclude_history(history)
    started = time.monotonic()
    for chunk in _chunks(entries, CHUNK_SIZE):
        if args.input_dir is not None:
            items = list(read_local(args.input_dir, chunk))
        else:
            items = list(download_entries(session, chunk, workers))
        if args.save_raw_dir is not None:
            for entry, content, _ in items:
                if content is not None:
                    target = args.save_raw_dir / _safe_relative(entry.path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
        converter.publish(converter.convert_chunk(items))
        print(
            f'{converter.total} read, {len(converter.written)} written, '
            f'{len(converter.failures)} failed '
            f'({time.monotonic() - started:.0f}s)',
            file=sys.stderr,
        )
    if converter.language_filtered:
        print(
            f'{converter.language_filtered} records outside --language',
            file=sys.stderr,
        )
    for change, count in sorted(converter.changes.items()):
        print(f'  mapping: {change}: {count}', file=sys.stderr)
    _report_entities(converter.resolver)
    return converter.result()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.emit_source_version:
        if args.input_dir is not None:
            print(local_version(args.input_dir))
        else:
            print(bucket_version(_session(1)))
        return 0
    result = run(args)
    print(
        f'Wrote {len(result.records)} EuroEval records to {args.output_dir}; '
        f'{len(result.failures)} failed, {len(result.exclusions)} excluded '
        f'of {result.total_records}.'
    )
    if result.failures or result.exclusions:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Failure report: {report}')
    result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

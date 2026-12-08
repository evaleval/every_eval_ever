"""Instance-level companions from the Inspect logs Epoch links to its own runs.

Each Epoch-run row names its Inspect log in the ``Logs`` column (kept on the
record as ``source_metadata.additional_details['epoch_logs']``). This module
downloads that exact URL, converts the samples with the in-tree Inspect
instance-level converter, and attaches the result as the record's
``detailed_evaluation_results``.

A companion is attached when the run completed and its model is the row's
model. Its samples are scored by the scorer that reports the record's headline
score, or by the log's first scorer when none does; which scorer was used, and
whether it matched, is recorded in the companion's ``additional_details``.
Anything else leaves the aggregate record unchanged and is reported as a
:class:`SourceRecordExclusion`, so a log that cannot be fetched never costs the
record itself.

Two things leave a record out of a run entirely, each reported as an
exclusion: its companion is already in the datastore with the same log and
scores, or the run's download budget is spent before its log is reached. Logs
are tried in an order shuffled by a per-run seed, so a later run reaches the
deferred ones.

Requires the ``inspect`` extra (``uv sync --extra inspect``).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import random
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import requests

from every_eval_ever import io as eee_io
from every_eval_ever.converters.common.metrics import infer_item_score_type
from every_eval_ever.eval_types import (
    DetailedEvaluationResults,
    DetailedTraces,
    EvaluationLog,
    EvaluationResult,
    Format,
    HashAlgorithm,
    TraceFormat,
)
from every_eval_ever.helpers import SourceRecordExclusion, raw_capture
from every_eval_ever.helpers.io import (
    datastore_output_dir,
    datastore_repo_file_path,
)
from every_eval_ever.trace_types import TraceLog

# Samples converted per call to the Inspect instance-level converter, which
# holds one call's rows in memory; SWE-bench logs run to many GB.
SAMPLES_PER_CHUNK = 100
DEFAULT_MAX_LOG_MB = 1024

# Characters JSON leaves raw inside strings but str.splitlines() breaks on;
# validators up to 0.3.0 split companion rows that way. Escaping them keeps
# every string identical once decoded.
_LINE_BREAKS = (
    ('\u2028'.encode(), b'\\u2028'),
    ('\u2029'.encode(), b'\\u2029'),
    ('\x85'.encode(), b'\\u0085'),
)


class LogUnavailable(Exception):
    """The log could not be used; the message is the exclusion reason."""


class LogDeferred(Exception):
    """The run's download budget cannot take this log."""


@dataclass
class DownloadBudget:
    """Bytes one run may download; ``None`` means no limit.

    A log is admitted while it fits in what is left, and the first log of a
    run is always admitted, so no log is too large ever to be fetched.
    """

    limit_bytes: int | None
    used: int = 0

    def admits(self, size: int) -> bool:
        return (not self.limit_bytes or self.used == 0
                or self.used + size <= self.limit_bytes)


def download_log(url: str, dest: Path, max_bytes: int | None,
                 user_agent: str, budget: DownloadBudget | None = None) -> str:
    """Stream *url* to *dest* and return its sha256.

    Raises LogUnavailable for a non-200 response or a log over *max_bytes*,
    and LogDeferred when *budget* cannot take the log's declared size.
    """
    with requests.get(url, stream=True, timeout=(30, 300),
                      headers={'User-Agent': user_agent}) as response:
        if response.status_code != 200:
            raise LogUnavailable(
                f'log not downloadable (HTTP {response.status_code})')
        declared = int(response.headers.get('Content-Length') or 0)
        if max_bytes and declared > max_bytes:
            raise LogUnavailable(
                f'log is {declared / 1e6:.0f} MB, over the '
                f'{max_bytes / 1e6:.0f} MB limit (--max-log-mb)')
        if budget is not None and not budget.admits(declared):
            raise LogDeferred(
                f'log is {declared / 1e6:,.0f} MB and '
                f'{budget.used / 1e6:,.0f} MB of this run\'s '
                f'{budget.limit_bytes / 1e6:,.0f} MB budget is used')
        digest = hashlib.sha256()
        written = 0
        with dest.open('wb') as handle:
            for chunk in response.iter_content(1 << 20):
                written += len(chunk)
                if max_bytes and written > max_bytes:
                    raise LogUnavailable(
                        f'log exceeds the {max_bytes / 1e6:.0f} MB limit '
                        '(--max-log-mb)')
                digest.update(chunk)
                handle.write(chunk)
    if budget is not None:
        budget.used += written
    return digest.hexdigest()


def _normalize_aggregate_for_comparison(data: dict) -> dict:
    """Upgrade legacy (<0.4.0) aggregates in memory so score_details.details matches."""
    from every_eval_ever.tools.migrate_v040 import (
        MigrationError,
        migrate_aggregate,
    )
    from every_eval_ever.validator.legacy_schemas import (
        is_legacy_aggregate_version,
    )

    if is_legacy_aggregate_version(data.get('schema_version')):
        try:
            return migrate_aggregate(data)
        except MigrationError:
            return data
    return data


def _aggregate_paths_from_collection_index(
    api, repo_id: str, collection: str, cache_dir: str
) -> list[str] | None:
    """Return aggregate repo paths with companions from flat/indexes/by_collection."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    index_path = f'flat/indexes/by_collection/{collection}.jsonl'
    file_exists = getattr(api, 'file_exists', None)
    if file_exists is None or not file_exists(
        repo_id, index_path, repo_type='dataset'
    ):
        return None
    try:
        local = hf_hub_download(
            repo_id, index_path, repo_type='dataset', cache_dir=cache_dir
        )
    except EntryNotFoundError:
        return None
    aggregates: list[str] = []
    for raw_line in Path(local).read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not row.get('instance_level_available'):
            continue
        target = row.get('object_path') or row.get('legacy_path')
        if isinstance(target, str) and target:
            aggregates.append(target)
    return sorted(aggregates)


def published_companions(repo_id: str, collection: str,
                         ) -> dict[str, tuple[str, list[dict]]]:
    """Map ``evaluation_id`` to (log URL, results) for published companions.

    Prefers ``flat/indexes/by_collection/<collection>.jsonl`` so moved
    companions in ``EEE_datastore_items`` are discovered without scanning
    ``data/``; falls back to listing ``data/<collection>`` when the flat index
    does not exist yet. Returns an empty mapping, with a warning, when the
    datastore cannot be read.
    """
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.hf_api import RepoFile

    try:
        api = HfApi()
        published = {}
        with tempfile.TemporaryDirectory() as cache:
            aggregates = _aggregate_paths_from_collection_index(
                api, repo_id, collection, cache
            )
            if aggregates is None:
                paths = {
                    entry.path for entry in api.list_repo_tree(
                        repo_id, path_in_repo=f'data/{collection}',
                        recursive=True, repo_type='dataset')
                    if isinstance(entry, RepoFile)
                }
                aggregates = []
                for path in sorted(paths):
                    logical = eee_io.strip_compression_suffix_text(path)
                    if not (
                        logical.endswith(eee_io.SAMPLES_SUFFIX)
                        or logical.endswith(eee_io.ITEMS_SUFFIX)
                    ):
                        continue
                    suffix = (
                        eee_io.ITEMS_SUFFIX
                        if logical.endswith(eee_io.ITEMS_SUFFIX)
                        else eee_io.SAMPLES_SUFFIX
                    )
                    agg_logical = logical[: -len(suffix)] + '.json'
                    agg_variants = eee_io.present_repo_variants(
                        agg_logical, paths
                    )
                    if agg_variants:
                        aggregates.append(agg_variants[0])

            for aggregate in aggregates:
                local = hf_hub_download(repo_id, aggregate,
                                        repo_type='dataset', cache_dir=cache)
                data = _normalize_aggregate_for_comparison(
                    json.loads(eee_io.read_eee_text(local))
                )
                url = ((data.get('source_metadata') or {})
                       .get('additional_details') or {}).get('epoch_logs')
                if url:
                    published[data['evaluation_id']] = (
                        url, _results(data['evaluation_results']))
    except Exception as exc:  # any Hub failure: fetch as if nothing published
        print(f'warning: could not read published companions from '
              f'{repo_id}: {type(exc).__name__}: {exc}')
        return {}
    return published


def _results(results: list) -> list[dict]:
    return [
        (r if isinstance(r, EvaluationResult)
         else EvaluationResult.model_validate(r))
        .model_dump(mode='json', exclude_none=True)
        for r in results
    ]


def _decimals(value: float) -> int:
    text = repr(value)
    return 0 if 'e' in text else len(text.partition('.')[2])


def matching_scorers(header, score: float, percent: bool) -> list[str]:
    """Scorers with a metric equal to *score*, exactly or at its precision.

    Epoch publishes some scores rounded; a rounded value counts only when it
    keeps at least three decimals, so ``0.8`` does not vouch for ``0.837``.
    """
    places = _decimals(score)
    names = []
    for scorer in (header.results.scores if header.results else []):
        for metric_name, metric in scorer.metrics.items():
            if metric_name in ('stderr', 'std', 'var'):
                continue
            value = metric.value
            if not isinstance(value, (int, float)):
                continue
            value = value * 100 if percent else value
            if abs(value - score) <= 1e-9 or (
                places >= 3 and round(value, places) == score
            ):
                names.append(scorer.name)
                break
    return names


def _headline_metrics(header, scorer: str) -> dict[str, float]:
    for score in (header.results.scores if header.results else []):
        if score.name == scorer:
            return {
                name: metric.value for name, metric in score.metrics.items()
                if isinstance(metric.value, (int, float))
            }
    return {}


def choose_scorer(header, score: float, percent: bool) -> tuple[str, bool]:
    """Return the scorer for the companion and whether it reports *score*.

    The first scorer that reports *score*, else the log's first scorer.
    Raises LogUnavailable when the log has no scorer.
    """
    matches = matching_scorers(header, score, percent)
    if matches:
        return matches[0], True
    scores = header.results.scores if header.results else []
    if not scores:
        raise LogUnavailable('log has no scorer')
    return scores[0].name, False


def _same_model(log_model: str, epoch_version: str,
                split_variant: Callable[[str], tuple[str, str | None]]) -> bool:
    base = split_variant(epoch_version)[0]
    return (log_model.rsplit('/', 1)[-1].casefold()
            == base.rsplit('/', 1)[-1].casefold())


def _reductions(path: Path, header=None):
    """Return single-epoch reductions from *path*, or ``None`` for multi-epoch logs.

    Inspect reductions aggregate across epochs, so they must not be applied to
    individual rollout rows when a log has multiple epochs (including when
    samples are streamed in chunks that may contain only one epoch per sample).
    """
    from inspect_ai.log import EvalSampleReductions

    epochs = getattr(
        getattr(getattr(header, 'eval', None), 'config', None),
        'epochs',
        None,
    )
    if epochs is not None and epochs > 1:
        return None

    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if 'reductions.json' not in names:
            return None
        for meta_name in ('header.json', '_journal/start.json'):
            if meta_name in names:
                meta = json.loads(archive.read(meta_name))
                meta_epochs = (
                    (meta.get('eval') or {}).get('config') or {}
                ).get('epochs')
                if meta_epochs is not None and meta_epochs > 1:
                    return None
                break
        for name in names:
            if (
                name.startswith('samples/')
                and name.endswith('.json')
                and not name.endswith('_epoch_1.json')
            ):
                return None
        data = json.loads(archive.read('reductions.json'))
    return [EvalSampleReductions.model_validate(item) for item in data]


def _escape_line_breaks(content: bytes) -> bytes:
    for raw, escaped in _LINE_BREAKS:
        content = content.replace(raw, escaped)
    return content


def _write_companions(
    log_path: Path,
    record: EvaluationLog,
    scorer: str,
    dest: Path,
    *,
    traces_dest: Path | None = None,
    header=None,
) -> tuple[int, str, int, str | None]:
    """Stream samples (and traces when multi-call/agentic) from *log_path*."""
    from inspect_ai.log import read_eval_log_samples

    from every_eval_ever.converters.inspect.instance_level_adapter import (
        InspectInstanceLevelDataAdapter,
    )
    from every_eval_ever.converters.inspect.trace_adapter import (
        is_multi_call_run,
        trace_row,
    )

    result = record.evaluation_results[0]
    reductions = _reductions(log_path, header=header)
    rows = 0
    trace_rows = 0
    has_multi_call = False
    samples_digest = hashlib.sha256()
    traces_digest = hashlib.sha256()

    eval_spec = getattr(header, 'eval', None)
    plan = getattr(header, 'plan', None)
    agent_name = (
        getattr(eval_spec, 'solver', None)
        or getattr(plan, 'name', None)
        or 'unknown'
    )
    default_model = getattr(eval_spec, 'model', None)
    packages = getattr(eval_spec, 'packages', None) or {}
    inspect_version = (
        packages.get('inspect_ai') or packages.get('inspect-ai') or 'unknown'
    )
    agent_extra = {
        'eval_library': 'inspect_ai',
        'eval_library_version': str(inspect_version),
    }

    with (
        tempfile.TemporaryDirectory() as scratch,
        dest.open('wb') as out,
        (
            traces_dest.open('wb')
            if traces_dest is not None
            else contextlib.nullcontext()
        ) as traces_out,
    ):
        converter = InspectInstanceLevelDataAdapter(
            evaluation_id=record.evaluation_id,
            file_basename='chunk',
            format=Format.jsonl.value,
            hash_algorithm=HashAlgorithm.sha256.value,
            evaluation_dir=scratch,
        )

        def flush(batch):
            nonlocal has_multi_call, trace_rows
            # the converter announces every file it writes; one log is many
            with contextlib.redirect_stdout(io.StringIO()):
                path, count = converter.convert_instance_level_logs(
                    result.evaluation_name, record.model_info.id, batch,
                    reductions, {scorer: [result.evaluation_result_id]},
                )
            content = _escape_line_breaks(Path(path).read_bytes())
            out.write(content)
            samples_digest.update(content)

            if traces_out is not None:
                if not has_multi_call and is_multi_call_run(batch):
                    has_multi_call = True
                for sample in batch:
                    row = trace_row(
                        sample,
                        evaluation_id=record.evaluation_id,
                        evaluation_name=result.evaluation_name,
                        model_id=record.model_info.id,
                        agent_name=agent_name,
                        agent_version='unknown',
                        default_model=default_model,
                        agent_extra=agent_extra,
                        scorer_emissions=lambda _s: [
                            (result.evaluation_result_id, scorer)
                        ],
                        parse_score=lambda value: (
                            converter._parse_score_value(value)[0]
                        ),
                    )
                    if row is None:
                        continue
                    validated = TraceLog.model_validate(row)
                    payload = _escape_line_breaks(
                        (
                            json.dumps(
                                validated.model_dump(
                                    mode='json', exclude_none=True
                                ),
                                ensure_ascii=False,
                                allow_nan=False,
                            )
                            + '\n'
                        ).encode('utf-8')
                    )
                    traces_out.write(payload)
                    traces_digest.update(payload)
                    trace_rows += 1
            return count

        batch = []
        for sample in read_eval_log_samples(log_path):
            batch.append(sample)
            if len(batch) == SAMPLES_PER_CHUNK:
                rows += flush(batch)
                batch = []
        if batch:
            rows += flush(batch)

    if traces_dest is not None and (not has_multi_call or trace_rows == 0):
        traces_dest.unlink(missing_ok=True)
        return rows, samples_digest.hexdigest(), 0, None
    return (
        rows,
        samples_digest.hexdigest(),
        trace_rows,
        traces_digest.hexdigest() if traces_dest is not None else None,
    )


def write_companion(log_path: Path, record: EvaluationLog, scorer: str,
                    dest: Path) -> int:
    """Convert every sample of *log_path* into JSONL rows at *dest*."""
    rows, _, _, _ = _write_companions(log_path, record, scorer, dest)
    return rows


def _companion_scores(path: Path):
    """Yield ``evaluation.score`` of every row of the companion at *path*."""
    with path.open('rb') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)['evaluation']['score']


def attach_one(record: EvaluationLog, file_uuid: str, staged_root: Path,
               collection: str, workdir: Path, *, max_bytes: int | None,
               user_agent: str,
               split_variant: Callable[[str], tuple[str, str | None]],
               budget: DownloadBudget | None = None,
               ) -> EvaluationLog:
    """Return *record* with its companion attached.

    Raises LogUnavailable when the log cannot be used and LogDeferred when
    *budget* cannot take it.
    """
    from inspect_ai.log import read_eval_log

    url = record.source_metadata.additional_details['epoch_logs']
    log_path = workdir / f'{file_uuid}.eval'
    try:
        try:
            digest = download_log(url, log_path, max_bytes, user_agent,
                                  budget)
        except requests.RequestException as exc:
            raise LogUnavailable(
                f'log download failed: {type(exc).__name__}') from exc
        raw_capture.record_pointer(
            kind='inspect_log', reference=url, revision=f'sha256:{digest}',
            url=url, label=record.evaluation_id,
        )
        try:
            header = read_eval_log(log_path, header_only=True)
        except Exception as exc:  # any unreadable archive
            raise LogUnavailable(
                f'log unreadable: {type(exc).__name__}: {exc}') from exc
        if header.status != 'success':
            raise LogUnavailable(f'log status is {header.status!r}')
        version = record.model_info.additional_details['epoch_model_version']
        if not _same_model(header.eval.model, version, split_variant):
            raise LogUnavailable(
                f'log model {header.eval.model!r} is not the row model '
                f'{version!r}')
        result = record.evaluation_results[0]
        scorer, matched = choose_scorer(
            header, result.score_details.score,
            result.metric_config.metric_unit == 'percent')
        name = f'{file_uuid}_samples.jsonl'
        traces_name = f'{file_uuid}_traces.jsonl'
        model_id = record.model_info.id
        developer = record.model_info.developer
        out_dir = datastore_output_dir(
            staged_root, collection, model_id, developer)
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / name
        traces_dest = out_dir / traces_name
        try:
            rows, samples_sha, trace_rows, traces_sha = _write_companions(
                log_path,
                record,
                scorer,
                dest,
                traces_dest=traces_dest,
                header=header,
            )
        except Exception as exc:  # a malformed sample in Epoch's log
            dest.unlink(missing_ok=True)
            traces_dest.unlink(missing_ok=True)
            raise LogUnavailable(
                f'log samples unreadable: {type(exc).__name__}: {exc}'
            ) from exc
        if rows == 0:
            dest.unlink(missing_ok=True)
            traces_dest.unlink(missing_ok=True)
            raise LogUnavailable('log has no samples')
        detailed = DetailedEvaluationResults(
            format=Format.jsonl,
            file_path=datastore_repo_file_path(
                collection, model_id, developer, name),
            item_score_type=infer_item_score_type(_companion_scores(dest)),
            hash_algorithm=HashAlgorithm.sha256,
            checksum=samples_sha,
            total_rows=rows,
            additional_details={
                'epoch_log_scorer': scorer,
                'epoch_log_score_matches_published': str(matched).lower(),
                'epoch_log_scorer_metrics': json.dumps(
                    _headline_metrics(header, scorer), sort_keys=True),
            },
        )
        updates: dict[str, object] = {'detailed_evaluation_results': detailed}
        if trace_rows > 0 and traces_sha is not None:
            updates['detailed_traces'] = DetailedTraces(
                format=Format.jsonl,
                file_path=datastore_repo_file_path(
                    collection, model_id, developer, traces_name
                ),
                trace_format=TraceFormat.ATIF,
                hash_algorithm=HashAlgorithm.sha256,
                checksum=traces_sha,
                total_rows=trace_rows,
            )
        return record.model_copy(update=updates)
    finally:
        log_path.unlink(missing_ok=True)


def attach_instance_level(
    records: list[EvaluationLog], file_uuids: list[str], staged_root: Path,
    collection: str, *, max_bytes: int | None, user_agent: str,
    split_variant: Callable[[str], tuple[str, str | None]],
    budget: DownloadBudget | None = None,
    published: dict[str, tuple[str, list[dict]]] | None = None,
    seed: str = '',
) -> tuple[list[EvaluationLog], list[str], list[SourceRecordExclusion]]:
    """Attach companions to every Epoch-run record that links a log.

    Returns the records to publish, their file UUIDs, and the exclusions.
    Records left out (already published, or deferred by *budget*) are
    reported as exclusions, never returned.
    """
    published = published or {}
    kept: dict[int, EvaluationLog] = {}
    skipped: list[SourceRecordExclusion] = []
    candidates = []
    for index, record in enumerate(records):
        details = record.source_metadata.additional_details or {}
        url = details.get('epoch_logs')
        if details.get('epoch_score_origin') != 'epoch_run' or not url:
            kept[index] = record
        elif published.get(record.evaluation_id) == (
            url, _results(record.evaluation_results)
        ):
            skipped.append(SourceRecordExclusion(
                source_ref=f'{record.evaluation_id}#inspect-log',
                reason='already published with its instance-level companion',
                source_record={'url': url},
            ))
        else:
            candidates.append(index)
    random.Random(seed).shuffle(candidates)
    with tempfile.TemporaryDirectory() as workdir:
        for index in candidates:
            record = records[index]
            url = record.source_metadata.additional_details['epoch_logs']
            try:
                kept[index] = attach_one(
                    record, file_uuids[index], staged_root, collection,
                    Path(workdir), max_bytes=max_bytes,
                    user_agent=user_agent, split_variant=split_variant,
                    budget=budget,
                )
            except LogDeferred as exc:
                skipped.append(SourceRecordExclusion(
                    source_ref=f'{record.evaluation_id}#inspect-log',
                    reason=f'deferred to a later run: {exc}',
                    source_record={'url': url},
                ))
            except LogUnavailable as exc:
                kept[index] = record
                skipped.append(SourceRecordExclusion(
                    source_ref=f'{record.evaluation_id}#inspect-log',
                    reason=f'no instance-level companion: {exc}',
                    source_record={'url': url},
                ))
    order = sorted(kept)
    return ([kept[i] for i in order], [file_uuids[i] for i in order],
            skipped)

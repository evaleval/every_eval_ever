"""Offline tests for Epoch AI instance-level companions (Inspect logs)."""
from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip(
    'inspect_ai', reason='inspect extra not installed (uv sync --extra inspect)'
)

from inspect_ai.log import read_eval_log, write_eval_log  # noqa: E402

from every_eval_ever.adapters.epoch_ai import (  # noqa: E402
    adapter,
    instance_level,
)
from every_eval_ever.helpers import SourceRecordsError  # noqa: E402
from every_eval_ever.validator import validate_file  # noqa: E402

FIXTURES = Path(__file__).parent / 'fixtures' / 'epoch_ai'
INSPECT_LOG = Path(__file__).parent / 'data' / 'inspect' / 'data_arc_qwen.json'
LOG_URL = 'https://logs.example/inspect_ai_logs/qwenrun.eval'
PRIVATE_URL = 'https://logs.example/inspect_ai_logs/private.eval'
SCORE = '0.3333333333333333'  # the fixture log's choice/accuracy


def _eval_bytes(tmp_path: Path) -> bytes:
    log = read_eval_log(INSPECT_LOG)
    log.eval.model = 'ollama/qwen2.5-0.5b'
    log.samples[0].input = 'Which one? Pick a letter.'
    path = tmp_path / 'qwenrun.eval'
    write_eval_log(log, path)
    return path.read_bytes()


def _zip_with_rows(rows: list[dict[str, str]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for path in sorted(FIXTURES.glob('*.csv')):
            data = path.read_text()
            if path.name == 'gpqa_diamond.csv':
                header = next(csv.reader(io.StringIO(data)))
                out = io.StringIO()
                writer = csv.DictWriter(out, header, lineterminator='\n')
                writer.writerows({**dict.fromkeys(header, ''), **row}
                                 for row in rows)
                data = data.rstrip('\n') + '\n' + out.getvalue()
            archive.writestr(path.name, data)
    return buffer.getvalue()


def _row(run_id: str, score: str, logs: str) -> dict[str, str]:
    return {'Model version': 'qwen2.5-0.5b', 'Organization': 'Alibaba',
            'mean_score': score, 'Best score (across scorers)': score,
            'Logs': logs, 'id': run_id}


class _Response:
    def __init__(self, status: int, body: bytes = b''):
        self.status_code, self.body = status, body
        self.headers = {'Content-Length': str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, size):
        for start in range(0, len(self.body), size):
            yield self.body[start:start + size]


def _validate(root: Path, path: Path):
    import hashlib

    from every_eval_ever import io as eee_io

    available = frozenset(
        p.relative_to(root).as_posix()
        for subdir in (root / 'data', root / 'flat' / 'objects')
        if subdir.is_dir()
        for p in eee_io.iter_eee_results([subdir])
    )
    aggregates_by_run_uuid: dict[str, list[str]] = {}
    if (root / 'data').is_dir():
        for agg in eee_io.iter_eee_results([root / 'data']):
            if eee_io.is_eee_result(agg) == 'aggregate':
                data = json.loads(eee_io.read_eee_text(agg))
                run_uuid = data.get('run_uuid')
                if isinstance(run_uuid, str):
                    aggregates_by_run_uuid.setdefault(run_uuid, []).append(
                        agg.relative_to(root).as_posix()
                    )

    return validate_file(
        path,
        repo_path=path.relative_to(root).as_posix(),
        available_files=available,
        read_repo_file=lambda f: eee_io.read_eee_text(root / f),
        hash_repo_file=lambda f: hashlib.sha256((root / f).read_bytes()).hexdigest(),
        aggregates_by_run_uuid=aggregates_by_run_uuid,
        run_semantic_checks=True,
    )


def test_instance_level_attaches_every_usable_log(
    tmp_path, monkeypatch,
):
    body = _eval_bytes(tmp_path)
    monkeypatch.setattr(
        instance_level.requests, 'get',
        lambda url, **kw: _Response(200, body) if url == LOG_URL
        else _Response(403))
    archive = tmp_path / 'benchmark_data.zip'
    archive.write_bytes(_zip_with_rows([
        _row('qwenrun', SCORE, LOG_URL),
        _row('otherrun', '0.5', LOG_URL),       # log does not give 0.5
        _row('privaterun', '0.25', PRIVATE_URL),  # 403
    ]))
    out = tmp_path / 'data' / adapter.COLLECTION
    args = adapter.parse_args(['--output-dir', str(out), '--instance-level'])
    args.input = archive
    with pytest.raises(SourceRecordsError):  # the fixture has failing rows
        adapter.run(args)

    aggregates = {
        json.loads(p.read_text())['evaluation_id'].split('/')[3]: p
        for p in out.glob('*/*/*.json')}
    from every_eval_ever import io as eee_io

    attached = aggregates['qwenrun']
    record = json.loads(attached.read_text())
    detailed = record['detailed_evaluation_results']
    samples = tmp_path / detailed['file_path']
    assert detailed['total_rows'] == 3
    assert detailed['item_score_type'] == 'binary'
    raw_samples_text = eee_io.read_eee_text(samples)
    rows = [json.loads(line) for line in raw_samples_text.split('\n')
            if line]
    assert {r['evaluation_id'] for r in rows} == {record['evaluation_id']}
    assert {r['evaluation_result_id'] for r in rows} == {'gpqa-diamond'}
    # escaped on disk, identical once decoded
    assert ' ' not in raw_samples_text
    assert any(' ' in r['input']['raw'] for r in rows)
    details = dict(detailed['additional_details'])
    metrics = json.loads(details.pop('epoch_log_scorer_metrics'))
    assert metrics['accuracy'] == float(SCORE)
    assert 'stderr' in metrics
    assert details == {
        'epoch_log_scorer': 'choice',
        'epoch_log_score_matches_published': 'true',
    }
    for path in (attached, samples):
        report = _validate(tmp_path, path)
        assert report.valid, report.errors
        assert not report.warnings, report.warnings

    # a log that does not reproduce the published score is attached, marked
    unmatched = aggregates['otherrun']
    detailed = json.loads(unmatched.read_text())['detailed_evaluation_results']
    assert detailed['total_rows'] == 3
    assert detailed['additional_details']['epoch_log_scorer'] == 'choice'
    assert detailed['additional_details'][
        'epoch_log_score_matches_published'] == 'false'
    for path in (unmatched, tmp_path / detailed['file_path']):
        report = _validate(tmp_path, path)
        assert report.valid, report.errors
        assert not report.warnings, report.warnings

    # a skipped log costs no record
    assert json.loads(aggregates['privaterun'].read_text()).get(
        'detailed_evaluation_results') is None
    report = json.loads(
        (tmp_path / 'adapter_reports' / f'{adapter.COLLECTION}_failures.json')
        .read_text())
    reasons = [e['reason'] for e in report['excluded_records']
               if e['source_ref'].endswith('#inspect-log')]
    assert reasons == [
        'no instance-level companion: log not downloadable (HTTP 403)',
    ]


def test_without_the_flag_no_log_is_fetched(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError('fetched a log without --instance-level')

    monkeypatch.setattr(instance_level.requests, 'get', refuse)
    archive = tmp_path / 'benchmark_data.zip'
    archive.write_bytes(_zip_with_rows([_row('qwenrun', SCORE, LOG_URL)]))
    args = adapter.parse_args(
        ['--output-dir', str(tmp_path / 'data' / adapter.COLLECTION)])
    args.input = archive
    with pytest.raises(SourceRecordsError):
        adapter.run(args)
    assert not list(tmp_path.glob('data/*/*/*/*_samples.jsonl'))


def test_oversized_log_is_skipped_before_download(tmp_path, monkeypatch):
    monkeypatch.setattr(instance_level.requests, 'get',
                        lambda url, **kw: _Response(200, b'x' * 2_000_001))
    with pytest.raises(instance_level.LogUnavailable, match='over the'):
        instance_level.download_log(
            LOG_URL, tmp_path / 'x.eval', 1_000_000, 'test')
    assert not (tmp_path / 'x.eval').exists()


def _header(*metrics: dict[str, float]):
    return SimpleNamespace(results=SimpleNamespace(scores=[
        SimpleNamespace(name=f's{i}', metrics={
            k: SimpleNamespace(value=v) for k, v in m.items()})
        for i, m in enumerate(metrics)]))


@pytest.mark.parametrize(('score', 'metrics', 'expected'), [
    (0.7575757575757576, {'accuracy': 0.7575757575757576}, ['s0']),
    (0.787, {'accuracy': 0.7867494824016563}, ['s0']),  # rounded, 3 places
    (0.8, {'accuracy': 0.8372093023255814}, []),        # 1 place vouches nothing
    (0.933, {'accuracy': 0.936397147691564}, []),
    (0.015, {'stderr': 0.015}, []),                      # stderr is not a score
    (41.8, {'accuracy': 0.418}, ['s0']),                 # percent column
])
def test_matching_scorers(score, metrics, expected):
    assert instance_level.matching_scorers(
        _header(metrics), score, percent=score > 1) == expected


@pytest.mark.parametrize(('score', 'metrics', 'expected'), [
    (0.5, [{'accuracy': 0.5}], ('s0', True)),
    (0.5, [{'accuracy': 0.4}, {'accuracy': 0.5}], ('s1', True)),
    (0.5, [{'accuracy': 0.5}, {'accuracy': 0.5}], ('s0', True)),
    (0.8, [{'accuracy': 0.837}, {'accuracy': 0.1}], ('s0', False)),
])
def test_choose_scorer(score, metrics, expected):
    assert instance_level.choose_scorer(
        _header(*metrics), score, percent=False) == expected


def test_choose_scorer_needs_a_scorer():
    with pytest.raises(instance_level.LogUnavailable, match='no scorer'):
        instance_level.choose_scorer(_header(), 0.5, percent=False)


def _records_with_logs(tmp_path, rows):
    archive = _zip_with_rows(rows)
    dataset = adapter.load_zip(archive, 'fixture')
    result = adapter.convert(dataset, '0', adapter.Registry(enabled=False))
    return [r for r in result.records
            if (r.source_metadata.additional_details or {}).get('epoch_logs')]


def _attach(tmp_path, records, **kw):
    uuids = [f'00000000-0000-4000-8000-{i:012d}' for i in range(len(records))]
    return instance_level.attach_instance_level(
        records, uuids, tmp_path / 'staged', adapter.COLLECTION,
        max_bytes=None, user_agent='test',
        split_variant=adapter.split_variant, **kw)


def test_budget_defers_logs_past_the_first_and_leaves_them_out(
    tmp_path, monkeypatch,
):
    body = _eval_bytes(tmp_path)
    fetched = []

    def get(url, **kw):
        fetched.append(url)
        return _Response(200, body)

    monkeypatch.setattr(instance_level.requests, 'get', get)
    urls = [f'https://logs.example/inspect_ai_logs/run{i}.eval'
            for i in range(3)]
    records = _records_with_logs(tmp_path, [
        _row(f'run{i}', SCORE, url) for i, url in enumerate(urls)])
    budget = instance_level.DownloadBudget(len(body) + 1)

    kept, uuids, skipped = _attach(tmp_path, records, budget=budget,
                                   seed='x')

    assert budget.used == len(body)  # the first log only
    assert len(kept) == len(uuids) == 1
    assert kept[0].detailed_evaluation_results is not None
    deferred = [e for e in skipped
                if e.reason.startswith('deferred to a later run')]
    assert len(deferred) == 2
    assert {e.source_record['url'] for e in deferred} | {
        kept[0].source_metadata.additional_details['epoch_logs']
    } == set(urls)


def test_first_log_is_admitted_whatever_its_size():
    budget = instance_level.DownloadBudget(10)
    assert budget.admits(10**12)
    budget.used = 5
    assert budget.admits(5)
    assert not budget.admits(6)
    assert instance_level.DownloadBudget(None).admits(10**12)


def test_seed_sets_the_order_logs_are_tried(tmp_path, monkeypatch):
    def order(seed):
        seen = []
        monkeypatch.setattr(
            instance_level.requests, 'get',
            lambda url, **kw: seen.append(url) or _Response(403))
        _attach(tmp_path, records, seed=seed)
        return seen

    records = _records_with_logs(tmp_path, [
        _row(f'run{i}', SCORE, f'https://logs.example/run{i}.eval')
        for i in range(8)])
    assert order('2026-11-29') == order('2026-11-29')
    assert sorted(order('a')) == sorted(order('b'))
    assert order('a') != order('b')


def test_published_companions_are_left_out_without_a_download(
    tmp_path, monkeypatch,
):
    def refuse(*args, **kwargs):
        raise AssertionError('downloaded a published log')

    monkeypatch.setattr(instance_level.requests, 'get', refuse)
    records = _records_with_logs(tmp_path, [_row('qwenrun', SCORE, LOG_URL)])
    record = records[0]
    published = {record.evaluation_id: (
        LOG_URL, instance_level._results(record.evaluation_results))}

    kept, _, skipped = _attach(tmp_path, records, published=published)

    assert kept == []
    assert [e.reason for e in skipped] == [
        'already published with its instance-level companion']


@pytest.mark.parametrize('change', ['url', 'score'])
def test_a_changed_log_or_score_is_fetched_again(
    tmp_path, monkeypatch, change,
):
    monkeypatch.setattr(instance_level.requests, 'get',
                        lambda url, **kw: _Response(403))
    records = _records_with_logs(tmp_path, [_row('qwenrun', SCORE, LOG_URL)])
    record = records[0]
    results = instance_level._results(record.evaluation_results)
    if change == 'score':
        results[0]['score_details']['score'] = 0.9
    url = PRIVATE_URL if change == 'url' else LOG_URL
    kept, _, skipped = _attach(
        tmp_path, records, published={record.evaluation_id: (url, results)})

    assert kept == records
    assert [e.reason for e in skipped] == [
        'no instance-level companion: log not downloadable (HTTP 403)']


def test_published_companions_reads_aggregates_beside_samples(
    tmp_path, monkeypatch,
):
    from huggingface_hub.hf_api import RepoFile, RepoFolder

    records = _records_with_logs(tmp_path, [_row('qwenrun', SCORE, LOG_URL)])
    payload = json.loads(records[0].model_dump_json(exclude_none=True))
    base = f'data/{adapter.COLLECTION}/alibaba/qwen2.5-0.5b'
    (tmp_path / 'agg.json').write_text(json.dumps(payload))
    entries = [
        RepoFolder(path=base, oid='0'),
        RepoFile(path=f'{base}/a.json', size=1, oid='1'),
        RepoFile(path=f'{base}/a_samples.jsonl', size=1, oid='2'),
        RepoFile(path=f'{base}/b.json', size=1, oid='3'),  # no samples
    ]
    downloaded = []

    class Api:
        def list_repo_tree(self, *args, **kwargs):
            return iter(entries)

    def download(repo_id, filename, **kwargs):
        downloaded.append(filename)
        return str(tmp_path / 'agg.json')

    monkeypatch.setattr('huggingface_hub.HfApi', Api)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)

    published = instance_level.published_companions('o/r', adapter.COLLECTION)

    assert downloaded == [f'{base}/a.json']
    assert published == {records[0].evaluation_id: (
        LOG_URL, instance_level._results(records[0].evaluation_results))}


def test_published_companions_handles_compressed_files(tmp_path, monkeypatch):
    from huggingface_hub.hf_api import RepoFile

    from every_eval_ever import io as eee_io

    records = _records_with_logs(tmp_path, [_row('qwenrun', SCORE, LOG_URL)])
    payload = records[0].model_dump_json(exclude_none=True).encode('utf-8')
    base = f'data/{adapter.COLLECTION}/alibaba/qwen2.5-0.5b'
    agg_gz = tmp_path / 'agg.json.gz'
    agg_gz.write_bytes(eee_io.compress_bytes(payload, 'gz'))
    entries = [
        RepoFile(path=f'{base}/a.json.gz', size=1, oid='1'),
        RepoFile(path=f'{base}/a_samples.jsonl.gz', size=1, oid='2'),
    ]

    class Api:
        def list_repo_tree(self, *args, **kwargs):
            return iter(entries)

    monkeypatch.setattr('huggingface_hub.HfApi', Api)
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download',
        lambda repo_id, filename, **kwargs: str(agg_gz),
    )

    published = instance_level.published_companions('o/r', adapter.COLLECTION)

    assert published == {
        records[0].evaluation_id: (
            LOG_URL,
            instance_level._results(records[0].evaluation_results),
        )
    }


def test_unreadable_datastore_means_nothing_is_skipped(monkeypatch, capsys):
    class Api:
        def list_repo_tree(self, *args, **kwargs):
            raise OSError('offline')

    monkeypatch.setattr('huggingface_hub.HfApi', Api)
    assert instance_level.published_companions('o/r', 'c') == {}
    assert 'could not read published companions' in capsys.readouterr().out


def test_agentic_log_attaches_samples_and_traces(tmp_path, monkeypatch):
    gaia_log = (
        Path(__file__).parent
        / 'data'
        / 'inspect'
        / '2026-02-07T11-26-57+00-00_gaia_4V8zHbbRKpU5Yv2BMoBcjE.json'
    )
    log = read_eval_log(gaia_log)
    log.eval.model = 'ollama/qwen2.5-0.5b'
    eval_file = tmp_path / 'gaia.eval'
    write_eval_log(log, eval_file)
    body = eval_file.read_bytes()

    monkeypatch.setattr(
        instance_level.requests,
        'get',
        lambda url, **kw: _Response(200, body)
        if url == LOG_URL
        else _Response(403),
    )
    archive = tmp_path / 'benchmark_data.zip'
    archive.write_bytes(_zip_with_rows([_row('gaiarun', '0.0', LOG_URL)]))
    out = tmp_path / 'data' / adapter.COLLECTION
    args = adapter.parse_args(['--output-dir', str(out), '--instance-level'])
    args.input = archive
    with pytest.raises(SourceRecordsError):
        adapter.run(args)

    aggregates = {
        json.loads(p.read_text())['evaluation_id'].split('/')[3]: p
        for p in out.glob('*/*/*.json')
    }
    attached = aggregates['gaiarun']
    record = json.loads(attached.read_text())
    assert record['detailed_evaluation_results']['total_rows'] > 0
    assert record['detailed_traces']['trace_format'] == 'ATIF'
    assert record['detailed_traces']['total_rows'] > 0

    samples = tmp_path / record['detailed_evaluation_results']['file_path']
    traces = tmp_path / record['detailed_traces']['file_path']
    assert samples.is_file()
    assert traces.is_file()
    for path in (attached, samples, traces):
        report = _validate(tmp_path, path)
        assert report.valid, report.errors
        assert not report.warnings, report.warnings


def test_multi_epoch_agentic_log_preserves_per_rollout_scores_across_chunks(
    tmp_path, monkeypatch
):
    from inspect_ai.log import EvalSampleReductions, EvalSampleScore

    gaia_log = (
        Path(__file__).parent
        / 'data'
        / 'inspect'
        / '2026-02-07T11-26-57+00-00_gaia_4V8zHbbRKpU5Yv2BMoBcjE.json'
    )
    log = read_eval_log(gaia_log)
    log.eval.model = 'ollama/qwen2.5-0.5b'
    log.eval.config.epochs = 3
    base = log.samples[0]
    scorer_name = next(iter(base.scores))
    rollouts = []
    for epoch, value in ((1, 'I'), (2, 'C'), (3, 'C')):
        copy = base.model_copy(deep=True)
        copy.epoch = epoch
        copy.uuid = None
        copy.scores[scorer_name].value = value
        rollouts.append(copy)
    log.samples = rollouts
    log.eval.dataset.sample_ids = [base.id]
    log.eval.dataset.samples = 1
    if log.results is not None:
        log.results.total_samples = len(rollouts)
        log.results.completed_samples = len(rollouts)
    log.reductions = [
        EvalSampleReductions(
            scorer=scorer_name,
            reducer='mean',
            samples=[
                EvalSampleScore(
                    sample_id=base.id,
                    value=2 / 3,
                )
            ],
        )
    ]
    eval_file = tmp_path / 'gaia_multi_epoch.eval'
    write_eval_log(log, eval_file)
    assert instance_level._reductions(eval_file) is None
    body = eval_file.read_bytes()

    # Force one sample per chunk so each flush sees a single epoch.
    monkeypatch.setattr(instance_level, 'SAMPLES_PER_CHUNK', 1)
    monkeypatch.setattr(
        instance_level.requests,
        'get',
        lambda url, **kw: (
            _Response(200, body) if url == LOG_URL else _Response(403)
        ),
    )
    archive = tmp_path / 'benchmark_data.zip'
    archive.write_bytes(_zip_with_rows([_row('gaiamulti', '0.0', LOG_URL)]))
    out = tmp_path / 'data' / adapter.COLLECTION
    args = adapter.parse_args(['--output-dir', str(out), '--instance-level'])
    args.input = archive
    with pytest.raises(SourceRecordsError):
        adapter.run(args)

    aggregates = {
        json.loads(p.read_text())['evaluation_id'].split('/')[3]: p
        for p in out.glob('*/*/*.json')
    }
    attached = aggregates['gaiamulti']
    record = json.loads(attached.read_text())
    assert record['detailed_evaluation_results']['item_score_type'] == 'binary'
    assert record['detailed_evaluation_results']['total_rows'] == 3
    assert record['detailed_traces']['total_rows'] == 3

    from every_eval_ever import io as eee_io

    samples = tmp_path / record['detailed_evaluation_results']['file_path']
    traces = tmp_path / record['detailed_traces']['file_path']
    sample_rows = [
        json.loads(line)
        for line in eee_io.iter_eee_text_lines(samples)
        if line.strip()
    ]
    trace_rows = [
        json.loads(line)
        for line in eee_io.iter_eee_text_lines(traces)
        if line.strip()
    ]

    sample_scores = sorted(
        (row['sample_id'], row['rollout_id'], row['evaluation']['score'])
        for row in sample_rows
    )
    trace_scores = sorted(
        (row['sample_id'], row['rollout_id'], row['scores'][0]['score'])
        for row in trace_rows
    )
    expected = [
        (str(base.id), '1', 0.0),
        (str(base.id), '2', 1.0),
        (str(base.id), '3', 1.0),
    ]
    assert sample_scores == expected
    assert trace_scores == expected
    for path in (attached, samples, traces):
        report = _validate(tmp_path, path)
        assert report.valid, report.errors
        assert not report.warnings, report.warnings

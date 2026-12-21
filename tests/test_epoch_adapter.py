"""Offline tests for the Epoch AI Benchmarking Hub adapter."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from every_eval_ever.adapters.epoch_ai import adapter
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers import SourceRecordsError

FIXTURES = Path(__file__).parent / 'fixtures' / 'epoch_ai'


@pytest.fixture(scope='module')
def zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for path in sorted(FIXTURES.glob('*.csv')):
            archive.writestr(
                zipfile.ZipInfo(path.name, (2026, 11, 13, 0, 0, 0)),
                path.read_bytes(),
            )
    return buffer.getvalue()


@pytest.fixture(scope='module')
def result(zip_bytes):
    dataset = adapter.load_zip(zip_bytes, 'fixture')
    return adapter.convert(dataset, '1.0', adapter.Registry())


def _by_version(result, benchmark):
    return {
        log.model_info.additional_details['epoch_model_version']: log
        for log in result.records
        if log.evaluation_results[0].evaluation_result_id == benchmark
    }


def test_row_accounting(result):
    # 3 gpqa + 3 aider + 4 mmlu + 2 os_world
    assert result.total_records == 12
    assert len(result.records) + len(result.failures) == 12
    reasons = {f.source_ref: f.reason for f in result.failures}
    assert 'no Model version' in reasons['aider_polyglot_external.csv:4']
    assert 'no Model version' in reasons['os_world_external.csv:2']
    assert 'no Organization' in reasons['mmlu_external.csv:4']
    assert "blank 'EM'" in reasons['mmlu_external.csv:5']
    assert len(result.failures) == 4
    assert len(result.records) == 8
    assert [e.source_ref for e in result.exclusions] == [
        'benchmark_metadata.csv:HLE'
    ]


def test_epoch_run_row(result):
    log = _by_version(result, 'gpqa-diamond')['grok-3-beta']
    res = log.evaluation_results[0]
    assert res.score_details.score == 0.7575757575757576  # Best score, not mean
    assert res.score_details.additional_details['mean_score'] == '0.6758207070707071'
    assert res.metric_config.metric_name == 'Best score (across scorers)'
    assert (res.metric_config.min_score, res.metric_config.max_score) == (0, 1)
    assert res.metric_config.metric_unit == 'proportion'
    meta = log.source_metadata
    assert meta.evaluator_relationship.value == 'third_party'
    assert meta.additional_details['epoch_score_origin'] == 'epoch_run'
    assert meta.additional_details['license'] == 'CC-BY-4.0'
    # archive-level facts stay out of the record (they would defeat
    # cross-run de-duplication); raw capture keeps the zip and its sha256
    assert 'epoch_snapshot' not in meta.additional_details
    assert 'epoch_zip_sha256' not in meta.additional_details
    assert log.eval_library.name == 'inspect_ai'
    assert log.model_info.id == 'xai/grok-3-beta'
    assert log.model_info.additional_details['deployment_type'] == (
        'externally_managed'
    )
    assert log.model_info.additional_details['model_availability'] == (
        'closed_weights'
    )
    assert log.evaluation_id == (
        'epoch-ai/gpqa-diamond/grok-3-beta/FQ8Ykq4JWRSXnyF9rbmLc7'
    )


def test_external_row_keeps_provenance_and_percent_scale(result):
    log = _by_version(result, 'aider-polyglot')['gpt-oss-120b_high']
    res = log.evaluation_results[0]
    assert res.score_details.score == 41.8
    assert res.metric_config.metric_unit == 'percent'
    assert (res.metric_config.min_score, res.metric_config.max_score) == (
        0, 100
    )
    meta = log.source_metadata
    assert meta.evaluator_relationship.value == 'other'
    assert meta.additional_details['epoch_score_origin'] == 'external'
    assert meta.additional_details['epoch_source'] == 'Aider LLM Leaderboards'
    # a blank provenance cell is absent, never invented
    assert 'epoch_source_link' not in meta.additional_details
    other = _by_version(result, 'aider-polyglot')['grok-3-beta']
    assert other.source_metadata.additional_details['epoch_source_link'] == (
        'https://aider.chat/docs/leaderboards/#polyglot-leaderboard'
    )
    assert 'Source' not in res.score_details.additional_details  # provenance not duplicated
    # external data keeps its original licence: no blanket CC BY claim
    assert 'license' not in meta.additional_details
    assert 'retains its original licensing' in (
        meta.additional_details['license_note'])
    assert meta.additional_details['epoch_contribution_license'] == 'CC-BY-4.0'
    assert log.eval_library.name == 'unknown'


def test_variant_suffix_leaves_model_id(result):
    log = _by_version(result, 'gpqa-diamond')['claude-opus-4-5-20251101_16K']
    assert log.model_info.id == 'anthropic/claude-opus-4-5-20251101'
    assert log.model_info.additional_details['thinking_budget'] == '16K'
    log = _by_version(result, 'gpqa-diamond')['Qwen3-32B_none']
    assert log.model_info.id.endswith('/Qwen3-32B')
    assert log.model_info.additional_details['reasoning_effort'] == 'none'
    assert log.model_info.additional_details['model_availability'] == (
        'open_weights'
    )
    # a trailing token that is not a reasoning setting stays in the id
    assert adapter.split_variant('MiniCPM-V-2_6') == ('MiniCPM-V-2_6', None)
    assert adapter.split_variant('gpt-5_high') == ('gpt-5', 'high')


def test_organization_fallback_from_model_metadata(result):
    # the os_world row has a blank Organization; model_metadata supplies it
    log = _by_version(result, 'osworld')['claude-opus-4-5-20251101_16K']
    assert log.model_info.id.startswith('anthropic/')


def test_publish_and_validate(zip_bytes, tmp_path):
    from every_eval_ever.validator import validate_file

    args = adapter.parse_args([
        '--output-dir', str(tmp_path / 'data' / adapter.COLLECTION),
    ])
    archive = tmp_path / 'benchmark_data.zip'
    archive.write_bytes(zip_bytes)
    args.input = archive
    with pytest.raises(SourceRecordsError):  # failures exit non-zero
        adapter.run(args)
    files = sorted((tmp_path / 'data' / adapter.COLLECTION).glob('*/*/*.json'))
    assert len(files) == 8
    for path in files:
        EvaluationLog.model_validate(json.loads(path.read_text()))
        report = validate_file(
            path,
            repo_path=str(path.relative_to(tmp_path)),
            available_files=frozenset(),
            run_semantic_checks=True,
        )
        assert report.valid, report.errors
        assert not report.warnings, report.warnings
    report = json.loads(
        (tmp_path / 'adapter_reports' / f'{adapter.COLLECTION}_failures.json')
        .read_text()
    )
    assert report['converted_records'] == 8
    assert report['failed_record_count'] == 4


def test_duplicate_rows_are_excluded_not_published_twice(zip_bytes):
    dataset = adapter.load_zip(zip_bytes, 'fixture')
    rows = dataset.tables['gpqa_diamond.csv']
    rows.append({**rows[0], 'id': 'a-second-row-id'})
    result = adapter.convert(dataset, '1.0', adapter.Registry())
    assert len(result.records) == 8
    duplicates = [e for e in result.exclusions if 'duplicate' in e.reason]
    assert [e.source_ref for e in duplicates] == ['gpqa_diamond.csv:5']


def test_catalog_entry_fetches_by_url_on_a_daily_schedule():
    from every_eval_ever.adapters import catalog

    spec = catalog.get('epoch_ai')
    argv = spec.argv('/tmp/staging/data')
    assert argv[argv.index('--url') + 1] == adapter.DATA_URL
    assert '--input' not in argv
    assert spec.collections == (adapter.COLLECTION,)
    assert (spec.cadence, spec.weekday) == ('daily', None)
    assert float(argv[argv.index('--max-download-gb') + 1]) > 0
    assert '--skip-published' in argv
    assert spec.captures_raw


# -- review fixes -----------------------------------------------------------


def _fixture_zip(*, extra: dict[str, bytes] | None = None,
                 date=(2026, 11, 13, 0, 0, 0),
                 edit=None) -> bytes:
    """The fixture archive, optionally with extra members, other member
    timestamps, or one CSV's text edited."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for path in sorted(FIXTURES.glob('*.csv')):
            data = path.read_bytes()
            if edit is not None and path.name == edit[0]:
                data = data.replace(edit[1], edit[2], 1)
            archive.writestr(zipfile.ZipInfo(path.name, date), data)
        for name, data in (extra or {}).items():
            archive.writestr(zipfile.ZipInfo(name, date), data)
    return buffer.getvalue()


def _published_fingerprints(content: bytes, tmp_path: Path, tag: str):
    """Run the adapter as the cron does and fingerprint what it publishes."""
    from every_eval_ever.cron.runner import record_fingerprint

    archive = tmp_path / f'{tag}.zip'
    archive.write_bytes(content)
    out = tmp_path / tag / 'data' / adapter.COLLECTION
    args = adapter.parse_args(['--output-dir', str(out)])
    args.input = archive
    with pytest.raises(SourceRecordsError):  # the fixture has failing rows
        adapter.run(args)
    return {
        record_fingerprint(json.loads(path.read_text()))
        for path in out.glob('*/*/*.json')
    }


def test_unrelated_archive_changes_do_not_make_records_new(tmp_path):
    base = _published_fingerprints(_fixture_zip(), tmp_path, 'base')
    assert len(base) == 8
    eci_only = _fixture_zip(extra={
        'epoch_capabilities_index/eci_scores.csv': b'Model version,ECI\nx,1\n',
    })
    assert _published_fingerprints(eci_only, tmp_path, 'eci') == base
    repackaged = _fixture_zip(date=(2026, 11, 14, 0, 0, 0))
    assert _published_fingerprints(repackaged, tmp_path, 'repack') == base
    one_score = _fixture_zip(
        edit=('mmlu_external.csv', b'v1:0,0.77,', b'v1:0,0.78,'))
    assert one_score != _fixture_zip()
    changed = _published_fingerprints(one_score, tmp_path, 'score')
    assert len(changed - base) == 1 and len(base - changed) == 1


def test_evaluation_id_does_not_change_with_the_archive_date():
    def ids(content):
        dataset = adapter.load_zip(content, 'fixture')
        return {log.evaluation_id
                for log in adapter.convert(dataset, '1.0').records}
    assert ids(_fixture_zip(date=(2026, 11, 14, 0, 0, 0))) == ids(
        _fixture_zip())


def test_score_outside_the_declared_scale_fails_the_row():
    dataset = _dataset_with(
        {'aider_polyglot_external.csv': [
            {'Model version': 'gpt-oss-120b_low', 'Percent correct': '418',
             'Organization': 'OpenAI', 'id': 'recOutOfRange'},
        ]},
        [],
    )
    result = adapter.convert(dataset, '1.0', adapter.Registry())
    assert 'gpt-oss-120b_low' not in _by_version(result, 'aider-polyglot')
    failure = next(f for f in result.failures
                   if f.source_record.get('id') == 'recOutOfRange')
    assert 'outside [0, 100]' in failure.reason


def _dataset_with(rows_by_table: dict[str, list[dict]], models: list[dict]):
    dataset = adapter.load_zip(_fixture_zip(), 'fixture')
    for table, rows in rows_by_table.items():
        template = dataset.tables[table][0]
        dataset.tables[table].extend(
            {**{k: '' for k in template}, **row} for row in rows)
    template = dataset.tables['model_metadata.csv'][0]
    dataset.tables['model_metadata.csv'].extend(
        {**{k: '' for k in template}, **row} for row in models)
    return dataset


def test_qualified_and_provider_spellings_share_one_model_id():
    dataset = _dataset_with(
        {'aider_polyglot_external.csv': [
            {'Model version': 'openai/gpt-oss-120b_high',
             'Percent correct': '40.0', 'Organization': 'OpenAI',
             'id': 'recQualified'},
            {'Model version': 'chutes/gpt-oss-120b',
             'Percent correct': '39.0', 'Organization': 'OpenAI',
             'id': 'recProvider'},
        ]},
        [{'model_version': 'openai/gpt-oss-120b_high',
          'model_group': 'gpt-oss-120b',
          'accessibility': 'Open weights (unrestricted)'},
         {'model_version': 'chutes/gpt-oss-120b',
          'model_group': 'gpt-oss-120b',
          'accessibility': 'Open weights (unrestricted)'}],
    )
    result = adapter.convert(dataset, '1.0', adapter.Registry())
    logs = _by_version(result, 'aider-polyglot')
    plain = logs['gpt-oss-120b_high']
    qualified = logs['openai/gpt-oss-120b_high']
    served = logs['chutes/gpt-oss-120b']
    assert plain.model_info.id == qualified.model_info.id == (
        served.model_info.id) == 'openai/gpt-oss-120b'
    # the settings stay distinguishable
    assert qualified.model_info.additional_details['reasoning_effort'] == 'high'
    assert 'reasoning_effort' not in served.model_info.additional_details
    assert served.model_info.additional_details['inference_provider'] == (
        'chutes')
    assert qualified.evaluation_id != plain.evaluation_id
    assert adapter.canonical_model_name(
        'fireworks/kimi-k2p5', {'kimi-k2.5', 'fireworks/kimi-k2p5'}
    )[0] == 'kimi-k2.5'


def test_collaborative_models_use_their_published_repository():
    dataset = _dataset_with(
        {'mmlu_external.csv': [
            {'Model version': 'bloom', 'EM': '0.3',
             'Organization': 'Hugging Face,BigScience', 'id': 'recBloom'},
            {'Model version': 'starcoder2-3b', 'EM': '0.4',
             'Organization': 'Hugging Face,ServiceNow,Nvidia,BigCode',
             'id': 'recStarcoder'},
        ]},
        [{'model_version': v, 'model_group': v,
          'accessibility': 'Open weights (restricted use)'}
         for v in ('bloom', 'starcoder2-3b')],
    )
    result = adapter.convert(dataset, '1.0', adapter.Registry())
    logs = _by_version(result, 'mmlu')
    assert logs['bloom'].model_info.id == 'bigscience/bloom'
    assert logs['starcoder2-3b'].model_info.id == 'bigcode/starcoder2-3b'
    details = logs['starcoder2-3b'].model_info.additional_details
    assert json.loads(details['epoch_organizations']) == [
        'Hugging Face', 'ServiceNow', 'Nvidia', 'BigCode']
    assert details['model_id_strategy'] == 'reviewed_override'


def test_training_compute_is_kept_and_counts_for_duplicates():
    row = {'Model version': 'grok-3-beta', 'Percent correct': '53.3',
           'Organization': 'xAI', 'Training compute (FLOP)': '4.6e+26',
           'Training compute notes': 'Estimate from reported GPU count'}
    dataset = _dataset_with(
        {'aider_polyglot_external.csv': [
            {**row, 'Model version': 'grok-4', 'id': 'recA'},
            {**row, 'Model version': 'grok-4', 'id': 'recB',
             'Training compute notes': 'A different note'},
        ]},
        [],
    )
    result = adapter.convert(dataset, '1.0', adapter.Registry())
    kept = [log for log in result.records
            if log.model_info.additional_details['epoch_model_version']
            == 'grok-4']
    assert len(kept) == 2  # differing notes are not an exact duplicate
    details = kept[0].model_info.additional_details
    assert details['epoch_training_compute_flop'] == '4.6e+26'
    assert details['epoch_training_compute_notes'] == (
        'Estimate from reported GPU count')
    assert not [e for e in result.exclusions if 'duplicate' in e.reason]


def test_global_metric_ids_where_the_column_is_one():
    log = _by_version(
        adapter.convert(adapter.load_zip(_fixture_zip(), 'fixture'), '1.0'),
        'mmlu')['Baichuan-7B']
    assert log.evaluation_results[0].metric_config.metric_id == 'exact-match'
    assert adapter.GLOBAL_METRICS['Pass@1 score'][0] == 'pass-at-1'
    log = _by_version(
        adapter.convert(adapter.load_zip(_fixture_zip(), 'fixture'), '1.0'),
        'gpqa-diamond')['grok-3-beta']
    assert log.evaluation_results[0].metric_config.metric_id == (
        'epoch-ai.gpqa-diamond.score')


def test_fetch_records_the_zip_in_raw_capture(monkeypatch, tmp_path):
    from every_eval_ever.helpers import raw_capture

    content = _fixture_zip()

    class Response:
        headers = {'Content-Type': 'application/zip'}

        def __init__(self, body):
            self.content = body

        def raise_for_status(self):
            return None

    calls = []
    monkeypatch.setattr(
        adapter.requests, 'get',
        lambda url, **kw: calls.append(url) or Response(content))
    sink = raw_capture.activate(tmp_path / 'raw')
    try:
        out = tmp_path / 'data' / adapter.COLLECTION
        args = adapter.parse_args(
            ['--url', adapter.DATA_URL, '--output-dir', str(out)])
        with pytest.raises(SourceRecordsError):
            adapter.run(args)
    finally:
        raw_capture.deactivate()
    assert calls == [adapter.DATA_URL]
    entries = sink.entries()
    assert [e['url'] for e in entries] == [adapter.DATA_URL]
    import hashlib
    assert entries[0]['sha256'] == hashlib.sha256(content).hexdigest()
    log = json.loads(next(out.glob('*/*/*.json')).read_text())
    assert log['source_metadata']['additional_details']['retrieved_from'] == (
        adapter.DATA_URL)


_RUN_HEADER = (FIXTURES / 'gpqa_diamond.csv').read_bytes().split(b'\n', 1)[0]
_RUN_ROW = (b'Qwen3-32B_none,0.62,0.62,2025-04-29,Alibaba,China,,,0.02,,,'
            b'2026-08-30T22:45:08.000Z,SweRun1')
_META_HEADER = (b'benchmark,in_eci,source_file,score_column,scale,'
                b'random_baseline,score_ceiling,release_date,superseded_by\n')


def _with_undeclared(name: str, body: bytes, entry: str | None):
    """The fixture plus one CSV and, optionally, a metadata entry that names
    neither its file nor its column."""
    edit = None if entry is None else (
        'benchmark_metadata.csv', _META_HEADER,
        _META_HEADER + f'{entry},False,,,1.0,0.0,1.0,2024-08-13,\n'.encode())
    dataset = adapter.load_zip(
        _fixture_zip(extra={name: body}, edit=edit), 'fixture')
    return adapter.convert(dataset, '1.0', adapter.Registry())


def test_undeclared_epoch_run_file_takes_the_declared_runs_column():
    result = _with_undeclared(
        'swe_bench_verified.csv', _RUN_HEADER + b'\n' + _RUN_ROW + b'\n',
        'SWE-Bench verified')
    log = _by_version(result, 'swe-bench-verified')['Qwen3-32B_none']
    config = log.evaluation_results[0].metric_config
    assert log.evaluation_results[0].score_details.score == 0.62
    assert config.metric_name == 'Best score (across scorers)'
    assert config.additional_details['epoch_score_column_declared'] == 'false'
    assert 'names no file or column' in config.evaluation_description
    assert not [e for e in result.exclusions
                if 'swe' in e.source_ref.lower()]
    # declared benchmarks carry no marker
    declared = _by_version(result, 'gpqa-diamond')['grok-3-beta']
    assert 'epoch_score_column_declared' not in (
        declared.evaluation_results[0].metric_config.additional_details)


@pytest.mark.parametrize(('name', 'body', 'entry'), [
    # no metadata entry names it
    ('spireclimb_sts2_a10.csv', _RUN_HEADER + b'\n' + _RUN_ROW + b'\n', None),
    # columns differ from every declared Epoch-run file
    ('swe_bench_verified.csv',
     _RUN_HEADER + b',extra\n' + _RUN_ROW + b',x\n', 'SWE-Bench verified'),
    # external compilations have no declared pattern to follow
    ('swe_bench_verified_external.csv',
     _RUN_HEADER + b'\n' + _RUN_ROW + b'\n', 'SWE-Bench verified external'),
])
def test_undeclared_file_without_evidence_stays_excluded(name, body, entry):
    result = _with_undeclared(name, body, entry)
    assert not any(
        log.evaluation_results[0].metric_config.additional_details[
            'epoch_source_file'] == name for log in result.records)
    assert any(e.source_ref == name for e in result.exclusions)


# -- normalization ----------------------------------------------------------


@pytest.mark.parametrize(
    ('version', 'expected'),
    [
        ('DeepSeek-V3.1_thinking', ('DeepSeek-V3.1', 'thinking')),
        (
            'gemini-2.5-flash-preview-04-17 (16K thinking)',
            ('gemini-2.5-flash-preview-04-17', '16K thinking'),
        ),
        (
            'gemini-2.5-flash-lite-preview-06-17-thinking',
            ('gemini-2.5-flash-lite-preview-06-17', 'thinking'),
        ),
        # a shipped name ending in -thinking stays whole
        ('kimi-k2-thinking', ('kimi-k2-thinking', None)),
        ('trinity-large-thinking', ('trinity-large-thinking', None)),
    ],
)
def test_thinking_variants_leave_the_model_id(version, expected):
    assert adapter.split_variant(version) == expected


def test_variant_settings():
    assert adapter.variant_settings('thinking') == {'reasoning': 'true'}
    assert adapter.variant_settings('16K thinking') == {
        'thinking_budget': '16K',
        'reasoning': 'true',
    }
    assert adapter.variant_settings('32K') == {'thinking_budget': '32K'}
    assert adapter.variant_settings('high') == {'reasoning_effort': 'high'}


def _model_info(version, organization, accessibility='API access'):
    row = {'Model version': version, 'Organization': organization}
    meta = {'accessibility': accessibility}
    return adapter.build_model_info(row, meta, adapter.Registry())[0]


def test_google_deepmind_models_take_the_google_prefix():
    info = _model_info(
        'gemini-2.5-flash-preview-04-17 (16K thinking)', 'Google DeepMind'
    )
    assert info.id == 'google/gemini-2.5-flash-preview-04-17'
    assert info.developer == 'google-deepmind'
    assert info.additional_details['thinking_budget'] == '16K'
    assert info.additional_details['reasoning'] == 'true'
    gemma = _model_info(
        'gemma-2-27b-it', 'Google DeepMind', 'Open weights (restricted use)'
    )
    assert gemma.id == 'google/gemma-2-27b-it'


def test_display_names_become_slugs():
    info = _model_info('PaLM 540B', 'Google')
    assert info.id == 'google/palm-540b'
    assert info.name == 'palm-540b'
    details = info.additional_details
    assert details['epoch_display_name'] == 'PaLM 540B'
    assert details['epoch_model_version'] == 'PaLM 540B'
    assert _model_info('Gopher (280B)', 'Google DeepMind').id == (
        'google/gopher-280b'
    )

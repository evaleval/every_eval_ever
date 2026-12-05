"""What a scheduled run is and is not allowed to publish.

These drive the real pipeline (a real adapter subprocess, the real validator,
the real duplicate fingerprint) against a stand-in adapter whose behaviour each
test chooses. Nothing here touches the network.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import textwrap
from datetime import date
from pathlib import Path

import pytest

from every_eval_ever.adapters.catalog import AdapterSpec
from every_eval_ever.cron import runner
from every_eval_ever.cron.provenance import is_cron_record
from every_eval_ever.validator.check_duplicate_entries import normalized_hash

FIXTURE_DIR = (
    Path(__file__).resolve().parent
    / 'data'
    / 'skill_reference_conversion'
    / 'data'
    / 'demo-source'
    / 'demo-org'
    / 'demo-model'
)
UUID_A = 'f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40'
UUID_B = 'aa11bb22-cc33-4d44-8e55-ff6677889900'
RUN_DATE = date(2026, 8, 10)
COLLECTION = 'demo-source'

# A stand-in adapter. It writes exactly the files a test hands it, then
# reports whatever exit code the test asked for, which is how the tests
# exercise crash, partial-conversion, and misplaced-output paths.
STAND_IN = """
import argparse
import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
FILES = json.loads((HERE / 'files.json').read_text('utf-8'))
BEHAVIOUR = json.loads((HERE / 'behaviour.json').read_text('utf-8'))


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--emit-source-version', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.emit_source_version:
        # A test that set a source_version answers the probe with it; one that
        # did not stands in for an adapter that cannot report a version, which
        # the runner reads from the non-zero exit.
        version = BEHAVIOUR.get('source_version')
        if version is None:
            return 2
        print(version)
        return 0
    staging = args.output_dir.parent.parent
    for capture in BEHAVIOUR.get('captures', []):
        from every_eval_ever.helpers import raw_capture

        raw_capture.record(
            url=capture['url'],
            content=b'x' * capture['bytes'],
            content_type='application/json',
        )
    for pointer in BEHAVIOUR.get('pointers', []):
        from every_eval_ever.helpers import raw_capture

        raw_capture.record_pointer(
            kind='hf_dataset',
            reference=pointer['reference'],
            revision=pointer.get('revision'),
            note=pointer.get('note'),
            revision_required=True,
        )
    for name, encoded in FILES.items():
        target = args.output_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(encoded))
    report = BEHAVIOUR.get('failure_report')
    if report:
        path = staging / 'adapter_reports' / 'demo-source_failures.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report), encoding='utf-8')
    stray = BEHAVIOUR.get('stray_file')
    if stray:
        path = staging / stray
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('stray', encoding='utf-8')
    print(BEHAVIOUR.get('stdout', 'stand-in adapter finished'))
    return BEHAVIOUR.get('exit_code', 0)


if __name__ == '__main__':
    sys.exit(main())
"""


def reference_record() -> dict:
    """The fixture's aggregate, without the traces file it declares.

    Tests that want a traces companion add one with `with_traces`.
    """
    record = json.loads((FIXTURE_DIR / f'{UUID_A}.json').read_text('utf-8'))
    record.pop('detailed_traces', None)
    return record


def record_without_samples(model: str = 'demo-model') -> dict:
    """A valid aggregate with no sidecar, retargeted onto ``model``."""
    record = reference_record()
    record.pop('detailed_evaluation_results', None)
    record['model_info']['name'] = model
    record['model_info']['id'] = f'demo-org/{model}'
    record['evaluation_id'] = f'demo-source/demo-org_{model}/1750000000'
    return record


def record_with_samples(uuid: str = UUID_A) -> tuple[dict, bytes]:
    """An aggregate and a sidecar whose checksum and row count agree.

    The fixture's rows are agentic and need its traces file; here they are
    recast as single-turn rows so the pair stands without one. The bytes are
    built with LF endings, so the pair stays self-consistent on a checkout
    that translates line endings.
    """
    record = reference_record()
    rows = []
    for line in (
        (FIXTURE_DIR / f'{UUID_A}_samples.jsonl')
        .read_text('utf-8')
        .splitlines()
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        row['interaction_type'] = 'single_turn'
        row.pop('rollout_id', None)
        for attribution in row['answer_attribution']:
            attribution.pop('step_id', None)
            attribution['source'] = 'output.raw'
        rows.append(json.dumps(row, ensure_ascii=False))
    payload = ('\n'.join(rows) + '\n').encode('utf-8')
    detail = record['detailed_evaluation_results']
    detail['file_path'] = (
        f'data/{COLLECTION}/demo-org/demo-model/{uuid}_samples.jsonl'
    )
    detail['total_rows'] = len(rows)
    detail['checksum'] = hashlib.sha256(payload).hexdigest()
    return record, payload


def with_traces(
    record: dict, uuid: str = UUID_A, *, final_message: str = 'done'
) -> tuple[dict, bytes]:
    """Declare a one-row traces companion on ``record``.

    Returns the aggregate and the companion's bytes, whose checksum and row
    count agree with the declaration. The row joins the fixture's one sample.
    """
    row = {
        'schema_version': '0.4.0',
        'evaluation_id': record['evaluation_id'],
        'model_id': record['model_info']['id'],
        'sample_id': 'demo_0001',
        'trace': {
            'schema_version': 'ATIF-v1.8',
            'agent': {'name': 'a', 'version': '1'},
            'steps': [
                {'step_id': 1, 'source': 'user', 'message': 'hi'},
                {'step_id': 2, 'source': 'agent', 'message': final_message},
            ],
        },
    }
    payload = (json.dumps(row) + '\n').encode('utf-8')
    record['detailed_traces'] = {
        'format': 'jsonl',
        'file_path': (
            f'data/{COLLECTION}/demo-org/demo-model/{uuid}_traces.jsonl'
        ),
        'trace_format': 'ATIF',
        'hash_algorithm': 'sha256',
        'checksum': hashlib.sha256(payload).hexdigest(),
        'total_rows': 1,
    }
    return record, payload


def encode(value: dict | bytes | str) -> str:
    import base64

    if isinstance(value, dict):
        raw = (
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
            + '\n'
        ).encode('utf-8')
    elif isinstance(value, str):
        raw = value.encode('utf-8')
    else:
        raw = value
    return base64.b64encode(raw).decode('ascii')


def stand_in_env(tmp_path, extra: dict | None = None) -> dict[str, str]:
    """The environment the stand-in adapter needs to import and run.

    The real runner hands a subprocess the whole environment; these tests hand
    it an otherwise empty one, so the few variables the interpreter cannot
    start without have to be named. Importing this package pulls in asyncio,
    whose Windows selector needs SystemRoot to load winsock.
    """
    return {
        'PYTHONPATH': str(tmp_path),
        **{
            name: value
            for name in ('SYSTEMROOT', 'SystemRoot')
            if (value := os.environ.get(name))
        },
        **(extra or {}),
    }


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """Return ``pipeline(files, **behaviour)`` -> :class:`runner.RunOutcome`.

    ``files`` maps a path relative to the adapter's ``--output-dir`` to the
    content to write there.
    """
    package = tmp_path / 'stand_in_pkg'
    package.mkdir()
    (package / '__init__.py').write_text('', encoding='utf-8')
    (package / 'adapter.py').write_text(
        textwrap.dedent(STAND_IN), encoding='utf-8'
    )
    # The runner digests the adapter's own source in-process for the freshness
    # token, so the stand-in has to be importable here as a real adapter would
    # be, not only in the subprocess it hands PYTHONPATH.
    monkeypatch.syspath_prepend(str(tmp_path))
    runs = 0

    def go(files, *, run_kwargs=None, env=None, spec_kwargs=None, **behaviour):
        nonlocal runs
        runs += 1
        # A real scheduled adapter always snapshots what it fetched, and a
        # run that leaves no manifest may not publish, so the stand-in
        # captures one small source unless a test says otherwise by passing
        # ``captures=[]``.
        behaviour.setdefault(
            'captures', [{'url': 'https://example/source.json', 'bytes': 16}]
        )
        (package / 'files.json').write_text(
            json.dumps({name: encode(value) for name, value in files.items()}),
            encoding='utf-8',
        )
        (package / 'behaviour.json').write_text(
            json.dumps(behaviour), encoding='utf-8'
        )
        spec = AdapterSpec(
            key='demo',
            module='stand_in_pkg.adapter',
            collections=(COLLECTION,),
            timeout_minutes=5,
            **(spec_kwargs or {}),
        )
        return runner.run(
            spec,
            tmp_path / f'work{runs}',
            run_date=RUN_DATE,
            base_env=stand_in_env(tmp_path, env),
            **(run_kwargs or {}),
        )

    return go


def published(outcome, *parts: str) -> Path:
    return outcome.upload_dir.joinpath('data', COLLECTION, *parts)


# --- the happy path ------------------------------------------------------


def test_a_clean_run_stages_validates_and_stamps(pipeline) -> None:
    record = record_without_samples()

    outcome = pipeline({f'demo-org/demo-model/{UUID_A}.json': record})

    assert outcome.status == 'completed'
    assert outcome.ok and outcome.has_upload
    assert [r.model_id for r in outcome.records] == ['demo-org/demo-model']
    assert (outcome.validation.valid, outcome.validation.invalid) == (1, 0)
    assert outcome.validation.warnings == 0

    result = json.loads(
        published(
            outcome, 'demo-org', 'demo-model', f'{UUID_A}.json'
        ).read_text('utf-8')
    )
    assert is_cron_record(result)
    details = result['source_metadata']['additional_details']
    assert details['cron_run_date'] == '2026-08-10'
    assert details['cron_adapter'] == 'demo'
    assert 'cron_run_url' not in details


def test_the_run_url_reaches_the_published_record(pipeline) -> None:
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        run_kwargs={'run_url': 'https://ci.example/run/7'},
    )

    result = json.loads(
        published(
            outcome, 'demo-org', 'demo-model', f'{UUID_A}.json'
        ).read_text('utf-8')
    )
    assert (
        result['source_metadata']['additional_details']['cron_run_url']
        == 'https://ci.example/run/7'
    )


def test_nothing_but_provenance_changes_on_the_way_to_the_upload_tree(
    pipeline,
) -> None:
    record = record_without_samples()

    outcome = pipeline({f'demo-org/demo-model/{UUID_A}.json': record})

    result = json.loads(
        published(
            outcome, 'demo-org', 'demo-model', f'{UUID_A}.json'
        ).read_text('utf-8')
    )
    del result['source_metadata']
    expected = dict(record)
    del expected['source_metadata']
    assert result == expected


def test_a_samples_sidecar_is_published_byte_for_byte(pipeline) -> None:
    record, payload = record_with_samples()

    outcome = pipeline(
        {
            f'demo-org/demo-model/{UUID_A}.json': record,
            f'demo-org/demo-model/{UUID_A}_samples.jsonl': payload,
        }
    )

    assert outcome.status == 'completed', outcome.messages
    assert outcome.records[0].samples_repo_path == (
        f'data/{COLLECTION}/demo-org/demo-model/{UUID_A}_samples.jsonl'
    )
    assert (
        published(
            outcome, 'demo-org', 'demo-model', f'{UUID_A}_samples.jsonl'
        ).read_bytes()
        == payload
    )


def test_a_traces_companion_is_published_byte_for_byte(pipeline) -> None:
    record, samples = record_with_samples()
    record, traces = with_traces(record)

    outcome = pipeline(
        {
            f'demo-org/demo-model/{UUID_A}.json': record,
            f'demo-org/demo-model/{UUID_A}_samples.jsonl': samples,
            f'demo-org/demo-model/{UUID_A}_traces.jsonl': traces,
        }
    )

    assert outcome.status == 'completed', outcome.messages
    # The validator saw the companion too, not only the files beside it.
    assert (outcome.validation.valid, outcome.validation.invalid) == (3, 0)
    staged = outcome.records[0]
    assert staged.traces_repo_path == (
        f'data/{COLLECTION}/demo-org/demo-model/{UUID_A}_traces.jsonl'
    )
    assert [path.name for path in staged.paths] == [
        f'{UUID_A}.json',
        f'{UUID_A}_samples.jsonl',
        f'{UUID_A}_traces.jsonl',
    ]
    assert (
        published(
            outcome, 'demo-org', 'demo-model', f'{UUID_A}_traces.jsonl'
        ).read_bytes()
        == traces
    )
    assert (
        published(
            outcome, 'demo-org', 'demo-model', f'{UUID_A}_samples.jsonl'
        ).read_bytes()
        == samples
    )


def test_a_traces_companion_needs_no_samples_file(pipeline) -> None:
    record, traces = with_traces(record_without_samples())

    outcome = pipeline(
        {
            f'demo-org/demo-model/{UUID_A}.json': record,
            f'demo-org/demo-model/{UUID_A}_traces.jsonl': traces,
        }
    )

    assert outcome.status == 'completed', outcome.messages
    staged = outcome.records[0]
    assert staged.samples is None and staged.samples_repo_path is None
    assert sorted(
        path.name for path in outcome.upload_dir.rglob('*') if path.is_file()
    ) == [f'{UUID_A}.json', f'{UUID_A}_traces.jsonl']


# --- raw capture is a precondition, not a side effect --------------------


def test_a_dropped_snapshot_stops_the_records_it_belongs_to(pipeline) -> None:
    """Records whose source was not kept cannot be checked later.

    The sink never fails the adapter, on purpose. Somebody has to notice, and
    the run that would publish those records is the place.
    """
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        env={'EEE_RAW_CAPTURE_MAX_PAYLOAD_MB': '1'},
        captures=[
            {'url': 'https://example/small.json', 'bytes': 16},
            {'url': 'https://example/huge.json', 'bytes': 2 * 1024 * 1024},
        ],
    )

    assert outcome.status == 'failed'
    assert not outcome.ok
    assert outcome.uploaded == []
    assert any('raw source capture failed' in m for m in outcome.messages)
    assert any('huge.json' in m for m in outcome.messages)
    # The manifest still records both lines, so the failure is durable once
    # the raw snapshot is uploaded.
    assert 'dropped' in (outcome.raw_dir / 'manifest.jsonl').read_text('utf-8')


def test_a_snapshot_that_was_stored_does_not_block_the_run(pipeline) -> None:
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        captures=[{'url': 'https://example/board.json', 'bytes': 16}],
    )

    assert outcome.status == 'completed', outcome.messages
    assert outcome.has_upload


def test_a_pointer_with_no_resolved_commit_stops_the_run(pipeline) -> None:
    """A pointer is a promise that the source can be fetched again.

    Without a commit it names whatever the reference points at tonight, which
    is the state a record cannot be checked against later.
    """
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        pointers=[
            {'reference': 'some/dataset', 'note': 'commit not resolved: 500'}
        ],
    )

    assert outcome.status == 'failed'
    assert not outcome.ok
    assert outcome.uploaded == []
    assert any('raw source capture failed' in m for m in outcome.messages)
    assert any('some/dataset' in m for m in outcome.messages)


def test_a_pointer_at_a_resolved_commit_does_not_block_the_run(
    pipeline,
) -> None:
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        pointers=[{'reference': 'some/dataset', 'revision': 'a' * 40}],
    )

    assert outcome.status == 'completed', outcome.messages
    assert outcome.has_upload


def test_an_adapter_that_captures_nothing_cannot_publish(pipeline) -> None:
    """A run that kept no source bytes must not look like one that had
    nothing to keep. An unwritable sink and an accidentally unwired fetch
    both leave no manifest at all, which is a totaller version of the
    dropped-snapshot failure, not a cleaner one."""
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        captures=[],
    )

    assert outcome.status == 'failed'
    assert not outcome.ok
    assert outcome.uploaded == []
    assert any('no raw-capture manifest' in m for m in outcome.messages)


def test_the_catalog_can_exempt_an_adapter_with_nothing_to_snapshot(
    pipeline,
) -> None:
    """The exemption is a reviewed catalog fact, not a runtime inference."""
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        captures=[],
        spec_kwargs={'captures_raw': False},
    )

    assert outcome.status == 'completed', outcome.messages
    assert runner.capture_problems(outcome.raw_dir) == []


# --- a source that is down ------------------------------------------------


def test_a_declared_source_outage_is_a_quiet_skip(pipeline) -> None:
    """An adapter the catalog says may hit an outage exits 75 to report one.

    A nightly red job for a source known to be down says nothing new; the
    run stays green and the report says why nothing was fetched.
    """
    outcome = pipeline(
        {},
        captures=[],
        exit_code=runner.SOURCE_UNAVAILABLE_EXIT,
        spec_kwargs={'allow_source_outage': True},
    )

    assert outcome.status == 'skipped_source_unavailable'
    assert outcome.ok
    assert outcome.uploaded == []
    assert any('unavailable' in m for m in outcome.messages)


def test_an_outage_exit_without_the_grant_is_still_a_failure(
    pipeline,
) -> None:
    """Exit 75 is a claim, and only the catalog can decide to honour it."""
    outcome = pipeline(
        {}, captures=[], exit_code=runner.SOURCE_UNAVAILABLE_EXIT
    )

    assert outcome.status == 'failed'
    assert not outcome.ok


def test_an_outage_exit_with_staged_records_is_not_an_outage(
    pipeline,
) -> None:
    """A source that served records was not down; whatever went wrong after
    that is a real failure and must not hide behind the outage code."""
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        exit_code=runner.SOURCE_UNAVAILABLE_EXIT,
        spec_kwargs={'allow_source_outage': True},
    )

    assert outcome.status != 'skipped_source_unavailable'
    assert not outcome.ok


# --- de-duplication ------------------------------------------------------


def test_the_fingerprint_is_taken_before_stamping(pipeline) -> None:
    """Otherwise the daily run date makes every record look new."""
    record = record_without_samples()

    outcome = pipeline({f'demo-org/demo-model/{UUID_A}.json': record})

    assert outcome.records[0].fingerprint == normalized_hash(record)


def test_a_records_sample_uuid_does_not_change_its_fingerprint(
    pipeline,
) -> None:
    """Otherwise anything with instance data republishes every single day.

    ``detailed_evaluation_results.file_path`` is written fresh with a new
    UUID4 on every conversion, so an unchanged record would never match the
    ledger.
    """
    first, first_samples = record_with_samples(UUID_A)
    second, second_samples = record_with_samples(UUID_B)
    assert (
        first['detailed_evaluation_results']['file_path']
        != (second['detailed_evaluation_results']['file_path'])
    )
    assert first_samples == second_samples

    yesterday = pipeline(
        {
            f'demo-org/demo-model/{UUID_A}.json': first,
            f'demo-org/demo-model/{UUID_A}_samples.jsonl': first_samples,
        }
    )
    today = pipeline(
        {
            f'demo-org/demo-model/{UUID_B}.json': second,
            f'demo-org/demo-model/{UUID_B}_samples.jsonl': second_samples,
        },
        run_kwargs={'known_fingerprints': {yesterday.records[0].fingerprint}},
    )

    assert today.status == 'completed', today.messages
    assert today.uploaded == []
    assert [r.fingerprint for r in today.skipped_unchanged] == [
        yesterday.records[0].fingerprint
    ]


def test_a_changed_sample_file_is_still_a_new_record() -> None:
    """Dropping the path must not also drop the sidecar's checksum."""
    record, samples = record_with_samples(UUID_A)
    edited, _ = record_with_samples(UUID_A)
    edited_samples = samples + b'{"extra": 1}\n'
    edited['detailed_evaluation_results']['checksum'] = hashlib.sha256(
        edited_samples
    ).hexdigest()
    edited['detailed_evaluation_results']['total_rows'] += 1

    assert runner.record_fingerprint(record) != runner.record_fingerprint(
        edited
    )


def test_a_records_traces_uuid_does_not_change_its_fingerprint(
    pipeline,
) -> None:
    """``detailed_traces.file_path`` carries the same per-run UUID."""
    first, first_traces = with_traces(record_without_samples(), UUID_A)
    second, second_traces = with_traces(record_without_samples(), UUID_B)
    assert (
        first['detailed_traces']['file_path']
        != second['detailed_traces']['file_path']
    )
    assert first_traces == second_traces

    yesterday = pipeline(
        {
            f'demo-org/demo-model/{UUID_A}.json': first,
            f'demo-org/demo-model/{UUID_A}_traces.jsonl': (first_traces),
        }
    )
    today = pipeline(
        {
            f'demo-org/demo-model/{UUID_B}.json': second,
            f'demo-org/demo-model/{UUID_B}_traces.jsonl': (second_traces),
        },
        run_kwargs={'known_fingerprints': {yesterday.records[0].fingerprint}},
    )

    assert today.status == 'completed', today.messages
    assert today.uploaded == []
    assert [r.fingerprint for r in today.skipped_unchanged] == [
        yesterday.records[0].fingerprint
    ]


def test_both_companion_uuids_are_left_out_of_the_fingerprint() -> None:
    first, _ = with_traces(record_with_samples(UUID_A)[0], UUID_A)
    second, _ = with_traces(record_with_samples(UUID_B)[0], UUID_B)

    assert runner.record_fingerprint(first) == runner.record_fingerprint(second)
    # Only the cron's ledger identity ignores the paths; inside one batch
    # these stay two records for ``check-duplicates``.
    assert normalized_hash(first) != normalized_hash(second)


def test_a_changed_traces_file_is_still_a_new_record() -> None:
    """Dropping the path must not also drop the companion's checksum."""
    record, traces = with_traces(record_without_samples())
    edited, edited_traces = with_traces(
        record_without_samples(), final_message='done, after a retry'
    )
    assert traces != edited_traces
    assert (
        record['detailed_traces']['file_path']
        == edited['detailed_traces']['file_path']
    )

    assert runner.record_fingerprint(record) != runner.record_fingerprint(
        edited
    )


def test_a_record_seen_on_a_previous_run_is_skipped_and_listed(
    pipeline,
) -> None:
    record = record_without_samples()

    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record},
        run_kwargs={'known_fingerprints': {normalized_hash(record)}},
    )

    assert outcome.status == 'completed'
    assert outcome.uploaded == []
    assert [r.model_id for r in outcome.skipped_unchanged] == [
        'demo-org/demo-model'
    ]
    assert not list(outcome.upload_dir.rglob('*.json'))
    assert 'unchanged since the last run' in outcome.coverage_line()
    assert outcome.to_manifest()['skipped_unchanged'][0]['model_id'] == (
        'demo-org/demo-model'
    )


def test_only_the_changed_record_of_a_batch_is_published(pipeline) -> None:
    unchanged = record_without_samples('model-a')
    changed = record_without_samples('model-b')

    outcome = pipeline(
        {
            f'demo-org/model-a/{UUID_A}.json': unchanged,
            f'demo-org/model-b/{UUID_B}.json': changed,
        },
        run_kwargs={'known_fingerprints': {normalized_hash(unchanged)}},
    )

    assert [r.model_id for r in outcome.uploaded] == ['demo-org/model-b']
    assert [r.model_id for r in outcome.skipped_unchanged] == [
        'demo-org/model-a'
    ]


def test_force_full_republishes_a_known_record(pipeline) -> None:
    record = record_without_samples()

    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record},
        run_kwargs={
            'known_fingerprints': {normalized_hash(record)},
            'force_full': True,
        },
    )

    assert len(outcome.uploaded) == 1
    assert outcome.skipped_unchanged == []
    assert any('bypassed' in message for message in outcome.messages)


# --- freshness skip ------------------------------------------------------


def test_an_unchanged_source_skips_the_run_without_converting(pipeline) -> None:
    record = record_without_samples()
    files = {f'demo-org/demo-model/{UUID_A}.json': record}

    first = pipeline(files, source_version='v1')
    assert first.status == 'completed'
    assert first.freshness_token is not None

    second = pipeline(
        files,
        source_version='v1',
        run_kwargs={'previous_freshness_token': first.freshness_token},
    )

    assert second.status == 'skipped_source_unchanged'
    assert second.ok  # a green day, not a failure
    assert second.uploaded == []
    assert second.records == []  # the adapter never ran
    assert not list(second.upload_dir.rglob('*.json'))
    assert any('unchanged' in message for message in second.messages)


def test_a_changed_source_is_not_skipped(pipeline) -> None:
    record = record_without_samples()
    files = {f'demo-org/demo-model/{UUID_A}.json': record}

    first = pipeline(files, source_version='v1')
    second = pipeline(
        files,
        source_version='v2',
        run_kwargs={'previous_freshness_token': first.freshness_token},
    )

    assert second.status == 'completed'
    assert second.freshness_token != first.freshness_token
    assert len(second.uploaded) == 1


def test_force_full_converts_even_when_the_source_is_unchanged(
    pipeline,
) -> None:
    record = record_without_samples()
    files = {f'demo-org/demo-model/{UUID_A}.json': record}

    first = pipeline(files, source_version='v1')
    second = pipeline(
        files,
        source_version='v1',
        run_kwargs={
            'previous_freshness_token': first.freshness_token,
            'force_full': True,
        },
    )

    assert second.status == 'completed'
    assert len(second.uploaded) == 1


def test_an_adapter_that_reports_no_version_is_never_skipped(pipeline) -> None:
    record = record_without_samples()
    files = {f'demo-org/demo-model/{UUID_A}.json': record}

    # No source_version: the stand-in exits non-zero on the probe, so the run
    # cannot be pinned and must go ahead even against a stored token.
    outcome = pipeline(
        files,
        run_kwargs={'previous_freshness_token': 'source=whatever|x'},
    )

    assert outcome.status == 'completed'
    assert outcome.freshness_token is None
    assert len(outcome.uploaded) == 1


def test_disabling_skip_if_unchanged_always_runs(pipeline) -> None:
    record = record_without_samples()
    files = {f'demo-org/demo-model/{UUID_A}.json': record}

    first = pipeline(files, source_version='v1')
    second = pipeline(
        files,
        source_version='v1',
        spec_kwargs={'skip_if_unchanged': False},
        run_kwargs={'previous_freshness_token': first.freshness_token},
    )

    assert second.status == 'completed'
    # The probe is not even attempted when the catalog turns the feature off.
    assert second.freshness_token is None
    assert len(second.uploaded) == 1


def test_the_adapter_code_is_part_of_the_token(tmp_path) -> None:
    package = tmp_path / 'digest_pkg'
    package.mkdir()
    (package / '__init__.py').write_text('', encoding='utf-8')
    (package / 'adapter.py').write_text('VERSION = 1\n', encoding='utf-8')
    spec = AdapterSpec(
        key='digest',
        module='digest_pkg.adapter',
        collections=(COLLECTION,),
    )

    import sys as _sys

    _sys.path.insert(0, str(tmp_path))
    try:
        before = runner.freshness_token('v1', spec)
        (package / 'adapter.py').write_text('VERSION = 2\n', encoding='utf-8')
        # find_spec caches nothing here; the digest reads the file fresh.
        after = runner.freshness_token('v1', spec)
    finally:
        _sys.path.remove(str(tmp_path))

    assert before is not None and after is not None
    assert before != after  # same source version, changed adapter code


# --- refusals ------------------------------------------------------------


def test_an_invalid_record_blocks_the_whole_upload(pipeline) -> None:
    good = record_without_samples('model-a')
    bad = record_without_samples('model-b')
    bad['evaluation_results'][0]['score_details']['score'] = 42.0

    outcome = pipeline(
        {
            f'demo-org/model-a/{UUID_A}.json': good,
            f'demo-org/model-b/{UUID_B}.json': bad,
        }
    )

    assert outcome.status == 'failed'
    assert not outcome.ok
    assert outcome.validation.invalid == 1
    assert not list(outcome.upload_dir.rglob('*.json'))
    assert any('outside' in problem for problem in outcome.validation.problems)


def test_a_record_outside_a_declared_collection_is_refused(pipeline) -> None:
    outcome = pipeline(
        {
            f'../other-collection/demo-org/demo-model/{UUID_A}.json': (
                record_without_samples()
            )
        }
    )

    assert outcome.status == 'failed'
    assert any('is not declared' in message for message in outcome.messages)
    assert not list(outcome.upload_dir.rglob('*.json'))


def test_a_misshapen_datastore_path_is_refused(pipeline) -> None:
    outcome = pipeline({f'{UUID_A}.json': record_without_samples()})

    assert outcome.status == 'failed'
    assert any(
        'data/<collection>/<developer>/<model>/<file>' in message
        for message in outcome.messages
    )


def test_a_non_uuid_filename_is_refused(pipeline) -> None:
    outcome = pipeline(
        {'demo-org/demo-model/latest.json': record_without_samples()}
    )

    assert outcome.status == 'failed'
    assert any('uuid4' in message for message in outcome.messages)


def test_a_file_written_outside_the_staging_layout_is_refused(
    pipeline,
) -> None:
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        stray_file='scratch/notes.txt',
    )

    assert outcome.status == 'failed'
    assert any(
        'outside its staging layout' in message for message in outcome.messages
    )


def test_a_samples_file_with_no_aggregate_is_refused(pipeline) -> None:
    _, payload = record_with_samples()

    outcome = pipeline(
        {
            f'demo-org/demo-model/{UUID_A}_samples.jsonl': payload,
            f'demo-org/demo-model/{UUID_B}.json': record_without_samples(),
        }
    )

    assert outcome.status == 'failed'
    assert any(
        'no sibling aggregate' in message for message in outcome.messages
    )


def test_a_traces_file_with_no_aggregate_is_refused(pipeline) -> None:
    _, payload = with_traces(record_without_samples())

    outcome = pipeline(
        {
            f'demo-org/demo-model/{UUID_A}_traces.jsonl': payload,
            f'demo-org/demo-model/{UUID_B}.json': record_without_samples(),
        }
    )

    assert outcome.status == 'failed'
    assert any(
        'traces files with no sibling aggregate' in message
        and f'{UUID_A}_traces.jsonl' in message
        for message in outcome.messages
    )
    assert not list(outcome.upload_dir.rglob('*.json*'))


def test_duplicate_records_in_one_batch_block_the_upload(pipeline) -> None:
    record = record_without_samples()
    twin = json.loads(json.dumps(record))
    twin['evaluation_id'] = 'demo-source/demo-org_demo-model/1750000099'

    outcome = pipeline(
        {
            f'demo-org/demo-model/{UUID_A}.json': record,
            f'demo-org/demo-model/{UUID_B}.json': twin,
        }
    )

    assert outcome.status == 'failed'
    assert any('duplicate' in message for message in outcome.messages)
    assert not list(outcome.upload_dir.rglob('*.json'))


def test_an_empty_refresh_is_a_failure_not_a_quiet_success(pipeline) -> None:
    """ "0 valid, 0 failed" must never read as an up-to-date leaderboard."""
    outcome = pipeline({})

    assert outcome.status == 'failed'
    assert any('no records' in message for message in outcome.messages)


def test_a_crash_with_no_provenance_report_fails(pipeline) -> None:
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        exit_code=1,
    )

    assert outcome.status == 'failed'
    assert any('exited 1' in message for message in outcome.messages)
    assert not list(outcome.upload_dir.rglob('*.json'))


# --- partial conversions -------------------------------------------------

PARTIAL_REPORT = {
    'source_name': 'demo',
    'total_source_records': 3,
    'converted_records': 1,
    'failed_record_count': 2,
    'excluded_record_count': 0,
    'failed_records': [
        {'source_ref': 'row 2', 'reason': 'missing model identity'}
    ],
    'excluded_records': [],
}


def test_a_partial_conversion_publishes_what_converted(pipeline) -> None:
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        exit_code=1,
        failure_report=PARTIAL_REPORT,
    )

    assert outcome.status == 'partial'
    assert outcome.ok
    assert len(outcome.uploaded) == 1
    assert outcome.coverage['total_source_records'] == 3
    assert outcome.coverage['failed_record_count'] == 2
    assert outcome.coverage['example_reasons'] == ['missing model identity']
    line = outcome.coverage_line()
    assert '3 source row(s)' in line
    assert '2 dropped' in line
    assert '1 uploaded' in line


def test_an_adapter_that_forbids_partial_runs_publishes_nothing(
    tmp_path, pipeline
) -> None:
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()},
        exit_code=1,
        failure_report=PARTIAL_REPORT,
        run_kwargs={},
    )
    assert outcome.status == 'partial'

    # Same run, with the adapter marked as requiring a complete refresh.
    spec = AdapterSpec(
        key='demo',
        module='stand_in_pkg.adapter',
        collections=(COLLECTION,),
        timeout_minutes=5,
        allow_partial=False,
    )
    strict = runner.run(
        spec,
        tmp_path / 'strict',
        run_date=RUN_DATE,
        base_env=stand_in_env(tmp_path),
    )

    assert strict.status == 'failed'
    assert any(
        'require a complete one' in message for message in strict.messages
    )


# --- configuration gaps --------------------------------------------------


def test_a_missing_credential_fails_the_job_and_names_the_variable(
    tmp_path,
) -> None:
    """An enabled adapter with no key is broken configuration, not a skip.

    Green, this is indistinguishable from an unchanged leaderboard, which is
    how an adapter goes missing for a month. An adapter that should not run at
    all is ``runnable=False`` in the catalog and never reaches a job.
    """
    spec = AdapterSpec(
        key='needs-key',
        module='every_eval_ever.adapters.hle.adapter',
        collections=('hle',),
        required_env=('DEMO_API_KEY',),
    )

    outcome = runner.run(
        spec, tmp_path / 'work', run_date=RUN_DATE, base_env={}
    )

    assert outcome.status == 'skipped_missing_credential'
    assert not outcome.ok
    assert not outcome.has_upload
    assert 'DEMO_API_KEY' in outcome.messages[0]
    assert outcome.process is None


def test_a_missing_optional_dependency_is_its_own_outcome(tmp_path) -> None:
    spec = AdapterSpec(
        key='needs-package',
        module='every_eval_ever.adapters.hle.adapter',
        collections=('hle',),
        with_packages=('a_package_that_does_not_exist',),
    )

    outcome = runner.run(
        spec, tmp_path / 'work', run_date=RUN_DATE, base_env={}
    )

    assert outcome.status == 'skipped_missing_dependency'
    assert outcome.ok
    assert 'a_package_that_does_not_exist' in outcome.messages[0]


# --- isolation and plumbing ----------------------------------------------


def test_an_adapter_is_not_handed_another_adapters_credentials(
    tmp_path,
) -> None:
    spec = AdapterSpec(
        key='one-key',
        module='every_eval_ever.adapters.llm_stats.adapter',
        collections=('llm-stats',),
        required_env=('LLM_STATS_API_KEY',),
    )

    env = runner.adapter_environment(
        spec,
        raw_dir=tmp_path / 'raw',
        base_env={
            'LLM_STATS_API_KEY': 'mine',
            'ARTIFICIAL_ANALYSIS_API_KEY': 'not mine',
            'PATH': '/usr/bin',
        },
    )

    assert env['LLM_STATS_API_KEY'] == 'mine'
    assert 'ARTIFICIAL_ANALYSIS_API_KEY' not in env
    assert env['PATH'] == '/usr/bin'
    assert env['EEE_RAW_CAPTURE_DIR'] == str(tmp_path / 'raw')


def test_an_adapter_is_not_handed_the_publication_token(tmp_path) -> None:
    """The token that can write to the datastore stays in the parent.

    An adapter reads public sources. Handing its subprocess, and every
    dependency it imports, a credential that can open pull requests on the
    datastore buys nothing and widens what a compromised adapter can do.
    """
    spec = AdapterSpec(
        key='one-key',
        module='every_eval_ever.adapters.llm_stats.adapter',
        collections=('llm-stats',),
        required_env=('LLM_STATS_API_KEY',),
    )

    env = runner.adapter_environment(
        spec,
        raw_dir=tmp_path / 'raw',
        base_env={
            'LLM_STATS_API_KEY': 'mine',
            'PATH': '/usr/bin',
            # Every spelling the Hub client and its dependencies read.
            # Removing three of four leaves the credential in place.
            **dict.fromkeys(runner.PUBLICATION_ENV, 'write-token'),
        },
    )

    assert not runner.PUBLICATION_ENV & set(env)
    assert {
        'HF_TOKEN',
        'HF_HUB_TOKEN',
        'HUGGING_FACE_HUB_TOKEN',
        'HUGGINGFACEHUB_API_TOKEN',
    } <= runner.PUBLICATION_ENV
    assert env['LLM_STATS_API_KEY'] == 'mine'


def test_an_adapter_that_asks_for_a_hub_token_still_gets_it(tmp_path) -> None:
    """Stripping is by default, not by prohibition.

    No adapter needs one today. If one ever reads a gated dataset, declaring
    it in the catalog is the way to say so, and the declaration is what makes
    the exception visible in review.
    """
    spec = AdapterSpec(
        key='gated',
        module='every_eval_ever.adapters.hle.adapter',
        collections=('hle',),
        required_env=('HF_TOKEN',),
    )

    env = runner.adapter_environment(
        spec, raw_dir=tmp_path / 'raw', base_env={'HF_TOKEN': 'read-token'}
    )

    assert env['HF_TOKEN'] == 'read-token'


def test_paperswithcode_gets_its_bucket_token_but_not_the_publish_token(
    tmp_path,
) -> None:
    from every_eval_ever.adapters import catalog

    env = runner.adapter_environment(
        catalog.get('paperswithcode'),
        raw_dir=tmp_path / 'raw',
        base_env={
            'HF_TOKEN': 'write-token',
            'PAPERSWITHCODE_HF_TOKEN': 'bucket-token',
        },
    )

    assert env['PAPERSWITHCODE_HF_TOKEN'] == 'bucket-token'
    assert 'HF_TOKEN' not in env


def test_adapter_output_encoding_does_not_depend_on_the_platform(
    tmp_path,
) -> None:
    """An adapter must not die on the arrow in its own summary line."""
    package = tmp_path / 'unicode_pkg'
    package.mkdir()
    (package / '__init__.py').write_text('', encoding='utf-8')
    (package / 'adapter.py').write_text(
        "print('done \u2192 data/demo')\n", encoding='utf-8'
    )
    spec = AdapterSpec(
        key='chatty',
        module='unicode_pkg.adapter',
        collections=(COLLECTION,),
    )

    process = runner.run_adapter(
        spec,
        data_root=tmp_path / 'data',
        raw_dir=tmp_path / 'raw',
        base_env={'PYTHONPATH': str(tmp_path)},
    )

    assert process.ok, process.stderr
    assert 'done → data/demo' in process.stdout


def test_raw_capture_is_pointed_at_this_runs_own_directory(pipeline) -> None:
    outcome = pipeline(
        {f'demo-org/demo-model/{UUID_A}.json': record_without_samples()}
    )

    assert outcome.raw_dir.name == 'raw'
    assert outcome.raw_dir.parent == outcome.staging_dir.parent


def test_a_hanging_adapter_is_killed_and_reported(tmp_path) -> None:
    """A stuck scrape must end the job, not occupy the runner forever."""
    package = tmp_path / 'hang_pkg'
    package.mkdir()
    (package / '__init__.py').write_text('', encoding='utf-8')
    (package / 'adapter.py').write_text(
        'import time\ntime.sleep(120)\n', encoding='utf-8'
    )
    spec = AdapterSpec(
        key='slow',
        module='hang_pkg.adapter',
        collections=(COLLECTION,),
        # A fraction of a minute, so the test exercises the timeout without
        # waiting for the smallest budget a real adapter would be given.
        timeout_minutes=0.02,
    )

    process = runner.run_adapter(
        spec,
        data_root=tmp_path / 'data',
        raw_dir=tmp_path / 'raw',
        base_env={'PYTHONPATH': str(tmp_path)},
    )

    assert process.argv[0] == sys.executable
    assert process.argv[1:3] == ['-m', 'hang_pkg.adapter']
    assert process.timed_out
    assert not process.ok
    assert process.returncode != 0
    assert 'timed out' in process.stderr


def test_validation_of_an_empty_tree_is_not_publishable(tmp_path) -> None:
    staging = tmp_path / 'staging'
    (staging / 'data').mkdir(parents=True)

    summary = runner.validate_staging(staging)

    assert not summary.publishable
    assert summary.valid == 0


def test_discover_and_stamp_support_compressed_aggregates_and_companions(
    tmp_path,
) -> None:
    from every_eval_ever import io as eee_io

    staging = tmp_path / 'staging'
    folder = staging / 'data' / COLLECTION / 'demo-org' / 'demo-model'
    folder.mkdir(parents=True)

    agg = record_without_samples()
    traces_text = (
        json.dumps(
            {
                'schema_version': runner.SCHEMA_VERSION,
                'evaluation_id': agg['evaluation_id'],
                'model_id': agg['model_info']['id'],
                'sample_id': 's1',
                'trace': {
                    'schema_version': 'ATIF-v1.8',
                    'agent': {'name': 'demo', 'version': '1.0'},
                    'steps': [
                        {'step_id': 1, 'source': 'user', 'message': 'hi'},
                        {'step_id': 2, 'source': 'agent', 'message': 'ok'},
                    ],
                },
            }
        )
        + '\n'
    ).encode('utf-8')
    traces_gz = eee_io.compress_bytes(traces_text, 'gz')
    traces_path = folder / f'{UUID_A}_traces.jsonl.gz'
    traces_path.write_bytes(traces_gz)

    agg['detailed_traces'] = {
        'format': 'jsonl',
        'file_path': (
            f'data/{COLLECTION}/demo-org/demo-model/{UUID_A}_traces.jsonl.gz'
        ),
        'trace_format': 'ATIF',
        'hash_algorithm': 'sha256',
        'checksum': hashlib.sha256(traces_gz).hexdigest(),
        'total_rows': 1,
    }
    agg_path = folder / f'{UUID_A}.json.gz'
    agg_path.write_bytes(
        eee_io.compress_bytes(json.dumps(agg).encode('utf-8'), 'gz')
    )

    spec = AdapterSpec(
        key='demo',
        module='demo.adapter',
        collections=(COLLECTION,),
    )
    records = runner.discover_records(staging, spec)
    assert len(records) == 1
    assert records[0].repo_path.endswith(f'{UUID_A}.json.gz')
    assert records[0].traces_repo_path is not None
    assert records[0].traces_repo_path.endswith(f'{UUID_A}_traces.jsonl.gz')

    summary = runner.validate_staging(staging)
    assert summary.publishable, summary.problems

    upload_dir = tmp_path / 'upload'
    runner.build_upload_tree(
        records, upload_dir, adapter='demo', run_date=date(2026, 12, 1)
    )
    stamped_agg = upload_dir / records[0].repo_path
    stamped_traces = upload_dir / records[0].traces_repo_path
    assert stamped_traces.read_bytes() == traces_gz
    stamped_payload = json.loads(eee_io.read_eee_text(stamped_agg))
    assert (
        stamped_payload['source_metadata']['additional_details']['cron_adapter']
        == 'demo'
    )


def test_discover_records_rejects_duplicate_compression_variants(
    tmp_path,
) -> None:
    from every_eval_ever import io as eee_io

    staging = tmp_path / 'staging'
    folder = staging / 'data' / COLLECTION / 'demo-org' / 'demo-model'
    folder.mkdir(parents=True)
    raw = json.dumps(record_without_samples()).encode('utf-8')
    (folder / f'{UUID_A}.json').write_bytes(raw)
    (folder / f'{UUID_A}.json.gz').write_bytes(eee_io.compress_bytes(raw, 'gz'))

    spec = AdapterSpec(
        key='demo', module='demo.adapter', collections=(COLLECTION,)
    )
    with pytest.raises(runner.StagingError, match='duplicate physical variant'):
        runner.discover_records(staging, spec)

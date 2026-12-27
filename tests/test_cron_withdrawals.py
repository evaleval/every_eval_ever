"""Rows a source stops listing: when they are marked, and what is written.

The rule is in ``withdrawals.observe``; ``_finish`` decides which runs count
and keeps the datastore's marker file and the raw store's ledger in step.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import date
from pathlib import Path

import pytest
from huggingface_hub.errors import EntryNotFoundError

from every_eval_ever.adapters import catalog
from every_eval_ever.cron import __main__ as cli
from every_eval_ever.cron import runner, store, submit, withdrawals
from every_eval_ever.cron.withdrawals import RowKey, TrackedRow
from tests.test_cron_store_and_submit import FakeHub

RUN_DATE = date(2026, 8, 10)
MARKERS = withdrawals.marker_path('hle')
LISTING = store.listing_path('hle')


@pytest.fixture(autouse=True)
def no_ci_environment(monkeypatch):
    for name in ('GITHUB_STEP_SUMMARY', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('EEE_ALLOW_PRODUCTION', 'true')
    monkeypatch.setattr(store, 'wait_before_retry', lambda attempt: None)


def key(model: str, name: str = 'hle', metric: str = 'accuracy') -> RowKey:
    return RowKey(
        collection='hle',
        model_id=f'org/{model}',
        evaluation_name=name,
        metric_id=metric,
        metric_name=None,
        metric_parameters=None,
    )


def listed(*keys: RowKey) -> list[RowKey]:
    return list(keys)


def observe(previous, keys, *, run_date: str, at: str = '200'):
    return withdrawals.observe(
        previous, keys, run_date=run_date, retrieved_at=at
    )


def tracked(row: RowKey, *, missing: int = 0, withdrawn: str | None = None):
    return TrackedRow(
        key=row,
        missing_runs=missing,
        missing_since='100' if missing else None,
        withdrawn_since=withdrawn,
    )


def ledger(*rows: TrackedRow) -> dict[RowKey, TrackedRow]:
    return {row.key: row for row in rows}


FOUR = [key('a'), key('b'), key('c'), key('d')]


# --- the rule ------------------------------------------------------------


def test_a_row_missing_from_two_runs_in_a_row_is_withdrawn() -> None:
    first = observe(
        ledger(*(tracked(row) for row in FOUR)),
        listed(*FOUR[1:]),
        run_date='2026-08-10',
    )
    assert first.withdrawn == []
    assert first.newly_missing == 1
    assert first.rows[key('a')].missing_runs == 1

    second = observe(
        first.rows, listed(*FOUR[1:]), run_date='2026-08-11', at='300'
    )
    (row,) = second.withdrawn
    assert row.key == key('a')
    assert row.withdrawn_since == '2026-08-11'
    # The first run that missed it, not the one that marked it.
    assert row.missing_since == '200'
    assert second.rows[key('b')] == TrackedRow(key('b'))


def test_a_row_listed_between_two_misses_starts_counting_again() -> None:
    first = observe(
        ledger(*(tracked(row) for row in FOUR)),
        listed(*FOUR[1:]),
        run_date='2026-08-10',
    )
    back = observe(first.rows, listed(*FOUR), run_date='2026-08-11')
    gone = observe(back.rows, listed(*FOUR[1:]), run_date='2026-08-12')
    assert gone.withdrawn == []
    assert gone.rows[key('a')].missing_runs == 1


def test_a_withdrawn_row_listed_again_is_no_longer_withdrawn() -> None:
    previous = ledger(
        *(tracked(row) for row in FOUR[1:]),
        tracked(key('a'), missing=2, withdrawn='2026-08-05'),
    )
    observation = observe(previous, listed(*FOUR), run_date='2026-08-10')
    assert [row.key for row in observation.relisted] == [key('a')]
    assert observation.rows[key('a')].withdrawn_since is None
    assert withdrawals.markers_text('hle', observation.rows) == ''


def test_a_withdrawn_row_stays_withdrawn_while_it_stays_away() -> None:
    previous = ledger(
        *(tracked(row) for row in FOUR[1:]),
        tracked(key('a'), missing=2, withdrawn='2026-08-05'),
    )
    observation = observe(previous, listed(*FOUR[1:]), run_date='2026-08-10')
    assert observation.withdrawn == []
    assert observation.rows[key('a')].withdrawn_since == '2026-08-05'


def test_many_rows_gone_at_once_are_not_marked() -> None:
    previous = ledger(*(tracked(row) for row in FOUR))
    observation = observe(previous, listed(*FOUR[2:]), run_date='2026-08-10')
    assert observation.held_back
    assert observation.vanished_at_once == [key('a'), key('b')]
    assert observation.withdrawn == []
    assert observation.newly_missing == 0
    # Forgotten, so the next run does not count them either.
    assert set(observation.rows) == {key('c'), key('d')}
    assert 'none was marked' in observation.message()


def test_the_guard_also_spares_rows_already_missing_once() -> None:
    rows = [key(name) for name in 'abcdefgh']
    previous = ledger(
        tracked(rows[0], missing=1), *(tracked(row) for row in rows[1:])
    )
    observation = observe(previous, listed(*rows[4:]), run_date='2026-08-10')
    assert observation.held_back
    assert observation.withdrawn == []
    assert observation.rows[rows[0]].missing_runs == 1


def test_one_row_in_four_gone_is_not_too_many() -> None:
    observation = observe(
        ledger(*(tracked(row) for row in FOUR)),
        listed(*FOUR[1:]),
        run_date='2026-08-10',
    )
    assert not observation.held_back


def test_a_row_listed_twice_in_a_run_is_never_marked() -> None:
    twice = listed(key('a'), key('a'), key('b'), key('c'), key('d'))
    first = observe(
        ledger(*(tracked(row) for row in FOUR)), twice, run_date='2026-08-10'
    )
    assert key('a') not in first.rows
    assert first.ambiguous == 1
    later = observe(first.rows, listed(*FOUR[1:]), run_date='2026-08-11')
    later = observe(later.rows, listed(*FOUR[1:]), run_date='2026-08-12')
    assert later.withdrawn == []


def test_a_cold_start_only_records_what_is_listed() -> None:
    observation = observe({}, listed(*FOUR), run_date='2026-08-10')
    assert set(observation.rows) == set(FOUR)
    assert observation.message() is None


# --- what a row is -------------------------------------------------------


def record(score: float, **result_extra) -> dict:
    return {
        'model_info': {'id': 'org/a'},
        'retrieved_timestamp': '200',
        'evaluation_results': [
            {
                'evaluation_name': 'hle',
                'evaluation_result_id': f'org/a/{score}#hle',
                'metric_config': {
                    'metric_id': 'accuracy',
                    'metric_name': 'Accuracy',
                    'max_score': 1,
                },
                'score_details': {'score': score},
                **result_extra,
            }
        ],
    }


def test_a_changed_score_or_relabelled_metadata_is_the_same_row() -> None:
    before = withdrawals.row_keys('hle', record(0.5))
    after = withdrawals.row_keys(
        'hle',
        record(
            0.6,
            source_data={'url': ['https://example/new']},
            generation_config={'temperature': 0},
        ),
    )
    assert before == after


def test_a_different_metric_or_parameter_is_another_row() -> None:
    base = record(0.5)
    other = record(0.5)
    other['evaluation_results'][0]['metric_config']['metric_parameters'] = {
        'k': 3
    }
    assert withdrawals.row_keys('hle', base) != withdrawals.row_keys(
        'hle', other
    )


def test_the_runner_attaches_each_records_rows(tmp_path: Path) -> None:
    staging = tmp_path / 'staging'
    path = staging / 'data/hle/org/a/00000000-0000-4000-8000-000000000000.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record(0.5)), encoding='utf-8')

    (staged,) = runner.discover_records(staging, catalog.get('hle'))

    assert staged.rows == (
        RowKey(
            collection='hle',
            model_id='org/a',
            evaluation_name='hle',
            metric_id='accuracy',
            metric_name='Accuracy',
            metric_parameters=None,
        ),
    )
    assert staged.retrieved_timestamp == '200'


# --- what is stored ------------------------------------------------------


def test_the_ledger_reads_back_as_written() -> None:
    rows = ledger(
        tracked(key('b')),
        tracked(key('a'), missing=2, withdrawn='2026-08-05'),
    )
    text = withdrawals.ledger_text(rows)
    assert withdrawals.parse_ledger(text) == rows
    # A listed row is its key alone.
    assert 'missing_runs' not in text.splitlines()[1]
    assert withdrawals.ledger_text(dict(reversed(rows.items()))) == text


def test_the_marker_file_names_what_a_consumer_matches_on() -> None:
    rows = ledger(
        tracked(key('b')),
        tracked(key('a'), missing=2, withdrawn='2026-08-05'),
    )
    (line,) = withdrawals.markers_text('hle', rows).splitlines()
    assert json.loads(line) == {
        'adapter': 'hle',
        'collection': 'hle',
        'model_id': 'org/a',
        'evaluation_name': 'hle',
        'metric_id': 'accuracy',
        'metric_name': None,
        'metric_parameters': None,
        'missing_since': '100',
        'withdrawn_since': '2026-08-05',
    }


def test_an_unreadable_ledger_stops_the_run() -> None:
    hub = FakeHub({LISTING: '{"collection": "hle"}\n'})
    with pytest.raises(store.StoreError, match='not a readable row ledger'):
        store.RawStore(hub).read_state('hle')


# --- a run ---------------------------------------------------------------


def staged(tmp_path: Path, *models: str) -> list[runner.StagedRecord]:
    return [
        runner.StagedRecord(
            aggregate=tmp_path / f'{model}.json',
            repo_path=f'data/hle/org/{model}/x.json',
            collection='hle',
            model_id=f'org/{model}',
            fingerprint=f'known-{model}',
            retrieved_timestamp='500',
            rows=(key(model),),
        )
        for model in models
    ]


def outcome_listing(
    tmp_path: Path, *models: str, status: runner.Status = 'completed'
) -> runner.RunOutcome:
    raw = tmp_path / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    records = staged(tmp_path, *models)
    return runner.RunOutcome(
        adapter='hle',
        run_date=RUN_DATE,
        status=status,
        staging_dir=tmp_path / 'staging',
        upload_dir=tmp_path / 'upload',
        raw_dir=raw,
        records=records,
        skipped_unchanged=records,
    )


def hub_with(*rows: TrackedRow, files: dict | None = None) -> FakeHub:
    return FakeHub(
        {LISTING: withdrawals.ledger_text(ledger(*rows)), **(files or {})}
    )


def finish(outcome, hub, spec=None, **kwargs):
    return cli._finish(
        outcome,
        spec=spec or catalog.get('hle'),
        state=store.RawStore(hub).read_state('hle'),
        raw_store=store.RawStore(hub),
        submitter=submit.DatastoreSubmitter(hub),
        run_url='https://github.com/x/actions/runs/1',
        run_token='run-1-1',
        dry_run=kwargs.pop('dry_run', False),
    )


def test_a_row_withdrawn_by_a_run_is_written_to_the_datastore(
    tmp_path,
) -> None:
    hub = hub_with(
        tracked(key('a'), missing=1), *(tracked(row) for row in FOUR[1:])
    )

    assert finish(outcome_listing(tmp_path, 'b', 'c', 'd'), hub) == 0

    (line,) = hub.files[MARKERS].splitlines()
    assert json.loads(line)['model_id'] == 'org/a'
    marker_commit = next(
        commit
        for commit in hub.commits
        if commit['operations'][0].path_in_repo == MARKERS
    )
    assert marker_commit['commit_message'] == (
        'cron: hle 2026-08-10 withdrawals (1 row(s))'
    )
    assert (
        'https://github.com/x/actions/runs/1'
        in (marker_commit['commit_description'])
    )
    closing = [
        commit
        for commit in hub.commits
        if commit['repo_id'] == store.DEFAULT_RAW_REPO
    ][-1]
    assert LISTING in {op.path_in_repo for op in closing['operations']}
    rows = withdrawals.parse_ledger(hub.files[LISTING])
    assert rows[key('a')].withdrawn_since == '2026-08-10'
    assert rows[key('a')].missing_since == '100'
    report = json.loads(
        hub.files[f'{store.raw_prefix("hle", RUN_DATE, "run-1-1")}/run.json']
    )
    assert report['withdrawals']['withdrawn'][0]['model_id'] == 'org/a'


def test_a_row_listed_again_leaves_the_marker_file(tmp_path) -> None:
    previous = [
        tracked(key('a'), missing=2, withdrawn='2026-08-05'),
        *(tracked(row) for row in FOUR[1:]),
    ]
    hub = hub_with(
        *previous,
        files={MARKERS: withdrawals.markers_text('hle', ledger(*previous))},
    )

    assert finish(outcome_listing(tmp_path, 'a', 'b', 'c', 'd'), hub) == 0

    assert hub.files[MARKERS] == ''


def test_a_partial_run_marks_nothing(tmp_path) -> None:
    hub = hub_with(
        tracked(key('a'), missing=1), *(tracked(row) for row in FOUR[1:])
    )
    before = hub.files[LISTING]

    finish(outcome_listing(tmp_path, 'b', 'c', 'd', status='partial'), hub)

    assert MARKERS not in hub.files
    assert hub.files[LISTING] == before


def test_an_adapter_that_leaves_rows_out_marks_nothing(tmp_path) -> None:
    spec = dataclasses.replace(catalog.get('hle'), lists_whole_source=False)
    hub = hub_with(
        tracked(key('a'), missing=1), *(tracked(row) for row in FOUR[1:])
    )
    before = hub.files[LISTING]

    finish(outcome_listing(tmp_path, 'b', 'c', 'd'), hub, spec=spec)

    assert MARKERS not in hub.files
    assert hub.files[LISTING] == before


def test_epoch_ai_is_not_read_as_listing_its_whole_source() -> None:
    spec = catalog.get('epoch_ai')
    assert '--skip-published' in spec.extra_args
    assert spec.lists_whole_source is False


def test_a_dry_run_writes_neither_file(tmp_path) -> None:
    hub = hub_with(
        tracked(key('a'), missing=1), *(tracked(row) for row in FOUR[1:])
    )
    before = hub.files[LISTING]

    finish(outcome_listing(tmp_path, 'b', 'c', 'd'), hub, dry_run=True)

    assert MARKERS not in hub.files
    assert hub.files[LISTING] == before


def test_a_run_with_nothing_withdrawn_does_not_read_the_marker_file(
    tmp_path,
) -> None:
    hub = hub_with(*(tracked(row) for row in FOUR))
    reads: list[str] = []
    original = hub.hf_hub_download

    def recording(**kwargs):
        reads.append(kwargs['filename'])
        return original(**kwargs)

    hub.hf_hub_download = recording
    finish(outcome_listing(tmp_path, 'a', 'b', 'c', 'd'), hub)

    assert MARKERS not in reads
    assert MARKERS not in hub.files


class FailingMarkerHub(FakeHub):
    """Refuses every commit to the marker file, landing nothing."""

    def create_commit(self, **kwargs):
        if kwargs['operations'][0].path_in_repo == MARKERS:
            self.commits.append(kwargs)
            raise RuntimeError('Hub unavailable')
        return super().create_commit(**kwargs)


def test_a_marker_that_could_not_be_written_keeps_the_ledger(
    tmp_path,
) -> None:
    rows = [tracked(key('a'), missing=1), *(tracked(row) for row in FOUR[1:])]
    hub = FailingMarkerHub({LISTING: withdrawals.ledger_text(ledger(*rows))})
    before = hub.files[LISTING]

    assert finish(outcome_listing(tmp_path, 'b', 'c', 'd'), hub) == 1

    assert hub.files[LISTING] == before
    assert MARKERS not in hub.files
    report = json.loads(
        hub.files[f'{store.raw_prefix("hle", RUN_DATE, "run-1-1")}/run.json']
    )
    assert 'Hub unavailable' in report['withdrawals_error']


def test_a_marker_file_left_by_a_lost_ledger_commit_is_repaired(
    tmp_path,
) -> None:
    """The marker landed but the ledger did not, then the row came back."""
    rows = [tracked(key('a'), missing=1), *(tracked(row) for row in FOUR[1:])]
    stale = withdrawals.markers_text(
        'hle',
        ledger(
            tracked(key('a'), missing=2, withdrawn='2026-08-09'),
            *(tracked(row) for row in FOUR[1:]),
        ),
    )
    hub = hub_with(*rows, files={MARKERS: stale})

    assert finish(outcome_listing(tmp_path, 'a', 'b', 'c', 'd'), hub) == 0

    assert hub.files[MARKERS] == ''


def test_an_unchanged_listing_leaves_the_ledger_unchanged(tmp_path) -> None:
    hub = hub_with(*(tracked(row) for row in FOUR))
    before = hub.files[LISTING]

    finish(outcome_listing(tmp_path, 'a', 'b', 'c', 'd'), hub)

    assert hub.files[LISTING] == before


def test_a_row_goes_missing_from_the_runs_earliest_retrieval(
    tmp_path,
) -> None:
    hub = hub_with(*(tracked(row) for row in FOUR))
    outcome = outcome_listing(tmp_path, 'b', 'c', 'd')
    outcome.records[1] = dataclasses.replace(
        outcome.records[1], retrieved_timestamp='450.5'
    )

    finish(outcome, hub)

    rows = withdrawals.parse_ledger(hub.files[LISTING])
    assert rows[key('a')].missing_since == '450.5'


def test_a_run_without_epoch_timestamps_is_not_counted(tmp_path) -> None:
    hub = hub_with(*(tracked(row) for row in FOUR))
    before = hub.files[LISTING]
    outcome = outcome_listing(tmp_path, 'b', 'c', 'd')
    outcome.records[0] = dataclasses.replace(
        outcome.records[0], retrieved_timestamp='2026-08-10T00:00:00Z'
    )

    finish(outcome, hub)

    assert hub.files[LISTING] == before


# --- writing one datastore file -----------------------------------------


class LandThenFail(FakeHub):
    def create_commit(self, **kwargs):
        super().create_commit(**kwargs)
        raise RuntimeError('timed out')


def test_a_replacement_that_landed_despite_an_error_is_accepted() -> None:
    hub = LandThenFail({MARKERS: 'old\n'})
    submit.DatastoreSubmitter(hub).replace_file(
        MARKERS, 'new\n', message='m', description='d'
    )
    assert hub.files[MARKERS] == 'new\n'
    assert len(hub.commits) == 1


class ConflictOnce(FakeHub):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.refused = False

    def create_commit(self, **kwargs):
        if not self.refused:
            self.refused = True
            raise RuntimeError('412 Precondition Failed: A commit has happened')
        return super().create_commit(**kwargs)


def test_a_replacement_refused_by_a_concurrent_commit_is_retried(
    monkeypatch,
) -> None:
    monkeypatch.setattr(store, 'is_commit_conflict', lambda exc: True)
    hub = ConflictOnce({MARKERS: 'old\n'})
    submit.DatastoreSubmitter(hub).replace_file(
        MARKERS, 'new\n', message='m', description='d'
    )
    assert hub.files[MARKERS] == 'new\n'


def test_a_replacement_that_cannot_be_checked_is_an_error() -> None:
    hub = FakeHub({MARKERS: 'old\n'})
    hub.commit_error = RuntimeError('timed out')
    hub.download_error = RuntimeError('503')
    with pytest.raises(submit.SubmissionError, match='could not write'):
        submit.DatastoreSubmitter(hub).replace_file(
            MARKERS, 'new\n', message='m', description='d'
        )


def test_an_absent_datastore_file_reads_as_none() -> None:
    assert submit.DatastoreSubmitter(FakeHub()).read_text(MARKERS) is None
    hub = FakeHub()
    hub.download_error = EntryNotFoundError('gone')
    assert submit.DatastoreSubmitter(hub).read_text(MARKERS) is None

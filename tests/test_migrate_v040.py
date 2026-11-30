"""Tests for the datastore migration tool to schema 0.4.0."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever import io as eee_io
from every_eval_ever.helpers.details import (
    agentic_eval_details,
    encode_detail,
    llm_scoring_details,
)
from every_eval_ever.schema import get_schema_version
from every_eval_ever.tools import migrate_v040
from every_eval_ever.tools.migrate_v040 import (
    AggregateChanges,
    MigrationError,
    failure_reason,
    failure_tally,
    item_score_type_for,
    migrate_aggregate,
    migrate_result,
    migrate_sample_row,
    trajectory_rows_from_samples,
)
from every_eval_ever.trajectory_types import TrajectoryLog
from every_eval_ever.validator.validation_core import validate_file

FIXTURES = Path(__file__).parent / 'data' / 'migrate_v040'
TARGET = get_schema_version()

DEMO = (
    'data/demo-source/demo-org/demo-model/'
    'f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40.json'
)
AGENTIC = (
    'data/agentic-bench/demo-org/demo-agent-model/'
    '2c6f8a1e-7b3d-4f59-9a1c-5e0d8b7c4a31.json'
)
JUDGE = (
    'data/judge-bench/demo-org/demo-model/'
    '8d4e2b90-1c5a-4e6f-b3a7-9f0c2d6e1b58.json'
)


def _fixture_json(relative: str) -> dict:
    return json.loads((FIXTURES / relative).read_text(encoding='utf-8'))


def _samples_path(aggregate_path: Path, suffix: str = '') -> Path:
    return aggregate_path.with_name(
        f'{aggregate_path.stem}{eee_io.SAMPLES_SUFFIX}{suffix}'
    )


def _trajectories_path(aggregate_path: Path, suffix: str = '') -> Path:
    return aggregate_path.with_name(
        f'{aggregate_path.stem}{eee_io.TRAJECTORIES_SUFFIX}{suffix}'
    )


def _fixture_rows(relative: str) -> list[dict]:
    text = _samples_path(FIXTURES / relative).read_text(encoding='utf-8')
    return [json.loads(line) for line in text.split('\n') if line]


def _rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in eee_io.read_eee_text(path).split('\n')
        if line
    ]


@pytest.fixture
def datastore(tmp_path: Path) -> Path:
    """A writable copy of the 0.3.0 fixtures, laid out as a datastore."""
    shutil.copytree(FIXTURES / 'data', tmp_path / 'data')
    return tmp_path


def _snapshot(root: Path) -> dict[str, bytes | None]:
    return {
        path.relative_to(root).as_posix(): (
            path.read_bytes() if path.is_file() else None
        )
        for path in sorted(root.rglob('*'))
    }


def _assert_validates(root: Path, *results: str) -> None:
    """Validate every file of the given results, semantic checks included."""
    paths = [
        path
        for result in results
        for path in eee_io.iter_eee_results([(root / result).parent])
    ]
    assert len(paths) >= len(results)
    repository = {path.relative_to(root).as_posix(): path for path in paths}
    for repo_path, path in repository.items():
        report = validate_file(
            path,
            repo_path=repo_path,
            available_files=repository,
            read_repo_file=lambda name: eee_io.read_eee_text(repository[name]),
            run_semantic_checks=True,
        )
        assert report.valid and not report.errors, (repo_path, report.errors)


# --- migrate_aggregate -------------------------------------------------------


def test_migrate_aggregate_moves_every_removed_field():
    source = _fixture_json(JUDGE)
    old = source['evaluation_results'][0]
    changes = AggregateChanges()

    migrated = migrate_aggregate(source, changes)
    result = migrated['evaluation_results'][0]

    assert migrated['schema_version'] == TARGET
    # The top-level timestamp is not the one that was renamed.
    assert migrated['evaluation_timestamp'] == source['evaluation_timestamp']
    assert 'evaluation_timestamp' not in result
    assert result['evaluation_results_timestamp'] == '2025-06-15T12:00:00Z'

    assert 'details' not in result['score_details']
    assert result['score_details'] == {
        'score': 7.5,
        'uncertainty': {'standard_error': {'value': 0.12}},
        'additional_details': {'n_samples': '200', 'judge_agreement': '0.81'},
    }

    scoring = old['metric_config']['llm_scoring']
    assert 'llm_scoring' not in {
        key for key in result['metric_config'] if key != 'additional_details'
    }
    assert result['metric_config']['additional_details'] == {
        'bounds_status': 'stated',
        'llm_scoring': encode_detail(scoring),
    }
    assert result['metric_config']['additional_details'] == {
        'bounds_status': 'stated',
        **llm_scoring_details(
            scoring['judges'],
            scoring['input_prompt'],
            aggregation_method=scoring['aggregation_method'],
        ),
    }

    old_args = old['generation_config']['generation_args']
    assert result['generation_config']['generation_args'] == {
        'temperature': 0.0,
        'max_tokens': 1024,
    }
    assert result['generation_config']['additional_details'] == {
        'seed': '7',
        **agentic_eval_details(
            available_tools=old_args['agentic_eval_config']['available_tools'],
            eval_plan=old_args['eval_plan'],
            eval_limits=old_args['eval_limits'],
        ),
    }
    assert json.loads(
        result['generation_config']['additional_details']['eval_limits']
    ) == {'message_limit': 50, 'token_limit': 200000}

    assert changes.counts == {
        'schema_version': 1,
        'evaluation_results_timestamp': 1,
        'score_details.additional_details': 1,
        'llm_scoring': 1,
        'agentic_eval_config': 1,
        'eval_plan': 1,
        'eval_limits': 1,
    }
    assert changes.notes == []


def test_migrate_aggregate_leaves_its_input_alone_and_is_idempotent():
    source = _fixture_json(JUDGE)
    before = copy.deepcopy(source)

    migrated = migrate_aggregate(source)
    changes = AggregateChanges()
    again = migrate_aggregate(migrated, changes)

    assert source == before
    assert again == migrated
    assert again is not migrated
    assert json.dumps(again) == json.dumps(migrated)
    assert not changes.counts


def test_migrate_aggregate_keeps_key_positions():
    migrated = migrate_aggregate(_fixture_json(JUDGE))
    result = migrated['evaluation_results'][0]

    assert list(result) == [
        'evaluation_result_id',
        'evaluation_name',
        'source_data',
        'evaluation_results_timestamp',
        'metric_config',
        'score_details',
        'generation_config',
    ]
    assert list(result['score_details']) == [
        'score',
        'uncertainty',
        'additional_details',
    ]


def _result_with(**overrides) -> dict:
    record = _fixture_json(DEMO)
    record.pop('detailed_evaluation_results')
    record['evaluation_results'][0].update(overrides)
    return record


def test_empty_agentic_objects_are_skipped_and_empty_generation_args_dropped():
    record = _result_with(
        generation_config={
            'generation_args': {
                # What the 0.3.0 Inspect converter stored for a task
                # without tools.
                'agentic_eval_config': {'available_tools': []},
                'eval_plan': {'name': None, 'steps': None},
                'eval_limits': None,
            }
        }
    )
    changes = AggregateChanges()

    migrated = migrate_aggregate(record, changes)

    assert migrated['evaluation_results'][0]['generation_config'] == {}
    assert changes.counts == {
        'schema_version': 1,
        'agentic_eval_config (empty, dropped)': 1,
        'eval_plan (empty, dropped)': 1,
        'eval_limits (empty, dropped)': 1,
        'generation_args (left empty, dropped)': 1,
    }
    # The same values produce no entry in the adapters' helper either.
    assert agentic_eval_details(available_tools=[], eval_plan={}) == {}


def test_generation_args_that_were_already_empty_are_kept():
    record = _result_with(generation_config={'generation_args': {}})

    migrated = migrate_aggregate(record)

    assert migrated['evaluation_results'][0]['generation_config'] == {
        'generation_args': {}
    }


def test_partly_set_agentic_objects_keep_only_what_is_set():
    record = _result_with(
        generation_config={
            'generation_args': {
                'temperature': 0.2,
                'eval_plan': {'name': 'plan', 'steps': [], 'config': None},
                'eval_limits': {'time_limit': None, 'token_limit': 10},
            }
        }
    )

    config = migrate_aggregate(record)['evaluation_results'][0][
        'generation_config'
    ]

    assert config == {
        'generation_args': {'temperature': 0.2},
        'additional_details': {
            'eval_plan': '{"name": "plan", "steps": []}',
            'eval_limits': '{"token_limit": 10}',
        },
    }


def test_agentic_eval_config_with_unmodelled_keys_is_encoded_whole():
    stored = {'available_tools': [], 'max_tool_output': 4096}
    record = _result_with(
        generation_config={'generation_args': {'agentic_eval_config': stored}}
    )

    config = migrate_aggregate(record)['evaluation_results'][0][
        'generation_config'
    ]

    assert config == {
        'additional_details': {'agentic_eval_config': encode_detail(stored)}
    }


def test_score_details_merge_prefers_additional_details_and_says_so():
    record = _result_with(
        score_details={
            'score': 0.75,
            'details': {'n': '10', 'split': 'test'},
            'additional_details': {'n': '12', 'seed': '1'},
        }
    )
    changes = AggregateChanges()

    migrated = migrate_aggregate(record, changes)

    assert migrated['evaluation_results'][0]['score_details'] == {
        'score': 0.75,
        'additional_details': {'n': '12', 'split': 'test', 'seed': '1'},
    }
    assert changes.counts['score_details.details keys overridden'] == 1
    assert len(changes.notes) == 1
    assert "details['n'] dropped" in changes.notes[0]


def test_score_details_merge_without_conflict_reports_none():
    record = _result_with(
        score_details={
            'score': 0.75,
            'details': {'n': '10'},
            'additional_details': {'n': '10', 'seed': '1'},
        }
    )
    changes = AggregateChanges()

    migrate_aggregate(record, changes)

    assert 'score_details.details keys overridden' not in changes.counts
    assert changes.notes == []


def test_a_different_value_already_under_the_destination_key_is_an_error():
    scoring = _fixture_json(JUDGE)['evaluation_results'][0]['metric_config'][
        'llm_scoring'
    ]
    record = _result_with()
    metric_config = record['evaluation_results'][0]['metric_config']
    metric_config['llm_scoring'] = scoring
    metric_config['additional_details'] = {'llm_scoring': '{"judges": []}'}

    with pytest.raises(MigrationError, match="additional_details\\['llm_scoring'\\]"):
        migrate_aggregate(record)

    metric_config['additional_details'] = {
        'llm_scoring': encode_detail(scoring)
    }
    migrated = migrate_aggregate(record)
    assert migrated['evaluation_results'][0]['metric_config'][
        'additional_details'
    ] == {'llm_scoring': encode_detail(scoring)}


def test_conflicting_agentic_destination_is_an_error():
    record = _result_with(
        generation_config={
            'generation_args': {'eval_limits': {'token_limit': 10}},
            'additional_details': {'eval_limits': '{"token_limit": 99}'},
        }
    )

    with pytest.raises(MigrationError, match='eval_limits'):
        migrate_aggregate(record)


def test_conflicting_result_timestamps_are_an_error():
    record = _result_with(
        evaluation_timestamp='1', evaluation_results_timestamp='2'
    )

    with pytest.raises(MigrationError, match='evaluation_results_timestamp'):
        migrate_aggregate(record)


@pytest.mark.parametrize('version', ['0.2.2', '0.2.0', '0.1', '0.3.0'])
def test_any_older_schema_version_is_migrated(version):
    record = _fixture_json(JUDGE)
    record['schema_version'] = version
    expected = migrate_aggregate(_fixture_json(JUDGE))

    assert migrate_aggregate(record) == expected
    assert expected['schema_version'] == TARGET


@pytest.mark.parametrize(
    'version', ['0.2.2', 'instance_level_eval_0.2.2', ' 0.3.0 ', TARGET]
)
def test_older_row_versions_are_migrated_whatever_their_spelling(version):
    row = _fixture_rows(DEMO)[0]
    row['schema_version'] = version

    migrated = migrate_sample_row(row)

    assert migrated == migrate_sample_row(_fixture_rows(DEMO)[0])
    assert migrated['schema_version'] == TARGET
    assert 'is_correct' not in migrated['evaluation']


@pytest.mark.parametrize(
    'version',
    [None, '', 'latest', 0.3, '0.5.0-not-yet', '99.0.0', 'eval_0.2.2'],
)
def test_missing_unparseable_and_newer_schema_versions_are_refused(version):
    record = _fixture_json(DEMO)
    record['schema_version'] = version
    row = _fixture_rows(DEMO)[0]
    row['schema_version'] = version

    with pytest.raises(MigrationError, match='schema_version'):
        migrate_aggregate(record)
    with pytest.raises(MigrationError, match='schema_version'):
        migrate_sample_row(row)


def test_the_legacy_row_spelling_is_not_an_aggregate_version():
    record = _fixture_json(DEMO)
    record['schema_version'] = 'instance_level_eval_0.2.2'

    with pytest.raises(MigrationError, match='not a version number'):
        migrate_aggregate(record)


def test_a_record_without_schema_version_is_refused():
    record = _fixture_json(DEMO)
    del record['schema_version']

    with pytest.raises(MigrationError, match='schema_version None'):
        migrate_aggregate(record)


# --- migrate_sample_row ------------------------------------------------------


def test_migrate_sample_row_drops_is_correct_and_nothing_else():
    row = _fixture_rows(AGENTIC)[0]
    before = copy.deepcopy(row)

    migrated = migrate_sample_row(row)

    assert row == before
    expected = copy.deepcopy(before)
    expected['schema_version'] = TARGET
    del expected['evaluation']['is_correct']
    assert migrated == expected
    assert list(migrated) == list(before)
    assert migrated['evaluation'] == {
        'score': 0.5,
        'num_turns': 5,
        'tool_calls_count': 1,
    }
    assert migrate_sample_row(migrated) == migrated


# --- item_score_type_for -----------------------------------------------------


def _scored(result_id: str | None, score) -> dict:
    return {'evaluation_result_id': result_id, 'evaluation': {'score': score}}


def _aggregate_with_metrics(**metric_by_result_id: str) -> dict:
    return {
        'evaluation_results': [
            {
                'evaluation_result_id': result_id,
                'metric_config': {'metric_name': metric_name},
            }
            for result_id, metric_name in metric_by_result_id.items()
        ]
    }


def test_item_score_type_is_binary_for_binary_scores_of_a_binary_metric():
    aggregate = _aggregate_with_metrics(r1='accuracy')
    rows = [_scored('r1', 1.0), _scored('r1', 0), _scored('r1', 1)]

    assert item_score_type_for(rows, aggregate) == 'binary'
    assert item_score_type_for(iter(rows), aggregate) == 'binary'


@pytest.mark.parametrize(
    ('aggregate', 'rows'),
    [
        # A fractional score, wherever it is in the file.
        (
            _aggregate_with_metrics(r1='accuracy'),
            [_scored('r1', 1.0), _scored('r1', 0.5), _scored('r1', 0.0)],
        ),
        # A continuous metric that only hit 0 and 1.
        (
            _aggregate_with_metrics(r1='f1'),
            [_scored('r1', 1.0), _scored('r1', 0.0)],
        ),
        # One binary and one continuous metric in the same file.
        (
            _aggregate_with_metrics(r1='accuracy', r2='f1'),
            [_scored('r1', 1.0), _scored('r2', 0.0)],
        ),
        # Dispersion metrics are not ignored.
        (
            _aggregate_with_metrics(r1='accuracy', r2='std'),
            [_scored('r1', 1.0), _scored('r2', 1.0)],
        ),
        # A row that names no aggregate result.
        (
            _aggregate_with_metrics(r1='accuracy'),
            [_scored('r1', 1.0), _scored(None, 1.0)],
        ),
        # A boolean is not a score.
        (_aggregate_with_metrics(r1='accuracy'), [_scored('r1', True)]),
        (_aggregate_with_metrics(r1='accuracy'), [_scored('r1', None)]),
        (_aggregate_with_metrics(r1='accuracy'), []),
    ],
)
def test_item_score_type_is_continuous_otherwise(aggregate, rows):
    assert item_score_type_for(rows, aggregate) == 'continuous'


def test_item_score_type_falls_back_to_the_result_id_as_the_metric_name():
    rows = [_scored('exact_match:test', 1.0), _scored('exact_match:test', 0.0)]

    assert item_score_type_for(rows, {'evaluation_results': []}) == 'binary'
    # The aggregate's metric name wins over the id when it states one.
    aggregate = _aggregate_with_metrics(**{'exact_match:test': 'rouge1'})
    assert item_score_type_for(rows, aggregate) == 'continuous'


def test_item_score_type_of_the_fixtures():
    assert (
        item_score_type_for(_fixture_rows(DEMO), _fixture_json(DEMO))
        == 'binary'
    )
    assert (
        item_score_type_for(_fixture_rows(AGENTIC), _fixture_json(AGENTIC))
        == 'continuous'
    )


# --- trajectory_rows_from_samples -------------------------------------------


@pytest.fixture
def helper_calls(monkeypatch) -> list[dict]:
    """Record how the trajectory helper is called, returning a placeholder."""
    calls: list[dict] = []

    def fake_trajectory_from_messages(messages, **kwargs):
        calls.append({'messages': messages, **kwargs})
        return {'placeholder': len(calls)}

    monkeypatch.setattr(
        migrate_v040, 'trajectory_from_messages', fake_trajectory_from_messages
    )
    return calls


def test_one_trajectory_per_sample_and_epoch(helper_calls):
    aggregate = _fixture_json(AGENTIC)
    rows = _fixture_rows(AGENTIC)
    assert len(rows) == 4
    # Each epoch is stored under two evaluation_result_ids.
    assert [row['metadata']['epoch'] for row in rows] == ['1', '1', '2', '2']

    trajectories = trajectory_rows_from_samples(rows, aggregate)

    assert trajectories == [
        {
            'schema_version': TARGET,
            'evaluation_id': aggregate['evaluation_id'],
            'model_id': aggregate['model_info']['id'],
            'evaluation_name': 'agentic-bench',
            'sample_id': 'task-1',
            'sample_hash': rows[0]['sample_hash'],
            'rollout_id': epoch,
            'trajectory': {'placeholder': index},
            'additional_details': {
                'derived_from': 'instance-level messages of a 0.3.0 record'
            },
        }
        for index, epoch in enumerate(('1', '2'), start=1)
    ]
    assert helper_calls == [
        {
            'messages': rows[0]['messages'],
            'agent_name': 'unknown',
            'agent_version': 'unknown',
            'model_name': 'demo-agent-model',
        },
        {
            'messages': rows[2]['messages'],
            'agent_name': 'unknown',
            'agent_version': 'unknown',
            'model_name': 'demo-agent-model',
        },
    ]
    assert rows[0]['messages'] != rows[2]['messages']


def test_derived_from_names_the_version_the_row_was_stored_under(helper_calls):
    rows = _fixture_rows(AGENTIC)[:1]
    rows[0]['schema_version'] = 'instance_level_eval_0.2.2'

    (trajectory_row,) = trajectory_rows_from_samples(
        rows, _fixture_json(AGENTIC)
    )

    assert trajectory_row['schema_version'] == TARGET
    assert trajectory_row['additional_details'] == {
        'derived_from': 'instance-level messages of a 0.2.2 record'
    }


def test_integer_epochs_are_rollouts_like_their_string_form(helper_calls):
    rows = _fixture_rows(AGENTIC)
    for row in rows:
        row['metadata']['epoch'] = int(row['metadata']['epoch'])
    # One row of the first epoch states it as a string.
    rows[1]['metadata']['epoch'] = '1'

    trajectories = trajectory_rows_from_samples(rows, _fixture_json(AGENTIC))

    assert [row['rollout_id'] for row in trajectories] == ['1', '2']
    assert [call['messages'] for call in helper_calls] == [
        rows[0]['messages'],
        rows[2]['messages'],
    ]


@pytest.mark.parametrize('epoch', [True, 1.0, ['1'], None, {'n': 1}])
def test_other_epoch_values_mean_no_rollout_id(helper_calls, epoch):
    rows = _fixture_rows(AGENTIC)[:1]
    rows[0]['metadata']['epoch'] = epoch

    (trajectory_row,) = trajectory_rows_from_samples(
        rows, _fixture_json(AGENTIC)
    )

    assert 'rollout_id' not in trajectory_row
    assert len(helper_calls) == 1


def test_rows_without_an_epoch_share_one_trajectory_without_rollout_id(
    helper_calls,
):
    rows = _fixture_rows(AGENTIC)[:2]
    rows[0]['metadata'] = None
    del rows[1]['metadata']
    del rows[1]['sample_hash']

    trajectories = trajectory_rows_from_samples(rows, _fixture_json(AGENTIC))

    assert len(trajectories) == 1
    assert 'rollout_id' not in trajectories[0]
    assert 'scores' not in trajectories[0]
    assert trajectories[0]['sample_hash'] == rows[0]['sample_hash']
    assert len(helper_calls) == 1


def test_differing_messages_of_one_rollout_keep_the_first_transcript(
    helper_calls,
):
    rows = _fixture_rows(AGENTIC)[:2]
    rows[1]['messages'] = rows[1]['messages'][:2]
    deriver = migrate_v040._TrajectoryDeriver(_fixture_json(AGENTIC))

    produced = [deriver.add(row) for row in rows]

    assert produced[0] is not None and produced[1] is None
    assert deriver.conflicts == 1
    assert [call['messages'] for call in helper_calls] == [rows[0]['messages']]
    assert len(trajectory_rows_from_samples(rows, _fixture_json(AGENTIC))) == 1


def test_rows_that_are_not_agentic_yield_no_trajectory(helper_calls):
    multi_turn = _fixture_rows(AGENTIC)[0]
    multi_turn['interaction_type'] = 'multi_turn'
    without_messages = _fixture_rows(AGENTIC)[0]
    without_messages['messages'] = []
    rows = [*_fixture_rows(DEMO), multi_turn, without_messages]

    assert trajectory_rows_from_samples(rows, _fixture_json(AGENTIC)) == []
    assert helper_calls == []


# --- migrate_result ----------------------------------------------------------


def test_frozen_030_conversion_migrates_and_validates(datastore):
    aggregate_path = datastore / DEMO
    source = json.loads(aggregate_path.read_text(encoding='utf-8'))

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert report.rows_total == report.rows_rewritten == 1
    assert report.item_score_type == 'binary'
    assert report.trajectories == 0
    assert not _trajectories_path(aggregate_path).exists()
    assert report.changes == {'schema_version': 1, 'item_score_type': 1}

    migrated = json.loads(aggregate_path.read_text(encoding='utf-8'))
    samples_bytes = _samples_path(aggregate_path).read_bytes()
    detail = migrated['detailed_evaluation_results']
    assert list(detail) == [
        'format',
        'file_path',
        'item_score_type',
        'hash_algorithm',
        'checksum',
        'total_rows',
    ]
    assert detail['checksum'] == hashlib.sha256(samples_bytes).hexdigest()
    assert detail['checksum'] != source['detailed_evaluation_results']['checksum']
    assert detail['total_rows'] == 1
    assert 'detailed_trajectories' not in migrated
    # Everything else is as stored, in the source file's own JSON style.
    expected = copy.deepcopy(source)
    expected['schema_version'] = TARGET
    expected['detailed_evaluation_results'] = detail
    assert migrated == expected
    assert aggregate_path.read_text(encoding='utf-8') == (
        json.dumps(migrated, indent=2) + '\n'
    )
    (row,) = _rows(_samples_path(aggregate_path))
    assert row['schema_version'] == TARGET
    assert row['evaluation'] == {'score': 1.0}
    assert samples_bytes == (json.dumps(row) + '\n').encode('utf-8')
    _assert_validates(datastore, DEMO)


def test_agentic_result_migrates_without_trajectories_on_request(datastore):
    aggregate_path = datastore / AGENTIC

    report = migrate_result(aggregate_path, write=True, trajectories=False)

    assert report.status == 'migrated', report.error
    assert report.rows_total == report.rows_rewritten == 4
    assert report.item_score_type == 'continuous'
    assert report.trajectories == 0
    assert not _trajectories_path(aggregate_path).exists()
    migrated = json.loads(aggregate_path.read_text(encoding='utf-8'))
    assert 'detailed_trajectories' not in migrated
    # Samples rows keep their transcript; only is_correct went.
    for stored, source in zip(
        _rows(_samples_path(aggregate_path)), _fixture_rows(AGENTIC)
    ):
        assert stored == migrate_sample_row(source)
        assert stored['messages'] == source['messages']
    _assert_validates(datastore, AGENTIC)
    # The record is now 0.4.0, so a later run does not derive trajectories.
    again = migrate_result(aggregate_path, write=True, trajectories=True)
    assert again.status == 'unchanged'


def test_aggregate_without_samples_migrates_and_validates(datastore):
    aggregate_path = datastore / JUDGE

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert report.samples_path is None
    assert report.item_score_type is None
    assert json.loads(
        aggregate_path.read_text(encoding='utf-8')
    ) == migrate_aggregate(_fixture_json(JUDGE))
    _assert_validates(datastore, JUDGE)


def test_dry_run_changes_nothing_on_disk(datastore):
    before = _snapshot(datastore)

    reports = [
        migrate_result(datastore / path, write=False, trajectories=False)
        for path in (DEMO, AGENTIC, JUDGE)
    ]

    assert [report.status for report in reports] == ['would_migrate'] * 3
    assert reports[0].item_score_type == 'binary'
    assert reports[1].rows_rewritten == 4
    assert reports[1].item_score_type == 'continuous'
    assert reports[2].changes['llm_scoring'] == 1
    assert _snapshot(datastore) == before


def test_migrated_result_is_unchanged_by_a_second_run(datastore):
    for path in (DEMO, AGENTIC, JUDGE):
        assert (
            migrate_result(
                datastore / path, write=True, trajectories=False
            ).status
            == 'migrated'
        )
    before = _snapshot(datastore)

    reports = [
        migrate_result(datastore / path, write=True, trajectories=False)
        for path in (DEMO, AGENTIC, JUDGE)
    ]

    assert [report.status for report in reports] == ['unchanged'] * 3
    assert reports[1].rows_rewritten == 0
    assert _snapshot(datastore) == before


def _compress_samples(aggregate_path: Path, suffix: str = '.gz') -> Path:
    """Store a fixture's samples compressed, as transcoding would."""
    plain = _samples_path(aggregate_path)
    compressed = _samples_path(aggregate_path, suffix)
    compressed.write_bytes(
        eee_io.compress_bytes(plain.read_bytes(), suffix.lstrip('.'))
    )
    plain.unlink()
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    detail = aggregate['detailed_evaluation_results']
    detail['file_path'] += suffix
    detail['checksum'] = hashlib.sha256(compressed.read_bytes()).hexdigest()
    aggregate_path.write_text(
        json.dumps(aggregate, indent=2) + '\n', encoding='utf-8'
    )
    return compressed


def test_compressed_companion_stays_compressed(datastore):
    aggregate_path = datastore / AGENTIC
    samples_path = _compress_samples(aggregate_path)

    report = migrate_result(aggregate_path, write=True, trajectories=False)

    assert report.status == 'migrated', report.error
    assert report.notes == []
    assert sorted(path.name for path in aggregate_path.parent.iterdir()) == [
        aggregate_path.name,
        samples_path.name,
    ]
    detail = json.loads(aggregate_path.read_text(encoding='utf-8'))[
        'detailed_evaluation_results'
    ]
    assert detail['file_path'].endswith('_samples.jsonl.gz')
    assert detail['checksum'] == (
        hashlib.sha256(samples_path.read_bytes()).hexdigest()
    )
    assert detail['total_rows'] == 4
    assert _rows(samples_path) == [
        migrate_sample_row(row) for row in _fixture_rows(AGENTIC)
    ]
    _assert_validates(datastore, AGENTIC)


def test_compressed_aggregate_stays_compressed(datastore):
    plain = datastore / JUDGE
    aggregate_path = plain.with_name(plain.name + '.gz')
    aggregate_path.write_bytes(eee_io.compress_bytes(plain.read_bytes(), 'gz'))
    plain.unlink()

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert not plain.exists()
    assert json.loads(
        eee_io.read_eee_text(aggregate_path)
    ) == migrate_aggregate(_fixture_json(JUDGE))
    _assert_validates(datastore, JUDGE + '.gz')


def test_validation_failure_leaves_the_originals_untouched(datastore):
    aggregate_path = datastore / DEMO
    samples_path = _samples_path(aggregate_path)
    (row,) = _fixture_rows(DEMO)
    row['model_id'] = 'someone-else/another-model'
    samples_path.write_text(json.dumps(row) + '\n', encoding='utf-8')
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'failed'
    assert 'does not validate' in report.error
    assert 'model_id' in report.error
    assert _snapshot(datastore) == before


def _fail_nth_replace(monkeypatch, nth: int) -> list[str]:
    """Make the nth os.replace of a migration fail; return the targets seen."""
    real_replace = migrate_v040.os.replace
    targets: list[str] = []

    def failing_replace(source, target):
        targets.append(Path(target).name)
        if len(targets) == nth:
            raise OSError('disk full')
        return real_replace(source, target)

    monkeypatch.setattr(migrate_v040.os, 'replace', failing_replace)
    return targets


def test_failed_commit_restores_every_file(datastore, monkeypatch):
    aggregate_path = datastore / AGENTIC
    before = _snapshot(datastore)
    # Two backups, the samples install, then the aggregate install.
    targets = _fail_nth_replace(monkeypatch, 4)

    report = migrate_result(aggregate_path, write=True, trajectories=False)

    assert targets[3] == aggregate_path.name
    assert report.status == 'failed'
    assert 'disk full' in report.error
    assert _snapshot(datastore) == before


def test_declared_companion_that_is_missing_is_an_error(datastore):
    aggregate_path = datastore / DEMO
    _samples_path(aggregate_path).unlink()
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'failed'
    assert 'declares a samples companion' in report.error
    assert _snapshot(datastore) == before


def test_undeclared_companion_is_an_error(datastore):
    aggregate_path = datastore / DEMO
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    del aggregate['detailed_evaluation_results']
    aggregate_path.write_text(json.dumps(aggregate), encoding='utf-8')

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'failed'
    assert 'does not declare detailed_evaluation_results' in report.error


def test_row_text_is_split_on_newlines_only_and_keeps_its_json_style(datastore):
    aggregate_path = datastore / DEMO
    samples_path = _samples_path(aggregate_path)
    row = _fixture_rows(DEMO)[0]
    # U+2028 and U+2029 are legal raw inside a JSON string.
    row['input']['raw'] = 'line one line two café'
    compact = {'separators': (',', ':'), 'ensure_ascii': False}
    samples_path.write_text(json.dumps(row, **compact) + '\n', encoding='utf-8')

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert report.rows_total == 1
    assert report.notes == [
        'the declared checksum did not match the stored samples file before '
        'migration'
    ]
    assert samples_path.read_text(encoding='utf-8') == (
        json.dumps(migrate_sample_row(row), **compact) + '\n'
    )
    _assert_validates(datastore, DEMO)


def test_existing_item_score_type_is_kept(datastore):
    aggregate_path = datastore / DEMO
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    aggregate['detailed_evaluation_results']['item_score_type'] = 'continuous'
    aggregate_path.write_text(json.dumps(aggregate, indent=2), encoding='utf-8')

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert report.item_score_type == 'continuous'
    assert 'item_score_type' not in report.changes
    migrated = json.loads(aggregate_path.read_text(encoding='utf-8'))
    assert (
        migrated['detailed_evaluation_results']['item_score_type']
        == 'continuous'
    )


def test_samples_already_migrated_are_not_rewritten(datastore):
    aggregate_path = datastore / DEMO
    samples_path = _samples_path(aggregate_path)
    (row,) = _fixture_rows(DEMO)
    samples_bytes = (json.dumps(migrate_sample_row(row)) + '\n').encode('utf-8')
    samples_path.write_bytes(samples_bytes)
    aggregate = _fixture_json(DEMO)
    aggregate['detailed_evaluation_results']['checksum'] = hashlib.sha256(
        samples_bytes
    ).hexdigest()
    aggregate_path.write_text(json.dumps(aggregate), encoding='utf-8')
    samples_stat = samples_path.stat()

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert report.rows_rewritten == 0
    assert samples_path.stat().st_ino == samples_stat.st_ino
    assert samples_path.read_bytes() == samples_bytes
    _assert_validates(datastore, DEMO)


# --- CLI ---------------------------------------------------------------------


def test_cli_dry_run_reports_and_writes_nothing(datastore, capsys):
    before = _snapshot(datastore)

    code = migrate_v040.main(
        [str(datastore / 'data' / '*' / '*' / '*' / '*'), '--no-trajectories']
    )

    out = capsys.readouterr().out
    assert code == 0
    assert out.count('would migrate: ') == 3
    assert 'samples rows rewritten 4/4, item_score_type continuous' in out
    assert 'samples rows rewritten 1/1, item_score_type binary' in out
    assert 'llm_scoring x1' in out
    summary = out.strip().splitlines()[-1]
    assert summary.startswith(
        'Summary (dry run, nothing written): 3 result(s): 3 would migrate, '
        '0 unchanged, 0 failed; samples rows rewritten 5; trajectories 0'
    )
    assert 'schema_version x3' in summary
    assert _snapshot(datastore) == before


def test_cli_write_then_rerun(datastore, capsys):
    arguments = [
        str(datastore / 'data' / '*' / '*' / '*' / '*.json'),
        '--write',
        '--no-trajectories',
    ]

    assert migrate_v040.main(arguments) == 0
    first = capsys.readouterr().out
    assert migrate_v040.main(arguments) == 0
    second = capsys.readouterr().out

    assert '3 migrated, 0 unchanged, 0 failed' in first
    assert '0 migrated, 3 unchanged, 0 failed' in second
    assert not _trajectories_path(datastore / AGENTIC).exists()
    _assert_validates(datastore, DEMO, AGENTIC, JUDGE)


def test_cli_exits_non_zero_when_a_result_fails(datastore, capsys):
    _samples_path(datastore / DEMO).unlink()
    before = (datastore / DEMO).read_bytes()

    code = migrate_v040.main(
        [str(datastore / DEMO), str(datastore / JUDGE), '--write']
    )

    out = capsys.readouterr().out
    assert code == 1
    assert out.startswith('FAILED: ')
    assert '1 migrated, 0 unchanged, 1 failed' in out
    assert (datastore / DEMO).read_bytes() == before
    assert (
        json.loads((datastore / JUDGE).read_text(encoding='utf-8'))[
            'schema_version'
        ]
        == TARGET
    )


def test_cli_rejects_directories_and_companion_files(datastore, capsys):
    assert migrate_v040.main([str(datastore / 'data')]) == 2
    assert 'directory arguments are not supported' in capsys.readouterr().err
    assert migrate_v040.main([str(_samples_path(datastore / DEMO))]) == 2
    assert 'not an aggregate EEE result' in capsys.readouterr().err
    assert migrate_v040.main([str(datastore / 'data' / '*.nothing')]) == 2
    assert 'matched no files' in capsys.readouterr().err


# --- legacy versions, relative companion paths, failure reporting ------------


def _restamp(
    aggregate_path: Path,
    *,
    aggregate_version: str = '0.2.2',
    row_version: str = 'instance_level_eval_0.2.2',
    file_path: str | None = None,
) -> None:
    """Rewrite a fixture as an older record would have been stored."""
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    aggregate['schema_version'] = aggregate_version
    samples_path = _samples_path(aggregate_path)
    if samples_path.is_file():
        rows = _rows(samples_path)
        for row in rows:
            row['schema_version'] = row_version
        samples_bytes = ''.join(json.dumps(row) + '\n' for row in rows).encode(
            'utf-8'
        )
        samples_path.write_bytes(samples_bytes)
        detail = aggregate['detailed_evaluation_results']
        detail['checksum'] = hashlib.sha256(samples_bytes).hexdigest()
        if file_path is not None:
            detail['file_path'] = file_path
    aggregate_path.write_text(
        json.dumps(aggregate, indent=2) + '\n', encoding='utf-8'
    )


@pytest.mark.parametrize(
    'row_version', ['0.2.2', 'instance_level_eval_0.2.2', '0.3.0']
)
def test_legacy_versions_migrate_and_validate(datastore, row_version):
    aggregate_path = datastore / DEMO
    _restamp(aggregate_path, row_version=row_version)

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert report.stored_schema_version == '0.2.2'
    assert report.rows_rewritten == 1
    assert report.notes == []
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    assert aggregate['schema_version'] == TARGET
    (row,) = _rows(_samples_path(aggregate_path))
    assert row == migrate_sample_row(_fixture_rows(DEMO)[0])
    _assert_validates(datastore, DEMO)


@pytest.mark.parametrize(
    'declared',
    [
        './{name}',
        '{name}',
        '../demo-model/{name}',
        ' ./{name} ',
    ],
)
def test_relative_companion_path_becomes_the_repository_path(
    datastore, declared
):
    aggregate_path = datastore / DEMO
    name = _samples_path(aggregate_path).name
    _restamp(aggregate_path, file_path=declared.format(name=name))

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert (
        report.changes['detailed_evaluation_results.file_path made canonical']
        == 1
    )
    detail = json.loads(aggregate_path.read_text(encoding='utf-8'))[
        'detailed_evaluation_results'
    ]
    assert detail['file_path'] == DEMO.replace('.json', '_samples.jsonl')
    _assert_validates(datastore, DEMO)


def test_relative_path_to_a_compressed_companion_gets_its_suffix(datastore):
    aggregate_path = datastore / DEMO
    samples_path = _compress_samples(aggregate_path)
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    aggregate['detailed_evaluation_results']['file_path'] = (
        f'./{_samples_path(aggregate_path).name}'
    )
    aggregate_path.write_text(json.dumps(aggregate), encoding='utf-8')

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    detail = json.loads(aggregate_path.read_text(encoding='utf-8'))[
        'detailed_evaluation_results'
    ]
    assert detail['file_path'] == DEMO.replace('.json', '_samples.jsonl.gz')
    assert samples_path.is_file()
    _assert_validates(datastore, DEMO)


@pytest.mark.parametrize(
    'declared',
    [
        # Another record's samples file.
        './2c6f8a1e-7b3d-4f59-9a1c-5e0d8b7c4a31_samples.jsonl',
        # Another folder.
        'elsewhere/{name}',
        '../{name}',
        '/{name}',
        # Rooted at data/ but in another collection.
        'data/other-source/demo-org/demo-model/{name}',
        '',
    ],
)
def test_a_path_that_is_not_the_sibling_stays_an_error(datastore, declared):
    aggregate_path = datastore / DEMO
    name = _samples_path(aggregate_path).name
    _restamp(aggregate_path, file_path=declared.format(name=name))
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'failed'
    assert (
        'detailed_evaluation_results.file_path made canonical'
        not in report.changes
    )
    assert any('file_path' in failure for failure in report.failures)
    assert _snapshot(datastore) == before


def _drop_deployment_metadata(aggregate_path: Path) -> None:
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    del aggregate['model_info']['additional_details']
    aggregate_path.write_text(
        json.dumps(aggregate, indent=2) + '\n', encoding='utf-8'
    )


def test_missing_deployment_metadata_fails_untouched_with_its_messages(
    datastore,
):
    aggregate_path = datastore / DEMO
    _restamp(aggregate_path)
    _drop_deployment_metadata(aggregate_path)
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'failed'
    assert report.error.startswith('the migrated result does not validate: ')
    assert report.failures == [
        "aggregate: model_info.additional_details: missing 'deployment_type' "
        '(expected self_deployed|externally_managed|unknown)',
        "aggregate: model_info.additional_details: missing "
        "'model_availability' (expected open_weights|closed_weights|unknown)",
    ]
    assert _snapshot(datastore) == before


def test_wrong_typed_values_are_not_coerced(datastore):
    aggregate_path = datastore / DEMO
    samples_path = _samples_path(aggregate_path)
    (row,) = _fixture_rows(DEMO)
    row['evaluation_result_id'] = 7
    samples_path.write_text(json.dumps(row) + '\n', encoding='utf-8')
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'failed'
    assert {failure_reason(failure) for failure in report.failures} == {
        'samples: evaluation_result_id: Input should be a valid string'
    }
    assert _snapshot(datastore) == before


def test_non_string_metadata_values_are_carried_over_as_stored(datastore):
    aggregate_path = datastore / DEMO
    samples_path = _samples_path(aggregate_path)
    (row,) = _fixture_rows(DEMO)
    row['metadata'] = {'item_index': 3, 'unparsed': False}
    samples_path.write_text(json.dumps(row) + '\n', encoding='utf-8')

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    # The validator's row type accepts any metadata value, so this migrates.
    assert report.status == 'migrated', report.error
    (stored,) = _rows(samples_path)
    assert stored['metadata'] == {'item_index': 3, 'unparsed': False}


def test_a_record_that_cannot_be_rewritten_reports_one_migration_failure(
    datastore,
):
    aggregate_path = datastore / JUDGE
    aggregate = _fixture_json(JUDGE)
    del aggregate['schema_version']
    aggregate_path.write_text(json.dumps(aggregate), encoding='utf-8')

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'failed'
    assert report.stored_schema_version is None
    assert report.failures == [
        'migration: aggregate has schema_version None, which is not a '
        'version number'
    ]


@pytest.mark.parametrize(
    ('message', 'reason'),
    [
        (
            'aggregate: evaluation_results[12] -> metric_config -> '
            'additional_details -> my key: Input should be a valid string',
            'aggregate: evaluation_results[] -> metric_config -> '
            'additional_details -> *: Input should be a valid string',
        ),
        (
            'samples: line 17 -> messages[2] -> tool_calls[0] -> arguments '
            '-> cmd: Input should be a valid string',
            'samples: messages[] -> tool_calls[] -> arguments -> *: Input '
            'should be a valid string',
        ),
        ('samples: line 3, col 5: Expecting value', 'samples: Expecting value'),
        (
            'aggregate: evaluation_results[3]: score -0.25 is outside '
            '[min_score=0.0, max_score=1e2]',
            'aggregate: evaluation_results[]: score N is outside '
            '[min_score=N, max_score=N]',
        ),
        (
            "aggregate: samples evaluation_id values must match the aggregate "
            "evaluation_id 'bench/a/1'; got ['f3a1c0de-4b2e-4c1a-9f6d-"
            "1b7e5a2c8d40_samples']",
            "aggregate: samples evaluation_id values must match the aggregate "
            "evaluation_id '...'; got ['...']",
        ),
        (
            "aggregate: detailed_evaluation_results -> hash_algorithm: Input "
            "should be 'sha256' or 'md5'",
            "aggregate: detailed_evaluation_results -> hash_algorithm: Input "
            "should be 'sha256' or 'md5'",
        ),
    ],
)
def test_failure_reason_drops_what_varies_between_records(message, reason):
    assert failure_reason(message) == reason


def test_failure_tally_counts_results_per_reason(datastore):
    for path in (DEMO, AGENTIC):
        _drop_deployment_metadata(datastore / path)
    rows = _rows(_samples_path(datastore / AGENTIC))
    rows[0]['evaluation_result_id'] = 1
    rows[1]['evaluation_result_id'] = 2
    _samples_path(datastore / AGENTIC).write_text(
        ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8'
    )
    reports = [
        migrate_result(datastore / path, write=False, trajectories=False)
        for path in (DEMO, AGENTIC, JUDGE)
    ]

    tally = failure_tally(reports)

    assert [report.status for report in reports] == [
        'failed',
        'failed',
        'would_migrate',
    ]
    assert tally == [
        (
            "aggregate: model_info.additional_details: missing "
            "'deployment_type' (expected "
            'self_deployed|externally_managed|unknown)',
            2,
            datastore / DEMO,
        ),
        (
            "aggregate: model_info.additional_details: missing "
            "'model_availability' (expected "
            'open_weights|closed_weights|unknown)',
            2,
            datastore / DEMO,
        ),
        # Two rows of one result count once.
        (
            'samples: evaluation_result_id: Input should be a valid string',
            1,
            datastore / AGENTIC,
        ),
    ]


def test_cli_prints_the_failure_tally_and_writes_the_report(
    datastore, capsys, tmp_path
):
    _restamp(datastore / DEMO, file_path='./' + _samples_path(datastore / DEMO).name)
    _restamp(datastore / AGENTIC)
    _drop_deployment_metadata(datastore / AGENTIC)
    report_path = tmp_path / 'report.json'
    before = _snapshot(datastore / 'data')

    code = migrate_v040.main(
        [
            str(datastore / 'data' / '*' / '*' / '*' / '*.json'),
            '--no-trajectories',
            '--report',
            str(report_path),
        ]
    )

    out = capsys.readouterr().out
    assert code == 1
    assert _snapshot(datastore / 'data') == before
    assert '2 would migrate, 0 unchanged, 1 failed' in out
    tally_lines = out[out.index('Failure reasons') :].splitlines()
    assert tally_lines[0] == (
        'Failure reasons (results affected, reason, one example):'
    )
    assert tally_lines[1] == (
        "       1  aggregate: model_info.additional_details: missing "
        "'deployment_type' (expected "
        f'self_deployed|externally_managed|unknown)  [{datastore / AGENTIC}]'
    )
    assert len(tally_lines) == 3

    document = json.loads(report_path.read_text(encoding='utf-8'))
    assert document['target_schema_version'] == TARGET
    assert document['written'] is False
    assert document['summary'] == {
        'results': 3,
        'migrated': 0,
        'would_migrate': 2,
        'unchanged': 0,
        'failed': 1,
    }
    assert [entry['results'] for entry in document['failure_tally']] == [1, 1]
    assert document['failure_tally'][0]['example'] == str(datastore / AGENTIC)
    by_path = {result['path']: result for result in document['results']}
    assert set(by_path) == {
        str(datastore / path) for path in (DEMO, AGENTIC, JUDGE)
    }
    demo = by_path[str(datastore / DEMO)]
    assert demo['status'] == 'would_migrate'
    assert demo['stored_schema_version'] == '0.2.2'
    assert demo['changes'] == {
        'detailed_evaluation_results.file_path made canonical': 1,
        'item_score_type': 1,
        'schema_version': 1,
    }
    assert demo['has_samples'] is True
    assert demo['samples_rows'] == demo['samples_rows_rewritten'] == 1
    assert demo['item_score_type'] == 'binary'
    assert demo['failures'] == []
    agentic = by_path[str(datastore / AGENTIC)]
    assert agentic['status'] == 'failed'
    assert len(agentic['failures']) == 2
    assert all(
        failure.startswith('aggregate: model_info.additional_details: ')
        for failure in agentic['failures']
    )
    assert by_path[str(datastore / JUDGE)]['has_samples'] is False
    assert by_path[str(datastore / JUDGE)]['changes']['llm_scoring'] == 1


# --- trajectories files, through helpers.trajectories ------------------------
# These assert row counts, identities and that the files validate; the layout
# of the `trajectory` payload belongs to the helper.


def test_derived_trajectories_rows_are_valid_trajectory_logs():
    trajectories = trajectory_rows_from_samples(
        _fixture_rows(AGENTIC), _fixture_json(AGENTIC)
    )

    assert len(trajectories) == 2
    for trajectory_row in trajectories:
        TrajectoryLog.model_validate(trajectory_row)


def test_agentic_result_gets_a_trajectories_file_and_validates(datastore):
    aggregate_path = datastore / AGENTIC

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert report.rows_total == report.rows_rewritten == 4
    assert report.trajectories == 2
    assert report.trajectory_conflicts == 0
    trajectories_path = _trajectories_path(aggregate_path)
    assert report.trajectories_path == trajectories_path

    migrated = json.loads(aggregate_path.read_text(encoding='utf-8'))
    assert migrated['detailed_trajectories'] == {
        'format': 'jsonl',
        'file_path': AGENTIC.replace('.json', '_trajectories.jsonl'),
        'trajectory_format': 'ATIF',
        'hash_algorithm': 'sha256',
        'checksum': hashlib.sha256(trajectories_path.read_bytes()).hexdigest(),
        'total_rows': 2,
    }
    assert list(migrated)[-2:] == [
        'detailed_evaluation_results',
        'detailed_trajectories',
    ]
    rows = _rows(trajectories_path)
    assert [(row['sample_id'], row['rollout_id']) for row in rows] == [
        ('task-1', '1'),
        ('task-1', '2'),
    ]
    for row in rows:
        assert row['evaluation_id'] == migrated['evaluation_id']
        assert row['model_id'] == migrated['model_info']['id']
        assert row['additional_details'] == {
            'derived_from': 'instance-level messages of a 0.3.0 record'
        }
        assert 'scores' not in row
    assert _rows(_samples_path(aggregate_path)) == [
        migrate_sample_row(row) for row in _fixture_rows(AGENTIC)
    ]
    _assert_validates(datastore, AGENTIC)

    before = _snapshot(datastore)
    again = migrate_result(aggregate_path, write=True, trajectories=True)
    assert again.status == 'unchanged'
    assert _snapshot(datastore) == before


def test_dry_run_counts_trajectories_without_writing_them(datastore):
    before = _snapshot(datastore)

    report = migrate_result(datastore / AGENTIC, write=False, trajectories=True)

    assert report.status == 'would_migrate', report.error
    assert report.trajectories == 2
    assert _snapshot(datastore) == before


def test_trajectories_file_takes_the_samples_compression(datastore):
    aggregate_path = datastore / AGENTIC
    samples_path = _compress_samples(aggregate_path)

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    trajectories_path = _trajectories_path(aggregate_path, '.gz')
    assert report.trajectories_path == trajectories_path
    assert sorted(path.name for path in aggregate_path.parent.iterdir()) == [
        aggregate_path.name,
        samples_path.name,
        trajectories_path.name,
    ]
    detail = json.loads(aggregate_path.read_text(encoding='utf-8'))[
        'detailed_trajectories'
    ]
    assert detail['file_path'].endswith('_trajectories.jsonl.gz')
    assert detail['checksum'] == (
        hashlib.sha256(trajectories_path.read_bytes()).hexdigest()
    )
    assert len(_rows(trajectories_path)) == detail['total_rows'] == 2
    _assert_validates(datastore, AGENTIC)


def test_failed_commit_removes_the_new_trajectories_file(datastore, monkeypatch):
    aggregate_path = datastore / AGENTIC
    before = _snapshot(datastore)
    # Two backups, the samples and trajectories installs, then the aggregate.
    targets = _fail_nth_replace(monkeypatch, 5)

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert targets[3] == _trajectories_path(aggregate_path).name
    assert targets[4] == aggregate_path.name
    assert report.status == 'failed'
    assert 'disk full' in report.error
    assert _snapshot(datastore) == before


def test_cli_reports_and_writes_trajectories(datastore, capsys):
    arguments = [str(datastore / AGENTIC)]

    assert migrate_v040.main(arguments) == 0
    dry_run = capsys.readouterr().out
    assert not _trajectories_path(datastore / AGENTIC).exists()
    assert migrate_v040.main([*arguments, '--write']) == 0
    written = capsys.readouterr().out

    assert 'would migrate: ' in dry_run and 'trajectories 2' in dry_run
    assert written.strip().splitlines()[-1].startswith(
        'Summary (written): 1 result(s): 1 migrated, 0 unchanged, 0 failed; '
        'samples rows rewritten 4; trajectories 2'
    )
    assert len(_rows(_trajectories_path(datastore / AGENTIC))) == 2
    _assert_validates(datastore, AGENTIC)


def test_legacy_agentic_record_gets_trajectories_and_validates(datastore):
    aggregate_path = datastore / AGENTIC
    _restamp(
        aggregate_path,
        file_path='./' + _samples_path(aggregate_path).name,
    )

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert report.trajectories == 2
    rows = _rows(_trajectories_path(aggregate_path))
    assert [row['rollout_id'] for row in rows] == ['1', '2']
    assert all(
        row['additional_details']
        == {'derived_from': 'instance-level messages of a 0.2.2 record'}
        for row in rows
    )
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    assert aggregate['detailed_evaluation_results']['file_path'] == (
        AGENTIC.replace('.json', '_samples.jsonl')
    )
    assert aggregate['detailed_trajectories']['file_path'] == (
        AGENTIC.replace('.json', '_trajectories.jsonl')
    )
    _assert_validates(datastore, AGENTIC)


def test_integer_epochs_give_one_trajectories_row_each(datastore):
    aggregate_path = datastore / AGENTIC
    rows = _fixture_rows(AGENTIC)
    for row in rows:
        row['metadata']['epoch'] = int(row['metadata']['epoch'])
    _samples_path(aggregate_path).write_text(
        ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8'
    )

    report = migrate_result(aggregate_path, write=True, trajectories=True)

    assert report.status == 'migrated', report.error
    assert report.trajectories == 2
    assert report.trajectory_conflicts == 0
    assert [
        row['rollout_id'] for row in _rows(_trajectories_path(aggregate_path))
    ] == ['1', '2']
    # The samples rows keep the epoch as stored.
    assert [
        row['metadata']['epoch']
        for row in _rows(_samples_path(aggregate_path))
    ] == [1, 1, 2, 2]
    _assert_validates(datastore, AGENTIC)

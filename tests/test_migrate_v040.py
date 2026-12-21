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
from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog
from every_eval_ever.schema import get_schema_version
from every_eval_ever.tools import migrate_v040
from every_eval_ever.tools.migrate_v040 import (
    AggregateChanges,
    MigrationError,
    TracePlacement,
    failure_reason,
    failure_tally,
    item_score_type_for,
    migrate_aggregate,
    migrate_result,
    migrate_sample_row,
    trace_rows_from_samples,
)
from every_eval_ever.trace_types import TraceLog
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


# What every trace the migration derives says about where it came from.
DERIVED_PROVENANCE = {
    'trace_source': 'derived_from_messages',
    'trace_omissions': (
        'no timestamps, token metrics, tool definitions or per-rollout '
        'scores: the stored messages do not record them'
    ),
}


def _fixture_json(relative: str) -> dict:
    return json.loads((FIXTURES / relative).read_text(encoding='utf-8'))


def _samples_path(aggregate_path: Path, suffix: str = '') -> Path:
    return aggregate_path.with_name(
        f'{aggregate_path.stem}{eee_io.LEGACY_SAMPLES_SUFFIX}{suffix}'
    )


def _traces_path(aggregate_path: Path, suffix: str = '') -> Path:
    return aggregate_path.with_name(
        f'{aggregate_path.stem}{eee_io.TRACES_SUFFIX}{suffix}'
    )


def _flat_items_path(
    root: Path, aggregate_path: Path, suffix: str = '.zst'
) -> Path:
    file_uuid = eee_io.strip_compression_suffix(aggregate_path).stem
    return (
        root
        / 'flat'
        / 'objects'
        / file_uuid[:2]
        / file_uuid[2:4]
        / f'{file_uuid}{eee_io.ITEMS_SUFFIX}{suffix}'
    )


def _flat_traces_path(
    root: Path, aggregate_path: Path, suffix: str = '.zst'
) -> Path:
    file_uuid = eee_io.strip_compression_suffix(aggregate_path).stem
    return (
        root
        / 'flat'
        / 'objects'
        / file_uuid[:2]
        / file_uuid[2:4]
        / f'{file_uuid}{eee_io.TRACES_SUFFIX}{suffix}'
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


def _migrated_agentic_row(
    source: dict, *, run_uuid: str | None = None
) -> dict:
    """The stored form of an AGENTIC fixture row, spelled out."""
    expected: dict = {}
    for key, value in source.items():
        if key == 'messages':
            continue
        expected[key] = copy.deepcopy(value)
        if key == 'schema_version' and run_uuid is not None:
            expected['run_uuid'] = run_uuid
    expected['schema_version'] = TARGET
    del expected['evaluation']['is_correct']
    return expected


def _wordle_row() -> dict:
    """A multi_turn row as a game arena stores it: no tools, no epoch."""
    roles = ['system', *(['user', 'assistant'] * 6), 'user']
    row = _fixture_rows(AGENTIC)[0]
    row['interaction_type'] = 'multi_turn'
    row['metadata'] = {'puzzle_number': '1732'}
    row['messages'] = [
        {'turn_idx': index, 'role': role, 'content': f'{role} {index}'}
        for index, role in enumerate(roles)
    ]
    row['answer_attribution'] = [
        {
            'turn_idx': 12,
            'source': 'messages[12].content',
            'extracted_value': 'LETTE',
            'extraction_method': 'exact_match',
            'is_terminal': True,
        }
    ]
    return row


def _write_rows(aggregate_path: Path, rows: list[dict]) -> None:
    _samples_path(aggregate_path).write_text(
        ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8'
    )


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
    roots = [(root / result).parent for result in results]
    if (root / 'flat' / 'objects').is_dir():
        roots.append(root / 'flat' / 'objects')
    paths = list(dict.fromkeys(eee_io.iter_eee_results(roots)))
    assert len(paths) >= len(results)
    repository = {path.relative_to(root).as_posix(): path for path in paths}
    aggregates_by_run_uuid: dict[str, list[str]] = {}
    for repo_path, path in repository.items():
        if eee_io.is_eee_result(path) == 'aggregate':
            data = json.loads(eee_io.read_eee_text(path))
            run_uuid = data.get('run_uuid')
            if isinstance(run_uuid, str):
                aggregates_by_run_uuid.setdefault(run_uuid, []).append(
                    repo_path
                )
    for repo_path, path in repository.items():
        report = validate_file(
            path,
            repo_path=repo_path,
            available_files=repository,
            read_repo_file=lambda name: eee_io.read_eee_text(repository[name]),
            hash_repo_file=lambda name: hashlib.sha256(
                repository[name].read_bytes()
            ).hexdigest(),
            aggregates_by_run_uuid=aggregates_by_run_uuid,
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

    with pytest.raises(
        MigrationError, match="additional_details\\['llm_scoring'\\]"
    ):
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


def test_migrate_sample_row_drops_is_correct_messages_and_a_zero_turn_idx():
    (row,) = _fixture_rows(DEMO)
    row['messages'] = None
    before = copy.deepcopy(row)

    migrated = migrate_sample_row(row)

    assert row == before
    expected = copy.deepcopy(before)
    expected['schema_version'] = TARGET
    del expected['messages']
    del expected['evaluation']['is_correct']
    del expected['answer_attribution'][0]['turn_idx']
    assert migrated == expected
    assert list(migrated) == [key for key in before if key != 'messages']
    assert migrated['answer_attribution'] == [
        {
            'source': 'output.raw',
            'extracted_value': '4',
            'extraction_method': 'match',
            'is_terminal': True,
        }
    ]
    assert 'rollout_id' not in migrated
    assert migrate_sample_row(migrated) == migrated
    demo_uuid = 'f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40'
    migrated_with_uuid = migrate_sample_row(row, run_uuid=demo_uuid)
    assert migrated_with_uuid['run_uuid'] == demo_uuid
    InstanceLevelEvaluationLog.model_validate(migrated_with_uuid)


@pytest.mark.parametrize('turn_idx', [1, 12, '0', None, False, 0.0])
def test_a_turn_idx_other_than_zero_without_messages_is_refused(turn_idx):
    (row,) = _fixture_rows(DEMO)
    row['answer_attribution'][0]['turn_idx'] = turn_idx

    with pytest.raises(MigrationError, match='the row has no messages'):
        migrate_sample_row(row)


def test_a_row_with_messages_is_refused_without_a_placement():
    row = _fixture_rows(AGENTIC)[0]

    with pytest.raises(MigrationError, match='discard its transcript'):
        migrate_sample_row(row)

    row['messages'] = []
    assert 'messages' not in migrate_sample_row(row)


def test_a_placement_restates_turn_idx_as_the_step():
    row = _fixture_rows(AGENTIC)[0]
    row['answer_attribution'] = [
        {
            'turn_idx': 4,
            'source': 'messages[4].content',
            'extracted_value': 'One file.',
            'extraction_method': 'custom',
            'is_terminal': True,
        },
        {
            'source': 'messages[3].content',
            'turn_idx': 3,
            'extracted_value': 'a.txt',
            'extraction_method': 'custom',
            'is_terminal': False,
        },
        {
            'turn_idx': 2,
            'source': 'the last tool call',
            'extracted_value': 'ls',
            'extraction_method': 'custom',
            'is_terminal': False,
        },
    ]
    before = copy.deepcopy(row)
    placement = TracePlacement(
        '1',
        {
            0: ((1, False),),
            1: ((2, False),),
            2: ((3, False),),
            3: ((3, True),),
            4: ((4, False),),
        },
    )

    migrated = migrate_sample_row(row, placement)

    assert row == before
    assert 'messages' not in migrated
    # The stored score may be reduced across epochs, so the row stays
    # sample-level: the trace has the rollout, the samples row does not.
    assert 'rollout_id' not in migrated
    assert migrated['answer_attribution'] == [
        {
            'step_id': 4,
            'source': 'trace.steps[4].message',
            'extracted_value': 'One file.',
            'extraction_method': 'custom',
            'is_terminal': True,
        },
        # A tool message is an observation of its step, not the step's
        # message, so what the row says about it is kept.
        {
            'source': 'messages[3].content',
            'step_id': 3,
            'extracted_value': 'a.txt',
            'extraction_method': 'custom',
            'is_terminal': False,
        },
        {
            'step_id': 3,
            'source': 'the last tool call',
            'extracted_value': 'ls',
            'extraction_method': 'custom',
            'is_terminal': False,
        },
    ]
    assert [list(item)[0] for item in migrated['answer_attribution']] == [
        'step_id',
        'source',
        'step_id',
    ]
    assert migrated['output'] is None
    InstanceLevelEvaluationLog.model_validate(
        {**migrated, 'run_uuid': '2c6f8a1e-7b3d-4f59-9a1c-5e0d8b7c4a31'}
    )
    assert migrate_sample_row(migrated) == migrated


def test_a_migrated_samples_row_keeps_its_epoch_but_names_no_rollout():
    row = _fixture_rows(AGENTIC)[0]

    migrated = migrate_sample_row(row, TracePlacement('2'))

    assert 'rollout_id' not in migrated
    assert migrated['metadata']['epoch'] == row['metadata']['epoch']


def test_a_placement_without_a_rollout_id_adds_none_and_a_stated_one_is_kept():
    row = _fixture_rows(AGENTIC)[0]

    assert 'rollout_id' not in migrate_sample_row(row, TracePlacement(None))

    row['rollout_id'] = 'attempt-a'
    assert (
        migrate_sample_row(row, TracePlacement('1'))['rollout_id']
        == 'attempt-a'
    )


@pytest.mark.parametrize(
    ('steps_by_turn', 'named'),
    [
        ({}, 'names 0 of'),
        ({4: ((4, False), (5, False))}, 'names 2 of'),
    ],
)
def test_a_turn_idx_that_names_no_message_or_several_is_refused(
    steps_by_turn, named
):
    row = _fixture_rows(AGENTIC)[0]
    row['answer_attribution'] = [
        {
            'turn_idx': 4,
            'source': 'messages[4].content',
            'extracted_value': 'One file.',
            'extraction_method': 'custom',
            'is_terminal': True,
        }
    ]

    with pytest.raises(MigrationError, match=named):
        migrate_sample_row(row, TracePlacement('1', steps_by_turn))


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


# --- trace_rows_from_samples -------------------------------------------


@pytest.fixture
def helper_calls(monkeypatch) -> list[dict]:
    """Record how the trace helper is called, returning a placeholder."""
    calls: list[dict] = []

    def fake_trace_from_messages(messages, **kwargs):
        calls.append({'messages': messages, **kwargs})
        return {'placeholder': len(calls)}

    monkeypatch.setattr(
        migrate_v040, 'trace_from_messages', fake_trace_from_messages
    )
    return calls


def test_one_trace_per_sample_and_epoch(helper_calls):
    aggregate = _fixture_json(AGENTIC)
    rows = _fixture_rows(AGENTIC)
    assert len(rows) == 4
    # Each epoch is stored under two evaluation_result_ids.
    assert [row['metadata']['epoch'] for row in rows] == ['1', '1', '2', '2']

    traces = trace_rows_from_samples(rows, aggregate)

    assert traces == [
        {
            'schema_version': TARGET,
            'evaluation_id': aggregate['evaluation_id'],
            'model_id': aggregate['model_info']['id'],
            'evaluation_name': 'agentic-bench',
            'sample_id': 'task-1',
            'sample_hash': rows[0]['sample_hash'],
            'rollout_id': epoch,
            'trace': {'placeholder': index},
            'additional_details': {
                **DERIVED_PROVENANCE,
                'derived_from': 'instance-level messages of a 0.3.0 record',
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

    (trace_row,) = trace_rows_from_samples(rows, _fixture_json(AGENTIC))

    assert trace_row['schema_version'] == TARGET
    assert trace_row['additional_details'] == {
        **DERIVED_PROVENANCE,
        'derived_from': 'instance-level messages of a 0.2.2 record',
    }


def test_integer_epochs_are_rollouts_like_their_string_form(helper_calls):
    rows = _fixture_rows(AGENTIC)
    for row in rows:
        row['metadata']['epoch'] = int(row['metadata']['epoch'])
    # One row of the first epoch states it as a string.
    rows[1]['metadata']['epoch'] = '1'

    traces = trace_rows_from_samples(rows, _fixture_json(AGENTIC))

    assert [row['rollout_id'] for row in traces] == ['1', '2']
    assert [call['messages'] for call in helper_calls] == [
        rows[0]['messages'],
        rows[2]['messages'],
    ]


@pytest.mark.parametrize('epoch', [True, 1.0, ['1'], None, {'n': 1}])
def test_other_epoch_values_mean_no_rollout_id(helper_calls, epoch):
    rows = _fixture_rows(AGENTIC)[:1]
    rows[0]['metadata']['epoch'] = epoch

    (trace_row,) = trace_rows_from_samples(rows, _fixture_json(AGENTIC))

    assert 'rollout_id' not in trace_row
    assert len(helper_calls) == 1


def test_rows_without_an_epoch_share_one_trace_without_rollout_id(
    helper_calls,
):
    rows = _fixture_rows(AGENTIC)[:2]
    rows[0]['metadata'] = None
    del rows[1]['metadata']
    del rows[1]['sample_hash']

    traces = trace_rows_from_samples(rows, _fixture_json(AGENTIC))

    assert len(traces) == 1
    assert 'rollout_id' not in traces[0]
    assert 'scores' not in traces[0]
    assert traces[0]['sample_hash'] == rows[0]['sample_hash']
    assert len(helper_calls) == 1


def test_rows_of_one_rollout_share_its_placement(helper_calls):
    rows = _fixture_rows(AGENTIC)[:2]
    deriver = migrate_v040._TraceDeriver(_fixture_json(AGENTIC))

    (first, first_trace), (second, second_trace) = [
        deriver.add(row) for row in rows
    ]

    assert first_trace is not None and second_trace is None
    assert first is second
    assert first.rollout_id == '1'
    # system, user, assistant with a tool call, its tool result, assistant.
    assert first.steps_by_turn == {
        0: ((1, False),),
        1: ((2, False),),
        2: ((3, False),),
        3: ((3, True),),
        4: ((4, False),),
    }
    deriver.finish()


def test_differing_messages_of_one_rollout_are_refused(helper_calls):
    rows = _fixture_rows(AGENTIC)[:2]
    rows[1]['messages'] = rows[1]['messages'][:2]

    with pytest.raises(MigrationError, match='carry different messages'):
        trace_rows_from_samples(rows, _fixture_json(AGENTIC))

    assert [call['messages'] for call in helper_calls] == [rows[0]['messages']]


def test_multi_turn_rows_yield_a_trace_and_single_turn_rows_none(helper_calls):
    multi_turn = _wordle_row()
    rows = [*_fixture_rows(DEMO), multi_turn]

    (trace_row,) = trace_rows_from_samples(rows, _fixture_json(AGENTIC))

    assert trace_row['sample_id'] == multi_turn['sample_id']
    assert 'rollout_id' not in trace_row
    assert [call['messages'] for call in helper_calls] == [
        multi_turn['messages']
    ]


def test_a_multi_turn_trace_holds_every_message_in_order():
    row = _wordle_row()

    (trace_row,) = trace_rows_from_samples(
        [row],
        _fixture_json(AGENTIC),
        run_uuid='2c6f8a1e-7b3d-4f59-9a1c-5e0d8b7c4a31',
    )

    TraceLog.model_validate(trace_row)
    assert [
        (step['step_id'], step['source'], step['message'])
        for step in trace_row['trace']['steps']
    ] == [
        (
            index + 1,
            {'assistant': 'agent'}.get(message['role'], message['role']),
            message['content'],
        )
        for index, message in enumerate(row['messages'])
    ]


@pytest.mark.parametrize('messages', [[], None])
def test_a_rollout_without_messages_is_refused(helper_calls, messages):
    row = _fixture_rows(AGENTIC)[0]
    row['messages'] = messages

    with pytest.raises(MigrationError, match='no messages to build a trace'):
        trace_rows_from_samples([row], _fixture_json(AGENTIC))

    assert helper_calls == []


def test_a_row_without_messages_joins_the_trace_of_its_rollout(helper_calls):
    rows = _fixture_rows(AGENTIC)[:2]
    del rows[0]['messages']
    deriver = migrate_v040._TraceDeriver(_fixture_json(AGENTIC))

    (early, early_trace), (later, later_trace) = [
        deriver.add(row) for row in rows
    ]
    deriver.finish()

    assert early_trace is None and later_trace is not None
    assert early.rollout_id == later.rollout_id == '1'
    assert early.steps_by_turn == {}


# --- migrate_result ----------------------------------------------------------


def test_frozen_030_conversion_migrates_and_validates(datastore):
    aggregate_path = datastore / DEMO
    source = json.loads(aggregate_path.read_text(encoding='utf-8'))

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.rows_total == report.rows_rewritten == 1
    assert report.item_score_type == 'binary'
    assert report.traces == 0
    assert not _flat_traces_path(datastore, aggregate_path).exists()
    assert not _samples_path(aggregate_path).exists()
    assert report.changes == {'schema_version': 1, 'item_score_type': 1}

    migrated = json.loads(aggregate_path.read_text(encoding='utf-8'))
    items_path = _flat_items_path(datastore, aggregate_path)
    items_bytes = items_path.read_bytes()
    detail = migrated['detailed_evaluation_results']
    assert list(detail) == [
        'format',
        'file_path',
        'item_score_type',
        'hash_algorithm',
        'checksum',
        'total_rows',
    ]
    assert detail['file_path'] == items_path.relative_to(datastore).as_posix()
    assert detail['checksum'] == hashlib.sha256(items_bytes).hexdigest()
    assert (
        detail['checksum'] != source['detailed_evaluation_results']['checksum']
    )
    assert detail['total_rows'] == 1
    assert 'detailed_traces' not in migrated
    assert migrated['run_uuid'] == aggregate_path.stem
    # Everything else is as stored, in the source file's own JSON style.
    expected = copy.deepcopy(source)
    expected['schema_version'] = TARGET
    expected['run_uuid'] = aggregate_path.stem
    expected['detailed_evaluation_results'] = detail
    assert migrated == expected
    assert aggregate_path.read_text(encoding='utf-8') == (
        json.dumps(migrated, indent=2) + '\n'
    )
    (row,) = _rows(items_path)
    assert row['schema_version'] == TARGET
    assert row['run_uuid'] == aggregate_path.stem
    assert row['evaluation'] == {'score': 1.0}
    assert eee_io.read_eee_bytes(items_path) == (
        json.dumps(row) + '\n'
    ).encode('utf-8')
    _assert_validates(datastore, DEMO)


def test_messages_in_a_record_already_at_the_target_version_fail_untouched(
    datastore,
):
    aggregate_path = datastore / AGENTIC
    aggregate = _fixture_json(AGENTIC)
    aggregate['schema_version'] = TARGET
    aggregate_path.write_text(
        json.dumps(aggregate, indent=2) + '\n', encoding='utf-8'
    )
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert 'line 1' in report.error
    assert 'discard its transcript' in report.error
    assert _snapshot(datastore) == before


def test_messages_beside_a_stored_traces_file_fail_untouched(datastore):
    aggregate_path = datastore / AGENTIC
    _traces_path(aggregate_path).write_text('{}\n', encoding='utf-8')
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert 'discard its transcript' in report.error
    assert _snapshot(datastore) == before


def test_conflicting_messages_of_a_rollout_fail_untouched(datastore):
    aggregate_path = datastore / AGENTIC
    rows = _fixture_rows(AGENTIC)
    rows[1]['messages'] = rows[1]['messages'][:2]
    _write_rows(aggregate_path, rows)
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert 'line 2' in report.error
    assert 'carry different messages' in report.error
    assert report.failures == [f'migration: {report.error}']
    assert _snapshot(datastore) == before


def test_a_rollout_without_messages_fails_untouched(datastore):
    aggregate_path = datastore / AGENTIC
    rows = _fixture_rows(AGENTIC)
    for row in rows[2:]:
        row['messages'] = None
    _write_rows(aggregate_path, rows)
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert 'no messages to build a trace from' in report.error
    assert "sample_id 'task-1' (rollout '2')" in report.error
    assert _snapshot(datastore) == before


def test_an_unplaceable_turn_idx_fails_untouched(datastore):
    aggregate_path = datastore / AGENTIC
    row = _wordle_row()
    row['answer_attribution'][0]['turn_idx'] = 40
    _write_rows(aggregate_path, [row])
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert 'turn_idx 40 names 0 of' in report.error
    assert _snapshot(datastore) == before


def test_multi_turn_result_moves_its_transcript_to_a_trace_and_validates(
    datastore,
):
    aggregate_path = datastore / AGENTIC
    source = _wordle_row()
    _write_rows(aggregate_path, [source])

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.rows_total == report.rows_rewritten == 1
    assert report.traces == 1
    assert not _samples_path(aggregate_path).exists()
    (row,) = _rows(_flat_items_path(datastore, aggregate_path))
    assert row['run_uuid'] == aggregate_path.stem
    assert 'messages' not in row
    assert 'rollout_id' not in row
    assert row['interaction_type'] == 'multi_turn'
    assert row['output'] is None
    # messages[12] is the thirteenth message, so the thirteenth step.
    assert row['answer_attribution'] == [
        {
            'step_id': 13,
            'source': 'trace.steps[13].message',
            'extracted_value': 'LETTE',
            'extraction_method': 'exact_match',
            'is_terminal': True,
        }
    ]
    (trace_row,) = _rows(_flat_traces_path(datastore, aggregate_path))
    assert trace_row['run_uuid'] == aggregate_path.stem
    assert trace_row['sample_id'] == row['sample_id']
    assert 'rollout_id' not in trace_row
    steps = trace_row['trace']['steps']
    assert len(steps) == len(source['messages']) == 14
    assert steps[12] == {
        'step_id': 13,
        'source': 'agent',
        'message': source['messages'][12]['content'],
    }
    assert (
        json.loads(aggregate_path.read_text(encoding='utf-8'))[
            'detailed_traces'
        ]['total_rows']
        == 1
    )
    _assert_validates(datastore, AGENTIC)

    before = _snapshot(datastore)
    assert migrate_result(aggregate_path, write=True).status == 'unchanged'
    assert _snapshot(datastore) == before


def test_aggregate_without_samples_migrates_and_validates(datastore):
    aggregate_path = datastore / JUDGE

    report = migrate_result(aggregate_path, write=True)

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
        migrate_result(datastore / path, write=False)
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
        assert migrate_result(datastore / path, write=True).status == 'migrated'
    before = _snapshot(datastore)

    reports = [
        migrate_result(datastore / path, write=True)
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


def test_compressed_companion_migrates_to_flat_zstd(datastore):
    aggregate_path = datastore / AGENTIC
    samples_path = _compress_samples(aggregate_path)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.notes == []
    assert not samples_path.exists()
    assert sorted(path.name for path in aggregate_path.parent.iterdir()) == [
        aggregate_path.name,
    ]
    items_path = _flat_items_path(datastore, aggregate_path)
    traces_path = _flat_traces_path(datastore, aggregate_path)
    assert items_path.is_file()
    assert traces_path.is_file()
    detail = json.loads(aggregate_path.read_text(encoding='utf-8'))[
        'detailed_evaluation_results'
    ]
    assert detail['file_path'].endswith('_items.jsonl.zst')
    assert detail['checksum'] == (
        hashlib.sha256(items_path.read_bytes()).hexdigest()
    )
    assert detail['total_rows'] == 4
    assert _rows(items_path) == [
        _migrated_agentic_row(row, run_uuid=aggregate_path.stem)
        for row in _fixture_rows(AGENTIC)
    ]
    _assert_validates(datastore, AGENTIC)


def test_compressed_aggregate_stays_compressed(datastore):
    plain = datastore / JUDGE
    aggregate_path = plain.with_name(plain.name + '.gz')
    aggregate_path.write_bytes(eee_io.compress_bytes(plain.read_bytes(), 'gz'))
    plain.unlink()

    report = migrate_result(aggregate_path, write=True)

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

    report = migrate_result(aggregate_path, write=True)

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
    aggregate_path = datastore / DEMO
    before = _snapshot(datastore)
    # Two backups, the samples install, then the aggregate install.
    targets = _fail_nth_replace(monkeypatch, 4)

    report = migrate_result(aggregate_path, write=True)

    assert targets[3] == aggregate_path.name
    assert report.status == 'failed'
    assert 'disk full' in report.error
    assert _snapshot(datastore) == before


def test_declared_companion_that_is_missing_is_an_error(datastore):
    aggregate_path = datastore / DEMO
    _samples_path(aggregate_path).unlink()
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert 'declares a samples companion' in report.error
    assert _snapshot(datastore) == before


def test_undeclared_companion_is_an_error(datastore):
    aggregate_path = datastore / DEMO
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    del aggregate['detailed_evaluation_results']
    aggregate_path.write_text(json.dumps(aggregate), encoding='utf-8')

    report = migrate_result(aggregate_path, write=True)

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

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.rows_total == 1
    assert report.notes == [
        'the declared checksum did not match the stored samples file before '
        'migration'
    ]
    assert not samples_path.exists()
    items_path = _flat_items_path(datastore, aggregate_path)
    assert eee_io.read_eee_text(items_path) == (
        json.dumps(
            migrate_sample_row(row, run_uuid=aggregate_path.stem), **compact
        )
        + '\n'
    )
    _assert_validates(datastore, DEMO)


def test_existing_item_score_type_is_kept(datastore):
    aggregate_path = datastore / DEMO
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    aggregate['detailed_evaluation_results']['item_score_type'] = 'continuous'
    aggregate_path.write_text(json.dumps(aggregate, indent=2), encoding='utf-8')

    report = migrate_result(aggregate_path, write=True)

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
    _samples_path(aggregate_path).unlink()
    items_path = _flat_items_path(datastore, aggregate_path)
    items_path.parent.mkdir(parents=True, exist_ok=True)
    (row,) = _fixture_rows(DEMO)
    items_bytes = eee_io.compress_bytes(
        (
            json.dumps(migrate_sample_row(row, run_uuid=aggregate_path.stem))
            + '\n'
        ).encode('utf-8'),
        'zst',
    )
    items_path.write_bytes(items_bytes)
    aggregate = _fixture_json(DEMO)
    aggregate['detailed_evaluation_results']['file_path'] = (
        items_path.relative_to(datastore).as_posix()
    )
    aggregate['detailed_evaluation_results']['checksum'] = hashlib.sha256(
        items_bytes
    ).hexdigest()
    aggregate_path.write_text(json.dumps(aggregate), encoding='utf-8')
    items_stat = items_path.stat()

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.rows_rewritten == 0
    assert items_path.stat().st_ino == items_stat.st_ino
    assert items_path.read_bytes() == items_bytes
    _assert_validates(datastore, DEMO)


# --- CLI ---------------------------------------------------------------------


def test_cli_dry_run_reports_and_writes_nothing(datastore, capsys):
    before = _snapshot(datastore)

    code = migrate_v040.main(
        [
            str(datastore / 'data' / '*' / '*' / '*' / '*'),
        ]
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
        '0 unchanged, 0 failed; samples rows rewritten 5; traces 2'
    )
    assert 'schema_version x3' in summary
    assert _snapshot(datastore) == before


def test_cli_write_then_rerun(datastore, capsys):
    arguments = [
        str(datastore / 'data' / '*' / '*' / '*' / '*.json'),
        '--write',
    ]

    assert migrate_v040.main(arguments) == 0
    first = capsys.readouterr().out
    assert migrate_v040.main(arguments) == 0
    second = capsys.readouterr().out

    assert '3 migrated, 0 unchanged, 0 failed' in first
    assert '0 migrated, 3 unchanged, 0 failed' in second
    assert len(_rows(_flat_traces_path(datastore, datastore / AGENTIC))) == 2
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

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.stored_schema_version == '0.2.2'
    assert report.rows_rewritten == 1
    assert report.notes == []
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    assert aggregate['schema_version'] == TARGET
    (row,) = _rows(_flat_items_path(datastore, aggregate_path))
    assert row == migrate_sample_row(
        _fixture_rows(DEMO)[0], run_uuid=aggregate_path.stem
    )
    _assert_validates(datastore, DEMO)


@pytest.mark.parametrize(
    'declared',
    [
        './{name}',
        '{name}',
        '../demo-model/{name}',
        ' ./{name} ',
        './data/demo-source/demo-org/demo-model/{name}',
    ],
)
def test_relative_companion_path_becomes_the_repository_path(
    datastore, declared
):
    aggregate_path = datastore / DEMO
    name = _samples_path(aggregate_path).name
    _restamp(aggregate_path, file_path=declared.format(name=name))

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert (
        report.changes['detailed_evaluation_results.file_path made canonical']
        == 1
    )
    detail = json.loads(aggregate_path.read_text(encoding='utf-8'))[
        'detailed_evaluation_results'
    ]
    assert (
        detail['file_path']
        == _flat_items_path(datastore, aggregate_path)
        .relative_to(datastore)
        .as_posix()
    )
    _assert_validates(datastore, DEMO)


def test_relative_path_to_a_compressed_companion_gets_its_suffix(datastore):
    aggregate_path = datastore / DEMO
    samples_path = _compress_samples(aggregate_path)
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    aggregate['detailed_evaluation_results']['file_path'] = (
        f'./{_samples_path(aggregate_path).name}'
    )
    aggregate_path.write_text(json.dumps(aggregate), encoding='utf-8')

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    detail = json.loads(aggregate_path.read_text(encoding='utf-8'))[
        'detailed_evaluation_results'
    ]
    items_path = _flat_items_path(datastore, aggregate_path)
    assert detail['file_path'] == items_path.relative_to(datastore).as_posix()
    assert not samples_path.exists()
    assert items_path.is_file()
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

    report = migrate_result(aggregate_path, write=True)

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


def test_missing_deployment_metadata_on_030_fails_untouched_with_its_messages(
    datastore,
):
    aggregate_path = datastore / DEMO
    _drop_deployment_metadata(aggregate_path)
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert report.error.startswith('the migrated result does not validate: ')
    assert report.failures == [
        "aggregate: model_info.additional_details: missing 'deployment_type' "
        '(expected self_deployed|externally_managed|unknown)',
        'aggregate: model_info.additional_details: missing '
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

    report = migrate_result(aggregate_path, write=True)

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

    report = migrate_result(aggregate_path, write=True)

    # The validator's row type accepts any metadata value, so this migrates.
    assert report.status == 'migrated', report.error
    (stored,) = _rows(_flat_items_path(datastore, aggregate_path))
    assert stored['metadata'] == {'item_index': 3, 'unparsed': False}


def test_a_record_that_cannot_be_rewritten_reports_one_migration_failure(
    datastore,
):
    aggregate_path = datastore / JUDGE
    aggregate = _fixture_json(JUDGE)
    del aggregate['schema_version']
    aggregate_path.write_text(json.dumps(aggregate), encoding='utf-8')

    report = migrate_result(aggregate_path, write=True)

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
            'aggregate: samples evaluation_id values must match the aggregate '
            "evaluation_id 'bench/a/1'; got ['f3a1c0de-4b2e-4c1a-9f6d-"
            "1b7e5a2c8d40_samples']",
            'aggregate: samples evaluation_id values must match the aggregate '
            "evaluation_id '...'; got ['...']",
        ),
        (
            'aggregate: detailed_evaluation_results -> hash_algorithm: Input '
            "should be 'sha256' or 'md5'",
            'aggregate: detailed_evaluation_results -> hash_algorithm: Input '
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
        migrate_result(datastore / path, write=False)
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
            'aggregate: model_info.additional_details: missing '
            "'deployment_type' (expected "
            'self_deployed|externally_managed|unknown)',
            2,
            datastore / DEMO,
        ),
        (
            'aggregate: model_info.additional_details: missing '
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
    _restamp(
        datastore / DEMO, file_path='./' + _samples_path(datastore / DEMO).name
    )
    _drop_deployment_metadata(datastore / AGENTIC)
    report_path = tmp_path / 'report.json'
    before = _snapshot(datastore / 'data')

    code = migrate_v040.main(
        [
            str(datastore / 'data' / '*' / '*' / '*' / '*.json'),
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
        '       1  aggregate: model_info.additional_details: missing '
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


# --- traces files, through helpers.traces ------------------------
# These assert row counts, identities and that the files validate; the layout
# of the `trace` payload belongs to the helper.


def test_derived_traces_rows_are_valid_trace_logs():
    traces = trace_rows_from_samples(
        _fixture_rows(AGENTIC),
        _fixture_json(AGENTIC),
        run_uuid='2c6f8a1e-7b3d-4f59-9a1c-5e0d8b7c4a31',
    )

    assert len(traces) == 2
    for trace_row in traces:
        TraceLog.model_validate(trace_row)


def test_agentic_result_gets_a_traces_file_and_validates(datastore):
    aggregate_path = datastore / AGENTIC

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.rows_total == report.rows_rewritten == 4
    assert report.traces == 2
    items_path = _flat_items_path(datastore, aggregate_path)
    traces_path = _flat_traces_path(datastore, aggregate_path)
    assert report.traces_path == traces_path

    migrated = json.loads(aggregate_path.read_text(encoding='utf-8'))
    assert migrated['detailed_traces'] == {
        'format': 'jsonl',
        'file_path': traces_path.relative_to(datastore).as_posix(),
        'trace_format': 'ATIF',
        'hash_algorithm': 'sha256',
        'checksum': hashlib.sha256(traces_path.read_bytes()).hexdigest(),
        'total_rows': 2,
    }
    assert list(migrated)[-2:] == [
        'detailed_evaluation_results',
        'detailed_traces',
    ]
    rows = _rows(traces_path)
    assert [(row['sample_id'], row['rollout_id']) for row in rows] == [
        ('task-1', '1'),
        ('task-1', '2'),
    ]
    for row in rows:
        assert row['run_uuid'] == aggregate_path.stem
        assert row['evaluation_id'] == migrated['evaluation_id']
        assert row['model_id'] == migrated['model_info']['id']
        assert row['additional_details'] == {
            **DERIVED_PROVENANCE,
            'derived_from': 'instance-level messages of a 0.3.0 record',
        }
        assert 'scores' not in row
    assert _rows(items_path) == [
        _migrated_agentic_row(row, run_uuid=aggregate_path.stem)
        for row in _fixture_rows(AGENTIC)
    ]
    _assert_validates(datastore, AGENTIC)

    before = _snapshot(datastore)
    again = migrate_result(aggregate_path, write=True)
    assert again.status == 'unchanged'
    assert _snapshot(datastore) == before


def test_dry_run_counts_traces_without_writing_them(datastore):
    before = _snapshot(datastore)

    report = migrate_result(datastore / AGENTIC, write=False)

    assert report.status == 'would_migrate', report.error
    assert report.traces == 2
    assert _snapshot(datastore) == before


def test_traces_file_writes_flat_zstd_from_compressed_samples(datastore):
    aggregate_path = datastore / AGENTIC
    samples_path = _compress_samples(aggregate_path)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    items_path = _flat_items_path(datastore, aggregate_path)
    traces_path = _flat_traces_path(datastore, aggregate_path)
    assert report.traces_path == traces_path
    assert not samples_path.exists()
    assert sorted(path.name for path in aggregate_path.parent.iterdir()) == [
        aggregate_path.name,
    ]
    assert items_path.is_file()
    assert traces_path.is_file()
    detail = json.loads(aggregate_path.read_text(encoding='utf-8'))[
        'detailed_traces'
    ]
    assert detail['file_path'].endswith('_traces.jsonl.zst')
    assert detail['checksum'] == (
        hashlib.sha256(traces_path.read_bytes()).hexdigest()
    )
    assert len(_rows(traces_path)) == detail['total_rows'] == 2
    _assert_validates(datastore, AGENTIC)


def test_failed_commit_removes_the_new_traces_file(datastore, monkeypatch):
    aggregate_path = datastore / AGENTIC
    before = _snapshot(datastore)
    # Two backups (aggregate + legacy samples), the flat items and traces
    # installs, then the aggregate.
    targets = _fail_nth_replace(monkeypatch, 5)

    report = migrate_result(aggregate_path, write=True)

    assert targets[3] == _flat_traces_path(datastore, aggregate_path).name
    assert targets[4] == aggregate_path.name
    assert report.status == 'failed'
    assert 'disk full' in report.error
    assert _snapshot(datastore) == before


def test_cli_reports_and_writes_traces(datastore, capsys):
    arguments = [str(datastore / AGENTIC)]

    assert migrate_v040.main(arguments) == 0
    dry_run = capsys.readouterr().out
    assert not _flat_traces_path(datastore, datastore / AGENTIC).exists()
    assert migrate_v040.main([*arguments, '--write']) == 0
    written = capsys.readouterr().out

    assert 'would migrate: ' in dry_run and 'traces 2' in dry_run
    assert (
        written.strip()
        .splitlines()[-1]
        .startswith(
            'Summary (written): 1 result(s): 1 migrated, 0 unchanged, 0 failed; '
            'samples rows rewritten 4; traces 2'
        )
    )
    assert len(_rows(_flat_traces_path(datastore, datastore / AGENTIC))) == 2
    _assert_validates(datastore, AGENTIC)


def test_legacy_agentic_record_gets_traces_and_validates(datastore):
    aggregate_path = datastore / AGENTIC
    _restamp(
        aggregate_path,
        file_path='./' + _samples_path(aggregate_path).name,
    )

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.traces == 2
    items_path = _flat_items_path(datastore, aggregate_path)
    traces_path = _flat_traces_path(datastore, aggregate_path)
    rows = _rows(traces_path)
    assert [row['rollout_id'] for row in rows] == ['1', '2']
    assert all(
        row['additional_details']
        == {
            **DERIVED_PROVENANCE,
            'derived_from': 'instance-level messages of a 0.2.2 record',
        }
        for row in rows
    )
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    assert (
        aggregate['detailed_evaluation_results']['file_path']
        == items_path.relative_to(datastore).as_posix()
    )
    assert (
        aggregate['detailed_traces']['file_path']
        == traces_path.relative_to(datastore).as_posix()
    )
    _assert_validates(datastore, AGENTIC)


def test_integer_epochs_give_one_traces_row_each(datastore):
    aggregate_path = datastore / AGENTIC
    rows = _fixture_rows(AGENTIC)
    for row in rows:
        row['metadata']['epoch'] = int(row['metadata']['epoch'])
    _samples_path(aggregate_path).write_text(
        ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8'
    )

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.traces == 2
    assert [
        row['rollout_id']
        for row in _rows(_flat_traces_path(datastore, aggregate_path))
    ] == ['1', '2']
    # The samples rows keep the epoch as stored and stay sample-level: each
    # joins every trace of its sample.
    assert [
        (row['metadata']['epoch'], row.get('rollout_id'))
        for row in _rows(_flat_items_path(datastore, aggregate_path))
    ] == [(1, None), (1, None), (2, None), (2, None)]
    _assert_validates(datastore, AGENTIC)


# --- pre-0.3.0 deployment metadata, evaluation_id artifacts, eval_name -------


@pytest.mark.parametrize('version', ['0.2.2', '0.2.0', '0.1'])
@pytest.mark.parametrize(
    'initial_details',
    [
        'missing',
        None,
        {},
        {'model_revision': 'main'},
    ],
)
def test_pre_030_missing_deployment_metadata_records_unknown(
    version, initial_details
):
    record = _fixture_json(DEMO)
    record.pop('detailed_evaluation_results')
    record['schema_version'] = version
    if initial_details == 'missing':
        del record['model_info']['additional_details']
    else:
        record['model_info']['additional_details'] = copy.deepcopy(
            initial_details
        )
    changes = AggregateChanges()

    migrated = migrate_aggregate(record, changes)

    expected_details = (
        dict(initial_details) if isinstance(initial_details, dict) else {}
    )
    expected_details['deployment_type'] = 'unknown'
    expected_details['model_availability'] = 'unknown'
    assert migrated['model_info']['additional_details'] == expected_details
    assert changes.counts == {
        'schema_version': 1,
        'model_info.additional_details.deployment_type set to unknown': 1,
        'model_info.additional_details.model_availability set to unknown': 1,
    }
    assert changes.notes == [
        'model_info.additional_details.deployment_type set to '
        f"'unknown' (not recorded in {version})",
        'model_info.additional_details.model_availability set to '
        f"'unknown' (not recorded in {version})",
    ]
    # Idempotent on a second pass.
    again_changes = AggregateChanges()
    assert migrate_aggregate(migrated, again_changes) == migrated
    assert not again_changes.counts
    assert again_changes.notes == []


def test_pre_030_preserves_existing_deployment_axes_and_backfills_only_missing():
    record = _fixture_json(DEMO)
    record.pop('detailed_evaluation_results')
    record['schema_version'] = '0.2.2'
    record['model_info']['additional_details'] = {
        'deployment_type': 'self_deployed',
        'quantization': 'fp16',
    }
    changes = AggregateChanges()

    migrated = migrate_aggregate(record, changes)

    assert migrated['model_info']['additional_details'] == {
        'deployment_type': 'self_deployed',
        'quantization': 'fp16',
        'model_availability': 'unknown',
    }
    assert changes.counts == {
        'schema_version': 1,
        'model_info.additional_details.model_availability set to unknown': 1,
    }
    assert changes.notes == [
        "model_info.additional_details.model_availability set to 'unknown' "
        '(not recorded in 0.2.2)'
    ]


def test_pre_030_does_not_overwrite_invalid_deployment_value(datastore):
    aggregate_path = datastore / DEMO
    _restamp(aggregate_path)
    aggregate = json.loads(aggregate_path.read_text(encoding='utf-8'))
    aggregate['model_info']['additional_details'] = {
        'deployment_type': 'local_gpu',
    }
    aggregate_path.write_text(
        json.dumps(aggregate, indent=2) + '\n', encoding='utf-8'
    )
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert any("got 'local_gpu'" in failure for failure in report.failures)
    assert _snapshot(datastore) == before


def test_030_missing_deployment_metadata_is_not_backfilled():
    record = _fixture_json(DEMO)
    record.pop('detailed_evaluation_results')
    del record['model_info']['additional_details']
    changes = AggregateChanges()

    migrated = migrate_aggregate(record, changes)

    assert 'additional_details' not in migrated['model_info']
    assert changes.counts == {'schema_version': 1}
    assert changes.notes == []


def test_pre_030_judge_models_missing_deployment_metadata_record_unknown():
    record = _fixture_json(JUDGE)
    record['schema_version'] = '0.2.2'
    del record['model_info']['additional_details']
    judges = record['evaluation_results'][0]['metric_config']['llm_scoring'][
        'judges'
    ]
    del judges[0]['model_info']['additional_details']
    judges.append(
        {
            'model_info': {
                'name': 'second-judge',
                'id': 'demo-org/second-judge',
                'developer': 'demo-org',
                'additional_details': {
                    'deployment_type': 'self_deployed',
                },
            }
        }
    )
    changes = AggregateChanges()

    migrated = migrate_aggregate(record, changes)

    scoring = json.loads(
        migrated['evaluation_results'][0]['metric_config'][
            'additional_details'
        ]['llm_scoring']
    )
    assert scoring['judges'][0]['model_info']['additional_details'] == {
        'deployment_type': 'unknown',
        'model_availability': 'unknown',
    }
    assert scoring['judges'][1]['model_info']['additional_details'] == {
        'deployment_type': 'self_deployed',
        'model_availability': 'unknown',
    }
    assert (
        changes.counts[
            'llm_scoring.judges.model_info.additional_details.deployment_type '
            'set to unknown'
        ]
        == 1
    )
    assert (
        changes.counts[
            'llm_scoring.judges.model_info.additional_details.'
            'model_availability set to unknown'
        ]
        == 2
    )
    assert any(
        'judges[0].model_info.additional_details.deployment_type' in note
        for note in changes.notes
    )
    assert any(
        'judges[1].model_info.additional_details.model_availability' in note
        for note in changes.notes
    )


def test_pre_030_encoded_llm_scoring_judge_deployment_metadata_records_unknown():
    record = _fixture_json(JUDGE)
    record['schema_version'] = '0.2.2'
    metric_config = record['evaluation_results'][0]['metric_config']
    scoring = metric_config.pop('llm_scoring')
    del scoring['judges'][0]['model_info']['additional_details']
    metric_config['additional_details']['llm_scoring'] = encode_detail(scoring)
    changes = AggregateChanges()

    migrated = migrate_aggregate(record, changes)

    updated = json.loads(
        migrated['evaluation_results'][0]['metric_config'][
            'additional_details'
        ]['llm_scoring']
    )
    assert updated['judges'][0]['model_info']['additional_details'] == {
        'deployment_type': 'unknown',
        'model_availability': 'unknown',
    }
    assert (
        changes.counts[
            'llm_scoring.judges.model_info.additional_details.deployment_type '
            'set to unknown'
        ]
        == 1
    )


def test_030_judge_missing_deployment_metadata_fails_untouched(datastore):
    aggregate_path = datastore / JUDGE
    aggregate = _fixture_json(JUDGE)
    del aggregate['evaluation_results'][0]['metric_config']['llm_scoring'][
        'judges'
    ][0]['model_info']['additional_details']
    aggregate_path.write_text(
        json.dumps(aggregate, indent=2) + '\n', encoding='utf-8'
    )
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert any('judges[0].model_info' in f for f in report.failures)
    assert _snapshot(datastore) == before


def test_022_aggregate_only_without_deployment_metadata_migrates_and_validates(
    datastore,
):
    aggregate_path = datastore / JUDGE
    aggregate = _fixture_json(JUDGE)
    aggregate['schema_version'] = '0.2.2'
    del aggregate['model_info']['additional_details']
    del aggregate['evaluation_results'][0]['metric_config']['llm_scoring'][
        'judges'
    ][0]['model_info']['additional_details']
    aggregate_path.write_text(
        json.dumps(aggregate, indent=2) + '\n', encoding='utf-8'
    )

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.stored_schema_version == '0.2.2'
    assert (
        report.changes[
            'model_info.additional_details.deployment_type set to unknown'
        ]
        == 1
    )
    assert (
        report.changes[
            'model_info.additional_details.model_availability set to unknown'
        ]
        == 1
    )
    assert (
        report.changes[
            'llm_scoring.judges.model_info.additional_details.deployment_type '
            'set to unknown'
        ]
        == 1
    )
    assert (
        report.changes[
            'llm_scoring.judges.model_info.additional_details.'
            'model_availability set to unknown'
        ]
        == 1
    )
    assert len(report.notes) == 4
    migrated = json.loads(aggregate_path.read_text(encoding='utf-8'))
    assert migrated['schema_version'] == TARGET
    assert migrated['model_info']['additional_details'] == {
        'deployment_type': 'unknown',
        'model_availability': 'unknown',
    }
    _assert_validates(datastore, JUDGE)

    before = _snapshot(datastore)
    assert migrate_result(aggregate_path, write=True).status == 'unchanged'
    assert _snapshot(datastore) == before


def test_022_single_turn_with_missing_deployment_and_samples_stem_eval_id_migrates(
    datastore,
):
    aggregate_path = datastore / DEMO
    samples_path = _samples_path(aggregate_path)
    _restamp(
        aggregate_path,
        aggregate_version='0.2.2',
        row_version='instance_level_eval_0.2.2',
        file_path='./' + samples_path.name,
    )
    _drop_deployment_metadata(aggregate_path)
    rows = _rows(samples_path)
    bad_eval_id = samples_path.stem  # <uuid>_samples artifact
    for row in rows:
        row['evaluation_id'] = bad_eval_id
    samples_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8'
    )

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.stored_schema_version == '0.2.2'
    assert report.changes['samples evaluation_id repaired'] == 1
    assert (
        report.changes['detailed_evaluation_results.file_path made canonical']
        == 1
    )
    assert (
        report.changes[
            'model_info.additional_details.deployment_type set to unknown'
        ]
        == 1
    )
    assert (
        report.changes[
            'model_info.additional_details.model_availability set to unknown'
        ]
        == 1
    )
    assert any(
        f"samples evaluation_id '{bad_eval_id}' replaced with aggregate "
        'evaluation_id' in note
        for note in report.notes
    )
    migrated_agg = json.loads(aggregate_path.read_text(encoding='utf-8'))
    (migrated_row,) = _rows(_flat_items_path(datastore, aggregate_path))
    assert migrated_row['evaluation_id'] == migrated_agg['evaluation_id']
    assert migrated_row['schema_version'] == TARGET
    assert 'is_correct' not in migrated_row['evaluation']
    _assert_validates(datastore, DEMO)

    before = _snapshot(datastore)
    assert migrate_result(aggregate_path, write=True).status == 'unchanged'
    assert _snapshot(datastore) == before


def test_022_agentic_with_missing_deployment_and_samples_stem_eval_id_migrates(
    datastore,
):
    aggregate_path = datastore / AGENTIC
    samples_path = _samples_path(aggregate_path)
    _restamp(
        aggregate_path,
        aggregate_version='0.2.2',
        row_version='instance_level_eval_0.2.2',
        file_path='./' + samples_path.name,
    )
    _drop_deployment_metadata(aggregate_path)
    rows = _rows(samples_path)
    bad_eval_id = samples_path.stem
    for row in rows:
        row['evaluation_id'] = bad_eval_id
    samples_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8'
    )

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.traces == 2
    assert report.changes['samples evaluation_id repaired'] == 1
    migrated_agg = json.loads(aggregate_path.read_text(encoding='utf-8'))
    assert migrated_agg['model_info']['additional_details'] == {
        'deployment_type': 'unknown',
        'model_availability': 'unknown',
    }
    sample_rows = _rows(_flat_items_path(datastore, aggregate_path))
    trace_rows = _rows(_flat_traces_path(datastore, aggregate_path))
    assert all(
        row['evaluation_id'] == migrated_agg['evaluation_id']
        for row in sample_rows
    )
    assert all(
        row['evaluation_id'] == migrated_agg['evaluation_id']
        for row in trace_rows
    )
    assert [row['evaluation_name'] for row in trace_rows] == [
        'agentic-bench',
        'agentic-bench',
    ]
    _assert_validates(datastore, AGENTIC)

    before = _snapshot(datastore)
    assert migrate_result(aggregate_path, write=True).status == 'unchanged'
    assert _snapshot(datastore) == before


def test_022_multi_turn_with_missing_deployment_and_agg_id_samples_suffix_migrates(
    datastore,
):
    aggregate_path = datastore / AGENTIC
    source_agg = _fixture_json(AGENTIC)
    row = _wordle_row()
    row['schema_version'] = 'instance_level_eval_0.2.2'
    row['evaluation_id'] = f'{source_agg["evaluation_id"]}_samples'
    _write_rows(aggregate_path, [row])
    _restamp(
        aggregate_path,
        aggregate_version='0.2.2',
        row_version='instance_level_eval_0.2.2',
    )
    _drop_deployment_metadata(aggregate_path)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.traces == 1
    assert report.changes['samples evaluation_id repaired'] == 1
    (migrated_row,) = _rows(_flat_items_path(datastore, aggregate_path))
    (trace_row,) = _rows(_flat_traces_path(datastore, aggregate_path))
    assert migrated_row['evaluation_id'] == source_agg['evaluation_id']
    assert trace_row['evaluation_id'] == source_agg['evaluation_id']
    assert trace_row['evaluation_name'] == migrated_row['evaluation_name']
    assert migrated_row['answer_attribution'][0]['step_id'] == 13
    _assert_validates(datastore, AGENTIC)


def test_022_compressed_samples_stem_eval_id_is_repaired(datastore):
    aggregate_path = datastore / DEMO
    _restamp(aggregate_path)
    _drop_deployment_metadata(aggregate_path)
    plain = _samples_path(aggregate_path)
    rows = _rows(plain)
    rows[0]['evaluation_id'] = plain.stem
    plain.write_text(json.dumps(rows[0]) + '\n', encoding='utf-8')
    _compress_samples(aggregate_path)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.changes['samples evaluation_id repaired'] == 1
    migrated_agg = json.loads(aggregate_path.read_text(encoding='utf-8'))
    (migrated_row,) = _rows(_flat_items_path(datastore, aggregate_path))
    assert migrated_row['evaluation_id'] == migrated_agg['evaluation_id']
    _assert_validates(datastore, DEMO)


@pytest.mark.parametrize(
    'bad_eval_id',
    [
        # Different UUID's _samples stem: genuine cross-run mismatch.
        '2c6f8a1e-7b3d-4f59-9a1c-5e0d8b7c4a31_samples',
        'other-bench/demo-org_demo-model/999',
    ],
)
def test_022_genuine_cross_run_evaluation_id_mismatch_is_not_repaired(
    datastore, bad_eval_id
):
    aggregate_path = datastore / DEMO
    _restamp(aggregate_path)
    _drop_deployment_metadata(aggregate_path)
    samples_path = _samples_path(aggregate_path)
    rows = _rows(samples_path)
    rows[0]['evaluation_id'] = bad_eval_id
    samples_path.write_text(json.dumps(rows[0]) + '\n', encoding='utf-8')
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert 'samples evaluation_id repaired' not in report.changes
    assert any('evaluation_id' in failure for failure in report.failures)
    assert _snapshot(datastore) == before


def test_030_samples_stem_evaluation_id_mismatch_is_not_repaired(datastore):
    aggregate_path = datastore / DEMO
    samples_path = _samples_path(aggregate_path)
    rows = _rows(samples_path)
    rows[0]['evaluation_id'] = samples_path.stem
    samples_path.write_text(json.dumps(rows[0]) + '\n', encoding='utf-8')
    before = _snapshot(datastore)

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'failed'
    assert 'samples evaluation_id repaired' not in report.changes
    assert any('evaluation_id' in failure for failure in report.failures)
    assert _snapshot(datastore) == before


def test_multi_benchmark_same_sample_id_derives_distinct_traces_per_eval_name():
    row_a = _wordle_row()
    row_a['evaluation_name'] = 'bench-a'
    row_a['sample_id'] = 'shared-sample-1'
    row_b = _wordle_row()
    row_b['evaluation_name'] = 'bench-b'
    row_b['sample_id'] = 'shared-sample-1'
    row_b['messages'][1]['content'] = 'different benchmark prompt'

    trace_rows = trace_rows_from_samples(
        [row_a, row_b],
        _fixture_json(AGENTIC),
        run_uuid='2c6f8a1e-7b3d-4f59-9a1c-5e0d8b7c4a31',
    )

    assert len(trace_rows) == 2
    for trace_row in trace_rows:
        TraceLog.model_validate(trace_row)
    assert [
        (row['evaluation_name'], row['sample_id']) for row in trace_rows
    ] == [
        ('bench-a', 'shared-sample-1'),
        ('bench-b', 'shared-sample-1'),
    ]
    assert trace_rows[0]['trace']['steps'][1]['message'] == 'user 1'
    assert (
        trace_rows[1]['trace']['steps'][1]['message']
        == 'different benchmark prompt'
    )


def test_multi_benchmark_migration_preserves_evaluation_name_on_traces(
    datastore,
):
    aggregate_path = datastore / AGENTIC
    row_a = _wordle_row()
    row_a['evaluation_name'] = 'bench-a'
    row_a['sample_id'] = 'sample-a'
    row_b = _wordle_row()
    row_b['evaluation_name'] = 'bench-b'
    row_b['sample_id'] = 'sample-b'
    row_b['messages'][1]['content'] = 'bench-b prompt'
    _write_rows(aggregate_path, [row_a, row_b])

    report = migrate_result(aggregate_path, write=True)

    assert report.status == 'migrated', report.error
    assert report.traces == 2
    trace_rows = _rows(_flat_traces_path(datastore, aggregate_path))
    assert [
        (row['evaluation_name'], row['sample_id']) for row in trace_rows
    ] == [
        ('bench-a', 'sample-a'),
        ('bench-b', 'sample-b'),
    ]
    _assert_validates(datastore, AGENTIC)

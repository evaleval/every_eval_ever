"""The trace schema, its generated types, and traces-file validation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft7Validator
from pydantic import ValidationError

from every_eval_ever.schema import get_schema_version, schema_json
from every_eval_ever.trace_types import TraceLog
from every_eval_ever.validate import (
    check_path_structure,
    validate_aggregate,
    validate_file,
    validate_instance_file,
    validate_trace_file,
)

UUID = '550e8400-e29b-41d4-a716-446655440000'
FOLDER = 'data/bench/dev/model'
AGGREGATE_REPO_PATH = f'{FOLDER}/{UUID}.json'
SAMPLES_REPO_PATH = f'flat/objects/{UUID[:2]}/{UUID[2:4]}/{UUID}_items.jsonl'
TRACES_REPO_PATH = f'flat/objects/{UUID[:2]}/{UUID[2:4]}/{UUID}_traces.jsonl'
RFC_EXAMPLE = Path(__file__).parent / 'data/traces/atif_rfc_example.json'
SCHEMA = Draft7Validator(schema_json('trace.schema.json'))


def atif_trajectory() -> dict:
    return {
        'schema_version': 'ATIF-v1.8',
        'agent': {'name': 'test-agent', 'version': '1.0'},
        'steps': [
            {'step_id': 1, 'source': 'user', 'message': 'List the files.'},
            {
                'step_id': 2,
                'source': 'agent',
                'message': '',
                'tool_calls': [
                    {
                        'tool_call_id': 'call-1',
                        'function_name': 'bash',
                        'arguments': {'cmd': 'ls'},
                    }
                ],
                'observation': {
                    'results': [
                        {'source_call_id': 'call-1', 'content': 'a.txt'}
                    ]
                },
                'metrics': {'prompt_tokens': 12, 'completion_tokens': 3},
            },
            {'step_id': 3, 'source': 'agent', 'message': 'One file: a.txt'},
        ],
    }


def trace_row(**overrides) -> dict:
    row = {
        'schema_version': get_schema_version(),
        'run_uuid': UUID,
        'evaluation_id': 'bench/dev_model/123',
        'model_id': 'dev/model',
        'sample_id': 'sample-1',
        'trace': atif_trajectory(),
    }
    row.update(overrides)
    return row


def aggregate(*, samples: bool = False, total_rows: int | None = 1) -> dict:
    data = {
        'schema_version': get_schema_version(),
        'run_uuid': UUID,
        'evaluation_id': 'bench/dev_model/123',
        'retrieved_timestamp': '123',
        'source_metadata': {
            'source_type': 'evaluation_run',
            'source_organization_name': 'Test',
            'evaluator_relationship': 'third_party',
        },
        'eval_library': {'name': 'unknown', 'version': 'unknown'},
        'model_info': {
            'name': 'model',
            'id': 'dev/model',
            'additional_details': {
                'deployment_type': 'unknown',
                'model_availability': 'unknown',
            },
        },
        'evaluation_results': [
            {
                'evaluation_name': 'bench',
                'source_data': {
                    'dataset_name': 'bench',
                    'source_type': 'other',
                },
                'metric_config': {
                    'lower_is_better': False,
                    'score_type': 'binary',
                },
                'score_details': {'score': 1.0},
            }
        ],
        'detailed_traces': {
            'format': 'jsonl',
            'file_path': TRACES_REPO_PATH,
            'trace_format': 'ATIF',
            'hash_algorithm': 'sha256',
            'checksum': '0' * 64,
        },
    }
    if total_rows is not None:
        data['detailed_traces']['total_rows'] = total_rows
    if samples:
        data['detailed_evaluation_results'] = {
            'format': 'jsonl',
            'file_path': SAMPLES_REPO_PATH,
            'item_score_type': 'binary',
            'hash_algorithm': 'sha256',
            'checksum': '0' * 64,
        }
    return data


def sample_row(sample_id: str = 'sample-1', **overrides) -> dict:
    row = {
        'schema_version': get_schema_version(),
        'run_uuid': UUID,
        'evaluation_id': 'bench/dev_model/123',
        'model_id': 'dev/model',
        'evaluation_name': 'bench',
        'sample_id': sample_id,
        'interaction_type': 'single_turn',
        'input': {'raw': 'question', 'reference': ['answer']},
        'output': {'raw': ['answer']},
        'answer_attribution': [],
        'evaluation': {'score': 1.0},
    }
    row.update(overrides)
    return row


def _agg_index_for(repo_files: dict[str, str]) -> dict[str, list[str]]:
    if AGGREGATE_REPO_PATH not in repo_files:
        return {}
    return {UUID: [AGGREGATE_REPO_PATH]}


def _with_matching_checksums(
    data: dict, repo_files: dict[str, str]
) -> dict:
    patched = copy.deepcopy(data)
    for field in ('detailed_evaluation_results', 'detailed_traces'):
        detail = patched.get(field)
        if not isinstance(detail, dict):
            continue
        fp = detail.get('file_path')
        if (
            isinstance(fp, str)
            and fp in repo_files
            and detail.get('checksum') == '0' * 64
        ):
            detail['checksum'] = hashlib.sha256(
                repo_files[fp].encode('utf-8')
            ).hexdigest()
    return patched


def validate_samples(
    tmp_path: Path, rows: list[dict], repo_files: dict[str, str]
):
    return validate_instance_file(
        write(tmp_path, f'{UUID}_items.jsonl', jsonl(rows)),
        repo_path=SAMPLES_REPO_PATH,
        available_files={SAMPLES_REPO_PATH, *repo_files},
        read_repo_file=repo_files.__getitem__,
        aggregates_by_run_uuid=_agg_index_for(repo_files),
        run_semantic_checks=True,
    )


def jsonl(rows: list[dict]) -> str:
    return ''.join(f'{json.dumps(row, ensure_ascii=False)}\n' for row in rows)


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return path


def validate_traces(
    tmp_path: Path,
    rows: list[dict],
    repo_files: dict[str, str],
):
    return validate_trace_file(
        write(tmp_path, f'{UUID}_traces.jsonl', jsonl(rows)),
        repo_path=TRACES_REPO_PATH,
        available_files={TRACES_REPO_PATH, *repo_files},
        read_repo_file=repo_files.__getitem__,
        aggregates_by_run_uuid=_agg_index_for(repo_files),
        run_semantic_checks=True,
    )


def validate_aggregate_with(
    tmp_path: Path, data: dict, repo_files: dict[str, str]
):
    patched = _with_matching_checksums(data, repo_files)
    return validate_aggregate(
        write(tmp_path, f'{UUID}.json', json.dumps(patched)),
        repo_path=AGGREGATE_REPO_PATH,
        available_files={AGGREGATE_REPO_PATH, *repo_files},
        read_repo_file=repo_files.__getitem__,
        run_semantic_checks=True,
    )


def messages(report) -> list[str]:
    return [error['msg'] for error in report.errors]


def test_trace_schema_version_matches_the_aggregate_schema():
    assert schema_json('trace.schema.json')['version'] == get_schema_version()


def test_the_atif_rfc_example_validates_unmodified():
    row = trace_row(trace=json.loads(RFC_EXAMPLE.read_text()))

    assert list(SCHEMA.iter_errors(row)) == []
    parsed = TraceLog.model_validate(row)
    assert parsed.trace.schema_version.value == 'ATIF-v1.5'
    assert len(parsed.trace.steps[1].tool_calls) == 2


def test_null_optional_fields_validate_as_atif_writes_them():
    trace = atif_trajectory()
    trace['steps'].append(
        {
            'step_id': 4,
            'source': 'system',
            'message': 'Context compaction performed',
            'observation': {
                'results': [
                    {
                        'content': 'Summary of the prior conversation.',
                        'subagent_trajectory_ref': [
                            {
                                'trajectory_id': 'compact-1',
                                'trajectory_path': None,
                            }
                        ],
                    }
                ]
            },
            'extra': {
                'context_management': {
                    'type': 'compaction',
                    'boundary': 'replace',
                }
            },
        }
    )
    trace['subagent_trajectories'] = [
        {**atif_trajectory(), 'trajectory_id': 'compact-1'}
    ]
    row = trace_row(trace=trace, rollout_id=None, scores=None)

    assert list(SCHEMA.iter_errors(row)) == []
    TraceLog.model_validate(row)


def _with_step(index: int, **changes) -> dict:
    trace = atif_trajectory()
    trace['steps'][index].update(changes)
    return trace


def _with_message_part(part: dict) -> dict:
    return _with_step(0, message=[part])


# Rules the JSON Schema and the generated types must both enforce.
REJECTED_BY_BOTH = {
    'unknown ATIF version': {
        **atif_trajectory(),
        'schema_version': 'ATIF-v9.0',
    },
    'unknown key in a step': _with_step(0, surprise=1),
    'agent-only field on a user step': _with_step(0, model_name='m'),
    'metrics on a deterministic dispatch': _with_step(1, llm_call_count=0),
    'text part without text': _with_message_part({'type': 'text'}),
    'image part with an audio source': _with_message_part(
        {
            'type': 'image',
            'source': {'media_type': 'audio/wav', 'path': 'a.wav'},
        }
    ),
    'no steps': {**atif_trajectory(), 'steps': []},
    'subagent ref that cannot resolve': _with_step(
        2,
        observation={
            'results': [{'subagent_trajectory_ref': [{'session_id': 's'}]}]
        },
    ),
    'embedded subagent without an id': {
        **atif_trajectory(),
        'subagent_trajectories': [atif_trajectory()],
    },
}


@pytest.mark.parametrize('name', sorted(REJECTED_BY_BOTH))
def test_schema_and_types_reject_the_same_traces(name):
    row = trace_row(trace=REJECTED_BY_BOTH[name])

    assert list(SCHEMA.iter_errors(row)), name
    with pytest.raises(ValidationError):
        TraceLog.model_validate(row)


def _dangling_call() -> dict:
    trace = atif_trajectory()
    trace['steps'][1]['observation']['results'][0]['source_call_id'] = 'x'
    return trace


# Cross-field rules JSON Schema cannot express; the generated types carry them.
REJECTED_BY_TYPES = {
    'step ids that skip': (_with_step(2, step_id=7), 'sequential from 1'),
    'observation for an unknown call': (_dangling_call(), 'source_call_id'),
    'embedded subagent reference that matches no embedded subagent': (
        _with_step(
            2,
            observation={
                'results': [
                    {
                        'content': 'done',
                        'subagent_trajectory_ref': [{'trajectory_id': 'gone'}],
                    }
                ]
            },
        ),
        "trajectory_id 'gone' matches no entry",
    ),
    'reference resolved only by a sibling subagent': (
        {
            **atif_trajectory(),
            'subagent_trajectories': [
                {
                    **_with_step(
                        2,
                        observation={
                            'results': [
                                {
                                    'content': 'done',
                                    'subagent_trajectory_ref': [
                                        {'trajectory_id': 'sibling'}
                                    ],
                                }
                            ]
                        },
                    ),
                    'trajectory_id': 'child',
                },
                {**atif_trajectory(), 'trajectory_id': 'sibling'},
            ],
        },
        "trajectory_id 'sibling' matches no entry",
    ),
    'embedded subagents sharing an id': (
        {
            **atif_trajectory(),
            'subagent_trajectories': [
                {**atif_trajectory(), 'trajectory_id': 'same'},
                {**atif_trajectory(), 'trajectory_id': 'same'},
            ],
        },
        'not unique',
    ),
    'timestamp that is not ISO 8601': (
        _with_step(0, timestamp='yesterday'),
        'ISO 8601',
    ),
}


@pytest.mark.parametrize('name', sorted(REJECTED_BY_TYPES))
def test_types_enforce_atif_cross_field_rules(name):
    trace, expected = REJECTED_BY_TYPES[name]

    with pytest.raises(ValidationError, match=expected):
        TraceLog.model_validate(trace_row(trace=trace))


def test_row_rejects_keys_outside_the_envelope():
    row = trace_row(is_correct=True)

    assert list(SCHEMA.iter_errors(row))
    with pytest.raises(ValidationError):
        TraceLog.model_validate(row)


def test_path_structure_accepts_a_traces_file():
    assert check_path_structure(TRACES_REPO_PATH) == []
    assert check_path_structure(f'{TRACES_REPO_PATH}.zst') == []
    assert check_path_structure(f'{FOLDER}/{UUID}_trajectories.jsonl') != []


def test_validate_file_reads_a_traces_file_as_traces(tmp_path):
    path = write(
        tmp_path,
        f'{UUID}_traces.jsonl',
        jsonl([trace_row(), trace_row(sample_id='sample-2')]),
    )

    report = validate_file(path)

    assert report.valid is True, report.errors
    assert report.file_type == 'trace'
    assert report.line_count == 2


def test_invalid_row_is_reported_with_its_line(tmp_path):
    bad = trace_row(trace=_with_step(2, step_id=7))
    path = write(tmp_path, f'{UUID}_traces.jsonl', jsonl([trace_row(), bad]))

    report = validate_file(path)

    assert report.valid is False
    assert report.errors[0]['loc'].startswith('line 2')


def test_trace_rows_split_only_on_newlines(tmp_path):
    # JSON allows a raw U+2028 inside strings; it must not end a JSONL row.
    row = trace_row()
    row['trace']['steps'][2]['message'] = 'line one line two'
    repo_files = {TRACES_REPO_PATH: jsonl([row])}

    assert (
        validate_file(
            write(tmp_path, f'{UUID}_traces.jsonl', jsonl([row]))
        ).line_count
        == 1
    )
    report = validate_aggregate_with(tmp_path, aggregate(), repo_files)
    assert report.valid is True, report.errors


def test_traces_and_aggregate_validate_together(tmp_path):
    rows = [trace_row(rollout_id='1'), trace_row(rollout_id='2')]
    data = aggregate(samples=True, total_rows=2)
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl([sample_row()]),
        TRACES_REPO_PATH: jsonl(rows),
    }

    traces_report = validate_traces(tmp_path, rows, repo_files)
    aggregate_report = validate_aggregate_with(tmp_path, data, repo_files)

    assert traces_report.valid is True, traces_report.errors
    assert traces_report.warnings == []
    assert aggregate_report.valid is True, aggregate_report.errors


def test_traces_file_requires_its_aggregate(tmp_path):
    report = validate_traces(tmp_path, [trace_row()], {})

    assert report.valid is False
    assert any(
        'requires a referencing aggregate' in m for m in messages(report)
    )


def test_aggregate_must_declare_a_sibling_traces_file(tmp_path):
    data = aggregate()
    del data['detailed_traces']
    rows = [trace_row()]
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRACES_REPO_PATH: jsonl(rows),
    }

    assert any(
        'detailed_traces is required' in m
        for m in messages(validate_aggregate_with(tmp_path, data, repo_files))
    )
    assert any(
        'must declare detailed_traces' in m
        for m in messages(validate_traces(tmp_path, rows, repo_files))
    )


def test_declared_traces_file_must_exist_beside_the_aggregate(tmp_path):
    missing = validate_aggregate_with(tmp_path, aggregate(), {})
    elsewhere = aggregate()
    elsewhere['detailed_traces']['file_path'] = (
        f'data/bench/dev/other/{UUID}_traces.jsonl'
    )
    moved = validate_aggregate_with(tmp_path, elsewhere, {})

    assert any('was not found' in m for m in messages(missing))
    assert any('matching run_uuid' in m for m in messages(moved))


@pytest.mark.parametrize(
    ('change', 'expected'),
    [
        (
            {'run_uuid': '550e8400-e29b-41d4-a716-446655440001'},
            'run_uuid values must match',
        ),
        ({'model_id': 'dev/other'}, 'model_id values must match'),
    ],
)
def test_trace_rows_must_belong_to_the_aggregate(tmp_path, change, expected):
    rows = [trace_row(**change)]
    data = aggregate()
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRACES_REPO_PATH: jsonl(rows),
    }

    for report in (
        validate_traces(tmp_path, rows, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any(expected in m for m in messages(report))


def test_total_rows_must_match_the_traces_file(tmp_path):
    rows = [trace_row()]
    data = aggregate(total_rows=5)
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRACES_REPO_PATH: jsonl(rows),
    }

    report = validate_aggregate_with(tmp_path, data, repo_files)

    assert any('declared 5, found 1' in m for m in messages(report))


def test_every_trace_joins_to_a_samples_row(tmp_path):
    rows = [trace_row(), trace_row(sample_id='never-scored')]
    data = aggregate(samples=True, total_rows=2)
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl([sample_row()]),
        TRACES_REPO_PATH: jsonl(rows),
    }

    for report in (
        validate_traces(tmp_path, rows, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any("'never-scored'" in m for m in messages(report))


def joined_record(
    samples: list[dict], traces: list[dict]
) -> tuple[dict, dict[str, str]]:
    data = aggregate(samples=True, total_rows=len(traces))
    return data, {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl(samples),
        TRACES_REPO_PATH: jsonl(traces),
    }


@pytest.mark.parametrize('interaction_type', ['multi_turn', 'agentic'])
def test_a_multi_call_samples_row_joins_its_trace_by_rollout(
    tmp_path, interaction_type
):
    samples = [
        sample_row(interaction_type=interaction_type, rollout_id=rollout_id)
        for rollout_id in ('1', '2')
    ]
    traces = [trace_row(rollout_id='1'), trace_row(rollout_id='2')]
    data, repo_files = joined_record(samples, traces)

    for report in (
        validate_traces(tmp_path, traces, repo_files),
        validate_samples(tmp_path, samples, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors


@pytest.mark.parametrize('interaction_type', ['multi_turn', 'agentic'])
def test_a_multi_call_rollout_may_have_no_trace(tmp_path, interaction_type):
    # A score is publishable without its transcript: rollout 2's trace is
    # missing, and only the trace that exists has to join.
    samples = [
        sample_row(interaction_type=interaction_type, rollout_id=rollout_id)
        for rollout_id in ('1', '2')
    ]
    traces = [trace_row(rollout_id='1')]
    data, repo_files = joined_record(samples, traces)

    for report in (
        validate_traces(tmp_path, traces, repo_files),
        validate_samples(tmp_path, samples, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors
        assert report.warnings == []


def test_a_trace_of_a_rollout_the_samples_file_lacks_is_rejected(tmp_path):
    samples = [sample_row(interaction_type='agentic', rollout_id='1')]
    traces = [trace_row(rollout_id='1'), trace_row(rollout_id='2')]
    data, repo_files = joined_record(samples, traces)

    report = validate_traces(tmp_path, traces, repo_files)

    assert report.valid is False
    assert any(
        'join no row of the samples file' in m and "rollout_id '2'" in m
        for m in messages(report)
    )


def test_reduced_sample_row_joins_all_trace_rollouts(tmp_path):
    # A sample-level row (rollout_id=None) joins every rollout of its sample.
    reduced = [sample_row(interaction_type='agentic')]
    rollouts = [trace_row(rollout_id='1'), trace_row(rollout_id='2')]
    data, repo_files = joined_record(reduced, rollouts)

    for report in (
        validate_traces(tmp_path, rollouts, repo_files),
        validate_samples(tmp_path, reduced, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors


def test_unlabelled_sample_joins_unlabelled_trace(tmp_path):
    samples = [sample_row(interaction_type='agentic')]
    traces = [trace_row()]
    data, repo_files = joined_record(samples, traces)

    for report in (
        validate_traces(tmp_path, traces, repo_files),
        validate_samples(tmp_path, samples, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors


@pytest.mark.parametrize(
    ('samples', 'traces'),
    [
        # Single named sample vs single unlabelled trace.
        (
            [
                sample_row(
                    sample_id='task-1',
                    interaction_type='agentic',
                    rollout_id='1',
                )
            ],
            [trace_row(sample_id='task-1')],
        ),
        # Multiple named samples vs single unlabelled trace.
        (
            [
                sample_row(
                    sample_id='task-1',
                    interaction_type='agentic',
                    rollout_id='1',
                ),
                sample_row(
                    sample_id='task-1',
                    interaction_type='agentic',
                    rollout_id='2',
                ),
            ],
            [trace_row(sample_id='task-1')],
        ),
        # Single-turn named sample vs unlabelled trace: trace must still fail to join.
        (
            [
                sample_row(
                    sample_id='task-1',
                    interaction_type='single_turn',
                    rollout_id='1',
                )
            ],
            [trace_row(sample_id='task-1')],
        ),
    ],
)
def test_explicit_rollout_sample_cannot_join_null_rollout_trace(
    tmp_path, samples, traces
):
    data, repo_files = joined_record(samples, traces)

    for report in (
        validate_traces(tmp_path, traces, repo_files),
        validate_samples(tmp_path, samples, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        join_errors = [
            m
            for m in messages(report)
            if 'join no row of the samples file' in m
        ]
        assert len(join_errors) == 1
        assert SAMPLES_REPO_PATH in join_errors[0]
        assert AGGREGATE_REPO_PATH not in join_errors[0]


def test_trace_with_explicit_evaluation_name_joins_only_matching_eval(tmp_path):
    samples = [
        sample_row(
            sample_id='task-1',
            evaluation_name='bench_a',
            interaction_type='agentic',
            rollout_id='1',
        )
    ]
    traces = [
        trace_row(
            sample_id='task-1',
            evaluation_name='bench_b',
            rollout_id='1',
        )
    ]
    data, repo_files = joined_record(samples, traces)

    for report in (
        validate_traces(tmp_path, traces, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any(
            'join no row of the samples file' in m and "'bench_b'" in m
            for m in messages(report)
        )


def test_multi_benchmark_colliding_sample_id_requires_evaluation_name_on_traces(
    tmp_path,
):
    samples = [
        sample_row(
            sample_id='task-1',
            evaluation_name='bench_a',
            interaction_type='agentic',
            rollout_id='1',
        ),
        sample_row(
            sample_id='task-1',
            evaluation_name='bench_b',
            interaction_type='agentic',
            rollout_id='1',
        ),
    ]

    # Explicit evaluation_name on each trace disambiguates the collision.
    scoped_traces = [
        trace_row(
            sample_id='task-1', evaluation_name='bench_a', rollout_id='1'
        ),
        trace_row(
            sample_id='task-1', evaluation_name='bench_b', rollout_id='1'
        ),
    ]
    data, repo_files = joined_record(samples, scoped_traces)
    for report in (
        validate_traces(tmp_path, scoped_traces, repo_files),
        validate_samples(tmp_path, samples, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors

    # Omitting evaluation_name on a trace for a colliding sample_id is rejected.
    unscoped_traces = [trace_row(sample_id='task-1', rollout_id='1')]
    data, repo_files = joined_record(samples, unscoped_traces)
    for report in (
        validate_traces(tmp_path, unscoped_traces, repo_files),
        validate_samples(tmp_path, samples, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any(
            'omit evaluation_name' in m and "'task-1'" in m
            for m in messages(report)
        )


def test_multi_benchmark_disjoint_sample_ids_allow_omitted_trace_evaluation_name(
    tmp_path,
):
    samples = [
        sample_row(
            sample_id='a-1',
            evaluation_name='bench_a',
            interaction_type='agentic',
            rollout_id='1',
        ),
        sample_row(
            sample_id='b-1',
            evaluation_name='bench_b',
            interaction_type='agentic',
            rollout_id='1',
        ),
    ]
    traces = [
        trace_row(sample_id='a-1', rollout_id='1'),
        trace_row(sample_id='b-1', rollout_id='1'),
    ]
    data, repo_files = joined_record(samples, traces)

    for report in (
        validate_traces(tmp_path, traces, repo_files),
        validate_samples(tmp_path, samples, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors


@pytest.mark.parametrize('interaction_type', ['multi_turn', 'agentic'])
def test_multi_call_samples_rows_need_no_traces_file(
    tmp_path, interaction_type
):
    samples = [sample_row(interaction_type=interaction_type, rollout_id='1')]
    data = aggregate(samples=True)
    del data['detailed_traces']
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl(samples),
    }

    for report in (
        validate_samples(tmp_path, samples, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors
        assert report.warnings == []


def test_single_turn_samples_rows_need_no_trace(tmp_path):
    samples = [sample_row(), sample_row('sample-2')]
    data = aggregate(samples=True)
    del data['detailed_traces']
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl(samples),
    }

    report = validate_samples(tmp_path, samples, repo_files)

    assert report.valid is True, report.errors


def test_a_samples_row_stored_as_030_needs_no_trace(tmp_path):
    legacy = sample_row(
        schema_version='0.3.0',
        interaction_type='agentic',
        output=None,
        messages=[{'turn_idx': 0, 'role': 'user', 'content': 'go'}],
        evaluation={'score': 1.0, 'is_correct': True},
    )
    legacy.pop('run_uuid', None)
    legacy_samples_path = f'{FOLDER}/{UUID}_samples.jsonl'
    data = aggregate(samples=True)
    data['schema_version'] = '0.3.0'
    data.pop('run_uuid', None)
    del data['detailed_traces']
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': legacy_samples_path,
    }
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        legacy_samples_path: jsonl([legacy]),
    }

    report = validate_instance_file(
        write(tmp_path, f'{UUID}_samples.jsonl', jsonl([legacy])),
        repo_path=legacy_samples_path,
        available_files={legacy_samples_path, *repo_files},
        read_repo_file=repo_files.__getitem__,
        run_semantic_checks=True,
    )

    assert report.valid is True, report.errors


def test_traces_need_no_samples_file(tmp_path):
    rows = [trace_row()]
    data = aggregate()
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRACES_REPO_PATH: jsonl(rows),
    }

    report = validate_traces(tmp_path, rows, repo_files)

    assert report.valid is True, report.errors


def test_rollouts_of_a_sample_need_distinct_rollout_ids(tmp_path):
    rows = [trace_row(rollout_id='1'), trace_row(rollout_id='1')]
    data = aggregate(total_rows=2)
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRACES_REPO_PATH: jsonl(rows),
    }

    for report in (
        validate_traces(tmp_path, rows, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any('rollout_id' in m for m in messages(report))


def test_traces_reject_mixing_null_and_explicit_rollout_ids_for_a_sample(
    tmp_path,
):
    rows = [trace_row(rollout_id=None), trace_row(rollout_id='1')]
    data = aggregate(total_rows=2)
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRACES_REPO_PATH: jsonl(rows),
    }

    for report in (
        validate_traces(tmp_path, rows, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any(
            'mix null and non-null rollout_id' in m for m in messages(report)
        )


@pytest.mark.parametrize(
    'rows',
    [
        [
            trace_row(evaluation_name=None, rollout_id='1'),
            trace_row(evaluation_name='bench_a', rollout_id='1'),
        ],
        [
            trace_row(evaluation_name=None, rollout_id=None),
            trace_row(evaluation_name='bench_a', rollout_id='1'),
        ],
    ],
)
def test_traces_reject_mixing_omitted_and_explicit_evaluation_names_for_a_sample(
    tmp_path, rows
):
    data = aggregate(total_rows=len(rows))
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRACES_REPO_PATH: jsonl(rows),
    }

    for report in (
        validate_traces(tmp_path, rows, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any(
            'mix omitted and explicit evaluation_name' in m
            for m in messages(report)
        )


def test_traces_allow_same_sample_and_rollout_under_distinct_evaluation_names(
    tmp_path,
):
    rows = [
        trace_row(
            evaluation_name='bench_a', sample_id='task-1', rollout_id='1'
        ),
        trace_row(
            evaluation_name='bench_b', sample_id='task-1', rollout_id='1'
        ),
    ]
    data = aggregate(total_rows=2)
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRACES_REPO_PATH: jsonl(rows),
    }

    for report in (
        validate_traces(tmp_path, rows, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors


def test_file_path_media_reference_warns_and_a_url_does_not(tmp_path):
    def row_with_image(path: str) -> dict:
        row = trace_row()
        row['trace']['steps'][0]['message'] = [
            {'type': 'text', 'text': 'What is this?'},
            {
                'type': 'image',
                'source': {'media_type': 'image/png', 'path': path},
            },
        ]
        return row

    data = aggregate()
    reports = {}
    for path in ('images/step_1.png', 'https://example.org/step_1.png'):
        rows = [row_with_image(path)]
        repo_files = {
            AGGREGATE_REPO_PATH: json.dumps(data),
            TRACES_REPO_PATH: jsonl(rows),
        }
        reports[path] = validate_traces(tmp_path, rows, repo_files)

    local = reports['images/step_1.png']
    assert local.valid is True, local.errors
    assert len(local.warnings) == 1
    assert 'images/step_1.png' in local.warnings[0]['msg']
    assert reports['https://example.org/step_1.png'].warnings == []


def test_inline_data_images_are_not_file_paths(tmp_path):
    row = trace_row()
    row['trace']['steps'][0]['message'] = [
        {
            'type': 'image',
            'source': {
                'media_type': 'image/png',
                'path': 'data:image/png;base64,iVBORw0KGgo=',
            },
        }
    ]
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(aggregate()),
        TRACES_REPO_PATH: jsonl([row]),
    }

    report = validate_traces(tmp_path, [row], repo_files)

    assert report.valid is True, report.errors
    assert report.warnings == []


def summarized_rollout() -> dict:
    """A Harbor Terminus-2 style rollout: context summarization wrote two more
    trajectory files beside the main one, and the main one names them."""
    trace = atif_trajectory()
    trace['steps'].append(
        {
            'step_id': 4,
            'source': 'system',
            'message': 'Context summarization',
            'observation': {
                'results': [
                    {
                        'content': 'Summary handed to the next context.',
                        'subagent_trajectory_ref': [
                            {'trajectory_path': name}
                            for name in (
                                'trajectory.summarization-1-summary.json',
                                'trajectory.summarization-1-answers.json',
                            )
                        ],
                    }
                ]
            },
        }
    )
    trace['continued_trajectory_ref'] = 'trajectory.cont-1.json'
    return trace_row(
        trace=trace,
        linked_traces={
            'trajectory.summarization-1-summary.json': atif_trajectory(),
            'trajectory.summarization-1-answers.json': atif_trajectory(),
            'trajectory.cont-1.json': atif_trajectory(),
        },
    )


def test_trajectory_files_carried_in_linked_traces_resolve(tmp_path):
    row = summarized_rollout()
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(aggregate()),
        TRACES_REPO_PATH: jsonl([row]),
    }

    assert list(SCHEMA.iter_errors(row)) == []
    report = validate_traces(tmp_path, [row], repo_files)
    assert report.valid is True, report.errors
    assert report.warnings == []

    # Leave one file out and its reference is unresolved again.
    del row['linked_traces']['trajectory.summarization-1-answers.json']
    report = validate_traces(tmp_path, [row], repo_files)
    assert report.valid is True, report.errors
    assert len(report.warnings) == 1
    assert 'summarization-1-answers' in report.warnings[0]['msg']


def test_linked_traces_hold_valid_atif_only():
    row = summarized_rollout()
    row['linked_traces']['trajectory.cont-1.json'] = {'steps': []}

    assert list(SCHEMA.iter_errors(row))
    with pytest.raises(ValidationError):
        TraceLog.model_validate(row)


def test_rollout_scores_are_optional_and_typed():
    row = trace_row(
        rollout_id='2',
        scores=[{'evaluation_result_id': 'scorer:accuracy', 'score': 0.0}],
    )
    assert list(SCHEMA.iter_errors(row)) == []
    assert TraceLog.model_validate(row).scores[0].score == 0.0

    bad = copy.deepcopy(row)
    bad['scores'][0]['score'] = 'pass'
    assert list(SCHEMA.iter_errors(bad))
    with pytest.raises(ValidationError):
        TraceLog.model_validate(bad)


def test_trace_score_result_ids_must_match_aggregate_results(tmp_path):
    data = aggregate()
    data['evaluation_results'][0]['evaluation_result_id'] = 'bench.accuracy'

    good_row = trace_row(
        scores=[{'evaluation_result_id': 'bench.accuracy', 'score': 1.0}]
    )
    good_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRACES_REPO_PATH: jsonl([good_row]),
    }
    assert validate_traces(tmp_path, [good_row], good_files).valid is True
    assert validate_aggregate_with(tmp_path, data, good_files).valid is True

    bad_row = trace_row(
        scores=[{'evaluation_result_id': 'nonexistent.metric', 'score': 1.0}]
    )
    bad_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRACES_REPO_PATH: jsonl([bad_row]),
    }
    trace_report = validate_traces(tmp_path, [bad_row], bad_files)
    assert trace_report.valid is False
    assert any(
        'nonexistent.metric' in message for message in messages(trace_report)
    )

    agg_report = validate_aggregate_with(tmp_path, data, bad_files)
    assert agg_report.valid is False
    assert any(
        'nonexistent.metric' in message for message in messages(agg_report)
    )


def test_answer_attribution_step_id_must_exist_in_joined_trace(tmp_path):
    data = aggregate(samples=True)
    trace = trace_row(rollout_id='1')

    def sample_citing(step_id: int) -> dict:
        row = sample_row(
            sample_id='sample-1',
            rollout_id='1',
            interaction_type='agentic',
            output=None,
        )
        row['answer_attribution'] = [
            {
                'step_id': step_id,
                'source': 'trace.steps',
                'extracted_value': 'a.txt',
                'extraction_method': 'match',
                'is_terminal': True,
            }
        ]
        return row

    good_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl([sample_citing(3)]),
        TRACES_REPO_PATH: jsonl([trace]),
    }
    assert validate_traces(tmp_path, [trace], good_files).valid is True
    assert validate_aggregate_with(tmp_path, data, good_files).valid is True

    bad_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl([sample_citing(99)]),
        TRACES_REPO_PATH: jsonl([trace]),
    }
    trace_report = validate_traces(tmp_path, [trace], bad_files)
    assert trace_report.valid is False
    assert any('step_id 99' in message for message in messages(trace_report))

    agg_report = validate_aggregate_with(tmp_path, data, bad_files)
    assert agg_report.valid is False
    assert any('step_id 99' in message for message in messages(agg_report))

    sample_report = validate_samples(tmp_path, [sample_citing(99)], bad_files)
    assert sample_report.valid is False
    assert any('step_id 99' in message for message in messages(sample_report))


def test_single_turn_step_id_without_traces_file_is_rejected(tmp_path):
    row = sample_row(interaction_type='single_turn')
    row['answer_attribution'] = [
        {
            'step_id': 1,
            'source': 'trace.steps[1].message',
            'extracted_value': 'answer',
            'extraction_method': 'match',
            'is_terminal': True,
        }
    ]
    data = aggregate(samples=True)
    del data['detailed_traces']
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl([row]),
    }

    for report in (
        validate_samples(tmp_path, [row], repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any(
            'answer_attribution.step_id' in m
            and 'declares no detailed_traces' in m
            for m in messages(report)
        )


def test_single_turn_null_step_id_without_traces_file_passes(tmp_path):
    row = sample_row(interaction_type='single_turn')
    row['answer_attribution'] = [
        {
            'step_id': None,
            'source': 'output.raw',
            'extracted_value': 'answer',
            'extraction_method': 'match',
            'is_terminal': True,
        }
    ]
    data = aggregate(samples=True)
    del data['detailed_traces']
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl([row]),
    }

    for report in (
        validate_samples(tmp_path, [row], repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors


def test_null_rollout_step_id_citation_requires_unique_trace_rollout(tmp_path):
    def reduced_sample_citing(step_id: int) -> dict:
        row = sample_row(
            sample_id='sample-1',
            rollout_id=None,
            interaction_type='agentic',
            output=None,
        )
        row['answer_attribution'] = [
            {
                'step_id': step_id,
                'source': f'trace.steps[{step_id}].message',
                'extracted_value': 'a.txt',
                'extraction_method': 'match',
                'is_terminal': True,
            }
        ]
        return row

    # With 1 trace rollout, rollout_id=None resolves unambiguously.
    single_trace = [trace_row(rollout_id='1')]
    data, repo_files = joined_record([reduced_sample_citing(3)], single_trace)
    for report in (
        validate_traces(tmp_path, single_trace, repo_files),
        validate_samples(tmp_path, [reduced_sample_citing(3)], repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors

    # With 2 trace rollouts, rollout_id=None is ambiguous even if step_id is in bounds.
    two_traces = [trace_row(rollout_id='1'), trace_row(rollout_id='2')]
    data, repo_files = joined_record([reduced_sample_citing(2)], two_traces)
    for report in (
        validate_traces(tmp_path, two_traces, repo_files),
        validate_samples(tmp_path, [reduced_sample_citing(2)], repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any(
            'ambiguous' in m and '2 trace rollouts' in m
            for m in messages(report)
        )


def test_step_id_citation_respects_evaluation_name_scoping(tmp_path):
    short_trace = atif_trajectory()
    short_trace['steps'] = short_trace['steps'][:1]  # 1 step
    long_trace = atif_trajectory()  # 3 steps

    traces = [
        trace_row(
            evaluation_name='bench_a',
            sample_id='task-1',
            rollout_id='1',
            trace=short_trace,
        ),
        trace_row(
            evaluation_name='bench_b',
            sample_id='task-1',
            rollout_id='1',
            trace=long_trace,
        ),
    ]

    def sample_citing(eval_name: str, step_id: int) -> dict:
        row = sample_row(
            evaluation_name=eval_name,
            sample_id='task-1',
            rollout_id='1',
            interaction_type='agentic',
            output=None,
        )
        row['answer_attribution'] = [
            {
                'step_id': step_id,
                'source': f'trace.steps[{step_id}].message',
                'extracted_value': 'a.txt',
                'extraction_method': 'match',
                'is_terminal': True,
            }
        ]
        return row

    good_samples = [sample_citing('bench_a', 1), sample_citing('bench_b', 3)]
    data, repo_files = joined_record(good_samples, traces)
    for report in (
        validate_traces(tmp_path, traces, repo_files),
        validate_samples(tmp_path, good_samples, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is True, report.errors

    # bench_a citing step_id 3 must fail against its 1-step trace, not pass via bench_b.
    bad_samples = [sample_citing('bench_a', 3), sample_citing('bench_b', 3)]
    data, repo_files = joined_record(bad_samples, traces)
    for report in (
        validate_traces(tmp_path, traces, repo_files),
        validate_samples(tmp_path, bad_samples, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any(
            'step_id 3' in m and "'bench_a'" in m and '1 step(s)' in m
            for m in messages(report)
        )

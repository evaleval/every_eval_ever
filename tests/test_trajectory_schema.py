"""The trajectory schema, its generated types, and trajectories-file validation."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft7Validator
from pydantic import ValidationError

from every_eval_ever.schema import get_schema_version, schema_json
from every_eval_ever.trajectory_types import TrajectoryLog
from every_eval_ever.validate import (
    check_path_structure,
    validate_aggregate,
    validate_file,
    validate_trajectory_file,
)

UUID = '550e8400-e29b-41d4-a716-446655440000'
FOLDER = 'data/bench/dev/model'
AGGREGATE_REPO_PATH = f'{FOLDER}/{UUID}.json'
SAMPLES_REPO_PATH = f'{FOLDER}/{UUID}_samples.jsonl'
TRAJECTORIES_REPO_PATH = f'{FOLDER}/{UUID}_trajectories.jsonl'
RFC_EXAMPLE = Path(__file__).parent / 'data/trajectories/atif_rfc_example.json'
SCHEMA = Draft7Validator(schema_json('trajectory.schema.json'))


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


def trajectory_row(**overrides) -> dict:
    row = {
        'schema_version': get_schema_version(),
        'evaluation_id': 'bench/dev_model/123',
        'model_id': 'dev/model',
        'sample_id': 'sample-1',
        'trajectory': atif_trajectory(),
    }
    row.update(overrides)
    return row


def aggregate(*, samples: bool = False, total_rows: int | None = 1) -> dict:
    data = {
        'schema_version': get_schema_version(),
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
                'source_data': {'dataset_name': 'bench', 'source_type': 'other'},
                'metric_config': {'lower_is_better': False, 'score_type': 'binary'},
                'score_details': {'score': 1.0},
            }
        ],
        'detailed_trajectories': {
            'format': 'jsonl',
            'file_path': TRAJECTORIES_REPO_PATH,
            'trajectory_format': 'ATIF',
        },
    }
    if total_rows is not None:
        data['detailed_trajectories']['total_rows'] = total_rows
    if samples:
        data['detailed_evaluation_results'] = {
            'format': 'jsonl',
            'file_path': SAMPLES_REPO_PATH,
            'item_score_type': 'binary',
        }
    return data


def sample_row(sample_id: str = 'sample-1') -> dict:
    return {
        'schema_version': get_schema_version(),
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


def jsonl(rows: list[dict]) -> str:
    return ''.join(
        f'{json.dumps(row, ensure_ascii=False)}\n' for row in rows
    )


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return path


def validate_trajectories(
    tmp_path: Path,
    rows: list[dict],
    repo_files: dict[str, str],
):
    return validate_trajectory_file(
        write(tmp_path, f'{UUID}_trajectories.jsonl', jsonl(rows)),
        repo_path=TRAJECTORIES_REPO_PATH,
        available_files={TRAJECTORIES_REPO_PATH, *repo_files},
        read_repo_file=repo_files.__getitem__,
        run_semantic_checks=True,
    )


def validate_aggregate_with(
    tmp_path: Path, data: dict, repo_files: dict[str, str]
):
    return validate_aggregate(
        write(tmp_path, f'{UUID}.json', json.dumps(data)),
        repo_path=AGGREGATE_REPO_PATH,
        available_files={AGGREGATE_REPO_PATH, *repo_files},
        read_repo_file=repo_files.__getitem__,
        run_semantic_checks=True,
    )


def messages(report) -> list[str]:
    return [error['msg'] for error in report.errors]


def test_trajectory_schema_version_matches_the_aggregate_schema():
    assert schema_json('trajectory.schema.json')['version'] == get_schema_version()


def test_the_atif_rfc_example_validates_unmodified():
    row = trajectory_row(trajectory=json.loads(RFC_EXAMPLE.read_text()))

    assert list(SCHEMA.iter_errors(row)) == []
    parsed = TrajectoryLog.model_validate(row)
    assert parsed.trajectory.schema_version.value == 'ATIF-v1.5'
    assert len(parsed.trajectory.steps[1].tool_calls) == 2


def test_null_optional_fields_validate_as_atif_writes_them():
    trajectory = atif_trajectory()
    trajectory['steps'].append(
        {
            'step_id': 4,
            'source': 'system',
            'message': 'Context compaction performed',
            'observation': {
                'results': [
                    {
                        'content': 'Summary of the prior conversation.',
                        'subagent_trajectory_ref': [
                            {'trajectory_id': 'compact-1', 'trajectory_path': None}
                        ],
                    }
                ]
            },
            'extra': {
                'context_management': {'type': 'compaction', 'boundary': 'replace'}
            },
        }
    )
    trajectory['subagent_trajectories'] = [
        {**atif_trajectory(), 'trajectory_id': 'compact-1'}
    ]
    row = trajectory_row(trajectory=trajectory, rollout_id=None, scores=None)

    assert list(SCHEMA.iter_errors(row)) == []
    TrajectoryLog.model_validate(row)


def _with_step(index: int, **changes) -> dict:
    trajectory = atif_trajectory()
    trajectory['steps'][index].update(changes)
    return trajectory


def _with_message_part(part: dict) -> dict:
    return _with_step(0, message=[part])


# Rules the JSON Schema and the generated types must both enforce.
REJECTED_BY_BOTH = {
    'unknown ATIF version': {**atif_trajectory(), 'schema_version': 'ATIF-v9.0'},
    'unknown key in a step': _with_step(0, surprise=1),
    'agent-only field on a user step': _with_step(0, model_name='m'),
    'metrics on a deterministic dispatch': _with_step(1, llm_call_count=0),
    'text part without text': _with_message_part({'type': 'text'}),
    'image part with an audio source': _with_message_part(
        {'type': 'image', 'source': {'media_type': 'audio/wav', 'path': 'a.wav'}}
    ),
    'no steps': {**atif_trajectory(), 'steps': []},
    'subagent ref that cannot resolve': _with_step(
        2,
        observation={
            'results': [{'subagent_trajectory_ref': [{'session_id': 's'}]}]
        },
    ),
}


@pytest.mark.parametrize('name', sorted(REJECTED_BY_BOTH))
def test_schema_and_types_reject_the_same_trajectories(name):
    row = trajectory_row(trajectory=REJECTED_BY_BOTH[name])

    assert list(SCHEMA.iter_errors(row)), name
    with pytest.raises(ValidationError):
        TrajectoryLog.model_validate(row)


def _dangling_call() -> dict:
    trajectory = atif_trajectory()
    trajectory['steps'][1]['observation']['results'][0]['source_call_id'] = 'x'
    return trajectory


# Cross-field rules JSON Schema cannot express; the generated types carry them.
REJECTED_BY_TYPES = {
    'step ids that skip': (_with_step(2, step_id=7), 'sequential from 1'),
    'observation for an unknown call': (_dangling_call(), 'source_call_id'),
    'embedded subagent without an id': (
        {**atif_trajectory(), 'subagent_trajectories': [atif_trajectory()]},
        'trajectory_id is required',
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
    trajectory, expected = REJECTED_BY_TYPES[name]

    with pytest.raises(ValidationError, match=expected):
        TrajectoryLog.model_validate(trajectory_row(trajectory=trajectory))


def test_row_rejects_keys_outside_the_envelope():
    row = trajectory_row(is_correct=True)

    assert list(SCHEMA.iter_errors(row))
    with pytest.raises(ValidationError):
        TrajectoryLog.model_validate(row)


def test_path_structure_accepts_a_trajectories_file():
    assert check_path_structure(TRAJECTORIES_REPO_PATH) == []
    assert check_path_structure(f'{TRAJECTORIES_REPO_PATH}.zst') == []
    assert check_path_structure(f'{FOLDER}/{UUID}_traces.jsonl') != []


def test_validate_file_reads_a_trajectories_file_as_trajectories(tmp_path):
    path = write(
        tmp_path,
        f'{UUID}_trajectories.jsonl',
        jsonl([trajectory_row(), trajectory_row(sample_id='sample-2')]),
    )

    report = validate_file(path)

    assert report.valid is True, report.errors
    assert report.file_type == 'trajectory'
    assert report.line_count == 2


def test_invalid_row_is_reported_with_its_line(tmp_path):
    bad = trajectory_row(trajectory=_with_step(2, step_id=7))
    path = write(
        tmp_path, f'{UUID}_trajectories.jsonl', jsonl([trajectory_row(), bad])
    )

    report = validate_file(path)

    assert report.valid is False
    assert report.errors[0]['loc'].startswith('line 2')


def test_trajectory_rows_split_only_on_newlines(tmp_path):
    # JSON allows a raw U+2028 inside strings; it must not end a JSONL row.
    row = trajectory_row()
    row['trajectory']['steps'][2]['message'] = 'line one line two'
    repo_files = {TRAJECTORIES_REPO_PATH: jsonl([row])}

    assert validate_file(
        write(tmp_path, f'{UUID}_trajectories.jsonl', jsonl([row]))
    ).line_count == 1
    report = validate_aggregate_with(tmp_path, aggregate(), repo_files)
    assert report.valid is True, report.errors


def test_trajectories_and_aggregate_validate_together(tmp_path):
    rows = [trajectory_row(rollout_id='1'), trajectory_row(rollout_id='2')]
    data = aggregate(samples=True, total_rows=2)
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl([sample_row()]),
        TRAJECTORIES_REPO_PATH: jsonl(rows),
    }

    trajectories_report = validate_trajectories(tmp_path, rows, repo_files)
    aggregate_report = validate_aggregate_with(tmp_path, data, repo_files)

    assert trajectories_report.valid is True, trajectories_report.errors
    assert trajectories_report.warnings == []
    assert aggregate_report.valid is True, aggregate_report.errors


def test_trajectories_file_requires_its_aggregate(tmp_path):
    report = validate_trajectories(tmp_path, [trajectory_row()], {})

    assert report.valid is False
    assert any('requires sibling aggregate' in m for m in messages(report))


def test_aggregate_must_declare_a_sibling_trajectories_file(tmp_path):
    data = aggregate()
    del data['detailed_trajectories']
    rows = [trajectory_row()]
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRAJECTORIES_REPO_PATH: jsonl(rows),
    }

    assert any(
        'detailed_trajectories is required' in m
        for m in messages(validate_aggregate_with(tmp_path, data, repo_files))
    )
    assert any(
        'must declare detailed_trajectories' in m
        for m in messages(validate_trajectories(tmp_path, rows, repo_files))
    )


def test_declared_trajectories_file_must_exist_beside_the_aggregate(tmp_path):
    missing = validate_aggregate_with(tmp_path, aggregate(), {})
    elsewhere = aggregate()
    elsewhere['detailed_trajectories']['file_path'] = (
        f'data/bench/dev/other/{UUID}_trajectories.jsonl'
    )
    moved = validate_aggregate_with(tmp_path, elsewhere, {})

    assert any('was not found' in m for m in messages(missing))
    assert any('share one UUID and folder' in m for m in messages(moved))


@pytest.mark.parametrize(
    ('change', 'expected'),
    [
        ({'evaluation_id': 'other/run/1'}, 'evaluation_id values must match'),
        ({'model_id': 'dev/other'}, 'model_id values must match'),
    ],
)
def test_trajectory_rows_must_belong_to_the_aggregate(tmp_path, change, expected):
    rows = [trajectory_row(**change)]
    data = aggregate()
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRAJECTORIES_REPO_PATH: jsonl(rows),
    }

    for report in (
        validate_trajectories(tmp_path, rows, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any(expected in m for m in messages(report))


def test_total_rows_must_match_the_trajectories_file(tmp_path):
    rows = [trajectory_row()]
    data = aggregate(total_rows=5)
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRAJECTORIES_REPO_PATH: jsonl(rows),
    }

    report = validate_aggregate_with(tmp_path, data, repo_files)

    assert any('declared 5, found 1' in m for m in messages(report))


def test_every_trajectory_joins_to_a_samples_row(tmp_path):
    rows = [trajectory_row(), trajectory_row(sample_id='never-scored')]
    data = aggregate(samples=True, total_rows=2)
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        SAMPLES_REPO_PATH: jsonl([sample_row()]),
        TRAJECTORIES_REPO_PATH: jsonl(rows),
    }

    for report in (
        validate_trajectories(tmp_path, rows, repo_files),
        validate_aggregate_with(tmp_path, data, repo_files),
    ):
        assert report.valid is False
        assert any("'never-scored'" in m for m in messages(report))


def test_trajectories_need_no_samples_file(tmp_path):
    rows = [trajectory_row()]
    data = aggregate()
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRAJECTORIES_REPO_PATH: jsonl(rows),
    }

    report = validate_trajectories(tmp_path, rows, repo_files)

    assert report.valid is True, report.errors


def test_rollouts_of_a_sample_need_distinct_rollout_ids(tmp_path):
    rows = [trajectory_row(rollout_id='1'), trajectory_row(rollout_id='1')]
    data = aggregate(total_rows=2)
    repo_files = {
        AGGREGATE_REPO_PATH: json.dumps(data),
        TRAJECTORIES_REPO_PATH: jsonl(rows),
    }

    report = validate_trajectories(tmp_path, rows, repo_files)

    assert report.valid is False
    assert any('rollout_id' in m for m in messages(report))


def test_file_path_media_reference_warns_and_a_url_does_not(tmp_path):
    def row_with_image(path: str) -> dict:
        row = trajectory_row()
        row['trajectory']['steps'][0]['message'] = [
            {'type': 'text', 'text': 'What is this?'},
            {'type': 'image', 'source': {'media_type': 'image/png', 'path': path}},
        ]
        return row

    data = aggregate()
    reports = {}
    for path in ('images/step_1.png', 'https://example.org/step_1.png'):
        rows = [row_with_image(path)]
        repo_files = {
            AGGREGATE_REPO_PATH: json.dumps(data),
            TRAJECTORIES_REPO_PATH: jsonl(rows),
        }
        reports[path] = validate_trajectories(tmp_path, rows, repo_files)

    local = reports['images/step_1.png']
    assert local.valid is True, local.errors
    assert len(local.warnings) == 1
    assert 'images/step_1.png' in local.warnings[0]['msg']
    assert reports['https://example.org/step_1.png'].warnings == []


def test_rollout_scores_are_optional_and_typed():
    row = trajectory_row(
        rollout_id='2',
        scores=[{'evaluation_result_id': 'scorer:accuracy', 'score': 0.0}],
    )
    assert list(SCHEMA.iter_errors(row)) == []
    assert TrajectoryLog.model_validate(row).scores[0].score == 0.0

    bad = copy.deepcopy(row)
    bad['scores'][0]['score'] = 'pass'
    assert list(SCHEMA.iter_errors(bad))
    with pytest.raises(ValidationError):
        TrajectoryLog.model_validate(bad)

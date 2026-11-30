"""Building, staging and publishing a trajectories file."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from every_eval_ever.converters.common.publication import (
    publish_evaluation_logs,
)
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.details import (
    agentic_eval_details,
    llm_scoring_details,
    merge_details,
)
from every_eval_ever.helpers.trajectories import (
    stage_trajectories,
    trajectory_from_messages,
    write_trajectories,
)
from every_eval_ever.instance_level_types import Message, ToolCall
from every_eval_ever.schema import get_schema_version
from every_eval_ever.trajectory_types import AtifTrajectory
from every_eval_ever.validate import validate_file

UUID = '5cd3f6ca-2fd0-4f88-8f19-9d53089641df'
COLLECTION = 'bench'
MODEL_ID = 'dev/model'


def aggregate() -> EvaluationLog:
    return EvaluationLog.model_validate(
        {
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
                'id': MODEL_ID,
                'developer': 'dev',
                'additional_details': {
                    'deployment_type': 'unknown',
                    'model_availability': 'unknown',
                },
            },
            'evaluation_results': [
                {
                    'evaluation_name': COLLECTION,
                    'source_data': {
                        'dataset_name': COLLECTION,
                        'source_type': 'other',
                    },
                    'metric_config': {
                        'lower_is_better': False,
                        'score_type': 'binary',
                    },
                    'score_details': {'score': 1.0},
                }
            ],
        }
    )


def transcript() -> list[Message]:
    return [
        Message(turn_idx=0, role='system', content='You are an agent.'),
        Message(turn_idx=1, role='user', content='List the files.'),
        Message(
            turn_idx=2,
            role='assistant',
            content=None,
            reasoning_trace='I should look.',
            tool_calls=[ToolCall(id='c1', name='bash', arguments={'cmd': 'ls'})],
        ),
        Message(turn_idx=3, role='tool', content='a.txt', tool_call_id=['c1']),
        Message(turn_idx=4, role='assistant', content='One file.'),
    ]


def row(sample_id: str = 'sample-1') -> dict:
    return {
        'schema_version': get_schema_version(),
        'evaluation_id': 'bench/dev_model/123',
        'model_id': MODEL_ID,
        'sample_id': sample_id,
        'trajectory': trajectory_from_messages(
            transcript(), agent_name='agent', agent_version='1.0'
        ),
    }


def test_instance_messages_become_an_atif_trajectory():
    trajectory = trajectory_from_messages(
        transcript(),
        agent_name='agent',
        agent_version='1.0',
        model_name='model',
        notes='Tool outputs are truncated.',
    )

    AtifTrajectory.model_validate(trajectory)
    steps = trajectory['steps']
    assert [step['source'] for step in steps] == [
        'system',
        'user',
        'agent',
        'agent',
    ]
    assert steps[2] == {
        'step_id': 3,
        'source': 'agent',
        'message': '',
        'reasoning_content': 'I should look.',
        'tool_calls': [
            {
                'tool_call_id': 'c1',
                'function_name': 'bash',
                'arguments': {'cmd': 'ls'},
            }
        ],
        'observation': {
            'results': [{'content': 'a.txt', 'source_call_id': 'c1'}]
        },
    }
    assert trajectory['agent'] == {
        'name': 'agent',
        'version': '1.0',
        'model_name': 'model',
    }
    assert trajectory['notes'] == 'Tool outputs are truncated.'


def test_the_dict_form_of_messages_and_unknown_roles_are_accepted():
    trajectory = trajectory_from_messages(
        [
            {'role': 'developer', 'content': 'Be brief.'},
            {'role': 'user', 'content': 'hi'},
            {'role': 'tool', 'content': 'stray', 'tool_call_id': ['zz']},
        ],
        agent_name='agent',
        agent_version='1.0',
    )

    AtifTrajectory.model_validate(trajectory)
    assert trajectory['steps'][0] == {
        'step_id': 1,
        'source': 'system',
        'message': 'Be brief.',
        'extra': {'role': 'developer'},
    }
    assert trajectory['steps'][2]['observation']['results'] == [
        {'content': 'stray', 'extra': {'tool_call_id': ['zz']}}
    ]


def test_writing_rejects_a_row_the_schema_would_reject(tmp_path: Path):
    bad = row()
    bad['trajectory']['steps'][1]['step_id'] = 9

    with pytest.raises(ValueError, match='sequential from 1'):
        write_trajectories([bad], tmp_path / f'{UUID}_trajectories.jsonl')


def test_staging_with_no_rows_leaves_no_file(tmp_path: Path):
    declared = stage_trajectories(
        [],
        staged_output_dir=tmp_path,
        collection=COLLECTION,
        model_id=MODEL_ID,
        developer='dev',
        file_uuid=UUID,
    )

    assert declared is None
    assert not list(tmp_path.rglob('*_trajectories.jsonl'))


@pytest.mark.parametrize('compression', ['none', 'gz'])
def test_staged_trajectories_publish_with_their_aggregate(
    tmp_path: Path, compression: str
):
    log = aggregate()
    staging = tmp_path / 'staging'
    log.detailed_trajectories = stage_trajectories(
        [row('sample-1'), row('sample-2')],
        staged_output_dir=staging,
        collection=COLLECTION,
        model_id=MODEL_ID,
        developer='dev',
        file_uuid=UUID,
    )

    [aggregate_path] = publish_evaluation_logs(
        [log],
        tmp_path / 'data',
        [UUID],
        staged_output_dir=staging,
        trajectories_compression=compression,
    )

    suffix = '' if compression == 'none' else f'.{compression}'
    trajectories_path = aggregate_path.with_name(
        f'{UUID}_trajectories.jsonl{suffix}'
    )
    declared = json.loads(aggregate_path.read_text())['detailed_trajectories']
    assert declared['file_path'] == (
        f'data/{COLLECTION}/dev/model/{trajectories_path.name}'
    )
    assert declared['total_rows'] == 2
    assert (
        declared['checksum']
        == hashlib.sha256(trajectories_path.read_bytes()).hexdigest()
    )
    opener = gzip.open if compression == 'gz' else open
    with opener(trajectories_path, 'rt', encoding='utf-8') as handle:
        assert len([line for line in handle if line.strip()]) == 2
    for path in (aggregate_path, trajectories_path):
        report = validate_file(path)
        assert report.valid, report.errors


def test_publication_refuses_trajectories_that_were_not_staged(tmp_path: Path):
    log = aggregate()
    staging = tmp_path / 'staging'
    log.detailed_trajectories = stage_trajectories(
        [row()],
        staged_output_dir=staging,
        collection=COLLECTION,
        model_id=MODEL_ID,
        developer='dev',
        file_uuid=UUID,
    )
    next(staging.rglob('*_trajectories.jsonl')).unlink()

    with pytest.raises(FileNotFoundError, match='trajectory artifact'):
        publish_evaluation_logs(
            [log], tmp_path / 'data', [UUID], staged_output_dir=staging
        )
    assert not (tmp_path / 'data').exists()


def test_judge_and_agentic_configuration_encode_to_string_details():
    judge = llm_scoring_details(
        [{'model_info': {'name': 'judge', 'id': 'org/judge'}, 'weight': None}],
        'Grade the answer.',
        aggregation_method='average',
    )
    agentic = agentic_eval_details(
        available_tools=[{'name': 'bash', 'description': None}],
        eval_limits={'message_limit': 30, 'token_limit': None},
        eval_plan={},
    )

    assert json.loads(judge['llm_scoring']) == {
        'judges': [{'model_info': {'name': 'judge', 'id': 'org/judge'}}],
        'input_prompt': 'Grade the answer.',
        'aggregation_method': 'average',
    }
    # Unset members and empty objects leave no trace.
    assert {key: json.loads(value) for key, value in agentic.items()} == {
        'agentic_eval_config': {'available_tools': [{'name': 'bash'}]},
        'eval_limits': {'message_limit': 30},
    }
    assert merge_details(None, {}) is None
    assert merge_details({'a': '1'}, judge) == {'a': '1', **judge}
    with pytest.raises(ValueError, match='at least one judge'):
        llm_scoring_details([], 'prompt')

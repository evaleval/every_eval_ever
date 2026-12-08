"""How Harbor jobs and trials become an aggregate, a samples file and a traces file."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from every_eval_ever import cli
from every_eval_ever.converters.harbor.adapter import (
    HarborConversionOptions,
    convert_directory,
    find_trial_dirs,
    harbor_mean,
    harbor_pass_at_k,
    load_trial,
)
from every_eval_ever.converters.harbor.error_policy import reward_is_valid
from every_eval_ever.helpers.io import SourceRecordsError
from tests.converter_cases import gate_complaints

DATA = Path(__file__).parent / 'data' / 'harbor'
LEADERBOARD_JOB = (
    DATA / 'terminal-bench-2.0' / 'Terminus2__GLM-4.7' / '2026-01-27__12-34-00'
)
SYNTHETIC_JOB = DATA / 'synthetic-job'


def read_jsonl(path: Path) -> list[dict]:
    from every_eval_ever import io as eee_io

    return [
        json.loads(line)
        for line in eee_io.iter_eee_text_lines(path)
        if line.strip()
    ]


def published(root: Path) -> dict[str, Path]:
    from every_eval_ever import io as eee_io

    repo_root = root.parent if root.name == 'data' else root
    files = sorted(
        eee_io.iter_eee_results(
            [
                subdir
                for subdir in (repo_root / 'data', repo_root / 'flat' / 'objects')
                if subdir.is_dir()
            ]
        )
    )
    return {
        'aggregate': next(
            p for p in files if eee_io.is_eee_result(p) == 'aggregate'
        ),
        'samples': next(
            p for p in files if eee_io.is_eee_result(p) == 'samples'
        ),
        'traces': next(
            p for p in files if eee_io.is_eee_result(p) == 'traces'
        ),
    }


def run_cli(job: Path, out: Path, *extra: str) -> int:
    return cli.main(
        [
            'convert',
            'harbor',
            '--log_path',
            str(job),
            '--output_dir',
            str(out),
            '--source_organization_name',
            'every-eval-ever-tests',
            *extra,
        ]
    )


# --- a real job from Harbor's Terminal-Bench 2.0 leaderboard -----------------


@pytest.fixture
def leaderboard(tmp_path, capsys) -> dict[str, Path]:
    out = tmp_path / 'data'
    assert run_cli(LEADERBOARD_JOB, out, '--model_id', 'zai-org/GLM-4.7') == 0
    return published(out)


def test_the_aggregate_carries_the_metric_harbor_recorded_for_the_job(
    leaderboard,
):
    aggregate = json.loads(leaderboard['aggregate'].read_text())
    (result,) = aggregate['evaluation_results']

    assert result['evaluation_result_id'] == 'reward:mean'
    assert result['score_details']['score'] == 0.3303370786516854
    assert result['score_details']['additional_details'] == {
        'computed_by': 'harbor',
        'harbor_evals_key': 'terminus-2__glm-4.7:cloud__terminal-bench',
        'trials_converted': '2',
        'harbor_n_trials': '423',
        'harbor_n_errors': '161',
        'harbor_n_total_trials': '445',
        'harbor_metric_index': '0',
    }
    assert result['metric_config']['metric_name'] == 'reward'
    assert result['metric_config']['metric_parameters'] == {
        'aggregation': 'mean'
    }
    assert aggregate['model_info']['id'] == 'zai-org/GLM-4.7'
    # What Harbor recorded stays visible beside the corrected id.
    assert aggregate['model_info']['name'] == 'openai/glm-4.7:cloud'
    assert result['source_data']['url'] == [
        'https://github.com/laude-institute/terminal-bench-2.git'
    ]
    assert result['generation_config']['generation_args'] == {
        'reasoning_effort': 'high',
        'max_attempts': 5,
    }


def test_each_trial_is_a_rollout_with_its_trajectory_unmodified(leaderboard):
    samples = read_jsonl(leaderboard['samples'])
    traces = read_jsonl(leaderboard['traces'])

    assert [(row['sample_id'], row['rollout_id']) for row in samples] == [
        ('code-from-image', 'code-from-image__K28nyrs'),
        ('prove-plus-comm', 'prove-plus-comm__SijdpWV'),
    ]
    assert [row['rollout_id'] for row in traces] == [
        row['rollout_id'] for row in samples
    ]
    for row in traces:
        stored = json.loads(
            (
                LEADERBOARD_JOB / row['rollout_id'] / 'agent/trajectory.json'
            ).read_text(encoding='utf-8')
        )
        assert row['trace'] == stored
        assert 'linked_traces' not in row

    timed_out = samples[0]
    assert timed_out['interaction_type'] == 'agentic'
    assert timed_out['evaluation'] == {
        'score': 0.0,
        'num_turns': 3,
        'tool_calls_count': 3,
    }
    # Harbor still grades a trial whose agent timed out.
    assert timed_out['error'] == (
        'AgentTimeoutError: Agent execution timed out after 1200.0 seconds'
    )
    assert timed_out['metadata']['reward_valid'] == 'true'
    assert timed_out['metadata']['input_source'] == (
        'first user step of agent/trajectory.json'
    )
    assert 'trial_uri' not in timed_out['metadata']
    assert timed_out['token_usage'] == {
        'input_tokens': 3334,
        'output_tokens': 613,
        'total_tokens': 3947,
    }
    assert traces[1]['scores'] == [
        {'evaluation_result_id': 'reward:mean', 'score': 1.0}
    ]


def test_the_leaderboard_job_passes_the_merge_gate(leaderboard, capsys):
    assert gate_complaints(list(leaderboard.values()), capsys) == []


# --- a synthetic job covering what the leaderboard trials do not ---------------


@pytest.fixture
def synthetic(tmp_path):
    return convert_directory(
        SYNTHETIC_JOB, staged_output_dir=tmp_path
    ), tmp_path


def staged(tmp_path: Path) -> dict[str, list[dict]]:
    return {
        'samples': read_jsonl(next(tmp_path.rglob('*_items.jsonl'))),
        'traces': read_jsonl(next(tmp_path.rglob('*_traces.jsonl'))),
    }


def test_without_a_job_result_the_score_is_harbors_default_mean(synthetic):
    result, _ = synthetic
    ((log, _),) = result.records

    scores = {
        r.evaluation_result_id: (
            r.score_details.score,
            r.score_details.uncertainty,
        )
        for r in log.evaluation_results
    }
    # Five trials have a reward Harbor counts; the cancelled one has none.
    assert scores['reward:mean'][0] == pytest.approx(0.4)
    assert scores['tests_passed:mean'][0] == pytest.approx(0.5)
    assert scores['reward:mean'][1].num_samples == 5
    details = log.evaluation_results[0].score_details.additional_details
    assert details['computed_by'] == 'every_eval_ever'
    assert details['trials_with_valid_reward'] == '5'
    # Two reward keys, so pass@k is undefined, as Harbor has it.
    assert set(scores) == {'reward:mean', 'tests_passed:mean'}


def test_a_trial_without_usable_atif_keeps_its_samples_rows_given_its_task(
    tmp_path,
):
    tasks = tmp_path / 'tasks'
    for task in ('fix-bug', 'long-task', 'crash', 'native-log', 'broken-atif'):
        (tasks / task).mkdir(parents=True)
        (tasks / task / 'instruction.md').write_text(f'Please {task}.\n')

    result = convert_directory(
        SYNTHETIC_JOB,
        HarborConversionOptions(tasks_dir=tasks),
        staged_output_dir=tmp_path / 'staged',
    )
    rows = staged(tmp_path / 'staged')

    # Its score is a measurement in its own right; only the trace is missing.
    assert result.failures == []
    without = [
        row for row in rows['samples'] if row['sample_id'] == 'native-log'
    ]
    assert without
    assert all(row['interaction_type'] == 'agentic' for row in without)
    assert without[0]['metadata']['trace_missing'].startswith(
        'agent/trajectory.json is not ATIF'
    )
    assert 'native-log' not in {row['sample_id'] for row in rows['traces']}


def test_a_trial_without_usable_atif_is_reported_and_left_out(synthetic):
    result, tmp_path = synthetic

    failed = {Path(f.source_ref).name: f.reason for f in result.failures}
    assert set(failed) == {'native-log__Mm9Nn0O', 'broken-atif__Pp1Qq2R'}
    assert failed['native-log__Mm9Nn0O'].startswith(
        'agent/trajectory.json is not ATIF'
    )
    assert 'steps' in failed['broken-atif__Pp1Qq2R']
    rollouts = {row['rollout_id'] for row in staged(tmp_path)['traces']}
    assert rollouts == {
        'fix-bug__Aa1Bb2C',
        'fix-bug__Dd3Ee4F',
        'long-task__Gg5Hh6I',
        'crash__Jj7Kk8L',
    }
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def test_a_cancelled_trial_keeps_its_rows_with_a_null_score(synthetic):
    _, tmp_path = synthetic
    rows = [
        row
        for row in staged(tmp_path)['samples']
        if row['rollout_id'] == 'crash__Jj7Kk8L'
    ]

    assert [row['evaluation_result_id'] for row in rows] == [
        'reward:mean',
        'tests_passed:mean',
    ]
    for row in rows:
        assert row['evaluation']['score'] is None
        assert row['error'] == (
            'CancelledError: Trial was cancelled\n'
            'the verifier recorded no reward for this trial'
        )
        assert row['metadata']['reward_valid'] == 'false'


def test_a_referenced_file_that_was_not_carried_is_named_as_an_omission(
    tmp_path,
):
    job = tmp_path / 'job'
    shutil.copytree(SYNTHETIC_JOB, job)
    # The trace still names this summarization file, but it is gone.
    (
        job
        / 'long-task__Gg5Hh6I'
        / 'agent'
        / 'trajectory.summarization-1-summary.json'
    ).unlink()

    convert_directory(
        job, HarborConversionOptions(), staged_output_dir=tmp_path / 'staged'
    )
    row = next(
        row
        for row in staged(tmp_path / 'staged')['traces']
        if row['rollout_id'] == 'long-task__Gg5Hh6I'
    )

    assert row['additional_details'] == {
        'trace_source': 'native_atif',
        'trace_omissions': (
            "referenced trajectory file 'trajectory.summarization-1-summary.json' "
            'is not in the trial'
        ),
    }


def test_the_trials_other_atif_files_ride_along_unmodified(synthetic):
    result, tmp_path = synthetic
    agent_dir = SYNTHETIC_JOB / 'long-task__Gg5Hh6I' / 'agent'
    (row,) = [
        row
        for row in staged(tmp_path)['traces']
        if row['rollout_id'] == 'long-task__Gg5Hh6I'
    ]

    # Keyed as the trace spells the reference; an unreferenced file by its name.
    assert row['linked_traces'] == {
        name: json.loads((agent_dir / name).read_text(encoding='utf-8'))
        for name in (
            'trajectory.summarization-1-summary.json',
            'trajectory.summarization-1-questions.json',
        )
    }
    skipped = {
        Path(exclusion.source_ref).name: exclusion.reason
        for exclusion in result.exclusions
    }
    assert skipped == {
        'trajectory-empty.json': 'is empty; not carried in linked_traces',
        'mini-swe-agent.trajectory.json': (
            'is not an ATIF trajectory; not carried in linked_traces'
        ),
    }


def test_the_synthetic_job_passes_the_merge_gate(tmp_path, capsys):
    out = tmp_path / 'data'

    with pytest.raises(SourceRecordsError):
        run_cli(SYNTHETIC_JOB, out)

    files = published(out)
    assert gate_complaints(list(files.values()), capsys) == []
    report = json.loads(
        (tmp_path / 'adapter_reports' / 'harbor_failures.json').read_text()
    )
    assert report['failed_record_count'] == 2
    assert report['excluded_record_count'] == 2


def test_a_job_result_with_several_reward_keys_names_each_mean(tmp_path):
    job = tmp_path / 'job'
    shutil.copytree(SYNTHETIC_JOB, job)
    (job / 'result.json').write_text(
        json.dumps(
            {
                'id': '7f3d2c1b-0a9e-4d8c-b7a6-5f4e3d2c1b0a',
                'started_at': '2026-11-20T10:00:00',
                'n_total_trials': 6,
                'stats': {
                    'evals': {
                        'terminus-2__claude-sonnet-4-5__demo-bench': {
                            'n_trials': 5,
                            'n_errors': 1,
                            'metrics': [{'reward': 0.4, 'tests_passed': 0.5}],
                            'pass_at_k': {},
                        }
                    }
                },
            }
        )
    )

    result = convert_directory(job)
    ((log, _),) = result.records

    assert {
        r.evaluation_result_id: r.score_details.score
        for r in log.evaluation_results
    } == {'reward:mean': 0.4, 'tests_passed:mean': 0.5}
    assert all(
        r.score_details.additional_details['computed_by'] == 'harbor'
        for r in log.evaluation_results
    )


def test_a_task_instruction_is_the_input_when_tasks_are_given(tmp_path):
    tasks = tmp_path / 'tasks'
    for task in ('fix-bug', 'long-task', 'crash'):
        (tasks / task).mkdir(parents=True)
        (tasks / task / 'instruction.md').write_text(f'Please {task}.\n')

    convert_directory(
        SYNTHETIC_JOB,
        HarborConversionOptions(tasks_dir=tasks),
        staged_output_dir=tmp_path / 'staged',
    )
    rows = staged(tmp_path / 'staged')
    row = rows['samples'][0]

    assert row['input']['raw'] == f'Please {row["sample_id"]}.\n'
    assert row['input']['formatted'] == f'Task: {row["sample_id"]}'
    assert row['metadata']['input_source'] == 'task instruction.md'
    assert row['sample_hash']
    # The trace carries the same hash, so the two join across runs too.
    trace = next(
        t for t in rows['traces'] if t['rollout_id'] == row['rollout_id']
    )
    assert trace['sample_hash'] == row['sample_hash']


# --- reading the directory tree --------------------------------------------------


def test_trials_are_found_at_any_depth_but_not_inside_a_trial():
    assert [path.name for path in find_trial_dirs(DATA)] == [
        'broken-atif__Pp1Qq2R',
        'crash__Jj7Kk8L',
        'fix-bug__Aa1Bb2C',
        'fix-bug__Dd3Ee4F',
        'long-task__Gg5Hh6I',
        'native-log__Mm9Nn0O',
        'code-from-image__K28nyrs',
        'prove-plus-comm__SijdpWV',
    ]


def test_a_reference_outside_the_agent_directory_is_not_followed(tmp_path):
    trial = tmp_path / 'fix-bug__Aa1Bb2C'
    shutil.copytree(SYNTHETIC_JOB / 'fix-bug__Aa1Bb2C', trial)
    path = trial / 'agent' / 'trajectory.json'
    document = json.loads(path.read_text())
    document['steps'][1]['observation']['results'][0][
        'subagent_trajectory_ref'
    ] = [{'trajectory_path': '../result.json'}]
    path.write_text(json.dumps(document))

    assert load_trial(trial).linked == {}


# --- Harbor's own rules, reproduced ------------------------------------------------


def trial_result(rewards=None, *exception_types, **fields):
    return {
        'verifier_result': {'rewards': rewards}
        if rewards is not None
        else None,
        'exception_info': (
            {'exception_type': exception_types[0]} if exception_types else None
        ),
        **fields,
    }


def test_reward_validity_follows_harbors_error_policy():
    assert reward_is_valid(trial_result({'reward': 1.0}))
    assert reward_is_valid(trial_result({'reward': 0.0}, 'AgentTimeoutError'))
    assert not reward_is_valid(
        trial_result({'reward': 1.0}, 'ApiRateLimitError')
    )
    assert not reward_is_valid(trial_result(None))
    assert not reward_is_valid(trial_result({}))
    # A type Harbor does not know keeps the reward, as Harbor's default does.
    assert reward_is_valid(trial_result({'reward': 1.0}, 'SomethingNewError'))
    # What the trial result states wins over the table.
    assert not reward_is_valid(
        trial_result({'reward': 1.0}, reward_valid=False)
    )
    override = trial_result({'reward': 1.0})
    override['exception_info'] = {
        'exception_type': 'ApiRateLimitError',
        'policy_override': {'has_valid_reward': True},
    }
    assert reward_is_valid(override)


def test_harbors_mean_names_one_key_after_the_metric_and_several_after_the_keys():
    assert harbor_mean([{'reward': 1}, {'reward': 0}]) == {'mean': 0.5}
    assert harbor_mean([{'a': 1, 'b': 1}, {'a': 0}]) == {'a': 0.5, 'b': 0.5}


def fake_trial(
    task: str, rewards: dict | None, **result_fields
) -> SimpleNamespace:
    return SimpleNamespace(
        result={
            'task_name': task,
            'verifier_result': {'rewards': rewards}
            if rewards is not None
            else None,
            **result_fields,
        },
        rewards=rewards or {},
    )


def test_pass_at_k_is_harbors_unbiased_estimate():
    trials = [
        fake_trial('a', {'reward': 1.0}),
        fake_trial('a', {'reward': 0.0}),
        fake_trial('b', {'reward': 0.0}),
        fake_trial('b', {'reward': 0.0}),
    ]

    assert harbor_pass_at_k(trials) == {2: 0.5}
    assert harbor_pass_at_k([fake_trial('a', {'reward': 0.5})]) == {}
    assert harbor_pass_at_k([fake_trial('a', {'x': 1.0, 'y': 1.0})]) == {}
    assert harbor_pass_at_k(
        [
            fake_trial('a', {'reward': 0.0}),
            fake_trial('a', {'reward': 0.0}),
            fake_trial('a', {'reward': 1.0}, reward_valid=False),
            fake_trial(
                'a',
                {'reward': 1.0},
                exception_info={'exception_type': 'ApiRateLimitError'},
            ),
            fake_trial('a', {}, reward_valid=True),
        ]
    ) == {2: 0.0}


def _make_trial(
    job_dir: Path,
    trial_name: str,
    *,
    task_name: str = 'fix-bug',
    rewards: dict | None = None,
    reward_valid: bool | None = None,
    exception_info: dict | None = None,
) -> Path:
    dest = job_dir / trial_name
    shutil.copytree(SYNTHETIC_JOB / 'fix-bug__Aa1Bb2C', dest)
    result_path = dest / 'result.json'
    result = json.loads(result_path.read_text(encoding='utf-8'))
    result['trial_name'] = trial_name
    result['task_name'] = task_name
    result['verifier_result'] = (
        {'rewards': rewards} if rewards is not None else None
    )
    result['exception_info'] = exception_info
    if reward_valid is not None:
        result['reward_valid'] = reward_valid
    else:
        result.pop('reward_valid', None)
    result_path.write_text(json.dumps(result), encoding='utf-8')
    return dest


def test_explicit_reward_valid_false_excludes_reward_everywhere(
    tmp_path, capsys
):
    job = tmp_path / 'job'
    _make_trial(job, 'fix-bug__valid1', rewards={'reward': 0.0})
    _make_trial(job, 'fix-bug__valid2', rewards={'reward': 0.0})
    _make_trial(
        job,
        'fix-bug__invalid_no_exc',
        rewards={'reward': 1.0},
        reward_valid=False,
    )
    _make_trial(
        job,
        'fix-bug__invalid_with_exc',
        rewards={'reward': 1.0},
        reward_valid=False,
        exception_info={
            'exception_type': 'VerifierOutputParseError',
            'exception_message': 'Could not parse verifier output',
        },
    )

    out = tmp_path / 'data'
    assert run_cli(job, out) == 0
    files = published(out)

    aggregate = json.loads(files['aggregate'].read_text(encoding='utf-8'))
    results = {
        r['evaluation_result_id']: r for r in aggregate['evaluation_results']
    }
    assert set(results) == {'reward:mean', 'pass@2'}
    assert results['reward:mean']['score_details']['score'] == 0.0
    assert (
        results['reward:mean']['score_details']['uncertainty']['num_samples']
        == 2
    )
    assert (
        results['reward:mean']['score_details']['additional_details'][
            'trials_with_valid_reward'
        ]
        == '2'
    )
    assert (
        results['reward:mean']['score_details']['additional_details'][
            'trials_converted'
        ]
        == '4'
    )
    assert results['pass@2']['score_details']['score'] == 0.0
    assert results['pass@2']['score_details']['uncertainty']['num_samples'] == 2
    assert (
        aggregate['detailed_evaluation_results']['item_score_type'] == 'binary'
    )

    samples = {row['rollout_id']: row for row in read_jsonl(files['samples'])}
    for rollout in ('fix-bug__valid1', 'fix-bug__valid2'):
        assert samples[rollout]['evaluation']['score'] == 0.0
        assert 'error' not in samples[rollout]
        assert samples[rollout]['metadata']['reward_valid'] == 'true'
        assert 'raw_verifier_reward' not in samples[rollout]['metadata']

    no_exc = samples['fix-bug__invalid_no_exc']
    assert no_exc['evaluation']['score'] is None
    assert no_exc['error'] == "Harbor marked this trial's reward invalid"
    assert no_exc['metadata']['reward_valid'] == 'false'
    assert no_exc['metadata']['raw_verifier_reward'] == '1.0'

    with_exc = samples['fix-bug__invalid_with_exc']
    assert with_exc['evaluation']['score'] is None
    assert with_exc['error'] == (
        'VerifierOutputParseError: Could not parse verifier output\n'
        "Harbor marked this trial's reward invalid"
    )
    assert with_exc['metadata']['reward_valid'] == 'false'
    assert with_exc['metadata']['raw_verifier_reward'] == '1.0'
    assert with_exc['metadata']['exception_type'] == 'VerifierOutputParseError'

    traces = {row['rollout_id']: row for row in read_jsonl(files['traces'])}
    for rollout in ('fix-bug__valid1', 'fix-bug__valid2'):
        assert traces[rollout]['scores'] == [
            {'evaluation_result_id': 'reward:mean', 'score': 0.0}
        ]
        assert traces[rollout]['additional_details'] == {
            'trace_source': 'native_atif'
        }

    for rollout in ('fix-bug__invalid_no_exc', 'fix-bug__invalid_with_exc'):
        assert 'scores' not in traces[rollout]
        assert traces[rollout]['additional_details'] == {
            'trace_source': 'native_atif',
            'reward_valid': 'false',
            'raw_verifier_rewards': '{"reward": 1.0}',
        }

    assert gate_complaints(list(files.values()), capsys) == []


def test_invalidating_exception_without_reward_valid_excludes_recorded_reward(
    tmp_path, capsys
):
    job = tmp_path / 'job'
    _make_trial(job, 'fix-bug__valid1', rewards={'reward': 0.0})
    _make_trial(job, 'fix-bug__valid2', rewards={'reward': 0.0})
    _make_trial(
        job,
        'fix-bug__rate_limited',
        rewards={'reward': 1.0},
        exception_info={
            'exception_type': 'ApiRateLimitError',
            'exception_message': '429 Too Many Requests',
        },
    )

    out = tmp_path / 'data'
    assert run_cli(job, out) == 0
    files = published(out)

    aggregate = json.loads(files['aggregate'].read_text(encoding='utf-8'))
    results = {
        r['evaluation_result_id']: r for r in aggregate['evaluation_results']
    }
    assert results['reward:mean']['score_details']['score'] == 0.0
    assert results['pass@2']['score_details']['score'] == 0.0
    assert (
        results['reward:mean']['score_details']['uncertainty']['num_samples']
        == 2
    )

    samples = {row['rollout_id']: row for row in read_jsonl(files['samples'])}
    rate_limited = samples['fix-bug__rate_limited']
    assert rate_limited['evaluation']['score'] is None
    assert rate_limited['error'] == (
        'ApiRateLimitError: 429 Too Many Requests\n'
        "Harbor marked this trial's reward invalid"
    )
    assert rate_limited['metadata']['reward_valid'] == 'false'
    assert rate_limited['metadata']['raw_verifier_reward'] == '1.0'
    assert rate_limited['metadata']['exception_type'] == 'ApiRateLimitError'

    traces = {row['rollout_id']: row for row in read_jsonl(files['traces'])}
    assert 'scores' not in traces['fix-bug__rate_limited']
    assert traces['fix-bug__rate_limited']['additional_details'] == {
        'trace_source': 'native_atif',
        'reward_valid': 'false',
        'raw_verifier_rewards': '{"reward": 1.0}',
    }

    assert gate_complaints(list(files.values()), capsys) == []


def test_invalid_trial_extra_reward_key_does_not_corrupt_aggregate_or_score_type(
    tmp_path, capsys
):
    job = tmp_path / 'job'
    _make_trial(job, 'fix-bug__valid1', rewards={'reward': 1.0})
    _make_trial(
        job,
        'fix-bug__invalid_extra',
        rewards={'reward': 0.5, 'extra': 0.25},
        reward_valid=False,
    )

    out = tmp_path / 'data'
    assert run_cli(job, out) == 0
    files = published(out)

    aggregate = json.loads(files['aggregate'].read_text(encoding='utf-8'))
    (result,) = aggregate['evaluation_results']
    assert result['evaluation_result_id'] == 'reward:mean'
    assert result['score_details']['score'] == 1.0
    assert (
        aggregate['detailed_evaluation_results']['item_score_type'] == 'binary'
    )

    traces = {row['rollout_id']: row for row in read_jsonl(files['traces'])}
    assert 'scores' not in traces['fix-bug__invalid_extra']
    assert traces['fix-bug__invalid_extra']['additional_details'] == {
        'trace_source': 'native_atif',
        'reward_valid': 'false',
        'raw_verifier_rewards': '{"extra": 0.25, "reward": 0.5}',
    }

    assert gate_complaints(list(files.values()), capsys) == []

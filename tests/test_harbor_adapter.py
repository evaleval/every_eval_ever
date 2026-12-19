"""Offline unit tests for the Harbor converter."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from every_eval_ever import cli
from every_eval_ever.converters.common.adapter import SupportedLibrary
from every_eval_ever.converters.harbor.adapter import HarborAdapter
from every_eval_ever.converters.harbor.instance_level_adapter import (
    HarborInstanceLevelAdapter,
)
from every_eval_ever.instance_level_types import InteractionType
from every_eval_ever.validate import main as validate_main

FIXTURE_JOB_DIR = Path(__file__).resolve().parent / 'data/harbor/sample_job'
FIXTURE_RESULT_JSON = FIXTURE_JOB_DIR / 'result.json'


def _load_fixture_job() -> dict:
    return json.loads(FIXTURE_RESULT_JSON.read_text(encoding='utf-8'))


def _load_fixture_trials() -> list[dict]:
    trials = []
    for child in sorted(FIXTURE_JOB_DIR.iterdir(), key=lambda p: p.name):
        trial_file = child / 'result.json'
        if child.is_dir() and trial_file.is_file():
            trials.append(json.loads(trial_file.read_text(encoding='utf-8')))
    return trials


def _meta(**overrides) -> dict:
    base = {
        'source_organization_name': 'every-eval-ever-tests',
        'evaluator_relationship': 'third_party',
        'eval_library_name': 'harbor',
        'eval_library_version': '0.28.0',
    }
    base.update(overrides)
    return base


def test_adapter_metadata_and_supported_library() -> None:
    adapter = HarborAdapter()
    assert adapter.supported_library is SupportedLibrary.HARBOR
    assert adapter.metadata.name == 'Harbor to every_eval_ever Adapter'
    assert '0.28.0' in adapter.metadata.supported_library_versions


def test_fixture_job_directory_converts_and_passes_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data'
    rc = cli.main(
        [
            'convert',
            'harbor',
            '--log_path',
            str(FIXTURE_JOB_DIR),
            '--output_dir',
            str(out_dir),
            '--source_organization_name',
            'every-eval-ever-tests',
            '--eval_library_version',
            '0.28.0',
        ]
    )
    assert rc == 0

    files = sorted(
        p
        for p in out_dir.rglob('*')
        if p.is_file() and p.suffix in {'.json', '.jsonl'}
    )
    aggregates = [p for p in files if p.suffix == '.json']
    sidecars = [p for p in files if p.suffix == '.jsonl']
    assert len(aggregates) == 1
    assert len(sidecars) == 1

    # Merge-gate CLI validation must report zero errors and zero warnings.
    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )

    agg = json.loads(aggregates[0].read_text(encoding='utf-8'))
    assert agg['model_info']['id'] == 'anthropic/claude-sonnet-4-5'
    assert agg['model_info']['developer'] == 'anthropic'
    assert agg['eval_library'] == {'name': 'harbor', 'version': '0.28.0'}
    assert agg['source_metadata']['source_name'] == 'harbor'
    assert agg['source_metadata']['source_type'] == 'evaluation_run'
    # Only `mean` has unknown bounds; `pass@2` has guaranteed [0.0, 1.0].
    assert (
        agg['source_metadata']['additional_details'][
            'metrics_with_unknown_bounds'
        ]
        == '1'
    )

    results_by_id = {
        r['evaluation_result_id']: r for r in agg['evaluation_results']
    }
    assert set(results_by_id) == {'mean', 'pass_at_2'}

    mean_res = results_by_id['mean']
    assert mean_res['score_details']['score'] == pytest.approx(0.75)
    assert mean_res['metric_config']['metric_id'] == 'harbor.mean'
    assert mean_res['metric_config'].get('min_score') is None
    assert (
        mean_res['metric_config']['additional_details']['bounds_status']
        == 'unknown'
    )
    unc = mean_res['score_details']['uncertainty']
    assert unc['num_samples'] == 4
    assert unc['standard_deviation'] == pytest.approx(0.5)
    assert unc['standard_error']['value'] == pytest.approx(0.25)
    assert unc['standard_error']['method'] == 'analytic'

    pak_res = results_by_id['pass_at_2']
    assert pak_res['score_details']['score'] == pytest.approx(1.0)
    assert pak_res['metric_config']['metric_name'] == 'pass@2'
    assert pak_res['metric_config']['metric_id'] == 'harbor.pass@2'
    assert pak_res['metric_config']['min_score'] == 0.0
    assert pak_res['metric_config']['max_score'] == 1.0
    assert pak_res['metric_config']['metric_unit'] == 'proportion'
    assert pak_res['metric_config']['metric_parameters'] == {'k': 2}
    assert pak_res['score_details']['uncertainty'] == {'num_samples': 2}

    gen = mean_res['generation_config']
    assert gen['generation_args']['sandbox'] == {'type': 'docker'}
    assert gen['generation_args']['eval_limits'] == {'time_limit': 300}
    assert gen['generation_args']['agentic_eval_config'][
        'additional_details'
    ] == {
        'agent_name': 'claude-code',
        'agent_version': '2.1.0',
    }
    assert gen['additional_details']['verifier_environment_mode'] == 'separate'
    assert gen['additional_details']['n_samples'] == '2'

    # Inspect instance-level sidecar rows: agentic trajectory + single_turn fallback.
    rows = [
        json.loads(line)
        for line in sidecars[0].read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    assert len(rows) == 8
    by_sample_and_metric = {
        (r['sample_id'], r['evaluation_result_id']): r for r in rows
    }

    agentic_row = by_sample_and_metric[('fix-parser__a1', 'mean')]
    assert agentic_row['interaction_type'] == 'agentic'
    assert agentic_row['output'] is None
    assert agentic_row['input']['raw'].startswith('Fix the trailing-comma bug')
    assert agentic_row['evaluation'] == {
        'score': 1.0,
        'is_correct': True,
        'num_turns': 4,
        'tool_calls_count': 1,
    }
    roles = [m['role'] for m in agentic_row['messages']]
    assert roles == ['user', 'assistant', 'tool', 'assistant']
    assert agentic_row['messages'][1]['tool_calls'][0]['name'] == 'bash'
    assert agentic_row['messages'][1]['tool_calls'][0]['arguments'] == {
        'command': 'pytest -q'
    }
    assert agentic_row['messages'][2]['tool_call_id'] == ['tc_1']
    assert agentic_row['token_usage'] == {
        'input_tokens': 1200,
        'output_tokens': 250,
        'total_tokens': 1450,
        'input_tokens_cache_read': 400,
        'input_tokens_cache_write': None,
        'reasoning_tokens': None,
    }
    assert agentic_row['performance']['latency_ms'] == pytest.approx(55000.0)
    assert agentic_row['performance']['generation_time_ms'] == pytest.approx(
        40000.0
    )
    assert agentic_row['metadata']['verifier_environment_mode'] == 'separate'

    failed_row = by_sample_and_metric[('fix-parser__a2', 'mean')]
    assert failed_row['interaction_type'] == 'single_turn'
    assert failed_row['messages'] is None
    assert failed_row['evaluation']['score'] == 0.0
    assert failed_row['evaluation']['is_correct'] is False


def test_idempotent_evaluation_id_and_naive_utc_timestamp(
    tmp_path: Path,
) -> None:
    payload = _load_fixture_job()
    # Naive ISO timestamp must be interpreted as UTC regardless of host TZ.
    payload['started_at'] = '2026-11-15T10:00:00'
    payload['stats']['evals'] = {
        'claude-code__anthropic/claude-sonnet-4-5__terminal-bench': payload[
            'stats'
        ]['evals']['claude-code__claude-sonnet-4-5__terminal-bench']
    }
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    log1 = HarborAdapter().transform_from_file(f, _meta())[0]
    log2 = HarborAdapter().transform_from_file(f, _meta())[0]
    assert log1.evaluation_id == log2.evaluation_id
    assert log1.evaluation_timestamp == '1794736800'
    assert (
        log1.evaluation_id
        == 'terminal-bench/anthropic/claude-sonnet-4-5/1794736800'
    )


def test_aggregate_only_result_derives_uncertainty_from_reward_stats(
    tmp_path: Path,
) -> None:
    payload = _load_fixture_job()
    payload['stats']['evals'] = {
        'claude-code__anthropic/claude-sonnet-4-5__terminal-bench': payload[
            'stats'
        ]['evals']['claude-code__claude-sonnet-4-5__terminal-bench']
    }
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    adapter = HarborAdapter()
    logs = adapter.transform_from_file(f, _meta())
    assert len(logs) == 1
    ctx = adapter.context_by_evaluation_id[logs[0].evaluation_id]
    assert ctx.trials == []

    mean_res = next(
        r
        for r in logs[0].evaluation_results
        if r.evaluation_result_id == 'mean'
    )
    assert mean_res.score_details.uncertainty.num_samples == 4
    assert (
        mean_res.score_details.uncertainty.standard_deviation
        == pytest.approx(0.5)
    )
    assert (
        mean_res.score_details.uncertainty.standard_error.value
        == pytest.approx(0.25)
    )


def test_oracle_or_flat_model_requires_explicit_model_id(
    tmp_path: Path,
) -> None:
    payload = _load_fixture_job()
    eval_stats = payload['stats']['evals'][
        'claude-code__claude-sonnet-4-5__terminal-bench'
    ]
    payload['stats']['evals'] = {'oracle__terminal-bench': eval_stats}
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(ValueError, match='--model_id'):
        HarborAdapter().transform_from_file(f, _meta())

    logs = HarborAdapter().transform_from_file(
        f, _meta(model_id='harbor/oracle-baseline')
    )
    assert logs[0].model_info.id == 'harbor/oracle-baseline'
    assert logs[0].model_info.developer == 'harbor'


def test_multi_agent_same_model_disambiguates_evaluation_id(
    tmp_path: Path,
) -> None:
    payload = _load_fixture_job()
    base_stats = payload['stats']['evals'][
        'claude-code__claude-sonnet-4-5__terminal-bench'
    ]
    payload['stats']['evals'] = {
        'claude-code__anthropic/claude-sonnet-4-5__terminal-bench': base_stats,
        'openhands__anthropic/claude-sonnet-4-5__terminal-bench': copy.deepcopy(
            base_stats
        ),
    }
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    logs = HarborAdapter().transform_from_file(f, _meta())
    assert len(logs) == 2
    ids = {log.evaluation_id for log in logs}
    assert ids == {
        'terminal-bench/anthropic/claude-sonnet-4-5/1794736800_claude_code',
        'terminal-bench/anthropic/claude-sonnet-4-5/1794736800_openhands',
    }


def test_model_id_rejected_on_multi_model_job(tmp_path: Path) -> None:
    payload = _load_fixture_job()
    base_stats = payload['stats']['evals'][
        'claude-code__claude-sonnet-4-5__terminal-bench'
    ]
    payload['stats']['evals'] = {
        'claude-code__anthropic/claude-sonnet-4-5__terminal-bench': base_stats,
        'codex__openai/gpt-5.4__terminal-bench': copy.deepcopy(base_stats),
    }
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(ValueError, match='multiple models'):
        HarborAdapter().transform_from_file(
            f, _meta(model_id='example/override')
        )


def test_graded_rewards_keep_is_correct_false(tmp_path: Path) -> None:
    payload = _load_fixture_job()
    trials = _load_fixture_trials()[:2]
    trials[0]['verifier_result'] = {'rewards': {'f1': 1.0}}
    trials[1]['verifier_result'] = {'rewards': {'f1': 0.5}}
    payload['stats']['evals'] = {
        'claude-code__claude-sonnet-4-5__terminal-bench': {
            'n_trials': 2,
            'n_errors': 0,
            'metrics': [{'f1': 0.75}],
            'pass_at_k': {},
            'reward_stats': {
                'f1': {
                    '1.0': [trials[0]['trial_name']],
                    '0.5': [trials[1]['trial_name']],
                }
            },
            'exception_stats': {},
        }
    }
    payload['trial_results'] = trials
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    adapter = HarborAdapter()
    logs = adapter.transform_from_file(f, _meta())
    assert logs[0].evaluation_results[0].metric_config.metric_id == 'f1'
    assert logs[0].evaluation_results[0].metric_config.min_score == 0.0
    assert logs[0].evaluation_results[0].metric_config.max_score == 1.0

    ctx = adapter.context_by_evaluation_id[logs[0].evaluation_id]
    rows = HarborInstanceLevelAdapter().transform_samples(
        ctx, logs[0].evaluation_id, logs[0].model_info.id
    )
    assert len(rows) == 2
    # Even the 1.0 row must stay is_correct=False for a graded metric.
    assert all(row.evaluation.is_correct is False for row in rows)


def test_out_of_bounds_score_rejected(tmp_path: Path) -> None:
    payload = _load_fixture_job()
    payload['stats']['evals'] = {
        'claude-code__anthropic/claude-sonnet-4-5__terminal-bench': {
            'n_trials': 1,
            'n_errors': 0,
            'metrics': [{'accuracy': 75.0}],
            'pass_at_k': {},
            'reward_stats': {},
            'exception_stats': {},
        }
    }
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(ValueError, match='outside asserted bounds'):
        HarborAdapter().transform_from_file(f, _meta())


def test_non_mean_or_custom_metric_omits_analytic_stderr(
    tmp_path: Path,
) -> None:
    payload = _load_fixture_job()
    payload['stats']['evals'] = {
        'claude-code__anthropic/claude-sonnet-4-5__terminal-bench': {
            'n_trials': 4,
            'n_errors': 0,
            'metrics': [{'sum': 3.0, 'median': 1.0, 'custom_agg': 0.8}],
            'pass_at_k': {},
            'reward_stats': {
                'reward': {'1.0': ['a', 'b', 'c'], '0.0': ['d']},
            },
            'exception_stats': {},
        }
    }
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    logs = HarborAdapter().transform_from_file(f, _meta())
    for res in logs[0].evaluation_results:
        unc = res.score_details.uncertainty
        assert unc.num_samples == 4
        assert unc.standard_error is None
        assert unc.standard_deviation is None


def test_aggregate_only_pass_at_k_omits_uncertainty_instead_of_using_n_trials(
    tmp_path: Path,
) -> None:
    payload = _load_fixture_job()
    payload['stats']['evals'] = {
        'claude-code__anthropic/claude-sonnet-4-5__terminal-bench': payload[
            'stats'
        ]['evals']['claude-code__claude-sonnet-4-5__terminal-bench']
    }
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    logs = HarborAdapter().transform_from_file(f, _meta())
    pak_res = next(
        r
        for r in logs[0].evaluation_results
        if r.evaluation_result_id == 'pass_at_2'
    )
    assert pak_res.score_details.uncertainty is None


def test_prefixed_evals_key_matches_flat_trial_model_name(
    tmp_path: Path,
) -> None:
    payload = _load_fixture_job()
    eval_stats = payload['stats']['evals'][
        'claude-code__claude-sonnet-4-5__terminal-bench'
    ]
    # stats.evals uses provider/name while TrialResult records flat name + provider.
    payload['stats']['evals'] = {
        'claude-code__anthropic/claude-sonnet-4-5__terminal-bench': eval_stats
    }
    payload['trial_results'] = _load_fixture_trials()
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    adapter = HarborAdapter()
    logs = adapter.transform_from_file(f, _meta())
    assert len(logs) == 1
    ctx = adapter.context_by_evaluation_id[logs[0].evaluation_id]
    assert len(ctx.trials) == 4
    rows = HarborInstanceLevelAdapter().transform_samples(
        ctx, logs[0].evaluation_id, logs[0].model_info.id
    )
    assert len(rows) == 8
    pak_res = next(
        r
        for r in logs[0].evaluation_results
        if r.evaluation_result_id == 'pass_at_2'
    )
    assert pak_res.score_details.uncertainty.num_samples == 2


def test_malformed_trajectory_falls_back_with_metadata_note(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / 'job'
    job_dir.mkdir()
    payload = _load_fixture_job()
    (job_dir / 'result.json').write_text(json.dumps(payload), encoding='utf-8')

    trials = _load_fixture_trials()[:1]
    t_dir = job_dir / trials[0]['trial_name']
    agent_dir = t_dir / 'agent'
    agent_dir.mkdir(parents=True)
    (t_dir / 'result.json').write_text(json.dumps(trials[0]), encoding='utf-8')
    (agent_dir / 'trajectory.json').write_text('{bad json', encoding='utf-8')

    adapter = HarborAdapter()
    logs = adapter.transform_from_file(job_dir / 'result.json', _meta())
    ctx = adapter.context_by_evaluation_id[logs[0].evaluation_id]
    rows = HarborInstanceLevelAdapter().transform_samples(
        ctx, logs[0].evaluation_id, logs[0].model_info.id
    )
    assert rows
    for row in rows:
        assert row.interaction_type == InteractionType.single_turn
        assert row.messages is None
        assert 'invalid JSON' in row.metadata['trajectory_load_error']


def test_git_task_source_data_uses_url_variant(tmp_path: Path) -> None:
    payload = _load_fixture_job()
    trials = _load_fixture_trials()[:1]
    trials[0]['task_id'] = {
        'git_url': 'https://github.com/harbor-framework/terminal-bench',
        'git_commit_id': 'abcdef123456',
        'path': 'tasks/fix-parser',
    }
    payload['stats']['evals'] = {
        'claude-code__claude-sonnet-4-5__terminal-bench': {
            'n_trials': 1,
            'n_errors': 0,
            'metrics': [{'mean': 1.0}],
            'pass_at_k': {},
            'reward_stats': {'reward': {'1.0': [trials[0]['trial_name']]}},
            'exception_stats': {},
        }
    }
    payload['trial_results'] = trials
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    logs = HarborAdapter().transform_from_file(f, _meta())
    sd = logs[0].evaluation_results[0].source_data
    assert sd.source_type == 'url'
    assert sd.url == ['https://github.com/harbor-framework/terminal-bench']
    assert sd.additional_details['git_commit_id'] == 'abcdef123456'


def test_nonfinite_scores_excluded_and_counted() -> None:
    payload = _load_fixture_job()
    payload['stats']['evals'] = {
        'claude-code__anthropic/claude-sonnet-4-5__terminal-bench': {
            'n_trials': 2,
            'n_errors': 0,
            'metrics': [{'mean': 0.5, 'broken_metric': math.nan}],
            'pass_at_k': {},
            'reward_stats': {'reward': {'1.0': ['a'], '0.0': ['b']}},
            'exception_stats': {},
        }
    }
    log = HarborAdapter()._transform_single(payload, _meta())
    assert [r.evaluation_result_id for r in log.evaluation_results] == ['mean']
    details = log.source_metadata.additional_details
    assert details['metrics_with_nonfinite_scores'] == '1'
    assert details['nonfinite_scores_excluded'] == '1'


def test_parent_directory_partial_failure_accounting(tmp_path: Path) -> None:
    good_dir = tmp_path / 'job_good'
    good_dir.mkdir()
    payload = _load_fixture_job()
    payload['stats']['evals'] = {
        'claude-code__anthropic/claude-sonnet-4-5__terminal-bench': payload[
            'stats'
        ]['evals']['claude-code__claude-sonnet-4-5__terminal-bench']
    }
    (good_dir / 'result.json').write_text(json.dumps(payload), encoding='utf-8')

    bad_dir = tmp_path / 'job_bad'
    bad_dir.mkdir()
    (bad_dir / 'result.json').write_text('{not valid json', encoding='utf-8')

    result = HarborAdapter().transform_from_directory_result(tmp_path, _meta())
    assert len(result.records) == 1
    assert len(result.failures) == 1
    assert 'job_bad' in result.failures[0].source_ref


def test_invalid_reward_trials_excluded_from_instance_rows(
    tmp_path: Path,
) -> None:
    payload = _load_fixture_job()
    trials = _load_fixture_trials()[:2]
    trials[1]['verifier_result'] = None
    trials[1]['reward_valid'] = False
    trials[1]['exception_info'] = {
        'exception_type': 'AgentTimeoutError',
        'exception_message': 'timed out',
        'exception_traceback': '...',
        'occurred_at': '2026-11-15T10:03:00+00:00',
    }
    payload['stats']['evals'] = {
        'claude-code__claude-sonnet-4-5__terminal-bench': {
            'n_trials': 1,
            'n_errors': 1,
            'metrics': [{'mean': 1.0}],
            'pass_at_k': {},
            'reward_stats': {'reward': {'1.0': [trials[0]['trial_name']]}},
            'exception_stats': {'AgentTimeoutError': [trials[1]['trial_name']]},
        }
    }
    payload['trial_results'] = trials
    f = tmp_path / 'result.json'
    f.write_text(json.dumps(payload), encoding='utf-8')

    adapter = HarborAdapter()
    logs = adapter.transform_from_file(f, _meta())
    assert (
        logs[0].source_metadata.additional_details[
            'harbor_invalid_reward_trials'
        ]
        == '1'
    )
    ctx = adapter.context_by_evaluation_id[logs[0].evaluation_id]
    rows = HarborInstanceLevelAdapter().transform_samples(
        ctx, logs[0].evaluation_id, logs[0].model_info.id
    )
    assert len(rows) == 1
    assert rows[0].sample_id == trials[0]['trial_name']
    assert rows[0].interaction_type == InteractionType.single_turn

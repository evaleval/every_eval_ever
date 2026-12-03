"""Offline tests for the CWE-bench v2 leaderboard adapter."""

from pathlib import Path

from every_eval_ever.adapters.cwe_bench import adapter

PAYLOAD = {
    'benchmark': 'CWE-bench v2 (public 100)',
    'tasks': 100,
    'rollouts_per_task': 4,
    'updated': '2026-11-24',
    'models': [
        # pass@1 = (1*3 + 2*10 + 3*5 + 4*69) / 400 = 78.5; pass@4 = 100 - 13 = 87
        {
            'model': 'Claude Fable 5.2',
            'pass1': 78.5,
            'pass4': 87.0,
            'dist': [13, 3, 10, 5, 69],
            'cost': 7.73,
            'rollouts': 400,
            'harness': 'Claude Code',
        },
        # open-weight model the HF leaderboard lists (rounded 63.75 -> 63.8)
        {
            'model': 'Hy4',
            'pass1': 63.75,
            'pass4': 79.0,
            'dist': [21, 6, 14, 15, 44],
            'cost': 1.32,
            'rollouts': 400,
            'harness': 'Claude Code',
        },
        # no published cost: the cost result is left out, not set to 0
        {
            'model': 'GPT-5.6 Cyber',
            'pass1': 49.0,
            'pass4': 70.0,
            'dist': [30, 17, 13, 7, 33],
            'cost': None,
            'rollouts': 400,
            'harness': 'Codex',
        },
        # inconsistent row: dist disagrees with pass@1 -> a failure, never a record
        {
            'model': 'Broken',
            'pass1': 90.0,
            'pass4': 87.0,
            'dist': [13, 3, 10, 5, 69],
            'cost': 1.0,
            'rollouts': 400,
            'harness': 'OpenCode',
        },
    ],
}
HF = [
    {
        'model_id': 'tencent/Hy4',
        'value': 63.8,
        'notes': 'Claude Code harness, 4 rollouts per task',
    }
]


def _convert(tmp_path: Path):
    return adapter.convert_rows(
        PAYLOAD,
        HF,
        tmp_path / 'data' / 'cwe-bench',
        '1764800000.0',
        resolve=False,
    )


def test_counts_and_failure_accounting(tmp_path):
    result = _convert(tmp_path)
    assert result.total_records == 4
    assert len(result.records) == 3
    assert len(result.failures) == 1
    assert 'dist gives pass@1' in result.failures[0].reason


def test_hf_match_gives_repo_id_and_open_weights(tmp_path):
    logs = {
        o.eval_log.model_info.name: o.eval_log
        for o in _convert(tmp_path).records
    }
    hy4 = logs['Hy4'].model_info
    assert hy4.id == 'tencent/Hy4'
    assert hy4.additional_details['model_availability'] == 'open_weights'
    fable = logs['Claude Fable 5.2'].model_info
    assert fable.id == 'Claude Fable 5.2'
    assert fable.developer == 'unattributed'
    assert fable.additional_details['model_availability'] == 'unknown'


def test_scores_bounds_and_harness(tmp_path):
    logs = {
        o.eval_log.model_info.name: o.eval_log
        for o in _convert(tmp_path).records
    }
    results = logs['Claude Fable 5.2'].evaluation_results
    by_metric = {
        (
            r.metric_config.metric_id,
            (r.metric_config.metric_parameters or {}).get('k'),
        ): r
        for r in results
    }
    assert by_metric[('pass_at_k', 1)].score_details.score == 78.5
    assert by_metric[('pass_at_k', 4)].score_details.score == 87.0
    assert by_metric[('pass_at_k', 1)].metric_config.max_score == 100.0
    cost = by_metric[('cwe-bench.cost_per_rollout', None)]
    assert cost.metric_config.lower_is_better is True
    assert (
        by_metric[('pass_at_k', 1)].score_details.details[
            'tasks_solved_by_4_of_4'
        ]
        == '69'
    )
    harness = by_metric[
        ('pass_at_k', 1)
    ].generation_config.generation_args.agentic_eval_config
    assert harness.additional_details['agent_harness'] == 'Claude Code'


def test_missing_cost_is_omitted(tmp_path):
    logs = {
        o.eval_log.model_info.name: o.eval_log
        for o in _convert(tmp_path).records
    }
    ids = [
        r.metric_config.metric_id
        for r in logs['GPT-5.6 Cyber'].evaluation_results
    ]
    assert 'cwe-bench.cost_per_rollout' not in ids


def test_evaluation_id_is_stable(tmp_path):
    a = {
        o.eval_log.model_info.name: o.eval_log.evaluation_id
        for o in _convert(tmp_path).records
    }
    b = {
        o.eval_log.model_info.name: o.eval_log.evaluation_id
        for o in _convert(tmp_path / 'again').records
    }
    assert a == b

"""Offline tests for the CWE-bench v2 leaderboard adapter."""

import json
import re
from pathlib import Path

from every_eval_ever.adapters.cwe_bench import adapter

FIXTURE_DIR = Path(__file__).parent / 'data' / 'cwe_bench'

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


SNAPSHOT = {
    '_meta': {'registry_revision': 'abc123'},
    'models': {
        'Claude Fable 5.2': {
            'canonical_id': 'anthropic/claude-fable-5.2',
            'strategy': 'exact',
            'review_status': 'reviewed',
            'matched_value': 'Claude Fable 5.2',
            'org_id': 'anthropic',
            'open_weights': False,
        },
        'GPT-5.6 Cyber': {'canonical_id': None, 'strategy': 'no_match'},
    },
}


def _convert(tmp_path: Path, *, resolve=True, snapshot=SNAPSHOT):
    return adapter.convert_rows(
        PAYLOAD,
        HF,
        tmp_path / 'data' / 'cwe-bench',
        '1764800000.0',
        resolve=resolve,
        snapshot=snapshot,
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
    assert hy4.additional_details['model_id_source'] == 'hf_leaderboard'


def test_registry_canonical_id_for_a_known_display_name(tmp_path):
    result = _convert(tmp_path)
    out = {o.eval_log.model_info.name: o for o in result.records}
    fable = out['Claude Fable 5.2']
    info = fable.eval_log.model_info
    assert info.id == 'anthropic/claude-fable-5.2'
    assert info.name == 'Claude Fable 5.2'
    assert info.developer == 'anthropic'
    assert (fable.developer, fable.model_name) == (
        'anthropic',
        'claude-fable-5.2',
    )
    details = info.additional_details
    assert details['model_availability'] == 'closed_weights'
    assert details['model_id_source'] == 'eval-card-registry'
    assert details['model_registry_strategy'] == 'snapshot_exact'
    assert details['model_registry_review_status'] == 'reviewed'
    assert details['model_registry_revision'] == 'abc123'


def test_unresolved_name_is_slugged_and_marked_unverified(tmp_path):
    out = {o.eval_log.model_info.name: o for o in _convert(tmp_path).records}
    cyber = out['GPT-5.6 Cyber']
    info = cyber.eval_log.model_info
    assert info.id == 'unattributed/gpt-5.6-cyber'
    assert info.name == 'GPT-5.6 Cyber'
    assert info.developer == 'unattributed'
    assert (cyber.developer, cyber.model_name) == (
        'unattributed',
        'gpt-5.6-cyber',
    )
    details = info.additional_details
    assert details['model_availability'] == 'unknown'
    assert details['model_id_verified'] == 'false'
    assert details['model_registry_strategy'] == 'no_canonical'


def test_registry_disabled_never_uses_the_snapshot(tmp_path):
    out = {
        o.eval_log.model_info.name: o
        for o in _convert(tmp_path, resolve=False).records
    }
    info = out['Claude Fable 5.2'].eval_log.model_info
    assert info.id == 'unattributed/claude-fable-5.2'
    assert (
        info.additional_details['model_registry_strategy']
        == 'registry_disabled'
    )
    # The HF leaderboard is not the registry: its match still applies.
    assert out['Hy4'].eval_log.model_info.id == 'tencent/Hy4'


def test_model_slug_has_no_spaces_or_parentheses():
    assert adapter.model_slug('Qwen 3.8 Max (0902)') == 'qwen-3.8-max-0902'
    assert adapter.model_slug('Amazon Ergo 1.0') == 'amazon-ergo-1.0'
    assert adapter.model_slug('GPT-5.6 Cyber') == 'gpt-5.6-cyber'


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
        by_metric[('pass_at_k', 1)].score_details.additional_details[
            'tasks_solved_by_4_of_4'
        ]
        == '69'
    )
    harness = json.loads(
        by_metric[('pass_at_k', 1)].generation_config.additional_details[
            'agentic_eval_config'
        ]
    )
    assert harness['additional_details']['agent_harness'] == 'Claude Code'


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


def test_evaluation_id_ignores_revision_and_registry(tmp_path, monkeypatch):
    before = {
        o.eval_log.model_info.name: o.eval_log.evaluation_id
        for o in _convert(tmp_path).records
    }
    monkeypatch.setattr(adapter, 'SPACE_REVISION', 'f' * 40)
    after = {
        o.eval_log.model_info.name: o.eval_log.evaluation_id
        for o in _convert(tmp_path / 'again', resolve=False).records
    }
    assert before == after


def _fixture(name):
    return json.loads((FIXTURE_DIR / name).read_text(encoding='utf-8'))


def test_shipped_snapshot_matches_the_pinned_payload():
    """A Space revision bump must come with a refreshed registry snapshot."""
    payload = _fixture('results.json')
    snapshot = adapter.load_registry_snapshot()
    assert (
        snapshot['_meta']['space']
        == f'{adapter.SPACE}@{adapter.SPACE_REVISION}'
    )
    assert set(snapshot['models']) == {m['model'] for m in payload['models']}
    for name, entry in snapshot['models'].items():
        canonical = entry['canonical_id']
        if canonical is None:
            assert name in snapshot['_meta']['unresolved']
        else:
            assert '/' in canonical
            assert entry['review_status'] == 'reviewed'
            assert entry['strategy'] in ('exact', 'normalized')


def test_full_leaderboard_converts_to_portable_unique_paths(tmp_path):
    result = adapter.convert_rows(
        _fixture('results.json'),
        _fixture('hf_entries.json'),
        tmp_path / 'data' / 'cwe-bench',
        '1764800000.0',
    )
    assert result.total_records == 23
    assert len(result.records) == 23
    assert result.failures == []
    paths = [(o.developer, o.model_name) for o in result.records]
    assert len(set(paths)) == len(paths)
    # No spaces or parentheses anywhere in the datastore path.
    for developer, model in paths:
        assert re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', developer)
        assert re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', model)
    by_name = {o.eval_log.model_info.name: o for o in result.records}
    assert by_name['Amazon Ergo 1.0'].eval_log.model_info.id == (
        'unattributed/amazon-ergo-1.0'
    )
    assert by_name['Qwen 3.8 Max (0902)'].eval_log.model_info.id == (
        'unattributed/qwen-3.8-max-0902'
    )
    assert by_name['Muse Wonder'].eval_log.model_info.id == 'meta/muse-wonder'
    assert by_name['Mistral Large 4'].eval_log.model_info.id == (
        'mistralai/Mistral-Large-4-1T-A52B'
    )

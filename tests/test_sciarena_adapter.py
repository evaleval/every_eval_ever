"""SciArena leaderboard rows to EEE records."""

from __future__ import annotations

from every_eval_ever.adapters.sciarena import adapter


def _row(model_id: str) -> dict:
    return {
        'modelId': model_id,
        'rating': 1006.94,
        'num_battles': 1200,
        'rating_q025': 990.1,
        'rating_q975': 1020.3,
        'variance': 51.2,
        'rank': 20,
        'cost_per_100_calls_usd': 0.9986,
    }


def test_models_get_registry_ids_and_canonical_developers(tmp_path):
    result = adapter.convert_rows([_row('GLM-4.5')], tmp_path, '123')
    assert not result.failures
    record = result.records[0]
    info = record.eval_log.model_info
    assert (info.id, info.developer) == ('zai-org/GLM-4.5', 'zai')
    assert info.additional_details['raw_model_id'] == 'GLM-4.5'
    assert (record.developer, record.model_name) == ('zai-org', 'GLM-4.5')


def test_an_unknown_model_is_a_failure(tmp_path):
    result = adapter.convert_rows([_row('Mystery-1')], tmp_path, '123')
    assert result.records == []
    assert 'Mystery-1' in result.failures[0].reason


def test_elo_is_unbounded_and_rank_starts_at_one(tmp_path):
    log = (
        adapter.convert_rows([_row('GLM-4.5')], tmp_path, '123')
        .records[0]
        .eval_log
    )
    configs = {
        r.metric_config.metric_kind: r.metric_config
        for r in log.evaluation_results
    }
    assert {r.evaluation_name for r in log.evaluation_results} == {'sciarena'}
    assert (configs['elo'].min_score, configs['elo'].max_score) == (
        float('-inf'),
        float('inf'),
    )
    assert (configs['rank'].min_score, configs['rank'].max_score) == (
        1.0,
        float('inf'),
    )
    assert configs['rank'].metric_id == 'sciarena.rank'
    assert configs['cost'].max_score == float('inf')
    dumped = log.model_dump(exclude_none=True)
    assert all(
        'metric_type' not in r['metric_config']
        for r in dumped['evaluation_results']
    )

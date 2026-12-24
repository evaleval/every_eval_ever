"""Offline tests for the ForecastBench leaderboard adapter.

The fixture holds a few published rows of each board and the matching entries
of ForecastBench's model registry.
"""

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.forecastbench import adapter
from every_eval_ever.helpers import eval_card_registry as registry_mod
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file

DATA = Path(__file__).parent / 'data' / 'forecastbench'
FIXTURE = DATA / 'payload.json'
RETRIEVED = '1234567890.0'
OPUS = 'claude-opus-5-5-max-web-search-128k'
GPT = 'gpt-4.1-2025-04-14'


@pytest.fixture
def payload() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def _convert(payload, tmp_path, **kwargs):
    kwargs.setdefault('retrieved_timestamp', RETRIEVED)
    return adapter.convert_payload(
        payload, tmp_path / 'data' / adapter.COLLECTION, **kwargs
    )


def _log(result, name, board='tournament'):
    prefix = f'forecastbench/{board}__{name}/'
    for output in result.records:
        if output.eval_log.evaluation_id.startswith(prefix):
            return output.eval_log
    raise AssertionError(f'no converted log for {board} {name!r}')


def _config(log):
    return log.evaluation_results[0].generation_config


def _replace(payload, board, old, new):
    source = payload['boards'][board]
    assert old in source['csv']
    source['csv'] = source['csv'].replace(old, new)


def test_rows_convert_and_validate(payload, tmp_path):
    result = _convert(payload, tmp_path)

    assert result.total_records == 9
    assert len(result.records) == 7
    assert result.failures == []
    paths = adapter.save_evaluation_logs(result.records)
    for path in paths:
        report = validate_file(path)
        assert report.valid, report.errors
        assert not report.warnings


def test_a_whole_record_matches_the_frozen_one(payload, tmp_path):
    result = _convert(
        payload, tmp_path, registry=registry_mod.Registry(enabled=False)
    )

    found = _log(result, OPUS).model_dump(mode='json', exclude_none=True)
    assert found == json.loads((DATA / 'record.json').read_text('utf-8'))


def test_human_and_external_rows_are_excluded_with_a_reason(payload, tmp_path):
    reasons = [e.reason for e in _convert(payload, tmp_path).exclusions]

    assert len(reasons) == 2
    assert any('comparison row' in reason for reason in reasons)
    assert any('external team' in reason for reason in reasons)


def test_scores_intervals_and_counts_match_the_source(payload, tmp_path):
    log = _log(_convert(payload, tmp_path), OPUS)

    found = {
        result.evaluation_name: (
            result.score_details.score,
            result.score_details.uncertainty.confidence_interval.lower,
            result.score_details.uncertainty.confidence_interval.upper,
            result.score_details.uncertainty.num_samples,
        )
        for result in log.evaluation_results
    }
    assert found == {
        'forecastbench.tournament.overall': (66.2, 65.1, 67.3, 643),
        'forecastbench.tournament.dataset': (62.3, 61.2, 63.3, 490),
        'forecastbench.tournament.market': (70.6, 68.5, 72.7, 153),
    }
    metric = log.evaluation_results[0].metric_config
    assert (metric.min_score, metric.max_score) == (0.0, 100.0)
    assert metric.lower_is_better is False


def test_brier_index_agrees_with_the_published_brier_score(payload, tmp_path):
    for output in _convert(payload, tmp_path).records:
        for result in output.eval_log.evaluation_results:
            details = result.score_details
            brier = float(details.details['difficulty_adjusted_brier_score'])
            assert (1 - brier**0.5) * 100 == pytest.approx(
                details.score, abs=0.2
            )


def test_a_plain_name_means_a_different_prompt_on_each_board(payload, tmp_path):
    result = _convert(payload, tmp_path)
    tournament = _config(_log(result, GPT)).additional_details
    baseline = _config(_log(result, GPT, 'baseline')).additional_details

    assert tournament['prompt_variant'] == 'zero-shot-with-freeze-values'
    assert tournament['market_prompt_includes_crowd_forecast'] == 'true'
    assert baseline['prompt_variant'] == 'zero-shot'
    assert baseline['market_prompt_includes_crowd_forecast'] == 'false'


def test_run_settings_stay_out_of_the_model_id(payload, tmp_path):
    result = _convert(payload, tmp_path)
    log = _log(result, OPUS)

    assert log.model_info.id == 'anthropic/claude-opus-5-5'
    args = _config(log).generation_args
    assert args.max_tokens == 128000
    assert args.reasoning is True
    off = _log(result, 'gpt-6-sol-non-reasoning-web-search')
    assert off.model_info.id == 'openai/gpt-6-sol'
    assert _config(off).generation_args.reasoning is False
    # Options that say nothing about reasoning leave the field unset.
    assert _config(_log(result, GPT)).generation_args.reasoning is None


def test_prompt_variants_of_one_model_get_distinct_stable_ids(
    payload, tmp_path
):
    def ids(retrieved):
        result = _convert(payload, tmp_path, retrieved_timestamp=retrieved)
        return [output.eval_log.evaluation_id for output in result.records]

    assert ids('1.0') == ids('2.0')
    assert len(set(ids('1.0'))) == 7


def test_developer_is_canonicalized_unless_the_registry_is_off(
    payload, tmp_path
):
    name = 'qwen3-235b-a22b-fp8-tput'
    log = _log(_convert(payload, tmp_path), name)
    assert log.model_info.id == f'alibaba/{name}'
    assert log.model_info.additional_details['model_availability'] == (
        'open_weights'
    )

    off = registry_mod.Registry(enabled=False)
    log = _log(_convert(payload, tmp_path, registry=off), name)
    assert log.model_info.id == f'Qwen/{name}'


def test_an_unregistered_model_is_a_failure_not_a_guess(payload, tmp_path):
    _replace(payload, 'tournament', OPUS, 'mystery-model')
    result = _convert(payload, tmp_path)

    assert len(result.records) == 6
    assert 'mystery-model' in result.failures[0].reason
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


@pytest.mark.parametrize('interval', ['[-1.1, 1.1]', '[67.3, 65.1]', '—'])
def test_an_interval_that_misses_its_score_is_a_failure(
    payload, tmp_path, interval
):
    _replace(payload, 'tournament', '[65.1, 67.3]', interval)
    result = _convert(payload, tmp_path)

    assert len(result.failures) == 1
    assert 'Overall 95% CI' in result.failures[0].reason


def test_an_interval_may_end_at_its_score(payload, tmp_path):
    _replace(payload, 'tournament', '[65.1, 67.3]', '[66.2, 66.2]')

    assert _convert(payload, tmp_path).failures == []


def test_call_options_fill_the_generation_config():
    def args(**options):
        config = adapter._generation_config({'options': options}, 'scratchpad')
        return config.generation_args.model_dump(exclude_none=True)

    sampling = {'temperature': 0.0, 'top_p': 0.9, 'top_k': 5.0}
    assert args(**sampling) == sampling
    assert args(max_output_tokens=7) == {'max_tokens': 7}
    assert args(max_completion_tokens=8) == {'max_tokens': 8}
    assert args(thinking={'type': 'disabled'}) == {'reasoning': False}
    assert args(thinking={'type': 'enabled'}) == {'reasoning': True}
    assert args(reasoning_effort='none') == {'reasoning': False}
    assert args(reasoning={'effort': 'high'}) == {'reasoning': True}


def test_every_file_is_fetched_at_its_pinned_commit(monkeypatch):
    monkeypatch.setattr(
        adapter,
        '_latest_commit',
        lambda repo, path: {'commit': f'sha-of-{Path(path).stem}', 'date': ''},
    )
    monkeypatch.setattr(adapter, 'fetch_text', lambda url: url)
    fetched = adapter.fetch_payload(['tournament'])

    raw = 'https://raw.githubusercontent.com/forecastingresearch'
    assert fetched['boards']['tournament']['csv'] == (
        f'{raw}/forecastbench-datasets/sha-of-leaderboard_tournament/'
        'leaderboards/csv/leaderboard_tournament.csv'
    )
    assert fetched['registry']['model_runs'] == (
        f'{raw}/utils/sha-of-llm/utils/llm/model_runs.py'
    )
    assert fetched['registry']['model_registry'] == (
        f'{raw}/utils/sha-of-llm/utils/llm/model_registry.py'
    )


def test_replay_writes_records_and_an_exclusion_report(tmp_path):
    output = tmp_path / 'data' / adapter.COLLECTION
    report = tmp_path / 'report.json'
    code = adapter.main(
        [
            '--input-json', str(FIXTURE),
            '--output-dir', str(output),
            '--failure-report', str(report),
        ]
    )  # fmt: skip

    assert code == 0
    assert len(list(output.glob('*/*/*.json'))) == 7
    assert json.loads(report.read_text())['excluded_record_count'] == 2


def test_raw_payload_may_not_land_in_the_collection(tmp_path):
    with pytest.raises(SystemExit):
        adapter.main(
            [
                '--input-json', str(FIXTURE),
                '--output-dir', str(tmp_path),
                '--save-raw-json', str(tmp_path / 'raw.json'),
            ]
        )  # fmt: skip


def test_source_version_names_every_pinned_commit(monkeypatch, capsys):
    monkeypatch.setattr(
        adapter,
        '_latest_commit',
        lambda repo, path: {'commit': path.split('/')[-1], 'date': ''},
    )

    assert adapter.main(['--emit-source-version']) == 0
    assert capsys.readouterr().out.strip() == (
        'leaderboard_tournament.csv:leaderboard_baseline.csv:llm'
    )


def test_commit_lookup_sends_github_token_when_set(monkeypatch):
    seen = {}

    def fake_fetch(url, headers=None, **kwargs):
        seen.update(url=url, headers=headers)
        return [{'sha': 'e' * 40, 'commit': {'committer': {'date': 'day'}}}]

    monkeypatch.setattr(adapter, 'fetch_json', fake_fetch)
    monkeypatch.setenv('GITHUB_TOKEN', 'token-value')

    assert adapter._latest_commit('owner/repo', 'file.csv') == {
        'commit': 'e' * 40,
        'date': 'day',
    }
    assert seen['headers']['Authorization'] == 'Bearer token-value'
    assert seen['url'] == (
        'https://api.github.com/repos/owner/repo/commits'
        '?path=file.csv&per_page=1'
    )

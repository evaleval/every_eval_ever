"""Offline tests for the AutoRLBench leaderboard adapter.

The fixture is three rows of the published results file: a closed-weights
model, a model the source names without any developer, and a model whose
developer namespace the registry canonicalizes.
"""

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.autorlbench import adapter
from every_eval_ever.helpers import eval_card_registry as registry_mod
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file

FIXTURE = Path(__file__).parent / 'data' / 'autorlbench' / 'latest-results.json'
COMMIT = 'a52a7fd13383af30a870640721bfc08051c34658'
RETRIEVED = '1234567890.0'


@pytest.fixture
def payload() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def _convert(payload, tmp_path, **kwargs):
    kwargs.setdefault('retrieved_timestamp', RETRIEVED)
    return adapter.convert_payload(
        payload, tmp_path / 'data' / adapter.COLLECTION, COMMIT, **kwargs
    )


def _log(result, model_name):
    for output in result.records:
        if output.eval_log.model_info.name == model_name:
            return output.eval_log
    raise AssertionError(f'no converted log for {model_name!r}')


def test_rows_convert_and_validate(payload, tmp_path):
    result = _convert(payload, tmp_path)

    assert result.total_records == 3
    assert len(result.records) == 2
    paths = adapter.save_evaluation_logs(result.records)
    assert len(paths) == 2
    for path in paths:
        report = validate_file(path)
        assert report.valid, report.errors


def test_three_tiers_as_published(payload, tmp_path):
    log = _log(_convert(payload, tmp_path), 'GPT-6.3-Astra')

    by_name = {r.evaluation_name: r for r in log.evaluation_results}
    assert list(by_name) == [
        'autorlbench.issue',
        'autorlbench.solution',
        'autorlbench.overall',
    ]
    issue = by_name['autorlbench.issue'].score_details
    assert issue.score == pytest.approx(17 / 51)
    assert issue.uncertainty.standard_error.value == pytest.approx(0.0604990)
    # pass@3, so more than the 17 the average amounts to.
    assert issue.details['tasks_passed_in_any_round'] == '21'
    assert issue.details['tier_tasks'] == '51'
    overall = by_name['autorlbench.overall'].score_details
    assert overall.score == pytest.approx((17 / 51 + 5.5 / 17) / 2)
    assert overall.uncertainty.standard_error.value == pytest.approx(0.0564428)
    assert overall.details['aggregation_level'] == 'overall'
    for result in log.evaluation_results:
        assert result.metric_config.metric_id.startswith('autorlbench.')
        assert result.metric_config.max_score == 1.0


def test_identity_is_stable_and_names_agent_protocol_and_commit(
    payload, tmp_path
):
    first = _log(_convert(payload, tmp_path), 'GPT-6.3-Astra')
    again = _log(
        _convert(payload, tmp_path, retrieved_timestamp='99.0'),
        'GPT-6.3-Astra',
    )

    assert first.evaluation_id == again.evaluation_id
    assert first.evaluation_id == (
        'autorlbench/codex__gpt-6.3-astra/'
        f'autorlbench-issue-v2-strict-20261206@{COMMIT[:12]}'
    )
    assert first.model_info.additional_details['agent_name'] == 'Codex'
    assert first.model_info.additional_details['model_availability'] == (
        'closed_weights'
    )


def test_developer_namespace_is_canonicalized(payload, tmp_path):
    log = _log(_convert(payload, tmp_path), 'Qwen4-Max')

    assert log.model_info.developer == 'alibaba'
    assert log.model_info.id == 'alibaba/qwen4-max'
    # Not every model of the family is open, so availability is not guessed.
    assert log.model_info.additional_details['model_availability'] == (
        'unknown'
    )


def test_registry_off_keeps_the_source_namespace(payload, tmp_path):
    registry = registry_mod.Registry(enabled=False)
    log = _log(_convert(payload, tmp_path, registry=registry), 'Qwen4-Max')

    assert log.model_info.developer == 'Qwen'


def test_a_model_without_a_developer_is_a_failure_not_a_guess(
    payload, tmp_path
):
    result = _convert(payload, tmp_path)

    assert [f.source_ref for f in result.failures] == ['leaderboard row 2']
    assert result.failures[0].source_record['model'] == 'HY4'
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def test_placeholder_standard_errors_are_left_out(payload, tmp_path):
    payload['leaderboard'][0].update(issue_se=0.0, solution_se=0.0)
    # Zero spread is real when every task failed.
    payload['leaderboard'][2].update(
        issue=0.0, issue_pass=0, issue_se=0.0, overall=0.5 / 17 / 2
    )

    result = _convert(payload, tmp_path)

    issue, solution, overall = _log(result, 'GPT-6.3-Astra').evaluation_results
    assert issue.score_details.uncertainty is None
    assert solution.score_details.uncertainty is None
    assert overall.score_details.uncertainty is not None
    failed = _log(result, 'Qwen4-Max').evaluation_results[0].score_details
    assert failed.uncertainty.standard_error.value == 0


@pytest.mark.parametrize(
    ('changes', 'reason'),
    [
        ({'overall': 0.9}, 'overall is 0.9 but the mean of its tiers'),
        ({'issue': 0.0}, 'issue is 0.0 but 21 tasks passed'),
        ({'issue_pass': 0}, 'but 0 tasks passed'),
        ({'issue_pass': 52}, '52 passes out of 51 tasks'),
        ({'issue_se': -0.1}, 'issue_se must not be negative'),
        ({'issue_se': None}, 'issue_se'),
    ],
)
def test_a_row_that_contradicts_itself_is_rejected(
    payload, tmp_path, changes, reason
):
    payload['leaderboard'][0].update(changes)

    result = _convert(payload, tmp_path)

    assert len(result.records) == 1
    assert reason in result.failures[0].reason


def test_the_older_pooled_scoring_is_rejected(payload, tmp_path):
    payload['leaderboard'][0] = {
        'model': 'GPT-6.3-Astra',
        'agent': 'Codex',
        'issue_pass': 27,
        'issue_tasks': 52,
        'solution_pass': 10,
        'solution_tasks': 19,
        'issue': 0.5192307692,
        'solution': 0.5263157894736842,
        'overall': 0.5211267606,
        'rank': 1,
    }

    result = _convert(payload, tmp_path)

    assert result.failures[0].source_ref == 'leaderboard row 1'


def test_source_version_follows_the_published_digest(payload):
    token = adapter.source_version(payload)
    assert token.startswith('autorlbench-issue-v2-strict-20261206:2026-12-24:')

    payload['metadata']['source_sha256'] = 'changed'
    assert adapter.source_version(payload).endswith(':changed')


def test_replay_needs_the_commit(tmp_path):
    with pytest.raises(SystemExit):
        adapter.parse_args(['--input-json', str(FIXTURE)])


def test_main_replays_a_saved_file(tmp_path):
    out = tmp_path / 'data' / adapter.COLLECTION
    with pytest.raises(SourceRecordsError):
        adapter.main(
            [
                '--input-json',
                str(FIXTURE),
                '--commit',
                COMMIT,
                '--output-dir',
                str(out),
            ]
        )
    assert len(list(out.glob('*/*/*.json'))) == 2


def test_resolve_commit_sends_github_token_when_set(monkeypatch):
    seen = {}

    def fake_fetch(url, headers=None, **kwargs):
        seen['headers'] = headers
        return [{'sha': 'e' * 40}]

    monkeypatch.setattr(adapter, 'fetch_json', fake_fetch)
    monkeypatch.setenv('GITHUB_TOKEN', 'token-value')

    assert adapter.resolve_commit('main') == 'e' * 40
    assert seen['headers']['Authorization'] == 'Bearer token-value'

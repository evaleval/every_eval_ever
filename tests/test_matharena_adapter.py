"""Offline tests for the MathArena adapter.

The fixture is a snapshot cut from a live fetch: AIME 2026 (final answers) for
five model configurations, one of which skipped six problems, and USAMO 2026
(proofs) for two. Expected scores and intervals are the ones matharena.ai
showed for the same data.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from every_eval_ever.adapters.matharena import adapter
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file

FIXTURE = Path(__file__).parent / 'data' / 'matharena' / 'snapshot.json'


@pytest.fixture
def snapshot() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def _convert(snapshot, tmp_path, **kwargs):
    return adapter.convert_snapshot(
        snapshot, tmp_path / 'data' / adapter.COLLECTION, **kwargs
    )


def _log(result, competition, model_config):
    for output in result.records:
        log = output.eval_log
        config = log.evaluation_results[0].generation_config
        if (
            log.evaluation_results[0].evaluation_name
            == f'matharena.{competition}'
            and config.additional_details['model_config'] == model_config
        ):
            return log
    raise AssertionError(f'no log for {competition} {model_config}')


def test_records_convert_and_validate(snapshot, tmp_path):
    result = _convert(snapshot, tmp_path)

    assert result.total_records == 7
    assert len(result.records) == 6
    for path in adapter.save_evaluation_logs(result.records):
        report = validate_file(path)
        assert report.valid, report.errors


@pytest.mark.parametrize(
    'competition, model_config, score, interval',
    [
        ('aime_2026', 'openai/gpt-55', 100.00, 0.00),
        ('aime_2026', 'anthropic/opus_46', 96.67, 3.21),
        ('aime_2026', 'deepseek/deepseek_v32_dec', 94.17, 4.19),
        ('aime_2026', 'gemini/gemini-36-flash', 96.67, 4.54),
        ('usamo_2026', 'openai/gpt-55', 98.21, 5.30),
        ('usamo_2026', 'anthropic/opus_46', 47.02, 19.97),
    ],
)
def test_scores_and_intervals_match_the_site(
    snapshot, tmp_path, competition, model_config, score, interval
):
    log = _log(_convert(snapshot, tmp_path), competition, model_config)
    details = log.evaluation_results[0].score_details

    assert round(details.score, 2) == score
    assert round(1.96 * details.uncertainty.standard_error.value, 2) == interval


def test_proof_competition_uses_the_proof_metric(snapshot, tmp_path):
    log = _log(_convert(snapshot, tmp_path), 'usamo_2026', 'openai/gpt-55')
    result = log.evaluation_results[0]

    assert result.metric_config.metric_id == 'matharena.proof_score'
    assert result.score_details.details['problems'] == '6'
    assert result.score_details.details['attempts'] == '24'
    assert result.source_data.hf_repo == 'MathArena/usamo_2026_outputs'


def test_proof_attempt_averages_the_judges_that_graded_it(tmp_path):
    """USAMO 2025 and IMO 2025 have two judges, and matharena.ai shows their
    mean; a judge that left no points does not pull the attempt down."""
    duckdb = pytest.importorskip('duckdb')
    parquet = str(tmp_path / 'outputs.parquet')
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT 'm' AS model_config, 'M' AS model_name, *,
                   0.0 AS cost, 0 AS output_tokens, 0 AS input_tokens
            FROM (VALUES
                (1, 0, 7.0, 7.0, 0.0, 7.0),
                (2, 0, 7.0, 7.0, NULL, NULL),
                (3, 0, NULL, NULL, NULL, NULL),
                (4, 0, 7.0, 7.0, 5.0, 10.0)
            ) AS t(problem_idx, idx_answer,
                   points_judge_1, max_points_judge_1,
                   points_judge_2, max_points_judge_2)
        ) TO '{parquet}' (FORMAT parquet)
        """
    )

    def scores(judges):
        rows = con.execute(
            adapter._aggregate_query([parquet], judges)
        ).fetchall()
        return {row[2]: row[5] for row in rows}

    # Problem 4: each judge counts the same, whatever its maximum.
    both = {'1': 0.5, '2': 1.0, '3': 0.0, '4': 0.75}
    assert scores(['judge_1', 'judge_2']) == both
    assert scores(['judge_1']) == {'1': 1.0, '2': 1.0, '3': 0.0, '4': 1.0}


def _fetch_local(tmp_path, columns):
    """Run fetch_dataset on a one-attempt parquet file with these columns."""
    duckdb = pytest.importorskip('duckdb')
    con = duckdb.connect()
    selected = ', '.join(
        f'{value} AS {name}' for name, value in columns.items()
    )
    con.execute(
        f"""
        COPY (
            SELECT 'm' AS model_config, 'M' AS model_name, 1 AS problem_idx,
                   0 AS idx_answer, 0.0 AS cost, 0 AS output_tokens,
                   0 AS input_tokens, {selected}
        ) TO '{tmp_path}/outputs.parquet' (FORMAT parquet)
        """
    )
    dataset_id = 'MathArena/usamo_2025_outputs'

    def local(text):
        return text.replace(f'hf://datasets/{dataset_id}@abc', str(tmp_path))

    info = SimpleNamespace(
        siblings=[SimpleNamespace(rfilename='outputs.parquet')],
        sha='abc',
        card_data=None,
        last_modified=None,
    )
    return adapter.fetch_dataset(
        SimpleNamespace(dataset_info=lambda _: info),
        SimpleNamespace(
            execute=lambda query, params=(): con.execute(
                local(query), [local(param) for param in params]
            )
        ),
        dataset_id,
    )


JUDGE_1 = {'points_judge_1': 7.0, 'max_points_judge_1': 7.0}
JUDGE_2 = {'points_judge_2': 0.0, 'max_points_judge_2': 7.0}


@pytest.mark.parametrize(
    'columns, kind, score',
    [
        ({'correct': True}, 'final_answer', 1.0),
        ({'correct': 0.25, **JUDGE_1}, 'proof', 1.0),
        ({'correct': 0.25, **JUDGE_1, **JUDGE_2}, 'proof', 0.5),
        ({'correct': 0.25, **JUDGE_1, 'points_judge_2': 0.0}, 'proof', 1.0),
    ],
    ids=['final answer', 'one judge', 'two judges', 'second has no maximum'],
)
def test_fetch_finds_the_judges(tmp_path, columns, kind, score):
    dataset = _fetch_local(tmp_path, columns)

    assert dataset['kind'] == kind
    assert [row['score_sum'] for row in dataset['rows']] == [score]


def test_fetch_rejects_a_proof_dataset_without_any_maximum(tmp_path):
    with pytest.raises(ValueError, match='maximum points'):
        _fetch_local(tmp_path, {'correct': 1.0, 'points_judge_1': 7.0})


def test_model_released_after_the_competition_is_flagged(snapshot, tmp_path):
    result = _convert(snapshot, tmp_path)
    gpt = _log(result, 'usamo_2026', 'openai/gpt-55')
    opus = _log(result, 'usamo_2026', 'anthropic/opus_46')

    flag = 'model_released_after_competition'
    assert gpt.evaluation_results[0].score_details.details[flag] == 'true'
    assert opus.evaluation_results[0].score_details.details[flag] == 'false'
    source = gpt.evaluation_results[0].source_data.additional_details
    assert source['competition_date'] == '2026-03-22'


def test_incomplete_model_fails_instead_of_being_scored(snapshot, tmp_path):
    result = _convert(snapshot, tmp_path)

    assert len(result.failures) == 1
    failure = result.failures[0]
    assert failure.source_ref == 'MathArena/aime_2026_outputs qwen/qwen3.5_4b'
    assert 'attempted 24 of 30 problems' in failure.reason


def test_api_alias_and_route_prefix_are_resolved(snapshot, tmp_path):
    result = _convert(snapshot, tmp_path)
    deepseek = _log(result, 'aime_2026', 'deepseek/deepseek_v32_dec')
    gemini = _log(result, 'aime_2026', 'gemini/gemini-36-flash')

    assert deepseek.model_info.name == 'DeepSeek-v3.2'
    assert deepseek.model_info.id == 'deepseek/deepseek-v3.2'
    setting = deepseek.evaluation_results[0].generation_config
    assert setting.additional_details['model_setting'] == 'Think'
    assert gemini.model_info.name == 'gemini-3.6-flash'
    assert gemini.model_info.id == 'google/gemini-3.6-flash'


def test_weights_and_licence_come_from_the_source(snapshot, tmp_path):
    result = _convert(snapshot, tmp_path)
    deepseek = _log(result, 'aime_2026', 'deepseek/deepseek_v32_dec')
    opus = _log(result, 'aime_2026', 'anthropic/opus_46')

    availability = 'model_availability'
    assert (
        deepseek.model_info.additional_details[availability] == 'open_weights'
    )
    assert opus.model_info.additional_details[availability] == 'closed_weights'
    source = opus.source_metadata.additional_details
    assert source['outputs_license'] == 'cc-by-nc-sa-4.0'


@pytest.mark.parametrize(
    'dataset_id, expected',
    [
        ('MathArena/aime_2026_outputs', 'aime_2026'),
        ('MathArena/arxivmath-1026_outputs', 'arxivmath-1026'),
        ('MathArena/arxivmath-training_outputs', None),
        ('MathArena/brokenarxiv-training_outputs_original', None),
        ('MathArena/aime_2026', None),
        ('someone/aime_2026_outputs', None),
    ],
)
def test_competition_name(dataset_id, expected):
    assert adapter.competition_name(dataset_id) == expected


def test_main_replays_a_snapshot_and_reports_the_failure(tmp_path):
    output_dir = tmp_path / 'data' / adapter.COLLECTION
    report = tmp_path / 'failures.json'

    with pytest.raises(SourceRecordsError):
        adapter.main(
            [
                '--input-json',
                str(FIXTURE),
                '--output-dir',
                str(output_dir),
                '--failure-report',
                str(report),
                '--no-registry-resolve',
            ]
        )

    assert len(list(output_dir.rglob('*.json'))) == 6
    assert json.loads(report.read_text())['failed_record_count'] == 1


def test_source_version_changes_with_a_dataset_revision(snapshot):
    before = adapter.source_version(snapshot)
    snapshot['datasets'][0]['revision'] = '0' * 40

    assert adapter.source_version(snapshot) != before


def test_model_without_a_config_takes_the_outputs_name(snapshot, tmp_path):
    del snapshot['models']['anthropic/opus_46']
    log = _log(_convert(snapshot, tmp_path), 'aime_2026', 'anthropic/opus_46')
    details = log.model_info.additional_details

    assert log.model_info.name == 'Claude-Opus-4.6'
    assert log.model_info.id == 'anthropic/claude-opus-4.6'
    assert details['model_id_source'] == 'matharena_outputs_model_name'
    assert details['model_availability'] == 'unknown'
    config = log.evaluation_results[0].generation_config.additional_details
    assert config['model_setting'] == 'High'


def test_each_problem_counts_once_when_attempts_are_uneven():
    problems = [
        {
            'attempts': 4,
            'runs': 4,
            'score_sum': 4.0,
            'cost': 0.0,
            'output_tokens': 0,
        },
        {
            'attempts': 2,
            'runs': 4,
            'score_sum': 0.0,
            'cost': 0.0,
            'output_tokens': 0,
        },
    ]
    stats = adapter.score_stats(problems)

    assert stats['score'] == 50.0
    assert stats['attempts'] == 6
    assert stats['min_attempts'] == 2
    assert round(stats['standard_error'], 4) == round(
        100 * (0.25 / 6) ** 0.5, 4
    )


def test_generation_args_and_reasoning_fields(snapshot, tmp_path):
    result = _convert(snapshot, tmp_path)
    opus = _log(result, 'aime_2026', 'anthropic/opus_46')
    gpt = _log(result, 'aime_2026', 'openai/gpt-55')
    deepseek = _log(result, 'aime_2026', 'deepseek/deepseek_v32_dec')

    opus_gen = opus.evaluation_results[0].generation_config
    assert opus_gen.generation_args.reasoning is True
    assert opus_gen.generation_args.max_tokens == 128000
    assert opus_gen.additional_details['reasoning_effort'] == 'high'
    assert opus_gen.additional_details['thinking_budget'] == '120000'

    gpt_gen = gpt.evaluation_results[0].generation_config
    assert gpt_gen.generation_args.reasoning is True
    assert gpt_gen.generation_args.max_tokens == 128000

    ds_gen = deepseek.evaluation_results[0].generation_config
    assert ds_gen.generation_args.reasoning is None
    ds_details = ds_gen.additional_details or {}
    assert 'reasoning_effort' not in ds_details
    assert 'thinking_budget' not in ds_details


@pytest.mark.parametrize(
    'config, expected',
    [
        ({'thinking': {'type': 'disabled'}}, (False, None, None)),
        ({'reasoning': {'effort': 'none'}}, (False, 'none', None)),
        ({'reasoning': False}, (False, None, None)),
        (
            {'reasoning': {'effort': 'high', 'max_tokens': 16000}},
            (True, 'high', '16000'),
        ),
        ({'reasoning_effort': 'medium'}, (True, 'medium', None)),
        ({'model_reasoning_effort': 'max'}, (True, 'max', None)),
        ({'extra_body': {'reasoning': {'enabled': True}}}, (True, None, None)),
        (
            {'extra_body': {'chat_template_kwargs': {'enable_thinking': True}}},
            (True, None, None),
        ),
        (
            {
                'extra_body': {
                    'chat_template_kwargs': {'enable_thinking': False}
                }
            },
            (False, None, None),
        ),
        (
            {
                'reasoning': False,
                'extra_body': {'reasoning': {'enabled': True}},
            },
            (False, None, None),
        ),
        (
            {
                'reasoning': False,
                'thinking': {'type': 'enabled', 'budget_tokens': 8000},
            },
            (False, None, '8000'),
        ),
        (
            {
                'reasoning': {'effort': 'high', 'max_tokens': 16000},
                'thinking': {'type': 'disabled', 'budget_tokens': 8000},
            },
            (True, 'high', '16000'),
        ),
        ({'output_config': {'effort': 'high'}}, (True, 'high', None)),
        ({'output_config': {'effort': 'none'}}, (False, 'none', None)),
        ({'thinking': {'thinking_level': 'high'}}, (True, 'high', None)),
        ({'thinking': {'thinking_level': 'off'}}, (False, 'off', None)),
        ({}, (None, None, None)),
    ],
)
def test_reasoning_fields_variants(config, expected):
    assert adapter._reasoning_fields(config) == expected


def test_resolve_commit_uses_ls_remote_before_the_api(monkeypatch):
    head = 'a' * 40
    tag = 'b' * 40

    class Done:
        stdout = f'{head}\trefs/heads/main\n{tag}\trefs/tags/v1^{{}}\n'

    monkeypatch.setattr(adapter.subprocess, 'run', lambda *a, **k: Done())
    monkeypatch.setattr(
        adapter, 'fetch_json', lambda *a, **k: pytest.fail('API called')
    )

    assert adapter.resolve_commit('main') == head
    assert adapter.resolve_commit('v1') == tag
    assert adapter.resolve_commit('c' * 40) == 'c' * 40


def test_resolve_commit_falls_back_to_the_api_with_a_token(monkeypatch):
    def no_git(*args, **kwargs):
        raise OSError('git not installed')

    seen = {}

    def fake_fetch(url, headers=None, **kwargs):
        seen['headers'] = headers
        return {'sha': 'd' * 40}

    monkeypatch.setattr(adapter.subprocess, 'run', no_git)
    monkeypatch.setattr(adapter, 'fetch_json', fake_fetch)
    monkeypatch.setenv('GITHUB_TOKEN', 'token-value')

    assert adapter.resolve_commit('main') == 'd' * 40
    assert seen['headers']['Authorization'] == 'Bearer token-value'

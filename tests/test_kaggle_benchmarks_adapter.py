"""Offline tests for the Kaggle Benchmarks leaderboard adapter.

Fixtures are trimmed copies of live leaderboard rows: a percentage task with a
symmetric interval (``openai/simpleqa``), an Elo-style rating with an uneven
interval beside a count task (``kaggle/game-arena``), a ``percentages`` task
with negative values (``kaggle/werewolf``), and a row with boolean and
missing results. Registry answers are injected, never fetched.
"""

import json
import subprocess
import sys

import pytest

from every_eval_ever.adapters.kaggle_benchmarks import adapter
from every_eval_ever.helpers import eval_card_registry as registry_mod
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file

RETRIEVED = '1700000000.0'
DATE = '2026-11-24T16:04:29.0217464Z'


def _numeric(value, ci=None, uneven=None, sd=None):
    payload = {
        'value': value,
        'hasConfidenceInterval': ci is not None,
        'confidenceInterval': ci or 0.0,
        'hasUnevenConfidenceInterval': uneven is not None,
        'hasStandardDeviation': sd is not None,
        'standardDeviation': sd or 0.0,
    }
    if uneven is not None:
        payload['unevenConfidenceInterval'] = uneven
    return payload


def _task(name, display, numeric=None, boolean=None, slug=''):
    result = {
        'hasNumericResult': numeric is not None,
        'hasBooleanResult': boolean is not None,
        'booleanResult': bool(boolean),
        'evaluationDate': DATE,
        'resultCase': (
            'numericResult'
            if numeric is not None
            else 'booleanResult'
            if boolean is not None
            else 'none'
        ),
    }
    if numeric is not None:
        result['numericResult'] = numeric
        result['numericResultNullable'] = numeric
    return {
        'benchmarkTaskName': name,
        'benchmarkTaskSlug': slug,
        'taskVersion': 1,
        'displayType': display,
        'result': result,
    }


def _row(slug, name, tasks, config='', agent='', harness=''):
    return {
        'modelVersionName': name,
        'modelVersionSlug': slug,
        'candidateClass': (
            'agent'
            if agent
            else 'modelVersionConfig'
            if config
            else 'modelVersion'
        ),
        'modelVersionConfigName': config,
        'modelVersionConfigSlug': config.lower().replace(' ', '-'),
        'agentName': agent,
        'agentSlug': agent.lower().replace(' ', '-'),
        'harnessName': harness,
        'harnessSlug': harness.lower().replace(' ', '-'),
        'taskResults': tasks,
    }


SIMPLEQA = {
    'rows': [
        _row(
            'gemini-3.1-pro-preview',
            'Gemini 3.1 Pro Preview',
            [
                _task(
                    'simpleqa_task',
                    'percentages',
                    _numeric(0.7476481655691438, ci=0.0138557380918974),
                    slug='/benchmarks/tasks/benchmarkler/simpleqa-task',
                )
            ],
        ),
        _row(
            'claude-opus-4-6-default',
            'Claude Opus 4.6',
            [_task('simpleqa_task', 'percentages', _numeric(0.41))],
            config='Claude Opus 4.6 High Reasoning',
        ),
    ]
}

GAME_ARENA = {
    'rows': [
        _row(
            'gemini-4-neon',
            'Gemini 4 Neon',
            [
                _task(
                    'Score',
                    'counts',
                    _numeric(
                        682.0139762370267,
                        uneven={
                            'plus': 6.445601478865342,
                            'minus': 7.145696263834111,
                        },
                    ),
                ),
                _task('Matches Played', 'counts', _numeric(7024.0)),
            ],
        ),
        _row(
            'deepseek-v3.2',
            'DeepSeek V3.2',
            [
                # the lowest-rated model is anchored at 0 and keeps its CI
                _task(
                    'Score',
                    'counts',
                    _numeric(0.0, uneven={'plus': 24.7, 'minus': 28.7}),
                ),
                _task('Matches Played', 'counts', _numeric(438.0)),
            ],
        ),
    ]
}

WEREWOLF = {
    'rows': [
        _row(
            'gpt-5-2025-08-07',
            'GPT-5',
            [_task('Equilibrium Rating', 'percentages', _numeric(0.00078))],
        ),
        _row(
            'grok-4-0709',
            'Grok 4',
            [_task('Equilibrium Rating', 'percentages', _numeric(-0.064))],
        ),
    ]
}

MIXED = {
    'rows': [
        _row(
            'claude-haiku-4-5-20251001',
            'Claude Haiku 4.5',
            [
                _task('(Overall)', 'rawValues', _numeric(53.3)),
                _task('Liar Paradox', 'rawValues', boolean=True),
                _task('Goat Riddle', 'rawValues', boolean=False),
                _task('Missing Task', 'rawValues'),
            ],
            config='Claude Haiku 4.5 Max Reasoning',
            agent='Claude Code 2.1 (Claude Haiku 4.5 Max Reasoning)',
            harness='Claude Code',
        ),
        _row(
            'gemini-2.5-pro',
            'Gemini 2.5 Pro',
            [_task('Missing Task', 'rawValues')],
        ),
        _row(
            'mystery-model-9',
            'Mystery 9',
            [_task('A', 'counts', _numeric(1.0))],
        ),
    ]
}

ELO = {
    'canonical_id': 'elo',
    'raw_value': 'elo',
    'strategy': 'exact',
    'confidence': 1.0,
    'review_status': 'reviewed',
    'record': {'id': 'elo', 'lower_is_better': False},
}
SIMPLEQA_BENCHMARK = {
    'canonical_id': 'simpleqa',
    'raw_value': 'simpleqa',
    'strategy': 'exact',
    'confidence': 1.0,
    'review_status': 'reviewed',
}


def _convert(payloads, tmp_path, resolutions=None, retrieved=RETRIEVED):
    return adapter.convert_benchmarks(
        payloads,
        tmp_path / 'data' / adapter.COLLECTION,
        retrieved,
        resolutions or adapter.Resolutions(),
        registry_mod.Registry(),
        {'kaggle/game-arena': {'Score'}},
    )


def _log(result, slug, benchmark):
    for output in result.records:
        log = output.eval_log
        details = log.model_info.additional_details
        if (
            details['kaggle_model_version_slug'] == slug
            and log.source_metadata.additional_details['kaggle_benchmark']
            == benchmark
        ):
            return log
    raise AssertionError(f'no log for {slug} on {benchmark}')


def test_percentage_task_is_bounded_with_absolute_interval(tmp_path):
    result = _convert(
        {'openai/simpleqa': SIMPLEQA},
        tmp_path,
        adapter.Resolutions(benchmarks={'simpleqa': SIMPLEQA_BENCHMARK}),
    )
    assert not result.failures
    log = _log(result, 'gemini-3.1-pro-preview', 'openai/simpleqa')

    assert log.source_metadata.source_type.value == 'documentation'
    assert log.source_metadata.evaluator_relationship.value == 'third_party'
    assert log.model_info.id == 'google/gemini-3.1-pro-preview'
    assert log.model_info.developer == 'google'
    assert log.model_info.additional_details['model_registry_strategy'] == (
        'unresolved'
    )
    (res,) = log.evaluation_results
    # a single-task board is reported under the resolved benchmark id
    assert res.evaluation_name == 'simpleqa'
    assert res.source_data.additional_details['benchmark_registry_id'] == (
        'simpleqa'
    )
    assert res.source_data.url == [
        'https://www.kaggle.com/benchmarks/openai/simpleqa'
    ]
    assert res.source_data.additional_details['kaggle_task_url'] == (
        'https://www.kaggle.com/benchmarks/tasks/benchmarkler/simpleqa-task'
    )
    mc = res.metric_config
    assert (mc.min_score, mc.max_score) == (0.0, 1.0)
    assert mc.score_type.value == 'continuous'
    assert mc.metric_unit == 'proportion'
    assert mc.metric_id == adapter.TASK_METRIC_ID
    assert mc.additional_details['polarity'] == 'unknown'
    assert res.score_details.score == pytest.approx(0.7476481655691438)
    ci = res.score_details.uncertainty.confidence_interval
    assert ci.lower == pytest.approx(0.7476481655691438 - 0.0138557380918974)
    assert ci.upper == pytest.approx(0.7476481655691438 + 0.0138557380918974)
    assert ci.confidence_level is None
    assert res.evaluation_timestamp == log.evaluation_timestamp
    assert float(log.evaluation_timestamp) == pytest.approx(1795536269.021746)


def test_default_config_suffix_stays_out_of_the_model_identity(tmp_path):
    result = _convert({'openai/simpleqa': SIMPLEQA}, tmp_path)
    log = _log(result, 'claude-opus-4-6-default', 'openai/simpleqa')

    assert log.model_info.id == 'anthropic/claude-opus-4-6'
    assert log.model_info.name == 'Claude Opus 4.6'
    gen = log.evaluation_results[0].generation_config.additional_details
    assert gen['kaggle_model_config'] == 'default'
    assert gen['kaggle_model_config_name'] == 'Claude Opus 4.6 High Reasoning'


def test_rating_task_uses_registry_elo_with_unknown_bounds(tmp_path):
    result = _convert(
        {'kaggle/game-arena': GAME_ARENA},
        tmp_path,
        adapter.Resolutions(metrics={'elo': ELO}),
    )
    assert not result.failures
    log = _log(result, 'gemini-4-neon', 'kaggle/game-arena')
    score, matches = log.evaluation_results

    assert score.evaluation_name == 'kaggle/game-arena.Score'
    assert score.source_data.additional_details['parent_benchmark'] == (
        'kaggle/game-arena'
    )
    assert score.metric_config.metric_id == 'elo'
    assert score.metric_config.lower_is_better is False
    assert 'polarity' not in score.metric_config.additional_details
    assert matches.metric_config.metric_id == adapter.TASK_METRIC_ID
    for res in (score, matches):
        mc = res.metric_config
        assert mc.score_type is None
        assert mc.min_score is None and mc.max_score is None
        assert mc.additional_details['bounds_status'] == 'unknown'
        assert mc.additional_details['kaggle_display_type'] == 'counts'
    ci = score.score_details.uncertainty.confidence_interval
    assert ci.lower == pytest.approx(682.0139762370267 - 7.145696263834111)
    assert ci.upper == pytest.approx(682.0139762370267 + 6.445601478865342)
    assert score.score_details.details['kaggle_ci_minus'] == (
        '7.145696263834111'
    )
    assert matches.score_details.uncertainty is None

    anchored = _log(result, 'deepseek-v3.2', 'kaggle/game-arena')
    assert anchored.evaluation_results[0].score_details.score == 0.0
    assert anchored.evaluation_results[0].score_details.uncertainty


def test_rating_task_without_a_resolved_elo_metric_is_marked(tmp_path):
    result = _convert({'kaggle/game-arena': GAME_ARENA}, tmp_path)
    score = _log(result, 'gemini-4-neon', 'kaggle/game-arena')
    details = score.evaluation_results[0].metric_config.additional_details
    assert details['rating_metric_registry_strategy'] == 'unresolved'
    assert details['bounds_status'] == 'unknown'


def test_percentages_outside_unit_interval_drop_bounds_for_whole_task(
    tmp_path,
):
    result = _convert({'kaggle/werewolf': WEREWOLF}, tmp_path)
    assert not result.failures
    for slug in ('gpt-5-2025-08-07', 'grok-4-0709'):
        (res,) = _log(result, slug, 'kaggle/werewolf').evaluation_results
        assert res.metric_config.max_score is None
        assert res.metric_config.additional_details['bounds_status'] == (
            'unknown'
        )


def test_unscored_cells_are_exclusions_and_unattributable_rows_fail(
    tmp_path,
):
    result = _convert({'someone/mixed': MIXED}, tmp_path)

    assert result.total_records == 3
    assert len(result.records) == 1
    excluded = {e.source_ref: e.reason for e in result.exclusions}
    assert 'no result' in excluded['someone/mixed row 0 task 3']
    assert 'no result' in excluded['someone/mixed row 1 task 0']
    assert excluded['someone/mixed row 1'] == 'row has no scored task'
    failed = {f.source_ref: f.reason for f in result.failures}
    assert list(failed) == ['someone/mixed row 2']
    assert 'developer' in failed['someone/mixed row 2']
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()

    log = result.records[0].eval_log
    overall, passed, failed = log.evaluation_results
    assert overall.evaluation_name == 'someone/mixed'
    assert passed.evaluation_name == 'someone/mixed.Liar Paradox'
    assert overall.metric_config.additional_details['aggregation_level'] == (
        'overall'
    )
    assert overall.metric_config.additional_details['bounds_status'] == (
        'unknown'
    )
    assert (passed.score_details.score, failed.score_details.score) == (
        1.0,
        0.0,
    )
    assert passed.metric_config.score_type.value == 'binary'
    assert passed.score_details.details == {'kaggle_boolean_result': 'true'}
    gen = passed.generation_config
    assert gen.additional_details['kaggle_model_config_name'] == (
        'Claude Haiku 4.5 Max Reasoning'
    )
    agentic = gen.generation_args.agentic_eval_config.additional_details
    assert agentic['harness_name'] == 'Claude Code'
    assert 'claude-code' not in log.model_info.id


def test_fetch_errors_and_empty_leaderboards_are_failures(tmp_path):
    result = _convert(
        {
            'a/gone': adapter.FetchError('404 Not Found'),
            'b/empty': {'rows': []},
        },
        tmp_path,
    )
    assert not result.records
    assert {f.source_ref for f in result.failures} == {'a/gone', 'b/empty'}


def test_evaluation_id_is_stable_and_keyed_on_raw_ids(tmp_path):
    first = _convert({'openai/simpleqa': SIMPLEQA}, tmp_path)
    resolved = adapter.Resolutions(
        models={
            'gemini-3.1-pro-preview': {
                'canonical_id': 'google/gemini-3.1-pro-preview-canonical',
                'strategy': 'exact',
                'confidence': 1.0,
                'review_status': 'reviewed',
            }
        },
        benchmarks={'simpleqa': SIMPLEQA_BENCHMARK},
    )
    second = _convert(
        {'openai/simpleqa': SIMPLEQA},
        tmp_path,
        resolutions=resolved,
        retrieved='1800000000.0',
    )
    ids = sorted(o.eval_log.evaluation_id for o in first.records)
    assert ids == sorted(o.eval_log.evaluation_id for o in second.records)
    assert ids == [
        'kaggle-benchmarks/openai/simpleqa/claude-opus-4-6-default'
        '/config=claude-opus-4.6-high-reasoning',
        'kaggle-benchmarks/openai/simpleqa/gemini-3.1-pro-preview',
    ]
    log = _log(second, 'gemini-3.1-pro-preview', 'openai/simpleqa')
    assert log.model_info.id == 'google/gemini-3.1-pro-preview-canonical'


def test_records_publish_and_pass_the_cli_gate(tmp_path):
    result = _convert(
        {
            'openai/simpleqa': SIMPLEQA,
            'kaggle/game-arena': GAME_ARENA,
            'kaggle/werewolf': WEREWOLF,
            'someone/mixed': MIXED,
        },
        tmp_path,
        adapter.Resolutions(metrics={'elo': ELO}),
    )
    paths = adapter.save_evaluation_logs(result.records)
    assert len(paths) == 7
    for path in paths:
        assert validate_file(path).valid
    validation = subprocess.run(
        [
            sys.executable,
            '-m',
            'every_eval_ever',
            'validate',
            *map(str, paths),
        ],
        capture_output=True,
        text=True,
    )
    assert validation.returncode == 0, validation.stdout + validation.stderr


def test_model_answers_that_drop_a_variant_are_rejected():
    def answer(raw, canonical, strategy):
        return {
            'raw_value': raw,
            'canonical_id': canonical,
            'strategy': strategy,
            'created_new': False,
        }

    assert adapter.accept_model(
        answer('deepseek-v3.2', 'deepseek-ai/DeepSeek-V3.2', 'normalized')
    )
    assert not adapter.accept_model(
        answer('grok-4.1-fast-reasoning', 'xai/grok-4-1', 'normalized')
    )
    assert adapter.accept_model(
        answer('grok-4.20-0309-reasoning', 'xai/grok-4.20-reasoning', 'exact')
    )
    assert not adapter.accept_model(answer('x', 'flat', 'exact'))
    assert not adapter.accept_model(
        {**answer('x', 'org/x', 'exact'), 'created_new': True}
    )


def test_resolve_entities_queries_every_kind_and_survives_outages():
    asked = {}

    def resolve(entity_type, values):
        asked[entity_type] = sorted(values)
        canned = {
            'model': [
                {
                    'raw_value': 'claude-opus-4-6',
                    'canonical_id': 'anthropic/claude-opus-4.6',
                    'strategy': 'exact',
                }
            ],
            'benchmark': [
                {
                    'raw_value': 'simpleqa',
                    'canonical_id': 'simpleqa',
                    'strategy': 'exact',
                }
            ],
            'metric': [
                {'raw_value': 'elo', 'canonical_id': 'elo', 'strategy': 'exact'}
            ],
            'harness': [],
        }
        return canned[entity_type]

    resolved = adapter.resolve_entities(
        {'openai/simpleqa': SIMPLEQA},
        resolve=resolve,
        metric_record=lambda metric_id: {'lower_is_better': False},
    )
    assert asked['model'] == ['claude-opus-4-6', 'gemini-3.1-pro-preview']
    assert asked['benchmark'] == ['simpleqa']
    assert set(resolved.models) == {'claude-opus-4-6'}
    assert resolved.metrics['elo']['record'] == {'lower_is_better': False}
    assert resolved.error is None
    assert adapter.resolution_summary(
        {'openai/simpleqa': SIMPLEQA}, resolved
    ) == {
        'model': (1, 2),
        'benchmark': (1, 1),
        'metric': (1, 2),
        'harness': (0, 1),
    }

    def offline(entity_type, values):
        raise adapter.requests.ConnectionError('asleep')

    down = adapter.resolve_entities({'openai/simpleqa': SIMPLEQA}, offline)
    assert down.models == {} and 'asleep' in down.error


def test_selection_skips_excluded_and_pinned_list_is_clean():
    assert adapter.selected_benchmarks(
        ['cohere-labs/global-mmlu-lite', 'openai/simpleqa', 'openai/simpleqa']
    ) == ['openai/simpleqa']
    pinned = adapter.load_benchmarks()
    assert pinned
    assert not set(pinned) & set(adapter.EXCLUDED_BENCHMARKS)
    assert set(adapter.load_rating_tasks()) <= set(pinned)
    with pytest.raises(ValueError):
        adapter.parse_benchmark_ref('../etc/passwd')


def test_cli_replays_saved_payloads(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    (raw / 'openai__simpleqa.json').write_text(json.dumps(SIMPLEQA))
    out = tmp_path / 'data' / adapter.COLLECTION
    assert (
        adapter.main(
            [
                '--benchmark',
                'openai/simpleqa',
                '--input-dir',
                str(raw),
                '--no-registry-resolve',
                '--output-dir',
                str(out),
            ]
        )
        == 0
    )
    assert len(list(out.glob('*/*/*.json'))) == 2


def test_one_namespace_is_filed_under_one_spelling(tmp_path):
    board = {
        'rows': [
            _row(slug, slug, [_task('t', 'percentages', _numeric(0.5))])
            for slug in ('qwen3-max-a', 'qwen3-max-b', 'qwen3.8-max')
        ]
    }

    def canonical(raw, model_id):
        return {'raw_value': raw, 'canonical_id': model_id, 'strategy': 'exact'}

    resolved = adapter.Resolutions(
        models={
            'qwen3-max-a': canonical('qwen3-max-a', 'Qwen/Qwen3-Max-A'),
            'qwen3-max-b': canonical('qwen3-max-b', 'Qwen/Qwen3-Max-B'),
            'qwen3.8-max': canonical('qwen3.8-max', 'qwen/qwen3.8-max'),
        }
    )
    result = _convert({'someone/qwen': board}, tmp_path, resolved)
    log = _log(result, 'qwen3.8-max', 'someone/qwen')
    assert log.model_info.id == 'Qwen/qwen3.8-max'
    assert log.model_info.additional_details['model_registry_id'] == (
        'qwen/qwen3.8-max'
    )
    assert {o.developer for o in result.records} == {'Qwen'}


def test_repeated_task_names_are_told_apart_by_version(tmp_path):
    first = _task('agent-tool-use', 'percentages', _numeric(1.0))
    second = _task('agent-tool-use', 'percentages', _numeric(0.987))
    second['taskVersion'] = 2
    board = {'rows': [_row('gpt-5-2025-08-07', 'GPT-5', [first, second])]}
    result = _convert({'someone/tools': board}, tmp_path)
    assert not result.failures
    names = [
        r.evaluation_name for r in result.records[0].eval_log.evaluation_results
    ]
    assert names == [
        'someone/tools.agent-tool-use@v1',
        'someone/tools.agent-tool-use@v2',
    ]


def test_a_slug_shared_by_two_owners_takes_no_benchmark_canonical():
    def resolve(entity_type, values):
        if entity_type == 'benchmark':
            return [
                {
                    'raw_value': 'mmlu',
                    'canonical_id': 'mmlu',
                    'strategy': 'exact',
                }
            ]
        return []

    payloads = {'a/mmlu': SIMPLEQA, 'b/mmlu': SIMPLEQA}
    resolved = adapter.resolve_entities(
        payloads, resolve=resolve, metric_record=lambda metric_id: {}
    )
    assert resolved.benchmarks == {}


def test_board_with_only_unscored_cells_exits_zero(tmp_path):
    board = {
        'rows': [
            _row(
                'gemini-2.5-pro',
                'Gemini 2.5 Pro',
                [
                    _task('a', 'percentages', _numeric(0.5)),
                    _task('b', 'percentages'),
                ],
            )
        ]
    }
    result = _convert({'someone/gaps': board}, tmp_path)
    assert not result.failures
    assert [e.source_ref for e in result.exclusions] == [
        'someone/gaps row 0 task 1'
    ]
    result.raise_if_incomplete()


def test_parenthesised_thinking_mode_comes_off_the_model_identity(tmp_path):
    thinking = _row(
        'claude-sonnet-4-5-thinking-20250929',
        'Claude Sonnet 4.5 (thinking)',
        [_task('t', 'percentages', _numeric(0.5))],
    )
    product = _row(
        'grok-4.20-0309-non-reasoning',
        'Grok 4.20 (Non-Reasoning)',
        [_task('t', 'percentages', _numeric(0.4))],
    )
    qwen = _row(
        'qwen3-next-80b-a3b-thinking',
        'Qwen 3 Next 80B Thinking',
        [_task('t', 'percentages', _numeric(0.3))],
    )
    result = _convert(
        {'someone/modes': {'rows': [thinking, product, qwen]}}, tmp_path
    )
    assert not result.failures

    log = _log(result, 'claude-sonnet-4-5-thinking-20250929', 'someone/modes')
    assert log.model_info.id == 'anthropic/claude-sonnet-4-5-20250929'
    assert log.model_info.name == 'Claude Sonnet 4.5 (thinking)'
    details = log.model_info.additional_details
    assert details['thinking_mode'] == 'thinking'
    assert details['kaggle_model_version_slug'] == (
        'claude-sonnet-4-5-thinking-20250929'
    )
    assert log.evaluation_id.endswith('/claude-sonnet-4-5-thinking-20250929')

    grok = _log(result, 'grok-4.20-0309-non-reasoning', 'someone/modes')
    assert grok.model_info.id == 'xai/grok-4.20-0309-non-reasoning'
    assert 'thinking_mode' not in grok.model_info.additional_details
    kept = _log(result, 'qwen3-next-80b-a3b-thinking', 'someone/modes')
    assert kept.model_info.id == 'Qwen/qwen3-next-80b-a3b-thinking'


def test_display_settings_reads_only_trailing_markers():
    assert adapter.display_settings('Claude Sonnet 4.5 (thinking)') == {
        'thinking_mode': 'thinking'
    }
    assert adapter.display_settings('Model X (High)') == {
        'reasoning_effort': 'High'
    }
    assert adapter.display_settings('Grok 4.20 (Non-Reasoning)') == {}
    assert adapter.display_settings('Qwen 3 Next 80B Thinking') == {}


def test_agent_scaffolds_stay_out_of_the_model_identity(tmp_path):
    swe = _row(
        'gemini-3.8-flash',
        'Gemini 3.8 Flash',
        [_task('t', 'percentages', _numeric(0.5))],
        config='Gemini 3.8 Flash Medium Reasoning',
        agent='mini-swe-agent 2.4.6 (Gemini 3.8 Flash Medium Reasoning)',
        harness='mini-SWE-agent',
    )
    codex = _row(
        'gpt-6.1-sol',
        'GPT-6.1 Sol',
        [_task('t', 'percentages', _numeric(0.6))],
        config='GPT-6.1 Sol Max Reasoning',
        agent='Codex 0.163.0 (GPT-6.1 Sol Max Reasoning)',
        harness='Codex',
    )
    result = _convert({'someone/agents': {'rows': [swe, codex]}}, tmp_path)
    assert not result.failures

    for slug, harness in (
        ('gemini-3.8-flash', 'mini-SWE-agent'),
        ('gpt-6.1-sol', 'Codex'),
    ):
        log = _log(result, slug, 'someone/agents')
        assert log.model_info.id.split('/', 1)[1] == slug
        gen = log.evaluation_results[0].generation_config
        agentic = gen.generation_args.agentic_eval_config.additional_details
        assert agentic['harness_name'] == harness
        assert '/agent=' in log.evaluation_id
        assert 'reasoning' not in log.model_info.id

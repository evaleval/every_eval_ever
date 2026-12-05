"""Offline tests for the LMArena leaderboard dataset adapter."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import requests

from every_eval_ever.adapters.lmarena import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file
from every_eval_ever.validator.check_duplicate_entries import main as dupes

RETRIEVED = '1780000000.0'
REVISION = 'c1520cf6165cc53004f972f7907790bb8d0d832e'
DATE = '2026-11-22'


def bt_row(
    model,
    category,
    rating,
    variance,
    votes,
    *,
    organization='google',
    license_name='Proprietary',
    date=DATE,
    rank=1,
    half_width=None,
):
    """A Bradley-Terry row whose interval is a 95% normal one by default."""
    if half_width is None:
        half_width = adapter.Z_95 * math.sqrt(variance)
    return {
        'model_name': model,
        'organization': organization,
        'license': license_name,
        'rating': rating,
        'rating_lower': rating - half_width,
        'rating_upper': rating + half_width,
        'variance': variance,
        'vote_count': votes,
        'rank': rank,
        'category': category,
        'leaderboard_publish_date': date,
    }


BT_COLUMNS = sorted(adapter.BRADLEY_TERRY_COLUMNS)
IPS_ROW = {
    'model_name': 'Claude Fable 5.2 (Max)',
    'organization': 'anthropic',
    'license': 'Proprietary',
    'score': 0.3345974560884699,
    'score_ci_lower': 0.2975062301528703,
    'score_ci_upper': 0.3716886820240695,
    'observation_count': 399505.0,
    'session_count': 9136.0,
    'rank': 1,
    'category': 'overall',
    'leaderboard_publish_date': '2026-12-03',
    'cost_per_task_p50': 21.09939705,
}


def make_payload():
    gemini = 'Gemini 4 Carbon (High)'
    return {
        'hf_repo': adapter.HF_REPO,
        'revision': REVISION,
        'split': 'latest',
        'publish_date': None,
        'subsets': {
            'text_style_control': {
                'files': ['text_style_control/latest-00000-of-00001.parquet'],
                'columns': BT_COLUMNS,
                'rows': [
                    bt_row(gemini, 'overall', 1526.5, 24.0952503078892, 4255),
                    # An interval that is not rating +/- 1.96 sqrt(variance).
                    bt_row(
                        gemini, 'coding', 1540.0, 30.0, 900.0, half_width=13
                    ),
                    # Blank organization, resolved by the registry map.
                    bt_row(
                        'Vicuna 13B',
                        'overall',
                        1100.0,
                        16.0,
                        5000,
                        organization='',
                        license_name='Llama 2 Community',
                        rank=300,
                    ),
                    # Blank organization, nothing to resolve it by.
                    bt_row(
                        'Alpaca 13B',
                        'overall',
                        900.0,
                        25.0,
                        800,
                        organization='',
                        license_name='Non-commercial',
                    ),
                    # Blank here, stated in the `text` config below.
                    bt_row(
                        'Trinity Large Thinking',
                        'overall',
                        1300.0,
                        9.0,
                        700,
                        organization='',
                        license_name='Apache 2.0',
                    ),
                ],
            },
            'text': {
                'files': ['text/latest-00000-of-00001.parquet'],
                'columns': BT_COLUMNS,
                'rows': [
                    bt_row(gemini, 'overall', 1538.9, 23.7767050438191, 4255.0),
                    bt_row(
                        'Trinity Large Thinking',
                        'overall',
                        1290.0,
                        9.0,
                        700,
                        organization='arcee-ai',
                        license_name='Apache 2.0',
                    ),
                ],
            },
            'text_to_image': {
                'files': ['text_to_image/latest-00000-of-00001.parquet'],
                'columns': BT_COLUMNS,
                'rows': [
                    bt_row(
                        'GPT-Image-2.5 Sunburst',
                        'overall',
                        1429.7,
                        5.4,
                        83564,
                        organization='openai',
                        date='2026-11-29',
                    ),
                    bt_row(
                        'GPT-Image-2.5 Sunburst',
                        'chinese',
                        1100.0,
                        40.0,
                        54,
                        organization='openai',
                        date='2025-01-24',
                    ),
                ],
            },
            'webdev': {
                'files': ['webdev/latest-00000-of-00001.parquet'],
                'columns': BT_COLUMNS,
                'rows': [
                    bt_row(
                        'GPT-5.3-Codex (Codex Harness)',
                        'overall',
                        1406.3,
                        48.8,
                        2632,
                        organization='openai',
                    ),
                    bt_row(
                        'GPT-5.3-Codex (Codex Harness)',
                        'overall',
                        1370.6,
                        33.4,
                        3644,
                        organization='openai',
                    ),
                ],
            },
            'agent': {
                'files': ['agent/latest-00000-of-00001.parquet'],
                'columns': sorted(IPS_ROW),
                'rows': [dict(IPS_ROW)],
            },
            'agent_capability': {
                'files': ['agent_capability/latest-00000-of-00001.parquet'],
                'columns': ['model_name', 'index_score', 'raw_score'],
                'rows': [{'model_name': 'x', 'index_score': 1.0}] * 4,
            },
            'brand_new_arena': {
                'files': ['brand_new_arena/latest-00000-of-00001.parquet'],
                'columns': ['model_name', 'mystery'],
                'rows': [{'model_name': 'x', 'mystery': 1.0}],
            },
        },
    }


RESOLUTIONS = {
    'Vicuna 13B': {
        'canonical_id': 'lmsys/vicuna-13b',
        'strategy': 'exact',
        'confidence': 1.0,
        'review_status': 'reviewed',
    },
    'Trinity Large Thinking': {
        'canonical_id': 'arcee-ai/Trinity-Large-Thinking',
        'strategy': 'exact',
        'confidence': 1.0,
        'review_status': 'reviewed',
    },
}


def convert(tmp_path, payload=None, resolutions=None, strategy='no_canonical'):
    output_dir = tmp_path / 'data' / adapter.COLLECTION
    result = adapter.convert_payload(
        payload or make_payload(),
        RETRIEVED,
        output_dir,
        model_resolutions=RESOLUTIONS if resolutions is None else resolutions,
        unresolved_strategy=strategy,
        registry=Registry(),
    )
    return result, output_dir


def logs_by_id(result):
    return {
        output.eval_log.evaluation_id: output.eval_log
        for output in result.records
    }


def result_named(log, name):
    (match,) = [r for r in log.evaluation_results if r.evaluation_name == name]
    return match


# -- coverage ----------------------------------------------------------------


def test_every_source_row_is_converted_or_reported(tmp_path):
    result, _ = convert(tmp_path)
    payload = make_payload()
    converted_rows = sum(
        len(log.evaluation_results) for log in logs_by_id(result).values()
    )
    convertible = sum(
        len(data['rows'])
        for name, data in payload['subsets'].items()
        if name != 'agent_capability'
    )
    assert result.total_records == convertible
    # One failure per unattributable or ambiguous row, one per unknown config.
    reasons = sorted(f.reason.split(':')[0] for f in result.failures)
    assert reasons == [
        '1 row(s) not converted',
        '2 rows share this model name, category and publish date with '
        'different values; which one the leaderboard means is ambiguous',
        '2 rows share this model name, category and publish date with '
        'different values; which one the leaderboard means is ambiguous',
        'unattributable model',
    ]
    assert converted_rows + 3 + 1 == convertible  # 3 failed rows + 1 config row
    assert [e.source_ref for e in result.exclusions] == [
        f'{adapter.HF_REPO}/agent_capability/latest'
    ]
    assert '4 row(s)' in result.exclusions[0].reason


def test_grain_is_one_log_per_config_model_and_publish_date(tmp_path):
    result, _ = convert(tmp_path)
    assert sorted(logs_by_id(result)) == sorted(
        [
            'lmarena/agent/Claude Fable 5.2 (Max)/2026-12-03',
            f'lmarena/text/Gemini 4 Carbon (High)/{DATE}',
            f'lmarena/text/Trinity Large Thinking/{DATE}',
            'lmarena/text_to_image/GPT-Image-2.5 Sunburst/2025-01-24',
            'lmarena/text_to_image/GPT-Image-2.5 Sunburst/2026-11-29',
            f'lmarena/text_style_control/Gemini 4 Carbon (High)/{DATE}',
            f'lmarena/text_style_control/Trinity Large Thinking/{DATE}',
            f'lmarena/text_style_control/Vicuna 13B/{DATE}',
        ]
    )
    log = logs_by_id(result)[
        f'lmarena/text_style_control/Gemini 4 Carbon (High)/{DATE}'
    ]
    assert log.evaluation_timestamp == DATE
    assert [r.evaluation_name for r in log.evaluation_results] == [
        'lmarena.text_style_control.coding',
        'lmarena.text_style_control.overall',
    ]


# -- scores and uncertainty ----------------------------------------------------


def test_bradley_terry_score_interval_and_votes_are_the_sources(tmp_path):
    result, _ = convert(tmp_path)
    log = logs_by_id(result)[
        f'lmarena/text_style_control/Gemini 4 Carbon (High)/{DATE}'
    ]
    overall = result_named(log, 'lmarena.text_style_control.overall')
    row = make_payload()['subsets']['text_style_control']['rows'][0]
    details = overall.score_details
    assert details.score == row['rating']
    interval = details.uncertainty.confidence_interval
    assert (interval.lower, interval.upper) == (
        row['rating_lower'],
        row['rating_upper'],
    )
    assert interval.confidence_level == 0.95
    # sqrt(24.0952503078892), hand-computed.
    assert details.uncertainty.standard_error.value == pytest.approx(
        4.908691303, abs=1e-9
    )
    assert details.uncertainty.num_samples == 4255
    assert details.details['rank'] == '1'
    assert details.details['vote_count'] == '4255'


def test_interval_level_is_left_unstated_when_it_is_not_normal_95(tmp_path):
    result, _ = convert(tmp_path)
    log = logs_by_id(result)[
        f'lmarena/text_style_control/Gemini 4 Carbon (High)/{DATE}'
    ]
    coding = result_named(log, 'lmarena.text_style_control.coding')
    interval = coding.score_details.uncertainty.confidence_interval
    assert (interval.lower, interval.upper) == (1527.0, 1553.0)
    assert interval.confidence_level is None
    assert interval.method is None
    assert coding.score_details.uncertainty.num_samples == 900


def test_arena_score_uses_the_registry_elo_metric_unbounded(tmp_path):
    result, _ = convert(tmp_path)
    for log in logs_by_id(result).values():
        for entry in log.evaluation_results:
            config = entry.metric_config
            if config.metric_id != adapter.ELO_METRIC_ID:
                continue
            assert config.metric_name == 'Arena Score'
            assert config.score_type.value == 'continuous'
            assert config.min_score == float('-inf')
            assert config.max_score == float('inf')
            assert config.lower_is_better is False


def test_style_control_and_raw_configs_stay_separate(tmp_path):
    result, _ = convert(tmp_path)
    logs = logs_by_id(result)
    raw = result_named(
        logs[f'lmarena/text/Gemini 4 Carbon (High)/{DATE}'],
        'lmarena.text.overall',
    )
    styled = result_named(
        logs[f'lmarena/text_style_control/Gemini 4 Carbon (High)/{DATE}'],
        'lmarena.text_style_control.overall',
    )
    assert raw.metric_config.metric_parameters['style_control'] is False
    assert styled.metric_config.metric_parameters['style_control'] is True
    assert raw.score_details.score == 1538.9
    assert styled.score_details.score == 1526.5
    # Both configs are fits to the same arena's votes.
    assert raw.source_data.dataset_name == styled.source_data.dataset_name
    # No style-control pair is documented for text-to-image.
    image = logs['lmarena/text_to_image/GPT-Image-2.5 Sunburst/2026-11-29']
    params = image.evaluation_results[0].metric_config.metric_parameters
    assert 'style_control' not in params


def test_ips_result_declares_no_bounds_and_keeps_extra_columns(tmp_path):
    result, _ = convert(tmp_path)
    log = logs_by_id(result)['lmarena/agent/Claude Fable 5.2 (Max)/2026-12-03']
    (entry,) = log.evaluation_results
    config = entry.metric_config
    assert config.metric_id == adapter.IPS_METRIC_ID
    assert config.score_type is None
    assert config.min_score is None and config.max_score is None
    assert config.additional_details['bounds_status'] == 'unknown'
    details = entry.score_details
    assert details.score == IPS_ROW['score']
    assert details.uncertainty.confidence_interval.confidence_level == 0.95
    assert details.uncertainty.num_samples == 399505
    assert details.details['session_count'] == '9136'
    assert details.details['source_cost_per_task_p50'] == '21.09939705'


# -- identity ------------------------------------------------------------------


def test_model_identity_and_deployment_axes(tmp_path):
    result, _ = convert(tmp_path)
    logs = logs_by_id(result)
    gemini = logs[f'lmarena/text/Gemini 4 Carbon (High)/{DATE}'].model_info
    assert gemini.id == 'google/gemini-4-carbon'
    assert gemini.name == 'Gemini 4 Carbon'
    assert gemini.additional_details['lmarena_display_name'] == (
        'Gemini 4 Carbon (High)'
    )
    assert gemini.additional_details['reasoning_effort'] == 'High'
    assert gemini.developer == 'google'
    assert (
        gemini.additional_details['model_registry_strategy'] == 'no_canonical'
    )
    assert gemini.additional_details['deployment_type'] == 'externally_managed'
    assert gemini.additional_details['model_availability'] == 'closed_weights'

    vicuna = logs[f'lmarena/text_style_control/Vicuna 13B/{DATE}'].model_info
    assert vicuna.id == 'lmsys/vicuna-13b'
    assert vicuna.developer == 'lmsys'
    assert vicuna.additional_details['model_registry_id'] == 'lmsys/vicuna-13b'
    assert vicuna.additional_details['model_availability'] == 'open_weights'
    assert vicuna.additional_details['deployment_type'] == 'unknown'
    assert 'source_organization' not in vicuna.additional_details


def test_blank_organization_is_filled_from_another_config(tmp_path):
    result, _ = convert(tmp_path, resolutions={})
    log = logs_by_id(result)[
        f'lmarena/text_style_control/Trinity Large Thinking/{DATE}'
    ]
    info = log.model_info
    assert info.id == 'arcee-ai/trinity-large-thinking'
    assert info.additional_details['source_organization'] == 'arcee-ai'


def test_conflicting_organizations_are_a_failure(tmp_path):
    payload = make_payload()
    payload['subsets']['text']['rows'].append(
        bt_row(
            'Gemini 4 Carbon (High)',
            'coding',
            1500.0,
            4.0,
            10,
            organization='openai',
        )
    )
    result, _ = convert(tmp_path, payload=payload)
    gemini = [f for f in result.failures if 'Gemini 4 Carbon' in f.source_ref]
    assert len(gemini) == 4  # every row of that name, in both configs
    assert all('conflicting organizations' in f.reason for f in gemini)
    assert not any('Gemini' in key for key in logs_by_id(result))


def test_unattributable_model_is_a_failure_not_a_guess(tmp_path):
    result, _ = convert(tmp_path)
    (failure,) = [f for f in result.failures if 'Alpaca 13B' in f.source_ref]
    assert failure.reason.startswith('unattributable model')
    assert failure.source_record['model_name'] == 'Alpaca 13B'
    assert not any('Alpaca' in key for key in logs_by_id(result))


def test_evaluation_id_does_not_move_with_registry_resolution(tmp_path):
    resolved, _ = convert(tmp_path / 'a')
    unresolved, _ = convert(
        tmp_path / 'b', resolutions={}, strategy='registry_disabled'
    )
    ids_resolved = set(logs_by_id(resolved))
    ids_unresolved = set(logs_by_id(unresolved))
    # Vicuna needs the registry for a developer; every other id is shared.
    assert ids_resolved - ids_unresolved == {
        f'lmarena/text_style_control/Vicuna 13B/{DATE}'
    }
    assert ids_unresolved <= ids_resolved


def test_namespace_casing_prefers_the_common_spelling():
    casing = adapter.namespace_casing(
        ['anthropic/a', 'anthropic/b', 'Anthropic/c', 'Qwen/x', 'qwen/y']
    )
    assert casing == {'anthropic': 'anthropic', 'qwen': 'qwen'}
    assert adapter.namespace_casing(['Qwen/x', 'Qwen/z', 'qwen/y']) == {
        'qwen': 'Qwen'
    }


def test_registry_outage_is_never_fatal(monkeypatch):
    def boom(*args, **kwargs):
        raise requests.ConnectionError('space asleep')

    monkeypatch.setattr(adapter.requests, 'post', boom)
    resolutions, error = adapter.resolve_models(['Vicuna 13B'])
    assert resolutions == {}
    assert 'space asleep' in error


def test_registry_drafts_and_flat_ids_are_not_used(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return [
                {
                    'raw_value': 'a',
                    'canonical_id': 'org/a',
                    'created_new': False,
                },
                {
                    'raw_value': 'b',
                    'canonical_id': 'org/b',
                    'created_new': True,
                },
                {
                    'raw_value': 'c',
                    'canonical_id': 'flat',
                    'created_new': False,
                },
                {'raw_value': 'd', 'canonical_id': None},
            ]

    sent = []

    def post(url, json, timeout):
        sent.append(json)
        return Response()

    monkeypatch.setattr(adapter.requests, 'post', post)
    resolutions, error = adapter.resolve_models(['a', 'b', 'c', 'd'])
    assert error is None
    assert list(resolutions) == ['a']
    assert {entry['mode'] for entry in sent[0]} == {'exact'}


# -- publication ---------------------------------------------------------------


def test_published_records_pass_the_datastore_gate(tmp_path):
    result, output_dir = convert(tmp_path)
    paths = save_evaluation_logs(result.records)
    assert len(paths) == len(result.records)
    for path in paths:
        repo_path = str(path.relative_to(tmp_path))
        assert repo_path.startswith(f'data/{adapter.COLLECTION}/')
        assert len(Path(repo_path).parts) == 5, repo_path
        report = validate_file(
            path,
            repo_path=repo_path,
            available_files=frozenset(),
            run_semantic_checks=True,
        )
        assert report.valid, report.errors
        assert report.warnings == [], report.warnings


def test_main_replays_a_saved_payload_and_fails_on_dropped_rows(tmp_path):
    payload_path = tmp_path / 'payload.json'
    payload_path.write_text(json.dumps(make_payload()), encoding='utf-8')
    output_dir = tmp_path / 'data' / adapter.COLLECTION
    with pytest.raises(SourceRecordsError):
        adapter.main(
            [
                '--input-json',
                str(payload_path),
                '--output-dir',
                str(output_dir),
                '--no-registry-resolve',
            ]
        )
    written = sorted(output_dir.rglob('*.json'))
    assert written
    report = json.loads(
        (tmp_path / 'adapter_reports' / 'lmarena_failures.json').read_text()
    )
    assert report['converted_records'] == len(written)
    assert report['excluded_record_count'] == 1


# -- source reading and CLI ------------------------------------------------------


def test_split_files_groups_parquet_files_by_config():
    files = adapter.split_files(
        [
            'README.md',
            'text/full-00000-of-00001.parquet',
            'text/latest-00000-of-00001.parquet',
            'webdev/latest-00000-of-00002.parquet',
            'webdev/latest-00001-of-00002.parquet',
        ],
        'latest',
    )
    assert files == {
        'text': ['text/latest-00000-of-00001.parquet'],
        'webdev': [
            'webdev/latest-00000-of-00002.parquet',
            'webdev/latest-00001-of-00002.parquet',
        ],
    }


def test_read_parquet_rows_filters_by_publish_date(tmp_path):
    duckdb = pytest.importorskip('duckdb')
    path = tmp_path / 'full.parquet'
    rows = [
        bt_row('A', 'overall', 1200.0, 4.0, 10, date='2026-11-01'),
        bt_row('A', 'overall', 1210.0, 4.0, 20, date='2026-11-22'),
    ]
    connection = duckdb.connect()
    connection.execute(
        'CREATE TABLE t AS SELECT * FROM (VALUES '
        + ', '.join(
            f"('{r['model_name']}', {r['rating']}, '{r['leaderboard_publish_date']}')"
            for r in rows
        )
        + ') AS v(model_name, rating, leaderboard_publish_date)'
    )
    connection.execute(f"COPY t TO '{path}' (FORMAT parquet)")
    connection.close()

    columns, everything = adapter.read_parquet_rows([str(path)])
    assert columns == ['model_name', 'rating', 'leaderboard_publish_date']
    assert len(everything) == 2
    _, dated = adapter.read_parquet_rows([str(path)], '2026-11-22')
    assert [row['rating'] for row in dated] == [1210.0]


def test_parse_args_defaults_and_publish_date_check():
    args = adapter.parse_args([])
    assert args.output_dir == adapter.OUTPUT_DIR == 'data/lmarena'
    assert args.subset is None and args.publish_date is None
    assert (
        adapter.parse_args(['--publish-date', '2026-11-22']).publish_date
        == DATE
    )
    with pytest.raises(SystemExit):
        adapter.parse_args(['--publish-date', '22/11/2026'])


# -- display-name settings ---------------------------------------------------------


@pytest.mark.parametrize(
    ('display', 'base', 'settings'),
    [
        (
            'Claude Fable 5 (High)',
            'Claude Fable 5',
            {'reasoning_effort': 'High'},
        ),
        (
            'DeepSeek-V4-Pro (High, 20260813)',
            'DeepSeek-V4-Pro (20260813)',
            {'reasoning_effort': 'High'},
        ),
        (
            'DeepSeek V4 Pro (High) (0813)',
            'DeepSeek V4 Pro (0813)',
            {'reasoning_effort': 'High'},
        ),
        (
            'Claude Opus 4.5 (High, 32K, 20251101)',
            'Claude Opus 4.5 (20251101)',
            {'reasoning_effort': 'High', 'thinking_budget': '32K'},
        ),
        (
            'Claude 3.7 Sonnet (Thinking 32K, 20250219)',
            'Claude 3.7 Sonnet (20250219)',
            {'thinking_mode': 'Thinking', 'thinking_budget': '32K'},
        ),
        (
            'DeepSeek-V3.1 (Thinking)',
            'DeepSeek-V3.1',
            {'thinking_mode': 'Thinking'},
        ),
        (
            'Gemini 2.5 Flash-Lite Preview (Non-Thinking, 09-2025)',
            'Gemini 2.5 Flash-Lite Preview (09-2025)',
            {'thinking_mode': 'Non-Thinking'},
        ),
        (
            'GPT-5.2 (Search, Non-Reasoning)',
            'GPT-5.2',
            {'search_mode': 'Search', 'thinking_mode': 'Non-Reasoning'},
        ),
        (
            'GPT-5.3-Codex (Codex Harness)',
            'GPT-5.3-Codex',
            {'agent_harness': 'Codex Harness'},
        ),
        # Product names and non-setting variants stay whole.
        ('Qwen3-VL-235B-A22B-Thinking', 'Qwen3-VL-235B-A22B-Thinking', {}),
        ('Trinity Large Thinking', 'Trinity Large Thinking', {}),
        ('GPT-4o (2024-05-13)', 'GPT-4o (2024-05-13)', {}),
        # A bare size next to no reasoning marker is an output resolution;
        # a codename stays.
        (
            'Gemini 3 Pro Image (nano-banana-pro, 2K)',
            'Gemini 3 Pro Image (nano-banana-pro)',
            {'output_resolution': '2K'},
        ),
        ('Kimi K2.5 (Instant)', 'Kimi K2.5', {'thinking_mode': 'Instant'}),
        # Serving and output settings in parentheses.
        (
            'Veo 3.1 Fast (Audio, 1080p)',
            'Veo 3.1 Fast',
            {'audio_mode': 'Audio', 'output_resolution': '1080p'},
        ),
        (
            'Seedream 4.0 (High Res, fal)',
            'Seedream 4.0',
            {'output_resolution': 'High Res', 'provider': 'fal'},
        ),
        (
            'Grok Imagine Image (Quality, 20260519)',
            'Grok Imagine Image (20260519)',
            {'quality_mode': 'Quality'},
        ),
        (
            'GPT-Image-1.5 (High Fidelity)',
            'GPT-Image-1.5',
            {'input_fidelity': 'High Fidelity'},
        ),
        (
            'Cosmos3-Super-Text2Image (Agentic)',
            'Cosmos3-Super-Text2Image',
            {'agentic_mode': 'Agentic'},
        ),
        (
            'Qwen-Image (Prompt Extend)',
            'Qwen-Image',
            {'prompt_extend': 'Prompt Extend'},
        ),
        (
            'Reka Flash 21B (Online, 20240226)',
            'Reka Flash 21B (20240226)',
            {'search_mode': 'Online'},
        ),
        ('Gemini Pro (Dev API)', 'Gemini Pro', {'provider': 'Dev API'}),
        # Precision variants are published weights, not settings.
        (
            'Llama 3.1 405B Instruct (FP8)',
            'Llama 3.1 405B Instruct (FP8)',
            {},
        ),
    ],
)
def test_split_display_name(display, base, settings):
    assert adapter.split_display_name(display) == (base, settings)


@pytest.mark.parametrize(
    ('display', 'base', 'settings'),
    [
        ('gpt-5-high', 'gpt-5', {'reasoning_effort': 'high'}),
        ('gpt-5.1-high', 'gpt-5.1', {'reasoning_effort': 'high'}),
        ('o4-mini-high-effort', 'o4-mini', {'reasoning_effort': 'high-effort'}),
        (
            'gemini-2.5-flash-lite-preview-09-2025-no-thinking',
            'gemini-2.5-flash-lite-preview-09-2025',
            {'thinking_mode': 'no-thinking'},
        ),
        (
            'claude-opus-4-thinking-16k',
            'claude-opus-4',
            {'thinking_mode': 'thinking', 'thinking_budget': '16k'},
        ),
        (
            'claude-opus-4-thinking-high',
            'claude-opus-4',
            {'thinking_mode': 'thinking', 'reasoning_effort': 'high'},
        ),
        ('gpt-5-codex-harness', 'gpt-5', {'agent_harness': 'codex-harness'}),
        (
            'glm-4.6-mini-swe-agent',
            'glm-4.6',
            {'agent_harness': 'mini-swe-agent'},
        ),
        ('grok-4-multi-agent', 'grok-4', {'agent_harness': 'multi-agent'}),
        (
            'gpt-5-w-code-execution',
            'gpt-5',
            {'tool_mode': 'w-code-execution'},
        ),
        ('sonar-2-search', 'sonar-2', {'search_mode': 'search'}),
        ('llama-3-70b-zero-shot', 'llama-3-70b', {'prompting': 'zero-shot'}),
        ('llama-3-70b-3-shot-cot', 'llama-3-70b', {'prompting': '3-shot-cot'}),
        ('gpt-4-best-of-16', 'gpt-4', {'prompting': 'best-of-16'}),
        ('gpt-4o-w-cot', 'gpt-4o', {'prompting': 'w-cot'}),
        ('qwen3-32b-default', 'qwen3-32b', {'config_label': 'default'}),
        ('deepseek-v3.2:free', 'deepseek-v3.2', {'routing_tag': 'free'}),
        (
            'gpt-4o-search:online',
            'gpt-4o',
            {'routing_tag': 'online', 'search_mode': 'search'},
        ),
        # Product names stay whole.
        ('Qwen3.7-Max', 'Qwen3.7-Max', {}),
        ('flux-2-max', 'flux-2-max', {}),
        ('mistral-medium', 'mistral-medium', {}),
        ('gpt-5.1-codex-max', 'gpt-5.1-codex-max', {}),
        ('deepseek-r1-hide-reasoning', 'deepseek-r1-hide-reasoning', {}),
        (
            'gemini-2.5-flash-preview-thinking',
            'gemini-2.5-flash-preview-thinking',
            {},
        ),
        # A suffix that would leave no versioned stem names the product.
        ('Amazon-Web-Search-Agent', 'Amazon-Web-Search-Agent', {}),
    ],
)
def test_split_display_name_slug_suffixes(display, base, settings):
    assert adapter.split_display_name(display) == (base, settings)


@pytest.mark.parametrize(
    ('name', 'slug'),
    [
        ('Claude 3.5 Haiku (20241022)', 'claude-3.5-haiku-20241022'),
        ('FLUX.1 [dev] (FP8)', 'flux.1-dev-fp8'),
        ('Command R+ (08-2024)', 'command-r+-08-2024'),
        (
            'Gemini 3 Pro Image (nano-banana-pro)',
            'gemini-3-pro-image-nano-banana-pro',
        ),
        # A slug-shaped name may be a repo name and keeps its spelling.
        ('Qwen3-Next-80B-A3B-Thinking', 'Qwen3-Next-80B-A3B-Thinking'),
    ],
)
def test_model_slug(name, slug):
    assert adapter.model_slug(name) == slug


def test_unresolved_display_names_get_slug_ids_and_settings(tmp_path):
    payload = make_payload()
    payload['subsets']['text_to_image']['rows'] += [
        bt_row(
            'Seedream 4.0 (High Res, fal)',
            'overall',
            1100.0,
            9.0,
            500,
            organization='bytedance',
        ),
        bt_row(
            'Seedream 4.0 (2K)',
            'overall',
            1090.0,
            9.0,
            500,
            organization='bytedance',
        ),
    ]
    result, _ = convert(tmp_path, payload=payload)
    logs = logs_by_id(result)
    fal = logs[f'lmarena/text_to_image/Seedream 4.0 (High Res, fal)/{DATE}']
    two_k = logs[f'lmarena/text_to_image/Seedream 4.0 (2K)/{DATE}']
    assert fal.model_info.id == two_k.model_info.id == 'bytedance/seedream-4.0'
    assert fal.model_info.name == 'Seedream 4.0'
    assert fal.model_info.additional_details['provider'] == 'fal'
    assert fal.model_info.additional_details['output_resolution'] == 'High Res'
    assert two_k.model_info.additional_details['output_resolution'] == '2K'
    assert not any(' ' in log.model_info.id for log in logs.values())
    paths = save_evaluation_logs(result.records)
    assert dupes([str(path) for path in paths]) == 0


def test_registry_is_also_asked_for_the_slug(tmp_path):
    payload = make_payload()
    payload['subsets']['text']['rows'].append(
        bt_row(
            'o3 (2025-04-16)',
            'overall',
            1400.0,
            9.0,
            900,
            organization='openai',
        )
    )
    resolutions = {
        **RESOLUTIONS,
        'o3-2025-04-16': {
            'canonical_id': 'openai/o3-2025-04-16',
            'strategy': 'exact',
            'confidence': 1.0,
            'review_status': 'reviewed',
        },
    }
    result, _ = convert(tmp_path, payload=payload, resolutions=resolutions)
    info = logs_by_id(result)[f'lmarena/text/o3 (2025-04-16)/{DATE}'].model_info
    assert info.id == 'openai/o3-2025-04-16'
    assert info.name == 'o3 (2025-04-16)'
    assert info.additional_details['model_registry_strategy'] == 'exact'


def effort_variant_payload():
    payload = make_payload()
    payload['subsets']['text_style_control']['rows'] += [
        bt_row('Gemini 4 Carbon (Max)', 'overall', 1530.0, 20.0, 3000, rank=2),
        bt_row(
            'Claude 3.7 Sonnet (Thinking 32K, 20250219)',
            'overall',
            1300.0,
            9.0,
            500,
            organization='anthropic',
        ),
        bt_row(
            'Claude 3.7 Sonnet (20250219)',
            'overall',
            1290.0,
            9.0,
            600,
            organization='anthropic',
        ),
    ]
    return payload


def test_effort_variants_are_separate_records_of_one_model(tmp_path):
    result, _ = convert(tmp_path, payload=effort_variant_payload())
    logs = logs_by_id(result)
    high = logs[f'lmarena/text_style_control/Gemini 4 Carbon (High)/{DATE}']
    top = logs[f'lmarena/text_style_control/Gemini 4 Carbon (Max)/{DATE}']
    assert high.model_info.id == top.model_info.id == 'google/gemini-4-carbon'
    assert top.model_info.additional_details['reasoning_effort'] == 'Max'
    thinking = logs[
        'lmarena/text_style_control/Claude 3.7 Sonnet (Thinking 32K, 20250219)'
        f'/{DATE}'
    ]
    plain = logs[
        f'lmarena/text_style_control/Claude 3.7 Sonnet (20250219)/{DATE}'
    ]
    assert thinking.model_info.id == plain.model_info.id
    assert thinking.model_info.additional_details['thinking_budget'] == '32K'
    assert 'thinking_mode' not in plain.model_info.additional_details

    paths = save_evaluation_logs(result.records)
    assert len(set(paths)) == len(paths) == len(result.records)
    same_dir = [p for p in paths if p.parent.name == 'gemini-4-carbon']
    assert len(same_dir) == 3  # text and text_style_control (High), (Max)
    for path in paths:
        report = validate_file(
            path,
            repo_path=str(path.relative_to(tmp_path)),
            available_files=frozenset(),
            run_semantic_checks=True,
        )
        assert report.valid, report.errors
        assert report.warnings == [], report.warnings

    assert dupes([str(path) for path in paths]) == 0

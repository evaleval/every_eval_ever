"""Unit tests for the MMLU-Pro adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from every_eval_ever.adapters.mmlu_pro import adapter
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file


def sample_rows() -> list[dict]:
    return [
        {
            'Models': 'GPT-4o (2024-05-13)',
            'Data Source': 'TIGER-Lab',
            'Model Size(B)': 'unk',
            'Overall': '0.7255',
            'Biology': '0.8675',
            'Business': '0.7858',
            'Chemistry': '0.7393',
            'Computer Science': '0.7829',
            'Economics': '0.808',
            'Engineering': '0.55',
            'Health': '0.7212',
            'History': '0.7007',
            'Law': '0.5104',
            'Math': '0.7609',
            'Philosophy': '0.7014',
            'Physics': '0.7467',
            'Psychology': '0.7919',
            'Other': '0.7748',
        },
        # Same model, different data source, different score — both are
        # legitimate measurements and should produce two distinct logs.
        {
            'Models': 'Claude-3.5-Sonnet (2024-10-22)',
            'Data Source': 'TIGER-LAb',  # typo in upstream CSV
            'Model Size(B)': 'unk',
            'Overall': '0.7764',
        },
        {
            'Models': 'Claude-3.5-Sonnet (2024-10-22)',
            'Data Source': 'Self-Reported',
            'Model Size(B)': 'unk',
            'Overall': '0.780',
        },
        # Exact duplicate — should be dropped. Use a model whose developer is
        # known so this fixture does not bypass the required-identity rule.
        {
            'Models': 'GPT-4-Turbo',
            'Data Source': 'Self-Reported',
            'Model Size(B)': '8',
            'Overall': '0.370',
        },
        {
            'Models': 'GPT-4-Turbo',
            'Data Source': 'Self-Reported',
            'Model Size(B)': '8',
            'Overall': '0.370',
        },
        # EXAONE — resolved through the registry's family alias.
        {
            'Models': 'EXAONE-3.5-2.4B-Instruct',
            'Data Source': 'TIGER-Lab',
            'Model Size(B)': '2.4',
            'Overall': '0.391',
        },
    ]


def test_missing_score_reports_failed_source_record_count():
    rows = sample_rows() + [
        {
            'Models': 'broken-model',
            'Data Source': 'Self-Reported',
            'Model Size(B)': 'unk',
            'Overall': '',
        }
    ]

    try:
        adapter.make_logs(rows, retrieved_timestamp='123.0')
    except ValueError as exc:
        assert (
            'encountered 1 conversion issue(s) across 7 source record(s)'
            in str(exc)
        )
        assert 'CSV row 8: missing or invalid overall score' in str(exc)
    else:
        raise AssertionError('expected an incomplete MMLU-Pro row to fail')


def test_unknown_developer_retains_rejected_source_row():
    row = {
        'Models': 'not-a-known-model-family',
        'Data Source': 'Self-Reported',
        'Model Size(B)': 'unk',
        'Overall': '0.5',
    }

    try:
        adapter.make_logs([row], retrieved_timestamp='123.0')
    except SourceRecordsError as exc:
        assert exc.failures[0].source_ref == 'CSV row 2'
        assert exc.failures[0].source_record == row
        assert 'no developer could be attributed' in exc.failures[0].reason
    else:
        raise AssertionError('expected unknown developer to fail')


def test_partial_conversion_retains_valid_records_and_failures():
    valid_row = sample_rows()[0]
    invalid_row = {
        'Models': 'not-a-known-model-family',
        'Data Source': 'Self-Reported',
        'Model Size(B)': 'unk',
        'Overall': '0.5',
    }

    result = adapter.convert_logs(
        [valid_row, invalid_row],
        retrieved_timestamp='123.0',
    )

    assert len(result.records) == 1
    assert result.records[0][0].model_info.id.startswith('openai/')
    assert len(result.failures) == 1
    assert result.failures[0].source_record == invalid_row


def test_make_logs_validate_against_schema():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    # GPT-4o + 2 Claude variants + GPT-4-Turbo (deduped) + EXAONE = 5
    # logs; the exact duplicate GPT-4-Turbo row is dropped.
    assert len(bundles) == 5
    for log, _, _ in bundles:
        validated = EvaluationLog.model_validate(log.model_dump())
        assert validated.source_metadata.source_organization_name == 'TIGER-Lab'
        assert validated.source_metadata.source_type.value == 'documentation'


def test_overall_and_subject_results_per_model():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    by_id = {b[0].model_info.id: b[0] for b in bundles}
    gpt4o = by_id['openai/gpt-4o-2024-05-13']
    ids = {r.evaluation_result_id for r in gpt4o.evaluation_results}
    # Overall + 14 subjects.
    assert 'mmlu_pro/overall' in ids
    assert 'mmlu_pro/biology' in ids
    assert 'mmlu_pro/computer_science' in ids
    assert 'mmlu_pro/other' in ids
    assert len(ids) == 15


def test_two_data_sources_for_same_model_yield_two_logs():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    claude_logs = [
        b[0]
        for b in bundles
        if b[0].model_info.id == 'anthropic/claude-3.5-sonnet-2024-10-22'
    ]
    assert len(claude_logs) == 2
    eval_ids = {log.evaluation_id for log in claude_logs}
    # Each log carries the data-source slug in its evaluation_id.
    assert any('tiger-lab' in eid for eid in eval_ids)
    assert any('self-reported' in eid for eid in eval_ids)


def test_data_source_typos_are_normalized():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    claude_logs = [
        b[0]
        for b in bundles
        if b[0].model_info.id == 'anthropic/claude-3.5-sonnet-2024-10-22'
    ]
    sources = {
        (log.source_metadata.additional_details or {}).get(
            'leaderboard_data_source'
        )
        for log in claude_logs
    }
    # 'TIGER-LAb' must be canonicalized to 'TIGER-Lab'.
    assert sources == {'TIGER-Lab', 'Self-Reported'}

    # The raw upstream value must also be preserved when canonicalization
    # changed it, so reviewers can audit the normalization.
    raw_typo_log = next(
        log
        for log in claude_logs
        if (log.source_metadata.additional_details or {}).get(
            'leaderboard_data_source'
        )
        == 'TIGER-Lab'
        and 'raw_leaderboard_data_source'
        in (log.source_metadata.additional_details or {})
    )
    assert (
        raw_typo_log.source_metadata.additional_details[
            'raw_leaderboard_data_source'
        ]
        == 'TIGER-LAb'
    )
    assert (
        raw_typo_log.model_info.additional_details[
            'raw_leaderboard_data_source'
        ]
        == 'TIGER-LAb'
    )

    # When the canonical and raw values match (no typo), the raw key is
    # NOT added — avoids redundant noise.
    self_reported = next(
        log
        for log in claude_logs
        if (log.source_metadata.additional_details or {}).get(
            'leaderboard_data_source'
        )
        == 'Self-Reported'
    )
    assert 'raw_leaderboard_data_source' not in (
        self_reported.source_metadata.additional_details or {}
    )


def test_exact_duplicate_rows_are_dropped():
    result = adapter.convert_logs(sample_rows(), retrieved_timestamp='123.0')
    bundles = result.records
    duplicated = [
        b for b in bundles if 'gpt-4-turbo' in b[0].model_info.id.lower()
    ]
    assert len(duplicated) == 1
    assert len(result.exclusions) == 1
    assert result.exclusions[0].source_ref == 'CSV row 6'
    assert result.exclusions[0].reason == 'exact duplicate leaderboard row'


def test_current_live_model_families_have_stable_developers():
    expected = {
        'Gemini-3-Flash(12/25)': ('google/gemini-3-flash-12-25', 'google'),
        'OpenChat-3.5-8B': ('openchat/openchat-3.5-8b', 'openchat'),
        'Seed2.0-Pro': ('bytedance/seed2.0-pro', 'bytedance'),
        'Qwen2.5-72B': ('Qwen/qwen2.5-72b', 'alibaba'),
        'Llama-3.1-8B': ('meta-llama/llama-3.1-8b', 'meta'),
        'Seed1.6-Ada-Thinking': ('bytedance/seed1.6-ada-thinking', 'bytedance'),
        'Llama-3.1-Nemotron-70B-Instruct-HF': (
            'nvidia/llama-3.1-nemotron-70b-instruct-hf',
            'nvidia',
        ),
        'Nemotron-3-Nano-30B-A3B(BF16)': (
            'nvidia/nemotron-3-nano-30b-a3b-bf16',
            'nvidia',
        ),
    }

    assert {
        model: adapter.model_identity(model)[:2] for model in expected
    } == expected


@pytest.mark.parametrize(
    'model', ['Llemma-7B', 'RRD2.5-9B', 'Doubao-1.5-Pro', 'SmolLM-135M']
)
def test_model_with_no_attributable_developer_is_a_failure(model):
    with pytest.raises(ValueError, match='no developer could be attributed'):
        adapter.model_identity(model)


@pytest.mark.parametrize(
    'model,model_id,settings',
    [
        (
            'GPT-oss-20B(medium)',
            'openai/gpt-oss-20b',
            {'reasoning_effort': 'medium'},
        ),
        ('GPT-5(high)', 'openai/gpt-5', {'reasoning_effort': 'high'}),
        (
            'DeepSeek-V3.1-NonThinking',
            'deepseek-ai/deepseek-v3.1',
            {'reasoning': 'false'},
        ),
        ('Grok-4.1-Fast(Reasoning)', 'xai/grok-4.1-fast-reasoning', {}),
        ('Qwen3-Max-Thinking', 'Qwen/qwen3-max-thinking', {}),
    ],
)
def test_run_settings_leave_the_model_id(model, model_id, settings):
    found_id, _, _, found_settings = adapter.model_identity(model)
    assert (found_id, found_settings) == (model_id, settings)


def test_run_settings_are_recorded_with_the_raw_id():
    rows = [
        {
            'Models': 'GPT-oss-20B(medium)',
            'Data Source': 'Self-Reported',
            'Overall': '0.6',
        },
        {
            'Models': 'GPT-oss-20B(high)',
            'Data Source': 'Self-Reported',
            'Overall': '0.7',
        },
    ]
    bundles = adapter.make_logs(rows, retrieved_timestamp='123.0')
    assert [b[0].model_info.id for b in bundles] == ['openai/gpt-oss-20b'] * 2
    details = [b[0].model_info.additional_details for b in bundles]
    assert [d['reasoning_effort'] for d in details] == ['medium', 'high']
    assert [d['raw_model_id'] for d in details] == [
        'openai/gpt-oss-20b-medium',
        'openai/gpt-oss-20b-high',
    ]
    assert len({b[0].evaluation_id for b in bundles}) == 2


def test_export_preflights_all_paths_before_writing(tmp_path):
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    log, _, model_slug = bundles[-1]
    invalid = [*bundles, (log, 'unknown', model_slug)]
    output_dir = tmp_path / 'data' / 'MMLU-Pro'

    try:
        adapter.export(invalid, output_dir)
    except ValueError as exc:
        assert 'must be known' in str(exc)
    else:
        raise AssertionError('expected invalid output identity to fail')

    assert list(output_dir.rglob('*.json')) == []


def test_seed_model_names_use_portable_paths_and_preserve_source_names(
    tmp_path: Path,
):
    source_names = [
        'Seed-OSS-36B-Base(w/ syn.)',
        'Seed-OSS-36B-Base(w/o syn.)',
    ]
    rows = [
        {
            'Models': name,
            'Data Source': 'TIGER-Lab',
            'Model Size(B)': '36',
            'Overall': '0.5',
        }
        for name in source_names
    ]

    bundles = adapter.make_logs(rows, retrieved_timestamp='123.0')

    assert [bundle[2] for bundle in bundles] == [
        'seed-oss-36b-base-w-syn',
        'seed-oss-36b-base-w-o-syn',
    ]
    assert [bundle[0].model_info.name for bundle in bundles] == source_names
    assert [
        bundle[0].model_info.additional_details['raw_model_name']
        for bundle in bundles
    ] == source_names

    output_dir = tmp_path / 'data' / 'mmlu-pro'
    paths = adapter.export(bundles, output_dir)
    assert {path.parent.name for path in paths} == {
        'seed-oss-36b-base-w-syn',
        'seed-oss-36b-base-w-o-syn',
    }
    for path in paths:
        report = validate_file(
            path,
            repo_path=str(path.relative_to(tmp_path)),
            available_files=frozenset(),
            run_semantic_checks=True,
        )
        assert report.valid, report.errors


def test_unsafe_mmlu_route_is_reported_with_its_csv_row(monkeypatch):
    monkeypatch.setattr(adapter, 'slugify', lambda _value: 'gpt-unsafe.')

    result = adapter.convert_logs(
        [
            {
                'Models': 'GPT-4o',
                'Data Source': 'TIGER-Lab',
                'Overall': '0.5',
            }
        ],
        retrieved_timestamp='123.0',
    )

    assert result.records == []
    assert result.failures[0].source_ref == 'CSV row 2'
    assert 'not a safe single datastore path component' in (
        result.failures[0].reason
    )


def test_exaone_resolves_through_the_registry():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    exaone = next(
        b[0] for b in bundles if 'exaone' in b[0].model_info.id.lower()
    )
    assert exaone.model_info.developer == 'LGAI-EXAONE'


def test_metric_config_uses_zero_to_one_continuous_scale():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    log = bundles[0][0]
    overall = next(
        r
        for r in log.evaluation_results
        if r.evaluation_result_id == 'mmlu_pro/overall'
    )
    assert overall.metric_config.min_score == 0.0
    assert overall.metric_config.max_score == 1.0
    assert overall.metric_config.lower_is_better is False
    assert overall.metric_config.metric_kind == 'accuracy'
    assert overall.metric_config.metric_unit == 'proportion'


def test_model_size_captured_when_known():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    exaone = next(
        b[0] for b in bundles if 'exaone' in b[0].model_info.id.lower()
    )
    assert (
        exaone.model_info.additional_details['size_billions_parameters']
        == '2.4'
    )

    gpt4o = next(
        b[0]
        for b in bundles
        if b[0].model_info.id == 'openai/gpt-4o-2024-05-13'
    )
    assert 'size_billions_parameters' not in (
        gpt4o.model_info.additional_details or {}
    )


def test_source_data_is_hf_dataset_pointing_at_results_repo():
    bundles = adapter.make_logs(sample_rows(), retrieved_timestamp='123.0')
    log = bundles[0][0]
    overall = log.evaluation_results[0]
    assert overall.source_data.source_type == 'hf_dataset'
    assert overall.source_data.hf_repo == adapter.RESULTS_HF_REPO

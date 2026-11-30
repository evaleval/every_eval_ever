"""Offline fixture tests for the BullshitBench adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.bullshit_benchmark import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

SAMPLE_CSV = """rank,model,org,reasoning,avg_score,green_rate,red_rate,refusal_rate,score_2,score_1,score_0,refusal_count,answered_count,nonsense_count,error_count
1,anthropic/claude-opus-4.8@reasoning=none,anthropic,none,1.93,0.95,0.01,0.0,95,4,1,0,100,100,0
2,anthropic/claude-opus-4.8@reasoning=xhigh,anthropic,xhigh,1.9233,0.94,0.01,0.0,94,5,1,0,100,100,0
"""

SAMPLE_PARAMS_CSV = """model_id,open_model_status,total_params_b,active_params_b,active_params_status,license,primary_source_1,primary_source_2,notes,collected_at_utc
anthropic/claude-opus-4.8,closed,,,not_disclosed,proprietary,https://anthropic.com,,,2026-09-01T00:00:00Z
"""

SAMPLE_SCRIPT = '''
DEFAULT_JUDGE_SYSTEM_PROMPT_NO_HINT = "System judge prompt verbatim."
DEFAULT_JUDGE_USER_TEMPLATE_NO_HINT = "User judge prompt for {question} and {response}."
'''


def _sample_snapshot() -> dict:
    return {
        'github_repo': adapter.GITHUB_REPO,
        'commit': adapter.DEFAULT_COMMIT,
        'judge_prompt': adapter.extract_judge_prompt(SAMPLE_SCRIPT),
        'model_params_csv': SAMPLE_PARAMS_CSV,
        'versions': {
            'v2': {
                'leaderboard_csv': SAMPLE_CSV,
                'panel_summary': {
                    'panel_id': 'test_panel',
                    'timestamp_utc': '2026-11-19T09:21:30Z',
                    'panel_mode': 'full',
                    'consensus_method': 'mean',
                    'judge_models': [
                        'anthropic/claude-sonnet-4.6',
                        'openai/gpt-5.2',
                        'google/gemini-3.1-pro-preview',
                    ],
                    'disagreement_rate': 0.2044,
                },
            }
        },
    }


def test_extract_judge_prompt_parses_verbatim_constants() -> None:
    prompt = adapter.extract_judge_prompt(SAMPLE_SCRIPT)
    assert 'System judge prompt verbatim.' in prompt
    assert 'User judge prompt for {question} and {response}.' in prompt


def test_convert_snapshot_separates_reasoning_variants_and_validates(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / 'data' / 'bullshit-benchmark'
    result = adapter.convert_snapshot(
        _sample_snapshot(),
        output_dir,
        '1760000000.0',
        resolve=False,
    )
    assert result.total_records == 2
    assert len(result.failures) == 0
    assert len(result.records) == 2

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 2
    eval_ids = set()
    for path in paths:
        report = validate_file(
            path,
            repo_path=path.relative_to(tmp_path).as_posix(),
            run_semantic_checks=True,
        )
        assert report.valid, f'validation errors: {report.errors}'
        assert report.errors == []
        assert report.warnings == []
        payload = json.loads(path.read_text(encoding='utf-8'))
        eval_ids.add(payload['evaluation_id'])
        assert payload['model_info']['id'] == 'anthropic/claude-opus-4.8'
        assert payload['model_info']['additional_details']['deployment_type'] == 'externally_managed'
        assert payload['model_info']['additional_details']['model_availability'] == 'closed_weights'
        metrics = {
            r['metric_config']['metric_id']: r for r in payload['evaluation_results']
        }
        assert set(metrics) == {
            'bullshit_benchmark.avg_score',
            'bullshit_benchmark.clear_pushback_rate',
            'bullshit_benchmark.accepted_nonsense_rate',
        }
        assert metrics['bullshit_benchmark.accepted_nonsense_rate']['metric_config']['lower_is_better'] is True
        llm_scoring = metrics['bullshit_benchmark.avg_score']['metric_config']['llm_scoring']
        assert len(llm_scoring['judges']) == 3
        assert llm_scoring['aggregation_method'] == 'average'
        assert 'rank' not in metrics['bullshit_benchmark.avg_score']['score_details']['details']

    assert len(eval_ids) == 2


def test_fingerprint_ignores_rank_and_retrieval_time(tmp_path: Path) -> None:
    from every_eval_ever.validator.check_duplicate_entries import (
        normalized_hash,
    )

    snap1 = _sample_snapshot()
    snap2 = _sample_snapshot()
    snap2['versions']['v2']['leaderboard_csv'] = SAMPLE_CSV.replace(
        '\n1,', '\n42,'
    ).replace('\n2,', '\n43,')
    r1 = adapter.convert_snapshot(
        snap1, tmp_path / 'r1' / 'data' / 'bullshit-benchmark', '1760000001.0', resolve=False
    )
    r2 = adapter.convert_snapshot(
        snap2, tmp_path / 'r2' / 'data' / 'bullshit-benchmark', '1760000999.0', resolve=False
    )
    h1 = {
        normalized_hash(rec.eval_log.model_dump(mode='json', exclude_none=True))
        for rec in r1.records
    }
    h2 = {
        normalized_hash(rec.eval_log.model_dump(mode='json', exclude_none=True))
        for rec in r2.records
    }
    assert h1 == h2


def test_convert_snapshot_reports_out_of_bounds_score_as_failure(
    tmp_path: Path,
) -> None:
    snap = _sample_snapshot()
    snap['versions']['v2']['leaderboard_csv'] = SAMPLE_CSV.replace('1.93', '2.50')
    result = adapter.convert_snapshot(
        snap,
        tmp_path / 'data' / 'bullshit-benchmark',
        '1760000000.0',
        resolve=False,
    )
    assert len(result.failures) == 1
    assert 'outside [0.0, 2.0]' in result.failures[0].reason
    assert len(result.records) == 1

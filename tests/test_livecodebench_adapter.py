"""Offline fixture tests for the LiveCodeBench adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.livecodebench import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file


def _sample_snapshot() -> dict:
    return {
        'commit': adapter.DEFAULT_COMMIT,
        'releases': {
            'v5': {
                'models': [
                    {
                        'model_name': 'deepseek-chat',
                        'model_repr': 'DeepSeek-V3',
                        'model_style': 'DeepSeekAPI',
                        'release_date': 1719705600000,
                        'link': 'https://huggingface.co/deepseek-ai/DeepSeek-V3',
                    },
                    {
                        'model_name': 'o3-mini',
                        'model_repr': 'O3-Mini-2025-01-31 (Med)',
                        'model_style': 'OpenAIReason',
                        'link': 'htthttps://platform.openai.com/docs/api-reference',
                    },
                ],
                'performances': [
                    {'question_id': 'q1', 'model': 'DeepSeek-V3', 'difficulty': 'easy', 'pass@1': 100.0},
                    {'question_id': 'q2', 'model': 'DeepSeek-V3', 'difficulty': 'medium', 'pass@1': 50.0},
                    {'question_id': 'q3', 'model': 'DeepSeek-V3', 'difficulty': 'hard', 'pass@1': 0.0},
                    {'question_id': 'q1', 'model': 'O3-Mini-2025-01-31 (Med)', 'difficulty': 'easy', 'pass@1': 100.0},
                    {'question_id': 'q2', 'model': 'O3-Mini-2025-01-31 (Med)', 'difficulty': 'hard', 'pass@1': 50.0},
                ],
            },
            'v6': {
                'models': [
                    {
                        'model_name': 'deepseek-chat',
                        'model_repr': 'DeepSeek-V3',
                        'model_style': 'DeepSeekAPI',
                        'link': 'https://huggingface.co/deepseek-ai/DeepSeek-V3',
                    },
                ],
                'performances': [
                    {'question_id': 'q1', 'model': 'DeepSeek-V3', 'difficulty': 'easy', 'pass@1': 100.0},
                    {'question_id': 'q2', 'model': 'DeepSeek-V3', 'difficulty': 'hard', 'pass@1': 40.0},
                ],
            },
        },
    }


def test_convert_snapshot_aggregates_exact_means_and_validates(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / 'data' / 'livecodebench'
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
    by_name = {}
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
        by_name[payload['model_info']['name']] = payload

    ds = by_name['DeepSeek-V3']
    assert ds['model_info']['id'] == 'deepseek-ai/DeepSeek-V3'
    assert ds['model_info']['inference_platform'] == 'deepseek'
    assert ds['model_info']['additional_details']['deployment_type'] == 'externally_managed'
    by_eval = {r['evaluation_name']: r for r in ds['evaluation_results']}
    assert by_eval['livecodebench-v5']['score_details']['score'] == pytest.approx(50.0)
    assert by_eval['livecodebench-v5']['score_details']['uncertainty']['num_samples'] == 3
    assert by_eval['livecodebench-v5.easy']['score_details']['score'] == pytest.approx(100.0)
    assert by_eval['livecodebench-v5.medium']['score_details']['score'] == pytest.approx(50.0)
    assert by_eval['livecodebench-v5.hard']['score_details']['score'] == pytest.approx(0.0)
    assert by_eval['livecodebench-v6']['score_details']['score'] == pytest.approx(70.0)
    assert by_eval['livecodebench-v6']['source_data']['hf_repo'] == 'livecodebench/code_generation_lite'

    o3 = by_name['O3-Mini-2025-01-31 (Med)']
    assert o3['model_info']['developer'] == 'openai'
    assert o3['model_info']['additional_details']['deployment_type'] == 'externally_managed'
    assert o3['evaluation_results'][0]['generation_config']['additional_details']['source_variant'] == 'Med'

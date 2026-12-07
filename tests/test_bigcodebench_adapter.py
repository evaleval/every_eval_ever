"""Offline fixture tests for the BigCodeBench adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.bigcodebench import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file


def _sample_snapshot() -> dict:
    return {
        'commit': adapter.DEFAULT_COMMIT,
        'splits': {
            'full': {
                'Magicoder-S-DS-6.7B': {
                    'link': 'https://huggingface.co/ise-uiuc/Magicoder-S-DS-6.7B',
                    'open-data': 'Partial',
                    'pass@1': {'instruct': 36.2, 'complete': 47.6},
                    'prompted': True,
                    'moe': False,
                    'size': 6.7,
                    'act_param': 6.7,
                    'date': '2024-12-04',
                },
                'StarCoder2-3B': {
                    'link': 'https://huggingface.co/bigcode/starcoder2-3b',
                    'open-data': 'Full',
                    'pass@1': {'instruct': None, 'complete': 21.4},
                    'prompted': False,
                    'moe': False,
                    'size': 3.0,
                    'date': '2024-06-15',
                },
                'GPT-4o-2024-05-13': {
                    'link': 'https://openai.com/index/hello-gpt-4o/',
                    'open-data': 'None',
                    'pass@1': {'instruct': 51.1, 'complete': 61.1},
                    'date': '2024-06-15',
                },
            },
            'hard': {
                'Magicoder-S-DS-6.7B': {
                    'link': 'https://huggingface.co/ise-uiuc/Magicoder-S-DS-6.7B',
                    'pass@1': {'instruct': 13.5, 'complete': 12.8},
                    'date': '2024-12-04',
                },
                'StarCoder2-3B': {
                    'link': 'https://huggingface.co/bigcode/starcoder2-3b',
                    'pass@1': {'instruct': None, 'complete': 4.7},
                    'date': '2024-06-15',
                },
                'GPT-4o-2024-05-13': {
                    'link': 'https://openai.com/index/hello-gpt-4o/',
                    'pass@1': {'instruct': 25.0, 'complete': 29.1},
                    'date': '2024-06-15',
                },
            },
        },
    }


def test_convert_snapshot_separates_splits_and_protocols_cleanly(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / 'data' / 'bigcodebench'
    result = adapter.convert_snapshot(
        _sample_snapshot(),
        output_dir,
        '1760000000.0',
        resolve=False,
    )
    assert result.total_records == 3
    assert len(result.failures) == 0
    assert len(result.records) == 3

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 3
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

    magic = by_name['Magicoder-S-DS-6.7B']
    assert magic['model_info']['id'] == 'ise-uiuc/Magicoder-S-DS-6.7B'
    assert magic['model_info']['additional_details']['model_availability'] == 'open_weights'
    assert {r['evaluation_name'] for r in magic['evaluation_results']} == {
        'bigcodebench.complete',
        'bigcodebench.instruct',
        'bigcodebench-hard.complete',
        'bigcodebench-hard.instruct',
    }

    base_model = by_name['StarCoder2-3B']
    assert {r['evaluation_name'] for r in base_model['evaluation_results']} == {
        'bigcodebench.complete',
        'bigcodebench-hard.complete',
    }

    closed = by_name['GPT-4o-2024-05-13']
    assert closed['model_info']['developer'] == 'openai'
    assert closed['model_info']['additional_details']['deployment_type'] == 'externally_managed'
    assert closed['model_info']['additional_details']['model_availability'] == 'closed_weights'


def test_convert_snapshot_records_out_of_bounds_score_as_failure(
    tmp_path: Path,
) -> None:
    snap = _sample_snapshot()
    snap['splits']['full']['GPT-4o-2024-05-13']['pass@1']['complete'] = 142.0
    result = adapter.convert_snapshot(
        snap,
        tmp_path / 'data' / 'bigcodebench',
        '1760000000.0',
        resolve=False,
    )
    assert len(result.failures) == 1
    assert 'outside [0, 100]' in result.failures[0].reason
    assert len(result.records) == 2

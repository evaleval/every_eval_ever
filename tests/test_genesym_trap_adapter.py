"""Offline fixture tests for the GeneSym-Trap adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.genesym_trap import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file


def _scores(n: int, acc: float, sw: float) -> dict:
    return {
        'n': n,
        'accuracy': acc,
        'silent_wrong_rate': sw,
        'wrong_flag_rate': 0.1,
        'invalid_rate': round(1 - acc - sw - 0.1, 4),
        'by_category': {
            'approved': {
                'n': 545,
                'accuracy': 0.8422,
                'silent_wrong_rate': 0.0312,
            },
            'ensembl_id': {
                'n': 279,
                'accuracy': 0.0,
                'silent_wrong_rate': 0.7921,
            },
        },
    }


RUN = {
    'key': 'medgemma-27b-text-it-fp8',
    'meta': {
        'repo': 'google/medgemma-27b-text-it',
        'llm_args': {'quantization': 'fp8_per_tensor'},
        'vllm': '0.35.0',
        'max_model_len': 4096,
        'decoding': 'greedy, temperature 0, enable_thinking=False',
    },
    'items': _scores(3804, 0.2676, 0.1606),
    'lists': {
        **_scores(4146, 0.631, 0.0157),
        'lists': 200,
        'lists_without_silent_error': 0.755,
    },
}


def test_convert_produces_semantically_valid_records(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / adapter.COLLECTION
    result = adapter.convert([RUN], out_dir, retrieved='1760000000.0')
    assert result.failures == []

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 1
    report = validate_file(
        paths[0],
        repo_path=paths[0].relative_to(tmp_path).as_posix(),
        run_semantic_checks=True,
    )
    assert report.errors == [], report.errors
    assert report.warnings == [], report.warnings

    data = json.loads(paths[0].read_text(encoding='utf-8'))
    details = data['model_info']['additional_details']
    assert details['quantization'] == 'fp8_per_tensor'
    assert details['deployment_type'] == 'self_deployed'
    results = {
        (r['evaluation_name'], r['metric_config']['metric_id']): r
        for r in data['evaluation_results']
    }
    # items 4 + lists 5 + 2 categories x 2 metrics.
    assert len(results) == 13
    silent = results[('genesym-trap.items', 'genesym-trap.silent_wrong_rate')]
    assert silent['score_details']['score'] == 0.1606
    assert silent['metric_config']['lower_is_better'] is True
    lists = results[
        ('genesym-trap.lists', 'genesym-trap.lists_without_silent_error')
    ]
    assert lists['score_details']['uncertainty']['num_samples'] == 200
    ens = results[('genesym-trap.items.ensembl_id', 'accuracy')]
    assert ens['source_data']['additional_details']['category'] == 'ensembl_id'


def test_bad_score_recorded_as_failure(tmp_path: Path) -> None:
    bad = {**RUN, 'items': {**RUN['items'], 'accuracy': None}}
    result = adapter.convert(
        [bad], tmp_path / 'data' / adapter.COLLECTION, retrieved='1.0'
    )
    assert result.records == []
    assert [f.source_ref for f in result.failures] == [RUN['key']]

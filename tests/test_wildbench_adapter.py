"""Offline unit tests for the WildBench v2 leaderboard adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.wildbench import adapter
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import main as validate_main

FIXTURE = (
    Path(__file__).resolve().parent / 'data' / 'wildbench' / 'snapshot.json'
)


def _load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'wildbench'
    rc = adapter.main(
        [
            '--input-json',
            str(FIXTURE),
            '--output-dir',
            str(out_dir),
        ]
    )
    assert rc == 0

    files = sorted(out_dir.rglob('*.json'))
    assert len(files) == 8

    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )

    by_key = {}
    path_by_key = {}
    for p in files:
        record = json.loads(p.read_text(encoding='utf-8'))
        key = record['model_info']['additional_details']['source_model_key']
        by_key[key] = record
        path_by_key[key] = p

    # Closed-weights API model with vendor URL
    gpt4o = by_key['gpt-4o-2024-05-13']
    assert gpt4o['model_info']['id'] == 'openai/gpt-4o-2024-05-13'
    assert gpt4o['model_info']['developer'] == 'openai'
    assert (
        gpt4o['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        gpt4o['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    assert len(gpt4o['evaluation_results']) == 11
    by_eval = {r['evaluation_name']: r for r in gpt4o['evaluation_results']}
    assert by_eval['wildbench.wb_score']['score_details'][
        'score'
    ] == pytest.approx(58.80742913000978)
    assert by_eval['wildbench.wb_score']['metric_config']['min_score'] == -80.0
    assert by_eval['wildbench.wb_score']['metric_config']['max_score'] == 100.0
    assert by_eval['wildbench.wb_score']['score_details']['uncertainty'] == {
        'num_samples': 1023
    }
    assert by_eval['wildbench.wb_elo']['score_details'][
        'score'
    ] == pytest.approx(1236.6659548269583)
    assert by_eval['wildbench.wb_elo']['metric_config']['min_score'] == (
        '-Infinity'
    )
    assert by_eval['wildbench.wb_elo']['metric_config']['max_score'] == (
        'Infinity'
    )
    assert by_eval['wildbench.wb_elo_lc']['score_details'][
        'score'
    ] == pytest.approx(1227.0583503209832)

    # Open-weights HF model preserves exact HF path spelling matching model_info.id
    llama = by_key['Meta-Llama-3-70B-Instruct']
    assert llama['model_info']['id'] == 'meta-llama/Meta-Llama-3-70B-Instruct'
    assert llama['model_info']['developer'] == 'meta'
    assert (
        path_by_key['Meta-Llama-3-70B-Instruct'].parent.name
        == 'Meta-Llama-3-70B-Instruct'
    )
    assert (
        path_by_key['Meta-Llama-3-70B-Instruct'].parent.parent.name
        == 'meta-llama'
    )
    assert (
        llama['model_info']['additional_details']['model_id_verified'] == 'true'
    )
    assert (
        llama['model_info']['additional_details']['model_availability']
        == 'open_weights'
    )

    # Greedy suffix sets temperature=0.0
    qwen_greedy = by_key['Qwen1.5-72B-Chat-greedy']
    assert qwen_greedy['model_info']['id'] == 'Qwen/Qwen1.5-72B-Chat'
    assert qwen_greedy['model_info']['developer'] == 'alibaba'
    assert (
        qwen_greedy['evaluation_results'][0]['generation_config'][
            'generation_args'
        ]['temperature']
        == 0.0
    )

    # Negative WB-Score (below checklist midpoint 5.0) is valid within [-80, 100]
    gemma2b = by_key['gemma-2b-it']
    gemma_evals = {
        r['evaluation_name']: r for r in gemma2b['evaluation_results']
    }
    assert gemma_evals['wildbench.wb_score']['score_details']['score'] < 0.0

    # Prefix fallback when model_info entry is absent
    ds = by_key['deepseek-coder-v2']
    assert ds['model_info']['developer'] == 'deepseek'
    assert ds['model_info']['id'] == 'deepseek/deepseek-coder-v2'

    # Mistral-Large-2 is not forced to closed_weights
    mistral = by_key['Mistral-Large-2']
    assert mistral['model_info']['developer'] == 'mistralai'
    assert (
        mistral['model_info']['additional_details']['model_availability']
        == 'unknown'
    )

    # Model absent from score.json still converts without num_samples
    gemma27 = by_key['gemma-2-27b-it']
    gemma27_evals = {
        r['evaluation_name']: r for r in gemma27['evaluation_results']
    }
    assert (
        'uncertainty'
        not in gemma27_evals['wildbench.wb_score']['score_details']
    )


def test_emit_source_version_is_deterministic_and_sensitive(
    tmp_path: Path, capsys
) -> None:
    rc = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    assert rc == 0
    v1 = capsys.readouterr().out.strip()
    assert v1.startswith('8:')

    payload = _load_fixture()
    payload['all_stat']['gpt-4o-2024-05-13']['WB_score'] = 59.0
    alt = tmp_path / 'alt.json'
    alt.write_text(json.dumps(payload), encoding='utf-8')
    rc2 = adapter.main(['--input-json', str(alt), '--emit-source-version'])
    assert rc2 == 0
    v2 = capsys.readouterr().out.strip()
    assert v1 != v2


def test_save_raw_json_rejects_path_inside_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'wildbench'
    with pytest.raises(SystemExit, match='outside --output-dir'):
        adapter.main(
            [
                '--input-json',
                str(FIXTURE),
                '--output-dir',
                str(out_dir),
                '--save-raw-json',
                str(out_dir / 'raw.json'),
            ]
        )


def test_per_row_failure_isolation_and_report(tmp_path: Path) -> None:
    payload = _load_fixture()
    payload['all_stat']['mystery-model-xyz'] = {'WB_score': 50.0}
    bad_snap = tmp_path / 'bad.json'
    bad_snap.write_text(json.dumps(payload), encoding='utf-8')
    out_dir = tmp_path / 'data' / 'wildbench'
    report_path = tmp_path / 'failures.json'

    with pytest.raises(SourceRecordsError):
        adapter.main(
            [
                '--input-json',
                str(bad_snap),
                '--output-dir',
                str(out_dir),
                '--failure-report',
                str(report_path),
            ]
        )

    assert len(list(out_dir.rglob('*.json'))) == 8
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert len(report['failed_records']) == 1
    assert report['failed_records'][0]['source_ref'] == 'mystery-model-xyz'


def test_out_of_range_wb_score_fails_row(tmp_path: Path) -> None:
    payload = copy.deepcopy(_load_fixture())
    payload['all_stat']['gpt-4o-2024-05-13']['WB_score'] = 150.0
    result = adapter.convert_payload(payload, tmp_path / 'data' / 'wildbench')
    assert len(result.records) == 7
    assert len(result.failures) == 1
    assert result.failures[0].source_ref == 'gpt-4o-2024-05-13'

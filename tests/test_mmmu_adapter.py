"""Offline unit tests for the MMMU & MMMU-Pro leaderboard adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.mmmu import adapter
from every_eval_ever.helpers import SourceRecordsError
from every_eval_ever.validate import main as validate_main

FIXTURE = Path(__file__).resolve().parent / 'data' / 'mmmu' / 'snapshot.json'


def _load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'mmmu'
    report_path = tmp_path / 'reports' / 'mmmu_failures.json'
    rc = adapter.main(
        [
            '--input-json',
            str(FIXTURE),
            '--output-dir',
            str(out_dir),
            '--failure-report',
            str(report_path),
        ]
    )
    assert rc == 0

    files = sorted(out_dir.rglob('*.json'))
    # 12 rows in fixture: 2 non-model baselines excluded, 10 model rows kept.
    assert len(files) == 10

    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['failed_record_count'] == 0
    assert report['excluded_record_count'] == 2
    excluded_refs = {item['source_ref'] for item in report['excluded_records']}
    assert excluded_refs == {'Human Expert (High)', 'Random Choice'}

    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )

    by_name = {}
    path_by_name = {}
    for p in files:
        record = json.loads(p.read_text(encoding='utf-8'))
        name = record['model_info']['name']
        by_name[name] = record
        path_by_name[name] = p

    # Proprietary model with validation + test + pro splits, all author-reported.
    horus = by_name['iMed-6 Horus']
    assert horus['evaluation_id'] == 'mmmu/imed-6-horus/2026-12-15'
    assert horus['model_info']['developer'] == 'unattributed'
    assert (
        horus['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        horus['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    assert (
        horus['source_metadata']['evaluator_relationship'] == 'first_party'
    )
    # 7 validation + 7 test + 3 pro = 17 results.
    assert len(horus['evaluation_results']) == 17
    by_eval = {r['evaluation_name']: r for r in horus['evaluation_results']}
    val_overall = by_eval['mmmu.validation.overall']
    assert val_overall['score_details']['score'] == pytest.approx(88.8)
    assert val_overall['metric_config']['metric_id'] == 'accuracy'
    assert val_overall['metric_config']['metric_unit'] == 'percent'
    assert val_overall['metric_config']['min_score'] == 0.0
    assert val_overall['metric_config']['max_score'] == 100.0
    assert val_overall['score_details']['uncertainty'] == {'num_samples': 900}
    assert val_overall['source_data']['hf_repo'] == 'MMMU/MMMU'
    assert val_overall['source_data']['hf_split'] == 'validation'
    assert val_overall['score_details']['details']['reported_by'] == 'author'

    test_overall = by_eval['mmmu.test.overall']
    assert test_overall['score_details']['score'] == pytest.approx(85.7)
    assert test_overall['score_details']['uncertainty'] == {
        'num_samples': 10500
    }

    pro_overall = by_eval['mmmu-pro.overall']
    assert pro_overall['score_details']['score'] == pytest.approx(87.2)
    assert pro_overall['source_data']['hf_repo'] == 'MMMU/MMMU_Pro'
    assert by_eval['mmmu-pro.standard']['score_details']['score'] == (
        pytest.approx(87.8)
    )
    assert by_eval['mmmu-pro.vision']['score_details']['score'] == (
        pytest.approx(86.5)
    )

    # Open-source model with direct Hugging Face model link.
    internvl = by_name['InternVL2.5-78B']
    assert internvl['model_info']['id'] == 'OpenGVLab/InternVL2_5-78B'
    assert (
        internvl['model_info']['additional_details']['model_id_source']
        == 'leaderboard_hf_link'
    )
    assert (
        internvl['model_info']['additional_details']['model_availability']
        == 'open_weights'
    )
    assert (
        internvl['model_info']['additional_details']['deployment_type']
        == 'unknown'
    )

    # HF organization-only link (1 path segment) is not mistaken for a model repo.
    hpt = by_name['HPT Pro']
    assert hpt['model_info']['developer'] == 'unattributed'
    assert (
        hpt['model_info']['additional_details']['model_id_source']
        == 'leaderboard_labels'
    )

    # Mixed official + author splits -> evaluator_relationship == 'other'.
    gpt4o = by_name['GPT-4o (0513)']
    assert gpt4o['source_metadata']['evaluator_relationship'] == 'other'
    gpt_evals = {r['evaluation_name']: r for r in gpt4o['evaluation_results']}
    assert (
        gpt_evals['mmmu.validation.overall']['score_details']['details'][
            'reported_by'
        ]
        == 'author'
    )
    assert (
        gpt_evals['mmmu-pro.overall']['score_details']['details'][
            'reported_by'
        ]
        == 'mmmu_team'
    )

    # DeepSeek-VL2 unrendered validation keys preserved in source_metadata.
    dsvl2 = by_name['DeepSeek-VL2']
    assert [r['evaluation_name'] for r in dsvl2['evaluation_results']] == [
        'mmmu.validation.overall'
    ]
    unmapped = json.loads(
        dsvl2['source_metadata']['additional_details'][
            'unmapped_source_fields'
        ]
    )
    assert unmapped == {'validation': {'standard': '60.2', 'vision': '42.0'}}

    # Plus-suffix models keep distinct evaluation_ids.
    assert (
        by_name['LLaVA-Critic-R1']['evaluation_id']
        != by_name['LLaVA-Critic-R1+']['evaluation_id']
    )
    assert (
        by_name['LLaVA-Critic-R1+']['evaluation_id']
        == 'mmmu/llava-critic-r1-plus/2025-08-30'
    )


def test_emit_source_version_is_deterministic_and_ignores_baselines(
    tmp_path: Path, capsys
) -> None:
    payload = _load_fixture()
    v1 = adapter.source_version(payload)
    assert v1.startswith('2026-12-19:10:')

    # Removing excluded human/random rows must not change the version token.
    trimmed = copy.deepcopy(payload)
    trimmed['leaderboardData'] = [
        r
        for r in trimmed['leaderboardData']
        if r['info']['type'] not in adapter.EXCLUDED_ROW_TYPES
    ]
    assert adapter.source_version(trimmed) == v1

    # CLI --emit-source-version prints the exact same token.
    rc = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    assert rc == 0
    assert capsys.readouterr().out.strip() == v1


def test_parse_hf_model_link_filters_non_model_urls() -> None:
    assert adapter._parse_hf_model_link(
        'https://huggingface.co/OpenGVLab/InternVL2_5-78B'
    ) == ('OpenGVLab', 'InternVL2_5-78B')
    assert adapter._parse_hf_model_link('https://huggingface.co/HyperGAI') is None
    assert (
        adapter._parse_hf_model_link(
            'https://huggingface.co/datasets/MMMU/MMMU'
        )
        is None
    )
    assert (
        adapter._parse_hf_model_link('https://huggingface.co/spaces/org/app')
        is None
    )
    assert adapter._parse_hf_model_link('https://arxiv.org/abs/2311.16502') is None


def test_out_of_range_score_fails_row_and_raises(tmp_path: Path) -> None:
    payload = _load_fixture()
    bad = copy.deepcopy(payload)
    bad['leaderboardData'] = [
        {
            'info': {
                'name': 'BrokenModel',
                'size': '7B',
                'date': '2026-01-01',
                'type': 'open_source',
            },
            'validation': {'overall': '105.5'},
        }
    ]
    snap = tmp_path / 'bad.json'
    snap.write_text(json.dumps(bad), encoding='utf-8')
    out_dir = tmp_path / 'data' / 'mmmu'
    report_path = tmp_path / 'bad_report.json'
    with pytest.raises(SourceRecordsError):
        adapter.main(
            [
                '--input-json',
                str(snap),
                '--output-dir',
                str(out_dir),
                '--failure-report',
                str(report_path),
            ]
        )
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['failed_record_count'] == 1
    assert 'between 0 and 100' in report['failed_records'][0]['reason']


def test_save_raw_json_refuses_path_inside_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'mmmu'
    with pytest.raises(SystemExit):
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

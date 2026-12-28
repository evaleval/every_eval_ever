"""Offline unit tests for the MathVista leaderboard adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.mathvista import adapter
from every_eval_ever.helpers import SourceRecordsError
from every_eval_ever.validate import main as validate_main

FIXTURE = Path(__file__).resolve().parent / 'data' / 'mathvista' / 'snapshot.js'


def _load_fixture() -> dict:
    return adapter.load_payload(FIXTURE)


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'mathvista'
    report_path = tmp_path / 'reports' / 'mathvista_failures.json'
    rc = adapter.main(
        [
            '--input-js',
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
    assert excluded_refs == {'Human Performance*', 'Random Chance'}

    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )

    by_name = {}
    for p in files:
        record = json.loads(p.read_text(encoding='utf-8'))
        by_name[record['model_info']['name']] = record

    # Gold-medal model: medal stripped for stable evaluation_id, raw label kept.
    dream = by_name['DreamPRM (o4-mini)']
    assert dream['evaluation_id'] == 'mathvista/dreamprm-o4-mini/2025-06-04'
    assert (
        dream['model_info']['additional_details']['raw_source_model_label']
        == 'DreamPRM (o4-mini) \U0001f947'
    )
    assert (
        dream['model_info']['additional_details']['method_category'] == 'Reason'
    )
    # 1 overall + 5 task + 7 reasoning = 13 results.
    assert len(dream['evaluation_results']) == 13
    by_eval = {r['evaluation_name']: r for r in dream['evaluation_results']}
    overall = by_eval['mathvista.testmini.all']
    assert overall['score_details']['score'] == pytest.approx(85.2)
    assert overall['metric_config']['metric_id'] == 'accuracy'
    assert overall['metric_config']['metric_unit'] == 'percent'
    assert overall['metric_config']['min_score'] == 0.0
    assert overall['metric_config']['max_score'] == 100.0
    assert overall['score_details']['uncertainty'] == {'num_samples': 1000}
    assert overall['source_data']['hf_repo'] == 'AI4Math/MathVista'
    assert overall['source_data']['hf_split'] == 'testmini'
    assert by_eval['mathvista.testmini.gps']['score_details'][
        'score'
    ] == pytest.approx(95.7)
    assert by_eval['mathvista.testmini.sta']['score_details'][
        'score'
    ] == pytest.approx(91.1)

    # Matching HF repo link is resolved into model_info.id.
    ovis = by_name['Ovis2_34B']
    assert ovis['model_info']['id'] == 'AIDC-AI/Ovis2-34B'
    assert (
        ovis['model_info']['additional_details']['model_id_source']
        == 'leaderboard_hf_link'
    )
    assert (
        ovis['model_info']['additional_details']['model_availability']
        == 'open_weights'
    )

    # Truncated model label matching HF repo prefix resolves cleanly.
    phi4 = by_name['Phi-4-multimodal-ins']
    assert phi4['model_info']['id'] == 'microsoft/Phi-4-multimodal-instruct'

    # Mismatched upstream HF link (Qwen2VL-72B -> Qwen/QVQ-72B-Preview) is NOT
    # misattributed to QVQ-72B-Preview.
    qwen2 = by_name['Qwen2VL-72B']
    assert qwen2['model_info']['id'] == 'Qwen2VL-72B'
    assert qwen2['model_info']['developer'] == 'unattributed'
    assert (
        qwen2['model_info']['additional_details']['model_id_source']
        == 'leaderboard_labels'
    )
    assert (
        qwen2['source_metadata']['additional_details']['source_url']
        == 'https://huggingface.co/Qwen/QVQ-72B-Preview'
    )

    # Row with only ALL reported (dashes for sub-metrics) emits 1 result.
    gpt4o = by_name['GPT-4o']
    assert len(gpt4o['evaluation_results']) == 1
    assert gpt4o['evaluation_results'][0]['evaluation_name'] == (
        'mathvista.testmini.all'
    )


def test_source_version_is_deterministic_and_rank_invariant() -> None:
    payload = _load_fixture()
    v1 = adapter.source_version(payload)

    # Re-numbering rank keys and moving medal emoji should not change version.
    reordered = {}
    for idx, (k, row) in enumerate(reversed(list(payload.items())), start=100):
        cloned = copy.deepcopy(row)
        if k == '1':
            cloned['Model'] = 'DreamPRM (o4-mini) \U0001f948'
        reordered[str(idx)] = cloned
    assert adapter.source_version(reordered) == v1

    mutated = copy.deepcopy(payload)
    mutated['1']['ALL'] = 86.0
    assert adapter.source_version(mutated) != v1


def test_emit_source_version_cli(capsys) -> None:
    rc = adapter.main(['--input-js', str(FIXTURE), '--emit-source-version'])
    assert rc == 0
    token = capsys.readouterr().out.strip()
    assert token.startswith('2025-06-04:10:')


def test_save_raw_json_inside_output_dir_rejected(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'mathvista'
    with pytest.raises(SystemExit):
        adapter.main(
            [
                '--input-js',
                str(FIXTURE),
                '--output-dir',
                str(out_dir),
                '--save-raw-json',
                str(out_dir / 'raw.json'),
            ]
        )


def test_unmapped_fields_preserved_and_bad_rows_fail_loudly(
    tmp_path: Path,
) -> None:
    payload = _load_fixture()
    payload['1']['EXTRA_COL'] = 'custom_tag'
    payload['999'] = {
        'Model': 'BrokenModel',
        'Method': 'LMM',
        'Source': 'https://example.org',
        'Date': '2025-01-01',
        'ALL': 123.4,  # out of [0, 100] range
    }

    res = adapter.convert_payload(
        payload,
        tmp_path / 'out',
        retrieved_timestamp='1700000000.0',
    )
    assert len(res.records) == 10
    assert len(res.exclusions) == 2
    assert len(res.failures) == 1
    assert res.failures[0].source_ref == 'BrokenModel'

    dream_rec = next(
        r.eval_log
        for r in res.records
        if r.eval_log.model_info.name == 'DreamPRM (o4-mini)'
    )
    assert json.loads(
        dream_rec.source_metadata.additional_details['unmapped_source_fields']
    ) == {'EXTRA_COL': 'custom_tag'}

    with pytest.raises(SourceRecordsError):
        res.raise_if_incomplete()

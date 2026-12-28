"""Offline unit tests for the CharXiv validation leaderboard adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.charxiv import adapter
from every_eval_ever.helpers import SourceRecordsError
from every_eval_ever.validate import main as validate_main

FIXTURE = Path(__file__).resolve().parent / 'data' / 'charxiv' / 'snapshot.csv'


def _load_rows() -> list[list[str]]:
    return adapter.parse_csv(adapter.load_csv_text(FIXTURE))


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'charxiv'
    report_path = tmp_path / 'reports' / 'charxiv_failures.json'
    rc = adapter.main(
        [
            '--input-csv',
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
    assert excluded_refs == {'Human', 'Random (GPT-4o)'}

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

    # Proprietary model with full 11 metrics (5 reasoning + 6 descriptive).
    claude35 = by_name['Claude 3.5 Sonnet']
    assert claude35['evaluation_id'] == 'charxiv/claude-3.5-sonnet'
    assert (
        claude35['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        claude35['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    assert len(claude35['evaluation_results']) == 11
    by_eval = {r['evaluation_name']: r for r in claude35['evaluation_results']}
    r_overall = by_eval['charxiv.validation.reasoning.overall']
    assert r_overall['score_details']['score'] == pytest.approx(60.2)
    assert r_overall['score_details']['uncertainty'] == {'num_samples': 1000}
    assert r_overall['source_data']['hf_repo'] == 'princeton-nlp/CharXiv'
    assert r_overall['source_data']['hf_split'] == 'validation'

    d_overall = by_eval['charxiv.validation.descriptive.overall']
    assert d_overall['score_details']['score'] == pytest.approx(84.3)
    assert d_overall['score_details']['uncertainty'] == {'num_samples': 4000}
    assert by_eval['charxiv.validation.reasoning.tg']['score_details'][
        'score'
    ] == pytest.approx(78.79)
    assert by_eval['charxiv.validation.descriptive.comp']['score_details'][
        'score'
    ] == pytest.approx(48.66)

    # Open model with reported [V/L] parameter size.
    phi3 = by_name['Phi-3 Vision']
    assert (
        phi3['model_info']['additional_details']['model_availability']
        == 'open_weights'
    )
    assert (
        phi3['model_info']['additional_details']['reported_parameter_size_vl_b']
        == '0.3 / 4'
    )

    # Domain-specific specialist keeps category without over-claiming availability.
    chartgemma = by_name['ChartGemma']
    assert (
        chartgemma['model_info']['additional_details']['source_weight_category']
        == 'Domain-specific'
    )
    assert (
        chartgemma['model_info']['additional_details']['model_availability']
        == 'unknown'
    )

    # Partial row (o3 (high)): only overall reasoning + overall descriptive.
    o3 = by_name['o3 (high)']
    assert {r['evaluation_name'] for r in o3['evaluation_results']} == {
        'charxiv.validation.reasoning.overall',
        'charxiv.validation.descriptive.overall',
    }

    # Reasoning-only row (Claude 3.7 Sonnet): descriptive columns are '-'.
    claude37 = by_name['Claude 3.7 Sonnet']
    assert len(claude37['evaluation_results']) == 5
    assert all(
        '.reasoning.' in r['evaluation_name']
        for r in claude37['evaluation_results']
    )


def test_source_version_is_order_invariant() -> None:
    rows = _load_rows()
    v1 = adapter.source_version(rows)
    assert adapter.source_version(list(reversed(rows))) == v1

    mutated = [list(r) for r in rows]
    mutated[2][3] = '61.00'
    assert adapter.source_version(mutated) != v1


def test_emit_source_version_cli(capsys) -> None:
    rc = adapter.main(['--input-csv', str(FIXTURE), '--emit-source-version'])
    assert rc == 0
    token = capsys.readouterr().out.strip()
    assert token.startswith('10:')


def test_header_drift_raises_and_bad_rows_fail_loudly(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='Unexpected CharXiv CSV header'):
        adapter.parse_csv('Model,Weight,WrongHeader\nA,Open,1.0\n')

    rows = _load_rows()
    rows.append(
        [
            'BrokenModel',
            'Open',
            'Unknown',
            '150.00',  # invalid > 100
            '-',
            '-',
            '-',
            '-',
            '-',
            '-',
            '-',
            '-',
            '-',
            '-',
        ]
    )
    res = adapter.convert_rows(
        rows, tmp_path / 'out', retrieved_timestamp='1700000000.0'
    )
    assert len(res.records) == 10
    assert len(res.exclusions) == 2
    assert len(res.failures) == 1
    assert res.failures[0].source_ref == 'BrokenModel'

    with pytest.raises(SourceRecordsError):
        res.raise_if_incomplete()


def test_save_raw_csv_inside_output_dir_rejected(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'charxiv'
    with pytest.raises(SystemExit):
        adapter.main(
            [
                '--input-csv',
                str(FIXTURE),
                '--output-dir',
                str(out_dir),
                '--save-raw-csv',
                str(out_dir / 'val_result.csv'),
            ]
        )

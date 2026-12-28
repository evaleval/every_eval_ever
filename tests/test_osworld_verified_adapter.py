"""Offline unit tests for the OSWorld-Verified leaderboard adapter."""

from __future__ import annotations

import copy
import io
import json
import zipfile
from pathlib import Path

import pytest

from every_eval_ever.adapters.osworld_verified import adapter
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import main as validate_main

FIXTURE = (
    Path(__file__).resolve().parent
    / 'data'
    / 'osworld_verified'
    / 'snapshot.json'
)


def _load_fixture() -> list[dict[str, str]]:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def _build_minimal_xlsx() -> bytes:
    """Create a tiny valid .xlsx workbook in memory (shared + inline strings)."""
    shared_strings = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'count="8" uniqueCount="8">'
        '<si><t>Model</t></si>'
        '<si><t>Institution</t></si>'
        '<si><t>Approach type</t></si>'
        '<si><t>Max steps</t></si>'
        '<si><t>Date</t></si>'
        '<si><t>Success rate</t></si>'
        '<si><t>Success/Total</t></si>'
        '<si><t>chrome</t></si>'
        '</sst>'
    )
    sheet1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData>'
        '<row r="1">'
        '<c r="A1" t="s"><v>0</v></c>'
        '<c r="B1" t="s"><v>1</v></c>'
        '<c r="C1" t="s"><v>2</v></c>'
        '<c r="D1" t="s"><v>3</v></c>'
        '<c r="E1" t="s"><v>4</v></c>'
        '<c r="F1" t="s"><v>5</v></c>'
        '<c r="G1" t="s"><v>6</v></c>'
        '<c r="H1" t="s"><v>7</v></c>'
        '</row>'
        '<row r="2">'
        '<c r="A2" t="inlineStr"><is><t>test-cua-1</t></is></c>'
        '<c r="B2" t="inlineStr"><is><t>OpenAI</t></is></c>'
        '<c r="C2" t="inlineStr"><is><t>General model</t></is></c>'
        '<c r="D2"><v>50</v></c>'
        '<c r="E2"><v>45866</v></c>'
        '<c r="F2"><v>42.5</v></c>'
        '<c r="G2" t="inlineStr"><is><t>153.4/361</t></is></c>'
        '<c r="H2" t="inlineStr"><is><t>23/46</t></is></c>'
        '</row>'
        '</sheetData>'
        '</worksheet>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr('xl/sharedStrings.xml', shared_strings)
        zf.writestr('xl/worksheets/sheet1.xml', sheet1)
    return buf.getvalue()


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'osworld-verified'
    report_path = tmp_path / 'report.json'
    rc = adapter.main(
        [
            '--input-file',
            str(FIXTURE),
            '--output-dir',
            str(out_dir),
            '--failure-report',
            str(report_path),
        ]
    )
    assert rc == 0

    files = sorted(out_dir.rglob('*.json'))
    # 12 rows: 2 placeholders excluded, 2 multi-run pairs merged -> 8 logs
    assert len(files) == 8

    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert len(report['failed_records']) == 0
    assert len(report['excluded_records']) == 2

    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )

    by_eval_id = {}
    path_by_eval_id = {}
    for p in files:
        record = json.loads(p.read_text(encoding='utf-8'))
        by_eval_id[record['evaluation_id']] = record
        path_by_eval_id[record['evaluation_id']] = p

    # Multi-run aggregation for computer-use-preview at 100 steps (31.4 & 29.63)
    cua_100 = by_eval_id[
        'osworld-verified/openai/computer-use-preview/steps-100'
    ]
    assert cua_100['model_info']['id'] == 'openai/computer-use-preview'
    assert cua_100['model_info']['developer'] == 'openai'
    assert cua_100['evaluation_timestamp'] == '2025-07-28'
    assert (
        cua_100['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        cua_100['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    assert len(cua_100['evaluation_results']) == 11  # overall + 10 apps
    by_eval = {r['evaluation_name']: r for r in cua_100['evaluation_results']}
    overall = by_eval['osworld-verified.overall.success_rate']
    assert overall['score_details']['score'] == pytest.approx(30.515)
    assert overall['score_details']['details']['runs_count'] == '2'
    assert overall['score_details']['uncertainty']['num_samples'] == 360
    assert (
        overall['score_details']['uncertainty']['standard_error']['method']
        == 'analytic'
    )
    assert overall['score_details']['uncertainty']['standard_error'][
        'value'
    ] == pytest.approx(0.885)

    # Distinct max_steps share the same model_info.id and model directory
    cua_15_id = 'osworld-verified/openai/computer-use-preview/steps-15'
    cua_50_id = 'osworld-verified/openai/computer-use-preview/steps-50'
    assert path_by_eval_id[cua_15_id].parent == (
        out_dir / 'openai' / 'computer-use-preview'
    )
    assert path_by_eval_id[cua_50_id].parent == (
        out_dir / 'openai' / 'computer-use-preview'
    )

    # Multi-org collaboration preserved cleanly without inventing a single org
    uitars = by_eval_id[
        'osworld-verified/bytedance-seed-tsinghua-university/uitars-1.5-7b/steps-100'
    ]
    assert (
        uitars['model_info']['developer']
        == 'ByteDance Seed & Tsinghua University'
    )
    assert (
        uitars['model_info']['additional_details']['model_availability']
        == 'unknown'
    )

    # Single-org alias normalization
    qwen = by_eval_id['osworld-verified/alibaba/qwen-3.7-plus/steps-100']
    assert qwen['model_info']['developer'] == 'alibaba'
    muse = by_eval_id['osworld-verified/meta/muse-spark-1.1/steps-100']
    assert muse['model_info']['developer'] == 'meta'

    # Agentic framework sets is_foundation_e2e_gui=false
    pointer = by_eval_id[
        'osworld-verified/pointer/pointer-agent-w-opus-4.7/steps-100'
    ]
    assert (
        pointer['evaluation_results'][0]['generation_config'][
            'additional_details'
        ]['is_foundation_e2e_gui']
        == 'false'
    )


def test_parse_xlsx_roundtrip_with_shared_and_inline_strings(
    tmp_path: Path, capsys
) -> None:
    xlsx_path = tmp_path / 'mini.xlsx'
    xlsx_path.write_bytes(_build_minimal_xlsx())
    out_dir = tmp_path / 'data' / 'osworld-verified'

    rc = adapter.main(
        ['--input-file', str(xlsx_path), '--output-dir', str(out_dir)]
    )
    assert rc == 0
    files = sorted(out_dir.rglob('*.json'))
    assert len(files) == 1

    capsys.readouterr()
    val_rc = validate_main([str(files[0]), '--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert reports[0]['valid'] and not reports[0]['warnings']

    rec = json.loads(files[0].read_text(encoding='utf-8'))
    assert rec['evaluation_timestamp'] == '2025-07-28'
    by_eval = {r['evaluation_name']: r for r in rec['evaluation_results']}
    assert by_eval['osworld-verified.overall.success_rate']['score_details'][
        'score'
    ] == pytest.approx(42.5)
    assert by_eval['osworld-verified.app.chrome.success_rate']['score_details'][
        'score'
    ] == pytest.approx(50.0)


def test_malformed_app_fraction_skipped_without_failing_model(
    tmp_path: Path,
) -> None:
    rows = copy.deepcopy(_load_fixture())
    rows[0]['os'] = '16.00.24'
    rows[0]['thunderbird'] = '46371'
    result = adapter.convert_rows(rows, tmp_path / 'data' / 'osworld-verified')
    assert len(result.failures) == 0
    assert len(result.records) == 8
    cua_15 = next(
        r.eval_log
        for r in result.records
        if r.eval_log.evaluation_id.endswith('computer-use-preview/steps-15')
    )
    eval_names = {er.evaluation_name for er in cua_15.evaluation_results}
    assert 'osworld-verified.overall.success_rate' in eval_names
    assert 'osworld-verified.app.os.success_rate' not in eval_names
    assert 'osworld-verified.app.thunderbird.success_rate' not in eval_names


def test_emit_source_version_is_deterministic_and_sensitive(
    tmp_path: Path, capsys
) -> None:
    rc = adapter.main(['--input-file', str(FIXTURE), '--emit-source-version'])
    assert rc == 0
    v1 = capsys.readouterr().out.strip()
    assert v1.startswith('12:')

    rows = _load_fixture()
    rows[0]['Success rate'] = '27.0'
    alt = tmp_path / 'alt.json'
    alt.write_text(json.dumps(rows), encoding='utf-8')
    rc2 = adapter.main(['--input-file', str(alt), '--emit-source-version'])
    assert rc2 == 0
    v2 = capsys.readouterr().out.strip()
    assert v1 != v2


def test_save_raw_json_rejects_path_inside_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'osworld-verified'
    with pytest.raises(SystemExit, match='outside --output-dir'):
        adapter.main(
            [
                '--input-file',
                str(FIXTURE),
                '--output-dir',
                str(out_dir),
                '--save-raw-json',
                str(out_dir / 'raw.json'),
            ]
        )


def test_out_of_range_success_rate_fails_group_with_isolation(
    tmp_path: Path,
) -> None:
    rows = copy.deepcopy(_load_fixture())
    rows.append(
        {
            'Model': 'broken-model',
            'Institution': 'TestLab',
            'Approach type': 'General model',
            'Max steps': '100',
            'Date': '45866',
            'Success rate': '140.0',
        }
    )
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps(rows), encoding='utf-8')
    out_dir = tmp_path / 'data' / 'osworld-verified'
    report_path = tmp_path / 'failures.json'

    with pytest.raises(SourceRecordsError):
        adapter.main(
            [
                '--input-file',
                str(bad),
                '--output-dir',
                str(out_dir),
                '--failure-report',
                str(report_path),
            ]
        )

    assert len(list(out_dir.rglob('*.json'))) == 8
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert len(report['failed_records']) == 1
    assert 'broken-model' in report['failed_records'][0]['source_ref']

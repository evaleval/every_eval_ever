"""Offline unit tests for the ScreenSpot-Pro official leaderboard adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.screenspot_pro import adapter
from every_eval_ever.validate import main as validate_main

FIXTURE = (
    Path(__file__).resolve().parent
    / 'data'
    / 'screenspot_pro'
    / 'snapshot.json'
)


def _load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'screenspot-pro'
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
    assert len(files) == 5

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
        rec = json.loads(p.read_text(encoding='utf-8'))
        by_name[rec['model_info']['name']] = rec
        path_by_name[rec['model_info']['name']] = p

    # Two variants pointing to same HF repo share model_info.id & directory, distinct evaluation_id.
    h_base = by_name['Holo2-4B']
    h_ag = by_name['Holo2-4B (Agentic)']
    assert h_base['model_info']['id'] == 'Hcompany/Holo2-4B'
    assert h_ag['model_info']['id'] == 'Hcompany/Holo2-4B'
    assert (
        path_by_name['Holo2-4B'].parent
        == path_by_name['Holo2-4B (Agentic)'].parent
    )
    assert h_base['evaluation_id'] != h_ag['evaluation_id']
    assert (
        h_base['model_info']['additional_details']['model_availability']
        == 'open_weights'
    )
    assert (
        h_base['model_info']['additional_details']['model_id_verified']
        == 'true'
    )
    # 3 overall + 2*3 groups + 2*3 apps = 15 results.
    assert len(h_base['evaluation_results']) == 15
    ev = {r['evaluation_name']: r for r in h_base['evaluation_results']}
    assert ev['screenspot-pro.overall.avg.accuracy']['score_details'][
        'score'
    ] == pytest.approx(0.542)
    assert (
        ev['screenspot-pro.overall.avg.accuracy']['metric_config'][
            'metric_unit'
        ]
        == 'proportion'
    )
    assert (
        ev['screenspot-pro.overall.avg.accuracy']['metric_config']['min_score']
        == 0.0
    )
    assert (
        ev['screenspot-pro.overall.avg.accuracy']['metric_config']['max_score']
        == 1.0
    )
    assert (
        ev['screenspot-pro.group.cad.icon.accuracy']['score_details'][
            'details'
        ]['aggregation_level']
        == 'group:cad'
    )
    assert (
        ev['screenspot-pro.app.vscode.text.accuracy']['score_details'][
            'details'
        ]['aggregation_level']
        == 'application:vscode'
    )

    # Closed API model.
    gpt4o = by_name['GPT-4o']
    assert gpt4o['model_info']['id'] == 'openai/gpt-4o'
    assert (
        gpt4o['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        gpt4o['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )

    # Multi-model cascade without single developer -> unattributed.
    cascade = by_name['GroundCascade (Indeed-UI-32B + Indeed-UI-8B)']
    assert cascade['model_info']['developer'] == 'unattributed'
    assert cascade['model_info']['id'].startswith('unattributed/')


def test_no_applications_flag_omits_app_slices(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'screenspot-pro'
    rc = adapter.main(
        [
            '--input-json',
            str(FIXTURE),
            '--no-applications',
            '--output-dir',
            str(out_dir),
        ]
    )
    assert rc == 0
    for p in out_dir.rglob('*.json'):
        rec = json.loads(p.read_text(encoding='utf-8'))
        names = [r['evaluation_name'] for r in rec['evaluation_results']]
        assert not any('.app.' in n for n in names)


def test_emit_source_version_is_deterministic_and_sensitive(capsys) -> None:
    rc1 = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    tok1 = capsys.readouterr().out.strip()
    rc2 = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    tok2 = capsys.readouterr().out.strip()
    assert rc1 == 0 and rc2 == 0
    assert tok1 == tok2
    assert tok1.startswith('5:')

    mutated = _load_fixture()
    mutated['GPT-4o']['results']['overall']['avg'] = 0.015
    assert adapter.source_version(mutated) != tok1


def test_out_of_range_score_records_failure_and_keeps_siblings(
    tmp_path: Path,
) -> None:
    payload = _load_fixture()
    bad = copy.deepcopy(payload)
    bad['GPT-4o']['results']['overall']['avg'] = 1.5
    result = adapter.convert_payload(bad, tmp_path / 'data' / 'screenspot-pro')
    assert len(result.records) == 4
    assert len(result.failures) == 1
    assert 'between 0 and 1' in result.failures[0].reason


def test_save_raw_json_inside_output_dir_is_rejected(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'screenspot-pro'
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

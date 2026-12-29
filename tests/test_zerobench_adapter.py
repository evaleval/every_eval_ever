"""Offline unit tests for the ZeroBench leaderboard adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.zerobench import adapter
from every_eval_ever.validate import main as validate_main

FIXTURE = (
    Path(__file__).resolve().parent / 'data' / 'zerobench' / 'snapshot.json'
)


def _load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def test_official_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'zerobench'
    failure_report = tmp_path / 'zerobench_failures.json'
    rc = adapter.main(
        [
            '--input-json',
            str(FIXTURE),
            '--output-dir',
            str(out_dir),
            '--failure-report',
            str(failure_report),
        ]
    )
    assert rc == 0

    files = sorted(out_dir.rglob('*.json'))
    assert len(files) == 5

    report = json.loads(failure_report.read_text(encoding='utf-8'))
    assert report['failed_record_count'] == 0
    assert report['excluded_record_count'] == 1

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

    opus45 = by_name['Claude Opus 4.5']
    assert opus45['model_info']['id'] == 'anthropic/claude-opus-4.5'
    assert (
        opus45['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        opus45['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    assert opus45['source_metadata']['evaluator_relationship'] == 'first_party'

    evals = {r['evaluation_name']: r for r in opus45['evaluation_results']}
    assert set(evals) == {
        'zerobench.main.pass_at_1',
        'zerobench.main.pass_at_5',
        'zerobench.main.pass_hat_5',
    }
    assert evals['zerobench.main.pass_at_1']['score_details'][
        'score'
    ] == pytest.approx(3.6)
    assert evals['zerobench.main.pass_at_5']['score_details'][
        'score'
    ] == pytest.approx(9.0)
    assert evals['zerobench.main.pass_hat_5']['score_details'][
        'score'
    ] == pytest.approx(1.0)
    assert (
        evals['zerobench.main.pass_hat_5']['metric_config']['metric_name']
        == 'pass^5'
    )
    assert evals['zerobench.main.pass_hat_5']['score_details'][
        'uncertainty'
    ] == {'num_samples': 100}

    grok = by_name['Grok 4 (0709)']
    g_evals = {r['evaluation_name']: r for r in grok['evaluation_results']}
    assert g_evals['zerobench.sub.pass_at_1']['score_details'][
        'uncertainty'
    ] == {'num_samples': 334}

    # Thinking and non-thinking runs share model_info.id and directory, distinct evaluation_id.
    opus4 = by_name['Claude Opus 4']
    opus4_t = by_name['Claude Opus 4 (think)']
    assert opus4['model_info']['id'] == 'anthropic/claude-opus-4'
    assert opus4_t['model_info']['id'] == 'anthropic/claude-opus-4'
    assert (
        path_by_name['Claude Opus 4'].parent
        == path_by_name['Claude Opus 4 (think)'].parent
    )
    assert opus4['evaluation_id'] != opus4_t['evaluation_id']
    assert (
        opus4_t['evaluation_results'][0]['generation_config'][
            'generation_args'
        ]['reasoning']
        is True
    )

    # Open-weights Llama 4 Maverick.
    llama = by_name['Llama 4 Maverick']
    assert (
        llama['model_info']['additional_details']['model_availability']
        == 'open_weights'
    )
    assert (
        llama['model_info']['additional_details']['deployment_type']
        == 'unknown'
    )


def test_include_reported_flag_converts_third_party_runs(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'zerobench'
    rc = adapter.main(
        [
            '--input-json',
            str(FIXTURE),
            '--include-reported',
            '--output-dir',
            str(out_dir),
        ]
    )
    assert rc == 0
    files = sorted(out_dir.rglob('*.json'))
    assert len(files) == 6
    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )


def test_extract_results_payload_round_trips_html() -> None:
    payload = _load_fixture()
    html = (
        '<html><script id="zb-results-data" type="application/json">'
        + json.dumps(payload)
        + '</script></html>'
    )
    extracted = adapter.extract_results_payload(html)
    assert extracted['built'] == '2026-11-07'
    assert len(extracted['points']) == len(payload['points'])


def test_emit_source_version_is_deterministic_and_sensitive(capsys) -> None:
    rc1 = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    tok1 = capsys.readouterr().out.strip()
    rc2 = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    tok2 = capsys.readouterr().out.strip()
    assert rc1 == 0 and rc2 == 0
    assert tok1 == tok2
    assert tok1.startswith('2026-11-07:8:')

    mutated = _load_fixture()
    mutated['points'][0]['score'] = 4.2
    assert adapter.source_version(mutated) != tok1


def test_invalid_score_records_failure_and_keeps_siblings(
    tmp_path: Path,
) -> None:
    payload = _load_fixture()
    bad = copy.deepcopy(payload)
    bad['points'][3]['score'] = 120.0
    result = adapter.convert_payload(bad, tmp_path / 'data' / 'zerobench')
    assert len(result.records) == 4
    assert len(result.failures) == 1
    assert 'between 0 and 100' in result.failures[0].reason


def test_save_raw_json_inside_output_dir_is_rejected(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'zerobench'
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

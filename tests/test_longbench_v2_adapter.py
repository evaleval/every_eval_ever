"""Offline unit tests for the LongBench v2 official leaderboard adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.longbench_v2 import adapter
from every_eval_ever.validate import main as validate_main

FIXTURE = (
    Path(__file__).resolve().parent / 'data' / 'longbench_v2' / 'snapshot.html'
)


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'longbench-v2'
    failure_report = tmp_path / 'longbench_v2_failures.json'
    rc = adapter.main(
        [
            '--input-html',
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
    assert report['excluded_record_count'] == 2
    excluded_refs = {e['source_ref'] for e in report['excluded_records']}
    assert excluded_refs == {'row[2]:Human', 'row[6]:Random'}

    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )

    by_id = {}
    path_by_id = {}
    for p in files:
        rec = json.loads(p.read_text(encoding='utf-8'))
        by_id[rec['model_info']['id']] = rec
        path_by_id[rec['model_info']['id']] = p

    # Open-weights HF repo link -> exact HF owner/repo ID + open_weights.
    qwen = by_id['Qwen/Qwen3-235B-A22B-Instruct-2507']
    assert (
        path_by_id['Qwen/Qwen3-235B-A22B-Instruct-2507'].parent.parent.name
        == 'Qwen'
    )
    assert (
        qwen['model_info']['additional_details']['model_availability']
        == 'open_weights'
    )
    assert (
        qwen['model_info']['additional_details']['model_id_verified'] == 'true'
    )
    assert len(qwen['evaluation_results']) == 12
    q_evals = {r['evaluation_name']: r for r in qwen['evaluation_results']}
    assert q_evals['longbench-v2.overall.direct.accuracy']['score_details'][
        'score'
    ] == pytest.approx(46.7)
    assert q_evals['longbench-v2.overall.cot.accuracy']['score_details'][
        'score'
    ] == pytest.approx(58.3)
    assert q_evals['longbench-v2.overall.cot.accuracy']['score_details'][
        'uncertainty'
    ] == {'num_samples': 503}
    assert q_evals['longbench-v2.long.cot.accuracy']['score_details'][
        'score'
    ] == pytest.approx(55.6)
    assert (
        'uncertainty'
        not in q_evals['longbench-v2.long.cot.accuracy']['score_details']
    )

    # Google AI Studio link -> exact API model slug + closed_weights + 6 CoT-only results.
    gemini = by_id['google/gemini-2.5-pro-exp-03-25']
    assert len(gemini['evaluation_results']) == 6
    assert (
        gemini['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        gemini['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    g_overall = gemini['evaluation_results'][0]
    assert g_overall['evaluation_name'] == 'longbench-v2.overall.cot.accuracy'
    assert g_overall['score_details']['score'] == pytest.approx(63.3)
    assert (
        g_overall['generation_config']['generation_args']['reasoning'] is True
    )

    # Duplicate GPT-4o display names are separated by release date.
    assert 'openai/gpt-4o-2024-11-20' in by_id
    assert 'openai/gpt-4o-2024-08-06' in by_id
    assert (
        by_id['openai/gpt-4o-2024-11-20']['evaluation_id']
        != by_id['openai/gpt-4o-2024-08-06']['evaluation_id']
    )

    # Closed Z.ai API model (GLM-4-Plus) resolves developer to zai and closed_weights.
    glm = by_id['zai/glm-4-plus']
    assert glm['model_info']['developer'] == 'zai'
    assert (
        glm['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        glm['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )


def test_emit_source_version_is_deterministic_and_sensitive(capsys) -> None:
    rc1 = adapter.main(['--input-html', str(FIXTURE), '--emit-source-version'])
    tok1 = capsys.readouterr().out.strip()
    rc2 = adapter.main(['--input-html', str(FIXTURE), '--emit-source-version'])
    tok2 = capsys.readouterr().out.strip()
    assert rc1 == 0 and rc2 == 0
    assert tok1 == tok2
    assert tok1.startswith('7:')

    html_mod = FIXTURE.read_text(encoding='utf-8').replace('63.3', '64.0', 1)
    assert (
        adapter.source_version(adapter.parse_leaderboard_html(html_mod)) != tok1
    )


def test_out_of_range_score_is_rejected() -> None:
    bad_html = FIXTURE.read_text(encoding='utf-8').replace('63.3', '105.0', 1)
    with pytest.raises(ValueError, match='between 0 and 100'):
        adapter.parse_leaderboard_html(bad_html)


def test_save_raw_html_inside_output_dir_is_rejected(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'longbench-v2'
    with pytest.raises(SystemExit, match='outside --output-dir'):
        adapter.main(
            [
                '--input-html',
                str(FIXTURE),
                '--output-dir',
                str(out_dir),
                '--save-raw-html',
                str(out_dir / 'raw.html'),
            ]
        )

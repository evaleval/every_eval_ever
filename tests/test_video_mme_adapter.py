"""Offline unit tests for the Video-MME official leaderboard adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.video_mme import adapter
from every_eval_ever.check_duplicate_entries import main as check_dups_main
from every_eval_ever.validate import main as validate_main

FIXTURE = (
    Path(__file__).resolve().parent / 'data' / 'video_mme' / 'snapshot.html'
)


def _load_fixture_html() -> str:
    return FIXTURE.read_text(encoding='utf-8')


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'video-mme'
    rc = adapter.main(
        [
            '--input-html',
            str(FIXTURE),
            '--output-dir',
            str(out_dir),
        ]
    )
    assert rc == 0

    files = sorted(out_dir.rglob('*.json'))
    assert len(files) == 10

    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )

    assert check_dups_main([str(out_dir)]) == 0

    by_name: dict[str, dict] = {}
    path_by_name: dict[str, Path] = {}
    for p in files:
        record = json.loads(p.read_text(encoding='utf-8'))
        name = record['model_info']['name']
        by_name[name] = record
        path_by_name[name] = p

    # Closed-source model with footnote 1* and canonical registry org (Google).
    gemini = by_name['Gemini 1.5 Pro']
    assert gemini['model_info']['id'] == 'google/gemini-1.5-pro'
    assert gemini['model_info']['developer'] == 'google'
    assert path_by_name['Gemini 1.5 Pro'].parent.name == 'gemini-1.5-pro'
    assert path_by_name['Gemini 1.5 Pro'].parent.parent.name == 'google'
    assert (
        gemini['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        gemini['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    assert 'llm_params' not in gemini['model_info']['additional_details']
    assert (
        gemini['model_info']['additional_details']['frames_sampling']
        == '1/0.5 fps'
    )
    assert '1*' in gemini['model_info']['additional_details']['frames_footnote']
    assert gemini['evaluation_timestamp'] == '2024-06-15'
    assert (
        gemini['source_metadata']['additional_details']['paper_url']
        == adapter.PAPER_URL
    )
    assert len(gemini['evaluation_results']) == 8
    by_eval = {r['evaluation_name']: r for r in gemini['evaluation_results']}
    assert by_eval['video-mme.overall.wo_subs']['score_details'][
        'score'
    ] == pytest.approx(75.0)
    assert by_eval['video-mme.overall.w_subs']['score_details'][
        'score'
    ] == pytest.approx(81.3)
    assert by_eval['video-mme.overall.wo_subs']['score_details'][
        'uncertainty'
    ] == {'num_samples': 2700}
    assert by_eval['video-mme.long.w_subs']['score_details'][
        'score'
    ] == pytest.approx(77.4)
    assert by_eval['video-mme.long.w_subs']['score_details']['uncertainty'] == {
        'num_samples': 900
    }
    assert (
        by_eval['video-mme.long.w_subs']['score_details']['details'][
            'aggregation_level'
        ]
        == 'duration:long'
    )
    assert (
        by_eval['video-mme.long.w_subs']['score_details']['details'][
            'subtitle_mode'
        ]
        == 'with_subtitles'
    )
    assert (
        by_eval['video-mme.overall.wo_subs']['metric_config']['metric_unit']
        == 'percent'
    )
    assert (
        by_eval['video-mme.overall.wo_subs']['metric_config']['min_score']
        == 0.0
    )
    assert (
        by_eval['video-mme.overall.wo_subs']['metric_config']['max_score']
        == 100.0
    )

    # En-dash closed-source model (JT4.1).
    jt = by_name['JT4.1']
    assert (
        jt['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        jt['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    assert jt['evaluation_timestamp'] == '2026-11-19'

    # Registry alias resolution: Shanghai AI Lab -> internlm.
    internvl = by_name['InternVL2.5']
    assert internvl['model_info']['developer'] == 'internlm'
    assert internvl['model_info']['id'] == 'internlm/internvl2.5'
    assert internvl['model_info']['additional_details']['llm_params'] == '72B'
    assert (
        internvl['model_info']['additional_details']['model_availability']
        == 'unknown'
    )

    # Multi-org collaboration with nested <p> inside <a> (VITA).
    vita = by_name['VITA']
    assert vita['model_info']['developer'] == 'Tencent Youtu Lab & NJU'
    assert vita['model_info']['id'] == 'tencent-youtu-lab-nju/vita'
    assert vita['model_info']['additional_details']['llm_params'] == '8×7B'

    # Multi-org collaboration with sibling <p> and footnote 6* (video-SALMONN 2+).
    salmonn = by_name['video-SALMONN 2+']
    assert salmonn['model_info']['developer'] == 'THU & ByteDance'
    assert salmonn['model_info']['id'] == 'thu-bytedance/video-salmonn-2'
    assert (
        salmonn['model_info']['additional_details']['frames_sampling']
        == '10 fps'
    )
    assert (
        '6*' in salmonn['model_info']['additional_details']['frames_footnote']
    )


def test_emit_source_version_is_deterministic_and_order_independent(
    tmp_path: Path, capsys
) -> None:
    rc1 = adapter.main(['--input-html', str(FIXTURE), '--emit-source-version'])
    tok1 = capsys.readouterr().out.strip()
    rc2 = adapter.main(['--input-html', str(FIXTURE), '--emit-source-version'])
    tok2 = capsys.readouterr().out.strip()
    assert rc1 == 0 and rc2 == 0
    assert tok1 == tok2
    assert tok1.startswith('10:')

    # Mutating a single score changes the version token.
    mutated_html = _load_fixture_html().replace('<b>79.7</b>', '<b>80.1</b>', 1)
    mutated_path = tmp_path / 'mutated.html'
    mutated_path.write_text(mutated_html, encoding='utf-8')
    rc3 = adapter.main(
        ['--input-html', str(mutated_path), '--emit-source-version']
    )
    tok3 = capsys.readouterr().out.strip()
    assert rc3 == 0
    assert tok3 != tok1


def test_non_model_reference_row_is_excluded(tmp_path: Path) -> None:
    human_row = """
        <tr>
          <td></td>
          <td><b><a href="https://video-mme.github.io/">Human</a><p>Human</p></b></td>
          <td>-</td>
          <td>-</td>
          <td>2024-06-15</td>
          <td>90.0</td><td>92.0</td><td>91.0</td><td>93.0</td>
          <td>90.0</td><td>92.0</td><td>89.0</td><td>91.0</td>
        </tr>
    """
    html = _load_fixture_html().replace('</tbody>', human_row + '</tbody>', 1)
    result = adapter.convert_html(html, tmp_path / 'data' / 'video-mme')
    assert len(result.records) == 10
    assert len(result.failures) == 0
    assert len(result.exclusions) == 1
    assert result.exclusions[0].source_ref == 'Human'


def test_invalid_score_records_failure_and_preserves_valid_siblings(
    tmp_path: Path,
) -> None:
    html = _load_fixture_html().replace('<b>79.7</b>', '<b>142.5</b>', 1)
    result = adapter.convert_html(html, tmp_path / 'data' / 'video-mme')
    assert len(result.records) == 9
    assert len(result.failures) == 1
    assert result.failures[0].source_ref == 'video-SALMONN 2+'
    assert 'between 0 and 100' in result.failures[0].reason


def test_missing_score_cell_is_omitted_not_zero_filled(tmp_path: Path) -> None:
    html = _load_fixture_html().replace('<td>76.4</td>', '<td>-</td>', 1)
    result = adapter.convert_html(html, tmp_path / 'data' / 'video-mme')
    assert len(result.failures) == 0
    salmonn = next(
        r.eval_log
        for r in result.records
        if r.eval_log.model_info.name == 'video-SALMONN 2+'
    )
    eval_names = [res.evaluation_name for res in salmonn.evaluation_results]
    assert len(eval_names) == 7
    assert 'video-mme.long.w_subs' not in eval_names


def test_save_raw_html_inside_output_dir_is_rejected(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'video-mme'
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


def test_corrupted_header_raises_value_error() -> None:
    bad_html = _load_fixture_html().replace('Long Video (%)', 'Extra (%)', 1)
    with pytest.raises(ValueError, match='Unexpected Video-MME'):
        adapter.parse_leaderboard_html(bad_html)

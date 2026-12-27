"""Offline unit tests for the SWE-rebench leaderboard adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.swe_rebench import adapter
from every_eval_ever.validate import main as validate_main

FIXTURE = (
    Path(__file__).resolve().parent / 'data' / 'swe_rebench' / 'snapshot.json'
)


def _load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'swe-rebench'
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
    assert len(files) == 10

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

    gemini = by_name['Gemini 4 Neon [high]']
    assert gemini['model_info']['id'] == 'google/gemini-4-neon'
    assert path_by_name['Gemini 4 Neon [high]'].parent.name == 'gemini-4-neon'
    assert path_by_name['Gemini 4 Neon [high]'].parent.parent.name == 'google'
    assert gemini['model_info']['developer'] == 'google'
    assert (
        gemini['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        gemini['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    assert (
        gemini['model_info']['additional_details']['model_release_date']
        == '2026-11-18'
    )
    assert (
        gemini['source_metadata']['additional_details']['paper_url']
        == adapter.PAPER_URL
    )
    assert gemini['evaluation_id'] == (
        'swe-rebench/google/gemini-4-neon-high/tools_2026-07-01_2026-11-01'
    )

    # 1 overall + 5 languages, each with resolved_rate + pass_at_3 = 12 results.
    assert len(gemini['evaluation_results']) == 12
    by_eval = {r['evaluation_name']: r for r in gemini['evaluation_results']}
    overall_rr = by_eval['swe-rebench.overall.resolved_rate']
    assert overall_rr['score_details']['score'] == pytest.approx(82.6666666667)
    assert overall_rr['metric_config']['metric_unit'] == 'percent'
    assert overall_rr['metric_config']['min_score'] == 0.0
    assert overall_rr['metric_config']['max_score'] == 100.0
    assert overall_rr['score_details']['uncertainty'] == {
        'standard_error': {
            'value': pytest.approx(0.3333333333333336),
            'method': 'reported',
        },
        'num_samples': 100,
    }
    assert (
        overall_rr['score_details']['details']['aggregation_level'] == 'overall'
    )
    assert (
        overall_rr['generation_config']['generation_args']['reasoning'] is True
    )
    assert (
        overall_rr['generation_config']['additional_details'][
            'reasoning_effort'
        ]
        == 'high'
    )

    overall_pak = by_eval['swe-rebench.overall.pass_at_3']
    assert overall_pak['score_details']['score'] == pytest.approx(87.0)
    assert overall_pak['metric_config']['metric_parameters'] == {'k': 3}
    assert overall_pak['score_details']['uncertainty'] == {'num_samples': 100}

    rust_rr = by_eval['swe-rebench.rust.resolved_rate']
    assert (
        rust_rr['score_details']['details']['aggregation_level']
        == 'language:rust'
    )
    assert rust_rr['score_details']['uncertainty']['num_samples'] == 28

    # Registry alias normalization: zhipu -> zai, moonshot -> moonshotai.
    glm = by_name['GLM-5.4 [max]']
    assert glm['model_info']['developer'] == 'zai'
    assert glm['model_info']['id'] == 'zai/glm-5.4'
    assert path_by_name['GLM-5.4 [max]'].parent.name == 'glm-5.4'
    assert (
        glm['model_info']['additional_details']['deployment_type'] == 'unknown'
    )
    assert (
        glm['model_info']['additional_details']['model_availability']
        == 'unknown'
    )

    kimi = by_name['Kimi K3.1 Pro [max]']
    assert kimi['model_info']['developer'] == 'moonshotai'
    assert kimi['model_info']['id'] == 'moonshotai/kimi-k3.1-pro'
    assert path_by_name['Kimi K3.1 Pro [max]'].parent.name == 'kimi-k3.1-pro'


def test_multiple_reasoning_efforts_share_model_id_and_directory(
    tmp_path: Path, capsys
) -> None:
    payload = _load_fixture()
    win_key = '1782864000000:1793491200000'
    high_item = copy.deepcopy(payload['items'][0])
    med_item = copy.deepcopy(high_item)
    med_item['modelId'] = 'Gemini 4 Neon [medium]__tools'
    med_item['modelName'] = 'Gemini 4 Neon [medium]'
    med_item['rangeStats']['all'][win_key]['resolvedRate'] = 76.0
    payload['items'] = [high_item, med_item]

    snap = tmp_path / 'two_efforts.json'
    snap.write_text(json.dumps(payload), encoding='utf-8')
    out_dir = tmp_path / 'data' / 'swe-rebench'
    rc = adapter.main(['--input-json', str(snap), '--output-dir', str(out_dir)])
    assert rc == 0

    files = sorted(out_dir.rglob('*.json'))
    assert len(files) == 2
    assert {p.parent for p in files} == {out_dir / 'google' / 'gemini-4-neon'}

    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )

    records = {
        json.loads(p.read_text(encoding='utf-8'))['model_info']['name']: (
            json.loads(p.read_text(encoding='utf-8'))
        )
        for p in files
    }
    high = records['Gemini 4 Neon [high]']
    med = records['Gemini 4 Neon [medium]']
    assert high['model_info']['id'] == 'google/gemini-4-neon'
    assert med['model_info']['id'] == 'google/gemini-4-neon'
    assert high['evaluation_id'] != med['evaluation_id']
    assert high['evaluation_id'] == (
        'swe-rebench/google/gemini-4-neon-high/tools_2026-07-01_2026-11-01'
    )
    assert med['evaluation_id'] == (
        'swe-rebench/google/gemini-4-neon-medium/tools_2026-07-01_2026-11-01'
    )
    assert (
        high['evaluation_results'][0]['generation_config'][
            'additional_details'
        ]['reasoning_effort']
        == 'high'
    )
    assert (
        med['evaluation_results'][0]['generation_config']['additional_details'][
            'reasoning_effort'
        ]
        == 'medium'
    )


def test_extract_rsc_payload_round_trips_html() -> None:
    payload = _load_fixture()
    mini = {
        'problems': payload['problems'][:2],
        'items': payload['items'][:1],
        'dates': payload['dates'],
    }
    rsc_inner = '7:' + json.dumps(mini)
    html = (
        '<html><script>self.__next_f.push([1,'
        + json.dumps(rsc_inner)
        + '])</script></html>'
    )
    extracted = adapter.extract_rsc_payload(html)
    assert len(extracted['items']) == 1
    assert len(extracted['problems']) == 2
    assert extracted['dates']['initialStartIndex'] == 36
    assert extracted['dates']['initialEndIndex'] == 44


def test_emit_source_version_is_deterministic_and_sensitive_to_changes(
    capsys,
) -> None:
    rc1 = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    tok1 = capsys.readouterr().out.strip()
    rc2 = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    tok2 = capsys.readouterr().out.strip()
    assert rc1 == 0 and rc2 == 0
    assert tok1 == tok2
    assert tok1.startswith('2026-07-01_2026-11-01:10:')

    mutated = _load_fixture()
    win_key = '1782864000000:1793491200000'
    mutated['items'][0]['rangeStats']['all'][win_key]['resolvedRate'] = 99.0
    assert adapter.source_version(mutated) != tok1


def test_non_model_agent_entry_is_excluded_not_published(
    tmp_path: Path,
) -> None:
    payload = _load_fixture()
    agent_item = copy.deepcopy(payload['items'][0])
    agent_item['modelId'] = 'Claude Code__tools'
    agent_item['modelName'] = 'Claude Code'
    agent_item['meta'] = {'developer': 'anthropic', 'instance_type': 'agent'}
    payload['items'] = [payload['items'][0], agent_item]

    result = adapter.convert_payload(payload, tmp_path / 'data' / 'swe-rebench')
    assert len(result.records) == 1
    assert len(result.failures) == 0
    assert len(result.exclusions) == 1
    assert result.exclusions[0].source_ref == 'Claude Code__tools'


def test_single_language_window_omits_redundant_language_subtask(
    tmp_path: Path,
) -> None:
    payload = _load_fixture()
    item = copy.deepcopy(payload['items'][0])
    item['rangeStats'] = {
        'all': item['rangeStats']['all'],
        'python': item['rangeStats']['python'],
    }
    payload['items'] = [item]

    result = adapter.convert_payload(payload, tmp_path / 'data' / 'swe-rebench')
    assert len(result.records) == 1
    eval_names = [
        r.evaluation_name for r in result.records[0].eval_log.evaluation_results
    ]
    assert eval_names == [
        'swe-rebench.overall.resolved_rate',
        'swe-rebench.overall.pass_at_3',
    ]


def test_invalid_score_records_failure_and_keeps_valid_siblings(
    tmp_path: Path,
) -> None:
    payload = _load_fixture()
    win_key = '1782864000000:1793491200000'
    bad = copy.deepcopy(payload['items'][1])
    bad['rangeStats']['all'][win_key]['resolvedRate'] = 150.0
    payload['items'] = [payload['items'][0], bad]

    result = adapter.convert_payload(payload, tmp_path / 'data' / 'swe-rebench')
    assert len(result.records) == 1
    assert len(result.failures) == 1
    assert 'between 0 and 100' in result.failures[0].reason


def test_save_raw_json_inside_output_dir_is_rejected(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'swe-rebench'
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

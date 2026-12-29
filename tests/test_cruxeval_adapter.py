"""Offline unit tests for the CRUXEval official leaderboard adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.cruxeval import adapter
from every_eval_ever.validate import main as validate_main

FIXTURE = (
    Path(__file__).resolve().parent / 'data' / 'cruxeval' / 'snapshot.json'
)


def _load_fixture() -> list[dict]:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'cruxeval'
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
    assert len(files) == 9

    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert len(reports) == 9
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )

    records = [json.loads(p.read_text(encoding='utf-8')) for p in files]
    by_name = {rec['model_info']['name']: rec for rec in records}
    path_by_name = {
        json.loads(p.read_text(encoding='utf-8'))['model_info']['name']: p
        for p in files
    }

    # Open-weights Hugging Face model with all 4 scores.
    phi1 = by_name['phi-1']
    assert phi1['model_info']['id'] == 'microsoft/phi-1'
    assert phi1['model_info']['developer'] == 'microsoft'
    assert (
        phi1['model_info']['additional_details']['model_availability']
        == 'open_weights'
    )
    assert (
        phi1['model_info']['additional_details']['model_id_verified'] == 'true'
    )
    phi_evals = {r['evaluation_name']: r for r in phi1['evaluation_results']}
    assert set(phi_evals) == {
        'cruxeval.input_prediction.pass_at_1',
        'cruxeval.input_prediction.pass_at_5',
        'cruxeval.output_prediction.pass_at_1',
        'cruxeval.output_prediction.pass_at_5',
    }
    assert phi_evals['cruxeval.input_prediction.pass_at_1']['score_details'][
        'score'
    ] == pytest.approx(13.1)
    assert phi_evals['cruxeval.output_prediction.pass_at_5']['score_details'][
        'score'
    ] == pytest.approx(32.0)
    assert phi_evals['cruxeval.input_prediction.pass_at_1']['score_details'][
        'uncertainty'
    ] == {'num_samples': 800}
    assert phi_evals['cruxeval.input_prediction.pass_at_1'][
        'generation_config'
    ]['generation_args']['temperature'] == pytest.approx(0.2)
    assert phi_evals['cruxeval.input_prediction.pass_at_5'][
        'generation_config'
    ]['generation_args']['temperature'] == pytest.approx(0.8)
    assert (
        phi_evals['cruxeval.input_prediction.pass_at_1']['generation_config'][
            'generation_args'
        ]['reasoning']
        is False
    )

    # Direct vs +cot share model_info.id and directory, distinct evaluation_id.
    cl_direct = by_name['codellama-7b']
    cl_cot = by_name['codellama-7b+cot']
    assert cl_direct['model_info']['id'] == 'codellama/CodeLlama-7b-hf'
    assert cl_cot['model_info']['id'] == 'codellama/CodeLlama-7b-hf'
    assert (
        path_by_name['codellama-7b'].parent
        == path_by_name['codellama-7b+cot'].parent
    )
    assert cl_direct['evaluation_id'] != cl_cot['evaluation_id']
    assert (
        cl_cot['evaluation_results'][0]['generation_config']['generation_args'][
            'reasoning'
        ]
        is True
    )

    # Closed API model with n=3 and omitted pass@5 ('-').
    gpt4o = by_name['gpt-4o (n=3)']
    gpt4o_cot = by_name['gpt-4o+cot (n=3)']
    assert gpt4o['model_info']['id'] == 'openai/gpt-4o'
    assert gpt4o_cot['model_info']['id'] == 'openai/gpt-4o'
    assert (
        path_by_name['gpt-4o (n=3)'].parent
        == path_by_name['gpt-4o+cot (n=3)'].parent
    )
    assert (
        gpt4o['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        gpt4o['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    gpt4o_evals = {r['evaluation_name']: r for r in gpt4o['evaluation_results']}
    assert set(gpt4o_evals) == {
        'cruxeval.input_prediction.pass_at_1',
        'cruxeval.output_prediction.pass_at_1',
    }
    assert (
        gpt4o_evals['cruxeval.input_prediction.pass_at_1']['generation_config'][
            'additional_details'
        ]['num_generations_per_problem']
        == '3'
    )

    # Anthropic closed API model with n=1.
    claude = by_name['claude-3-opus (n=1)']
    assert claude['model_info']['id'] == 'anthropic/claude-3-opus'
    assert claude['model_info']['developer'] == 'anthropic'
    assert len(claude['evaluation_results']) == 2

    # Entry with leading whitespace in score and "(under verification)" note.
    sem = by_name['semcoder-6.7b+cot (under verification)']
    assert sem['model_info']['id'] == 'semcoder/semcoder_1030'
    assert (
        sem['model_info']['additional_details']['verification_status']
        == 'under_verification'
    )
    sem_evals = {r['evaluation_name']: r for r in sem['evaluation_results']}
    assert sem_evals['cruxeval.input_prediction.pass_at_1']['score_details'][
        'score'
    ] == pytest.approx(62.5)


def test_input_csv_replay_works(tmp_path: Path) -> None:
    csv_path = tmp_path / 'sample.csv'
    csv_path.write_text(
        'Model,i@1,i@5,o@1,o@5,link\n'
        'phi-1,13.1,21.1,21.7,32.0,https://huggingface.co/microsoft/phi-1\n',
        encoding='utf-8',
    )
    out_dir = tmp_path / 'data' / 'cruxeval'
    rc = adapter.main(
        ['--input-csv', str(csv_path), '--output-dir', str(out_dir)]
    )
    assert rc == 0
    assert len(list(out_dir.rglob('*.json'))) == 1


def test_emit_source_version_is_deterministic_and_sensitive(capsys) -> None:
    rc1 = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    tok1 = capsys.readouterr().out.strip()
    rc2 = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    tok2 = capsys.readouterr().out.strip()
    assert rc1 == 0 and rc2 == 0
    assert tok1 == tok2
    assert tok1.startswith('9:')

    mutated = _load_fixture()
    mutated[0]['i@1'] = '14.0'
    assert adapter.source_version(mutated) != tok1


def test_invalid_score_records_failure_and_keeps_siblings(
    tmp_path: Path,
) -> None:
    rows = _load_fixture()
    bad = copy.deepcopy(rows)
    bad[0]['i@1'] = '120.5'
    result = adapter.convert_rows(bad, tmp_path / 'data' / 'cruxeval')
    assert len(result.records) == 8
    assert len(result.failures) == 1
    assert 'between 0 and 100' in result.failures[0].reason


def test_save_raw_json_inside_output_dir_is_rejected(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'cruxeval'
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

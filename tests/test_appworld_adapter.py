"""Offline unit tests for the AppWorld official leaderboard adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.appworld import adapter
from every_eval_ever.validate import main as validate_main

FIXTURE = (
    Path(__file__).resolve().parent / 'data' / 'appworld' / 'snapshot.json'
)


def _load_fixture() -> list[dict]:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def test_snapshot_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'appworld'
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
    assert len(files) == 8

    capsys.readouterr()
    val_rc = validate_main([str(p) for p in files] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    assert val_rc == 0
    assert len(reports) == 8
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )

    records = [json.loads(p.read_text(encoding='utf-8')) for p in files]
    by_id = {rec['evaluation_id']: rec for rec in records}
    path_by_id = {
        json.loads(p.read_text(encoding='utf-8'))['evaluation_id']: p
        for p in files
    }

    # Same HF model under two agent methods shares model_info.id & directory.
    plan_exec = by_id['appworld/77f25849-862250c4']
    react = by_id['appworld/4077db41-07bc5204']
    assert plan_exec['model_info']['id'] == 'meta-llama/Llama-3-70b-chat-hf'
    assert react['model_info']['id'] == 'meta-llama/Llama-3-70b-chat-hf'
    assert plan_exec['model_info']['developer'] == 'meta'
    assert (
        plan_exec['model_info']['additional_details']['model_availability']
        == 'open_weights'
    )
    assert (
        plan_exec['model_info']['additional_details']['model_id_verified']
        == 'true'
    )
    assert (
        path_by_id['appworld/77f25849-862250c4'].parent
        == path_by_id['appworld/4077db41-07bc5204'].parent
    )
    assert len(plan_exec['evaluation_results']) == 18

    evals = {r['evaluation_name']: r for r in plan_exec['evaluation_results']}
    assert evals['appworld.test_normal.all.tgc']['score_details'][
        'score'
    ] == pytest.approx(8.9)
    assert evals['appworld.test_normal.all.sgc']['score_details'][
        'score'
    ] == pytest.approx(1.8)
    assert evals['appworld.test_normal.all.interactions']['score_details'][
        'score'
    ] == pytest.approx(33.72)
    assert (
        evals['appworld.test_normal.all.interactions']['metric_config'][
            'lower_is_better'
        ]
        is True
    )
    assert (
        evals['appworld.test_normal.all.interactions']['metric_config'][
            'max_score'
        ]
        == 'Infinity'
    )
    assert 'appworld.test_normal.level_1.interactions' not in evals
    assert (
        evals['appworld.test_normal.level_1.tgc']['score_details']['details'][
            'upstream_interactions'
        ]
        == '33.72'
    )

    # Closed API model (OpenAI GPT-4.1 with IBM CUGA agent).
    cuga = by_id['appworld/8a02d49a-0df800d6']
    assert cuga['model_info']['id'] == 'openai/gpt-4.1-2025-04-14'
    assert cuga['model_info']['developer'] == 'openai'
    assert cuga['model_info']['inference_platform'] == 'openai'
    assert (
        cuga['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        cuga['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )
    assert cuga['evaluation_timestamp'] == '2025-07-12'
    cuga_evals = {r['evaluation_name']: r for r in cuga['evaluation_results']}
    assert (
        cuga_evals['appworld.test_normal.level_1.tgc']['score_details'][
            'details'
        ]['upstream_interactions']
        == '5.94'
    )

    # Anthropic Claude Opus 4.6.
    opus = by_id['appworld/f072cd07-6ae0fbdf']
    assert opus['model_info']['id'] == 'anthropic/claude-opus-4-6'
    assert opus['model_info']['developer'] == 'anthropic'
    assert (
        opus['model_info']['additional_details']['model_availability']
        == 'closed_weights'
    )

    # Third-party OpenAI-compatible gateway must NOT be attributed to OpenAI.
    luna = by_id['appworld/1095b768-6513e0c6']
    assert luna['model_info']['id'] == 'unattributed/gpt-5.6-luna'
    assert luna['model_info']['developer'] == 'unattributed'
    assert (
        luna['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )
    assert (
        luna['model_info']['additional_details']['model_id_verified'] == 'false'
    )

    # OpenRouter slug resolves canonical org, HF namespace, and platform.
    glm = by_id['appworld/a2db3f1e-2c28b1b2']
    assert glm['model_info']['id'] == 'zai-org/glm-5.3-flash'
    assert glm['model_info']['developer'] == 'zai'
    assert glm['model_info']['inference_platform'] == 'openrouter'
    assert (
        glm['model_info']['additional_details']['deployment_type']
        == 'externally_managed'
    )

    # Alibaba Qwen model preserves Qwen namespace and canonical developer.
    qwen = by_id['appworld/3bd98253-d4fa6c8e']
    assert qwen['model_info']['id'] == 'Qwen/Qwen3.5-27B'
    assert qwen['model_info']['developer'] == 'alibaba'
    assert (
        qwen['model_info']['additional_details']['model_availability']
        == 'open_weights'
    )


def test_emit_source_version_is_deterministic_and_sensitive(capsys) -> None:
    rc1 = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    tok1 = capsys.readouterr().out.strip()
    rc2 = adapter.main(['--input-json', str(FIXTURE), '--emit-source-version'])
    tok2 = capsys.readouterr().out.strip()
    assert rc1 == 0 and rc2 == 0
    assert tok1 == tok2
    assert tok1.startswith('local:8:')

    mutated = _load_fixture()
    mutated[0]['test_normal']['all']['task_goal_completion'] = 9.5
    assert adapter.source_version(mutated) != tok1


def test_invalid_score_records_failure_and_keeps_siblings(
    tmp_path: Path,
) -> None:
    payload = _load_fixture()
    bad = copy.deepcopy(payload)
    bad[0]['test_normal']['all']['task_goal_completion'] = 150.0
    result = adapter.convert_payload(bad, tmp_path / 'data' / 'appworld')
    assert len(result.records) == 7
    assert len(result.failures) == 1
    assert 'between 0 and 100' in result.failures[0].reason


def test_duplicate_submission_id_records_failure(tmp_path: Path) -> None:
    payload = _load_fixture()[:2]
    payload[1]['id'] = payload[0]['id']
    result = adapter.convert_payload(payload, tmp_path / 'data' / 'appworld')
    assert len(result.records) == 1
    assert len(result.failures) == 1
    assert 'duplicate submission id' in result.failures[0].reason


def test_save_raw_json_inside_output_dir_is_rejected(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / 'appworld'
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

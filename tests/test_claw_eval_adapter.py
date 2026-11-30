"""Offline fixture tests for the Claw-Eval adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.claw_eval import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

SAMPLE_BUNDLE_JS = (
    'const s={models:['
    '{id:"opus46",name:"Claude Opus 4.6",org:"Anthropic",color:"#7c3aed",'
    'avg_score:.804,avg_score_std:.007,pass_rate:75.4,pass_at_3_rate:82.4,'
    'pass_all_3_rate:70.4,avg_completion:.777,avg_completion_std:.007,'
    'avg_robustness:.942,avg_robustness_std:.003,avg_safety:.975,avg_safety_std:0,'
    'general_score:80.6,general_n_tasks:161,multi_turn_score:79.6,multi_turn_n_tasks:38,'
    'tasks_evaluated:199,task_results:{T001:{score:.87}}}'
    ']},e=[{id:"opus46",name:"Claude Opus 4.6",org:"Anthropic",color:"#7c3aed",'
    'avg_score:.612,avg_score_std:.011,pass_rate:41.6,pass_at_3_rate:60.4,'
    'pass_all_3_rate:35.6,avg_completion:.55,avg_completion_std:.02,'
    'avg_robustness:.95,avg_robustness_std:.01,avg_safety:.99,avg_safety_std:0,'
    'tasks_evaluated:101,task_results:{M001:{score:.9}}}'
    '];export{s as benchmarkData,e as multimodalModels};'
)


def test_parse_bundle_models_splits_text_and_multimodal() -> None:
    text_models, mm_models = adapter.parse_bundle_models(SAMPLE_BUNDLE_JS)
    assert len(text_models) == 1
    assert len(mm_models) == 1
    assert text_models[0]['avg_score'] == 0.804
    assert mm_models[0]['tasks_evaluated'] == 101.0


def test_convert_bundle_combines_suites_and_validates_cleanly(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / 'data' / 'claw-eval'
    result = adapter.convert_bundle(
        SAMPLE_BUNDLE_JS,
        output_dir,
        '1760000000.0',
        resolve=False,
    )
    assert result.total_records == 2
    assert len(result.failures) == 0
    assert len(result.records) == 1

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 1
    report = validate_file(
        paths[0],
        repo_path=paths[0].relative_to(tmp_path).as_posix(),
        run_semantic_checks=True,
    )
    assert report.valid, f'validation errors: {report.errors}'
    assert report.errors == []
    assert report.warnings == []

    payload = json.loads(paths[0].read_text(encoding='utf-8'))
    assert payload['model_info']['developer'] == 'anthropic'
    eval_names = {r['evaluation_name'] for r in payload['evaluation_results']}
    assert eval_names == {'claw-eval', 'claw-eval-multimodal'}
    assert len(payload['evaluation_results']) == 14
    assert payload['evaluation_results'][0]['source_data']['hf_repo'] == 'claw-eval/Claw-Eval'


def test_convert_bundle_reports_out_of_bounds_score_as_failure(
    tmp_path: Path,
) -> None:
    bad_js = SAMPLE_BUNDLE_JS.replace('avg_score:.804', 'avg_score:1.5')
    result = adapter.convert_bundle(
        bad_js,
        tmp_path / 'data' / 'claw-eval',
        '1760000000.0',
        resolve=False,
    )
    assert len(result.failures) == 1
    assert 'outside [0.0, 1.0]' in result.failures[0].reason

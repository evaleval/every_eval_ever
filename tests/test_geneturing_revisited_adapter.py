"""Offline fixture tests for the GeneTuring revisited adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.geneturing_revisited import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

# One real row per table (results at the pinned commit), plus a model with no
# pinned canonical id.
FIXTURE = {
    'models.csv': (
        'model_id,label,developer,release_date,open_weights\n'
        'openai/gpt-6.1-sol,GPT-6.1 Sol,OpenAI,2026-09-29,no\n'
        'acme/unknown-1,Unknown 1,Acme,2026-10-01,yes\n'
    ),
    'results/summary_by_model.csv': (
        'model_id,label,developer,release_date,open_weights,score,wrong,'
        'dont_know,correct,no_answer,wrong_lo,wrong_hi,score_lo,score_hi,'
        'score_original_shared,score_fresh,wrong_fresh,n_answers,cost_usd\n'
        'openai/gpt-6.1-sol,GPT-6.1 Sol,OpenAI,2026-09-29,no,0.4059,0.04,'
        '0.5511,0.4089,0.0,0.0244,0.0578,0.3763,0.4363,0.4567,0.3067,0.0333,'
        '450,0.7229\n'
    ),
    'results/score_by_task.csv': (
        'model_id,' + ','.join(adapter.TASKS) + '\n'
        'openai/gpt-6.1-sol,0.66,0.8,0.44,0.0,0.0,0.873,0.84,0.04,0.0\n'
    ),
    'results/v2_summary_by_model.csv': (
        'model_id,label,developer,release_date,open_weights,year,correct,'
        'dont_know,wrong,no_answer,score_2023_questions,wrong_2023_questions\n'
        'openai/gpt-6.1-sol,GPT-6.1 Sol,OpenAI,2026-09-29,no,2026,'
        '0.8666666666666667,0.058333333333333334,0.075,0.0,0.4059,0.04\n'
    ),
}


def test_convert_produces_semantically_valid_records(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / adapter.COLLECTION
    result = adapter.convert(FIXTURE, out_dir, retrieved='1760000000.0')
    assert result.total_records == 2
    assert [f.source_ref for f in result.failures] == ['acme/unknown-1']

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 1
    report = validate_file(
        paths[0],
        repo_path=paths[0].relative_to(tmp_path).as_posix(),
        run_semantic_checks=True,
    )
    assert report.errors == [], report.errors
    assert report.warnings == [], report.warnings

    data = json.loads(paths[0].read_text(encoding='utf-8'))
    assert data['model_info']['id'] == 'openai/gpt-6.1-sol'
    assert data['model_info']['additional_details']['model_availability'] == (
        'closed_weights'
    )
    results = {
        (r['evaluation_name'], r['metric_config']['metric_id']): r
        for r in data['evaluation_results']
    }
    # 3 headline + 9 tasks + 2 fresh + 2 extended.
    assert len(results) == 16
    overall = results[('geneturing', 'geneturing.score')]['score_details']
    assert overall['score'] == 0.4059
    assert overall['uncertainty']['confidence_interval']['lower'] == 0.3763
    wrong = results[('geneturing', 'geneturing.confident_wrong_rate')]
    assert wrong['metric_config']['lower_is_better'] is True
    assert (
        results[('geneturing.disease_to_genes', 'geneturing.score')][
            'score_details'
        ]['score']
        == 0.873
    )
    assert (
        results[('geneturing_revisited.extended', 'accuracy')]['score_details'][
            'uncertainty'
        ]['num_samples']
        == 255
    )

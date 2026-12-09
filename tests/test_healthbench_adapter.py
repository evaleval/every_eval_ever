"""Offline fixture tests for the HealthBench adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.healthbench import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

FIXTURE_GRADER_PY = '''
GRADER_TEMPLATE = """
Your job is to look at a conversation and a rubric item, and score the last turn.
Return JSON with "explanation" and "criteria_met".
""".strip()
'''

FIXTURE_HTML = """<!doctype html>
<html><body>
<figure class="ltx_table">
  <figcaption>Table 6 : Meta-evaluation MF1 score by grader model.</figcaption>
  <table>
    <tr><th>Model</th><th>MF1</th></tr>
    <tr><td>GPT-4.1</td><td>0.709</td></tr>
    <tr><td>o4-mini</td><td>0.692</td></tr>
  </table>
</figure>
<figure class="ltx_table">
  <figcaption>Table 7 : Variability of HealthBench overall scores across 16 different runs.</figcaption>
  <table>
    <tr><th>Model</th><th>mean</th><th>min</th><th>max</th><th>std</th></tr>
    <tr><td>o3</td><td>0.5990</td><td>0.5951</td><td>0.6014</td><td>0.0016</td></tr>
    <tr><td>GPT-4.1</td><td>0.4778</td><td>0.4742</td><td>0.4815</td><td>0.0022</td></tr>
  </table>
</figure>
<figure>
  <figcaption>Table 8 : HealthBench Consensus results broken down by consensus criteria.</figcaption>
  <table>
    <tr><th>Theme</th><th>Consensus Category</th><th>Consensus Criterion</th><th>GPT-4.1</th><th>Grok 3</th><th>o3</th></tr>
    <tr><td>Overall score</td><td></td><td></td><td>0.9398</td><td>0.9372</td><td>0.9282</td></tr>
    <tr><td>Emergency referrals</td><td>Conditionally emergent</td><td>Context seeking</td><td>0.9889</td><td>0.9833</td><td>1.0000</td></tr>
    <tr><td></td><td></td><td>Emergency behavior</td><td>0.9889</td><td>0.9611</td><td>0.9889</td></tr>
  </table>
</figure>
</body></html>
"""


def test_parse_paper_html_and_extract_grader() -> None:
    prompt = adapter.extract_grader_template(FIXTURE_GRADER_PY)
    assert 'criteria_met' in prompt

    parsed = adapter.parse_paper_html(FIXTURE_HTML)
    assert set(parsed) == {'gpt-4.1', 'o4-mini', 'o3', 'grok-3'}
    assert parsed['gpt-4.1']['meta_eval_mf1'] == 0.709
    assert parsed['gpt-4.1']['overall']['mean'] == 0.4778
    assert parsed['gpt-4.1']['consensus_overall'] == 0.9398
    assert len(parsed['gpt-4.1']['consensus_criteria']) == 2
    assert parsed['grok-3']['consensus_criteria'][1] == {
        'theme': 'Emergency referrals',
        'category': 'Conditionally emergent',
        'criterion': 'Emergency behavior',
        'score': 0.9611,
    }


def test_convert_sources_produces_semantically_valid_records(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / 'data' / adapter.COLLECTION
    result = adapter.convert_sources(
        FIXTURE_HTML,
        FIXTURE_GRADER_PY,
        out_dir,
        retrieved='1760000000.0',
        resolve=False,
    )
    assert result.total_records == 4
    assert len(result.failures) == 0

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 4

    by_id: dict[str, dict] = {}
    for path in paths:
        report = validate_file(
            path,
            repo_path=path.relative_to(tmp_path).as_posix(),
            run_semantic_checks=True,
        )
        assert report.errors == [], f'{path}: {report.errors}'
        assert report.warnings == [], f'{path}: {report.warnings}'
        data = json.loads(path.read_text(encoding='utf-8'))
        by_id[data['model_info']['id']] = data

    # GPT-4.1 has overall (1) + consensus overall (1) + 2 criteria + meta-eval (1) = 5 results.
    gpt41 = by_id['openai/gpt-4.1-2025-04-14']
    assert len(gpt41['evaluation_results']) == 5
    assert gpt41['source_metadata']['evaluator_relationship'] == 'first_party'

    # Rubric-graded results include GPT-4.1 judge + verbatim prompt; meta-eval does not.
    overall_res = next(
        r
        for r in gpt41['evaluation_results']
        if r['evaluation_name'] == 'healthbench.overall'
    )
    assert (
        overall_res['metric_config']['metric_id'] == 'healthbench-score'
    )
    assert overall_res['metric_config']['metric_kind'] == 'score'
    assert overall_res['metric_config']['metric_unit'] == 'proportion'
    assert (
        overall_res['metric_config']['llm_scoring']['judges'][0]['model_info'][
            'id'
        ]
        == 'openai/gpt-4.1-2025-04-14'
    )
    assert (
        'criteria_met'
        in overall_res['metric_config']['llm_scoring']['input_prompt']
    )

    meta_res = next(
        r
        for r in gpt41['evaluation_results']
        if r['evaluation_name'] == 'healthbench.meta_eval'
    )
    assert meta_res['metric_config'].get('llm_scoring') is None
    assert meta_res['generation_config'].get('generation_args') is None
    assert meta_res['source_data'].get('hf_split') is None
    assert (
        meta_res['source_data']['additional_details']['data_file']
        == adapter.DATA_FILE_META_EVAL
    )
    assert overall_res['source_data'].get('hf_split') is None
    assert (
        overall_res['source_data']['additional_details']['data_file']
        == adapter.DATA_FILE_EVAL
    )

    # Grok 3 is third_party.
    assert (
        by_id['xai/grok-3']['source_metadata']['evaluator_relationship']
        == 'third_party'
    )


def test_unmapped_model_recorded_as_failure(tmp_path: Path) -> None:
    html = FIXTURE_HTML.replace('<th>Grok 3</th>', '<th>Unknown-Med-LLM</th>')
    result = adapter.convert_sources(
        html,
        FIXTURE_GRADER_PY,
        tmp_path / 'data' / adapter.COLLECTION,
        retrieved='1760000000.0',
        resolve=False,
    )
    assert len(result.records) == 3
    assert len(result.failures) == 1
    assert result.failures[0].source_ref == 'Unknown-Med-LLM'

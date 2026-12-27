"""Offline fixture tests for the AgentBoard adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.agentboard import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

FIXTURE_HTML = """<!doctype html>
<html><body>
<figure class="ltx_table">
  <figcaption>Table 3: Performance of different LLMs sorted by success rate. The "Avg." represents the average calculated over all tasks in 9 environments.</figcaption>
  <table>
    <tr><th>Model</th><th colspan="3">Embodied AI</th><th colspan="2">Game</th><th colspan="2">Web</th><th colspan="2">Tool</th><th>Avg.</th></tr>
    <tr><th></th><th>ALF</th><th>SW</th><th>BA</th><th>JC</th><th>PL</th><th>WS</th><th>WA</th><th>TQ</th><th>TO</th><th></th></tr>
    <tr>
      <td>GPT-4</td>
      <td>65.5/43.3</td>
      <td><math><mn>78.8</mn><mo>/</mo><mn>52.2</mn><annotation encoding="application/x-tex">\\textbf{78.8}/\\textbf{52.2}</annotation></math></td>
      <td>70.7 / 56.2</td>
      <td>52.4 / 35.0</td>
      <td>81.2 / 61.7</td>
      <td>76.5 / 39.0</td>
      <td>39.4 / 15.1</td>
      <td>85.1 / 68.3</td>
      <td>80.8 / 60.0</td>
      <td>70.0 / 47.9</td>
    </tr>
    <tr>
      <td>Claude3-Haiku</td>
      <td>20.7/<span class="ltx_phantom">1</span>2.2</td>
      <td>43.7 / 14.4</td>
      <td>34.4 / 24.1</td>
      <td>34.7 / 10.0</td>
      <td>31.9 / 13.3</td>
      <td>73.6 / 30.3</td>
      <td>26.8 / 12.7</td>
      <td>61.9 / 24.0</td>
      <td>62.4 / 27.5</td>
      <td>43.3 / 17.6</td>
    </tr>
    <tr>
      <td>xLAM-70b</td>
      <td>53.4/42.5</td>
      <td>15.4 / 1.1</td>
      <td>37.7 / 28.6</td>
      <td>16.2 / 5.0</td>
      <td>38.4 / 16.7</td>
      <td>73.6 / 32.7</td>
      <td>34.5 / 11.3</td>
      <td>66.5 / 38.3</td>
      <td>26.5 / 7.5</td>
      <td>40.2 / 20.4</td>
    </tr>
  </table>
</figure>
<figure class="ltx_table">
  <figcaption>Table 4: Grounding accuracy (%) on different categories of tasks.</figcaption>
  <table>
    <tr><th>Model</th><th colspan="3">Embodied AI</th><th colspan="2">Game</th><th colspan="2">Web</th><th colspan="2">Tool</th><th>Avg.</th></tr>
    <tr><th></th><th>ALF</th><th>SW</th><th>BA</th><th>JC</th><th>PL</th><th>WS</th><th>WA</th><th>TQ</th><th>TO</th><th></th></tr>
    <tr><td>GPT-4</td><td>82.6</td><td>22.8</td><td>80.3</td><td>100.0</td><td>93.0</td><td>98.3</td><td>97.6</td><td>97.5</td><td>98.5</td><td>85.6</td></tr>
    <tr><td>Claude3-Haiku</td><td>42.6</td><td>15.5</td><td>41.2</td><td>98.2</td><td>35.4</td><td>98.2</td><td>60.0</td><td>98.2</td><td>94.7</td><td>64.9</td></tr>
  </table>
</figure>
</body></html>
"""


def test_parse_paper_html_strips_phantoms_and_annotations() -> None:
    parsed = adapter.parse_paper_html(FIXTURE_HTML)
    assert set(parsed) == {'gpt-4', 'claude3-haiku', 'xlam-70b'}

    # MathML <annotation> must not duplicate 78.8/52.2.
    assert parsed['gpt-4']['tasks']['scienceworld']['progress_rate'] == 78.8
    assert parsed['gpt-4']['tasks']['scienceworld']['success_rate'] == 52.2
    assert parsed['gpt-4']['tasks']['overall']['grounding_accuracy'] == 85.6

    # LaTeX \phantom{1} before 2.2 must be dropped (not parsed as 12.2).
    assert parsed['claude3-haiku']['tasks']['alfworld']['progress_rate'] == 20.7
    assert parsed['claude3-haiku']['tasks']['alfworld']['success_rate'] == 2.2
    assert parsed['claude3-haiku']['tasks']['overall']['grounding_accuracy'] == 64.9

    # xLAM-70b is in Table 3 only, not Table 4.
    assert 'grounding_accuracy' not in parsed['xlam-70b']['tasks']['overall']


def test_convert_html_produces_semantically_valid_records(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / adapter.COLLECTION
    result = adapter.convert_html(
        FIXTURE_HTML,
        out_dir,
        retrieved='1760000000.0',
        resolve=False,
    )
    assert result.total_records == 3
    assert len(result.failures) == 0
    assert len(result.records) == 3

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 3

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

    # GPT-4 has 10 tasks x 3 metrics = 30 results; xLAM-70b has 10 tasks x 2 metrics = 20 results.
    assert len(by_id['openai/gpt-4']['evaluation_results']) == 30
    assert len(by_id['Salesforce/xLAM-70b']['evaluation_results']) == 20
    assert by_id['openai/gpt-4']['evaluation_id'] == (
        f'agentboard/gpt-4/arXiv:{adapter.ARXIV_ID}'
    )
    # xLAM-70b is absent from Table 12 and Table 4; self-deployed models record vLLM + temperature=0.
    xlam = by_id['Salesforce/xLAM-70b']
    assert 'table12_model_ref' not in xlam['model_info']['additional_details']
    assert xlam['model_info']['inference_engine']['name'] == 'vLLM'
    assert (
        xlam['source_metadata']['additional_details']['tables_parsed']
        == 'Table 3 (Progress/Success Rate)'
    )
    overall_res = next(
        r
        for r in xlam['evaluation_results']
        if r['evaluation_name'] == 'agentboard.overall'
    )
    assert overall_res['score_details'].get('uncertainty') is None
    assert (
        overall_res['metric_config']['additional_details']['aggregation_method']
        == 'macro_over_9_environments'
    )
    assert overall_res['generation_config']['generation_args']['temperature'] == 0.0
    sr_res = next(
        r
        for r in xlam['evaluation_results']
        if r['evaluation_name'] == 'agentboard.overall'
        and r['metric_config']['metric_name'] == 'Success Rate'
    )
    assert sr_res['metric_config']['metric_id'] == 'task-success-rate'
    assert sr_res['metric_config']['metric_kind'] == 'pass_rate'
    assert sr_res['metric_config']['metric_unit'] == 'percent'


def test_unmapped_model_recorded_as_failure(tmp_path: Path) -> None:
    html = FIXTURE_HTML.replace('<td>xLAM-70b</td>', '<td>Unknown-Model-99B</td>')
    result = adapter.convert_html(
        html,
        tmp_path / 'data' / adapter.COLLECTION,
        retrieved='1760000000.0',
        resolve=False,
    )
    assert len(result.records) == 2
    assert len(result.failures) == 1
    assert result.failures[0].source_ref == 'Unknown-Model-99B'

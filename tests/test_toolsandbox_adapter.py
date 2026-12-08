"""Offline fixture tests for the ToolSandbox adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.toolsandbox import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

FIXTURE_HTML = """<!doctype html>
<html><body>
<figure class="ltx_table">
  <figcaption>Table 5: Comparing the average similarity score broken down by scenario category and tool augmentations.</figcaption>
  <table>
    <tr><th></th><th>Avg Score</th><th colspan="7">Scenario Categories</th><th colspan="8">Tool Augmentations</th></tr>
    <tr><th></th><th></th><th>STC</th><th>MTC</th><th>SUT</th><th>MUT</th><th>SD</th><th>C</th><th>II</th><th>0 DT</th><th>3 DT</th><th>10 DT</th><th>AT</th><th>TNS</th><th>TDS</th><th>ADS</th><th>ATS</th></tr>
    <tr><td>GPT-4o-2024-05-13</td><td>73.0</td><td>87.8</td><td>80.1</td><td>84.2</td><td>74.7</td><td>84.0</td><td>76.6</td><td>42.0</td><td>75.1</td><td>75.0</td><td>74.6</td><td>72.6</td><td>72.4</td><td>69.3</td><td>73.0</td><td>71.9</td></tr>
    <tr><td>C4AI-Command R+</td><td>24.7</td><td>57.2</td><td>13.6</td><td>24.3</td><td>15.2</td><td>4.0</td><td>19.4</td><td>35.3</td><td>23.4</td><td>27.2</td><td>24.9</td><td>23.5</td><td>21.7</td><td>27.6</td><td>24.8</td><td>24.8</td></tr>
  </table>
</figure>
<figure class="ltx_table">
  <figcaption>Table 9: A comparison between default prompting and ReAct prompting.</figcaption>
  <table>
    <tr><th></th><th>Baseline Score</th><th>ReAct Score</th></tr>
    <tr><td>GPT-4o-2024-05-13</td><td>73.0</td><td>73.6</td></tr>
  </table>
</figure>
<figure class="ltx_table">
  <figcaption>Table 11: Comparing the average turn count broken down by scenario category and tool augmentations.</figcaption>
  <table>
    <tr><th></th><th>Avg Turn Count</th><th colspan="7">Scenario Categories</th><th colspan="8">Tool Augmentations</th></tr>
    <tr><th></th><th></th><th>STC</th><th>MTC</th><th>SUT</th><th>MUT</th><th>SD</th><th>C</th><th>II</th><th>0 DT</th><th>3 DT</th><th>10 DT</th><th>AT</th><th>TNS</th><th>TDS</th><th>ADS</th><th>ATS</th></tr>
    <tr><td>GPT-4o-2024-05-13</td><td>12.2</td><td>4.7</td><td>12.9</td><td>10.7</td><td>13.2</td><td>17.4</td><td>12.4</td><td>15.2</td><td>12.0</td><td>12.4</td><td>12.2</td><td>12.4</td><td>12.6</td><td>12.0</td><td>12.3</td><td>11.8</td></tr>
    <tr><td>C4AI-Command-R+</td><td>30.0</td><td>30.0</td><td>30.1</td><td>30.1</td><td>30.0</td><td>30.0</td><td>30.1</td><td>30.0</td><td>30.0</td><td>30.0</td><td>30.0</td><td>30.0</td><td>30.1</td><td>30.0</td><td>30.0</td><td>30.0</td></tr>
  </table>
</figure>
</body></html>
"""


def test_parse_paper_html_aligns_space_and_hyphen_model_names() -> None:
    parsed = adapter.parse_paper_html(FIXTURE_HTML)
    assert set(parsed['default']) == {'gpt-4o-2024-05-13', 'c4ai-command-r+'}
    assert parsed['default']['c4ai-command-r+']['similarity']['overall'] == 24.7
    assert parsed['default']['c4ai-command-r+']['turn_count']['multiple_tool_call'] == 30.1
    assert parsed['react']['gpt-4o-2024-05-13']['react_score'] == 73.6


def test_convert_html_produces_semantically_valid_records(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / adapter.COLLECTION
    result = adapter.convert_html(
        FIXTURE_HTML,
        out_dir,
        retrieved='1760000000.0',
        resolve=False,
    )
    # 2 default model logs + 1 ReAct variant log = 3 records.
    assert result.total_records == 3
    assert len(result.failures) == 0

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 3

    by_eval_id: dict[str, dict] = {}
    for path in paths:
        report = validate_file(
            path,
            repo_path=path.relative_to(tmp_path).as_posix(),
            run_semantic_checks=True,
        )
        assert report.errors == [], f'{path}: {report.errors}'
        assert report.warnings == [], f'{path}: {report.warnings}'
        data = json.loads(path.read_text(encoding='utf-8'))
        by_eval_id[data['evaluation_id']] = data

    default_key = f'toolsandbox/gpt-4o-2024-05-13/arXiv:{adapter.ARXIV_ID}/default'
    react_key = f'toolsandbox/gpt-4o-2024-05-13/arXiv:{adapter.ARXIV_ID}/react'
    assert default_key in by_eval_id
    assert react_key in by_eval_id
    # 16 slices x 2 metrics (similarity + turn count) = 32 results.
    assert len(by_eval_id[default_key]['evaluation_results']) == 32
    assert len(by_eval_id[react_key]['evaluation_results']) == 1
    assert (
        by_eval_id[react_key]['evaluation_results'][0]['score_details']['score']
        == 73.6
    )
    ats_names = {
        r['evaluation_name'] for r in by_eval_id[default_key]['evaluation_results']
    }
    assert 'toolsandbox.argument_type_scrambling' in ats_names
    assert 'toolsandbox.all_tool_scrambling' not in ats_names


def test_unmapped_model_recorded_as_failure(tmp_path: Path) -> None:
    html = FIXTURE_HTML.replace('C4AI-Command R+', 'Mystery-Model-X').replace(
        'C4AI-Command-R+', 'Mystery-Model-X'
    )
    result = adapter.convert_html(
        html,
        tmp_path / 'data' / adapter.COLLECTION,
        retrieved='1760000000.0',
        resolve=False,
    )
    assert len(result.records) == 2
    assert len(result.failures) == 1
    assert result.failures[0].source_ref == 'Mystery-Model-X'

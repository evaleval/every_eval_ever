"""Offline fixture tests for the API-Bank adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.api_bank import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

FIXTURE_HTML = """<!doctype html>
<html><body>
<figure class="ltx_table">
  <figcaption>Table 3: Main results of different LLMs on the API-Bank evaluation system.</figcaption>
  <table>
    <tr><th>Ability</th><th>LLM</th><th colspan="2">Call</th><th colspan="2">Retrieve+Call</th><th colspan="2">Plan+Retrieve+Call</th><th colspan="2">Total</th></tr>
    <tr><th></th><th></th><th>Correctness</th><th>Rouge</th><th>Correctness</th><th>Rouge</th><th>Correctness</th><th>Rouge</th><th>Correctness</th><th>Rouge</th></tr>
    <tr><td rowspan="5">Zero-shot</td><td>Alpaca-7B</td><td>24.06%</td><td>0.0204</td><td>5.19%</td><td>0.0019</td><td>0.00%</td><td>0.0860</td><td>15.19%</td><td>0.0318</td></tr>
    <tr><td>ChatGLM-6B</td><td>23.62%</td><td>0.2451</td><td>13.33%</td><td>0.2173</td><td>0.00%</td><td>0.1522</td><td>16.42%</td><td>0.2191</td></tr>
    <tr><td>GPT-3 Davinci</td><td>0.50%</td><td>0.1035</td><td>1.48%</td><td>0.0910</td><td>0.00%</td><td>0.0156</td><td>0.57%</td><td>0.0814</td></tr>
    <tr><td>GPT-3.5-turbo</td><td>59.40%</td><td>0.4598</td><td>38.52%</td><td>0.3758</td><td>22.00%</td><td>0.3809</td><td>47.16%</td><td>0.4267</td></tr>
    <tr><td>GPT-4</td><td>63.66%</td><td>0.3691</td><td>37.04%</td><td>0.351</td><td>70.00%</td><td>0.4808</td><td>60.24%</td><td>0.3910</td></tr>
    <tr><td>Fine-tuning</td><td>Lynx-7B</td><td>49.87%</td><td>0.4332</td><td>30.37%</td><td>0.2503</td><td>20.00%</td><td>0.3425</td><td>39.58%</td><td>0.3794</td></tr>
  </table>
</figure>
</body></html>
"""


def test_parse_paper_html_handles_rowspan_abilities() -> None:
    rows = adapter.parse_paper_html(FIXTURE_HTML)
    assert len(rows) == 6
    by_key = {r['key']: r for r in rows}
    assert by_key['alpaca-7b']['ability'] == 'Zero-shot'
    assert by_key['gpt-3-davinci']['ability'] == 'Zero-shot'
    assert by_key['gpt-3.5-turbo']['ability'] == 'Zero-shot'
    assert by_key['gpt-4']['ability'] == 'Zero-shot'
    assert by_key['chatglm-6b']['ability'] == 'Zero-shot'
    assert by_key['lynx-7b']['ability'] == 'Fine-tuning'
    assert by_key['alpaca-7b']['scores']['call'] == {
        'correctness': 24.06,
        'rouge_l': 0.0204,
    }
    assert by_key['gpt-3.5-turbo']['scores']['total'] == {
        'correctness': 47.16,
        'rouge_l': 0.4267,
    }
    assert by_key['gpt-4']['scores']['total'] == {
        'correctness': 60.24,
        'rouge_l': 0.391,
    }


def test_convert_html_produces_semantically_valid_records(tmp_path: Path) -> None:
    out_dir = tmp_path / 'data' / adapter.COLLECTION
    result = adapter.convert_html(
        FIXTURE_HTML,
        out_dir,
        retrieved='1760000000.0',
        resolve=False,
    )
    assert result.total_records == 6
    assert len(result.failures) == 0

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 6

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

    # 4 levels x 2 metrics = 8 results per model; dialogue counts live in source_data, not uncertainty.num_samples.
    gpt4 = by_id['openai/gpt-4-0613']
    assert len(gpt4['evaluation_results']) == 8
    assert gpt4['evaluation_results'][0]['score_details'].get('uncertainty') is None
    assert (
        gpt4['evaluation_results'][0]['source_data']['additional_details'][
            'num_dialogues'
        ]
        == '214'
    )
    assert 'Section 7.1' in gpt4['model_info']['additional_details']['checkpoint_note']
    assert (
        gpt4['source_metadata']['evaluator_relationship']
        == 'third_party'
    )
    assert (
        by_id['liminghao1630/Lynx-7b']['source_metadata'][
            'evaluator_relationship'
        ]
        == 'first_party'
    )


def test_unmapped_model_recorded_as_failure(tmp_path: Path) -> None:
    html = FIXTURE_HTML.replace('<td>ChatGLM-6B</td>', '<td>Mystery-LLM</td>')
    result = adapter.convert_html(
        html,
        tmp_path / 'data' / adapter.COLLECTION,
        retrieved='1760000000.0',
        resolve=False,
    )
    assert len(result.records) == 5
    assert len(result.failures) == 1
    assert result.failures[0].source_ref == 'Mystery-LLM'


def test_non_numeric_cell_recorded_as_failure(tmp_path: Path) -> None:
    html = FIXTURE_HTML.replace('<td>0.2451</td>', '<td>N/A</td>')
    result = adapter.convert_html(
        html,
        tmp_path / 'data' / adapter.COLLECTION,
        retrieved='1760000000.0',
        resolve=False,
    )
    assert len(result.records) == 5
    assert len(result.failures) == 1
    assert result.failures[0].source_ref == 'ChatGLM-6B'
    assert 'non-numeric score cell' in result.failures[0].reason

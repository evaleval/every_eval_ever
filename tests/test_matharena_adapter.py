"""Offline fixture tests for the MathArena adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.matharena import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

AIME_TABLE_HTML = """
<table>
  <thead>
    <tr>
      <th>Rank</th>
      <th>Model Name</th>
      <th>Provider</th>
      <th>Accuracy (± 95% CI)</th>
      <th>Cost</th>
      <th>Output Tokens</th>
      <th>Open</th>
      <th>Parameters</th>
    </tr>
  </thead>
  <tbody>
    <tr class="model-row" data-config="openai/gpt-55">
      <td class="rank">1</td>
      <td class="model-name">
        <a class="model-link" href="/models/openai_gpt_55">
          GPT-5.5 (xhigh)
          <span class="contamination-warning" title="Model released after competition.">⚠️</span>
        </a>
      </td>
      <td>OpenAI</td>
      <td>96.67% ± 3.12%</td>
      <td>$0.16</td>
      <td>18420</td>
      <td>❌</td>
      <td>—</td>
    </tr>
    <tr class="model-row" data-config="qwen/qwen3.5_4b">
      <td class="rank">2</td>
      <td class="model-name">
        <a class="model-link" href="/models/qwen_qwen3_5_4b">Qwen3.5-4B</a>
      </td>
      <td>Qwen</td>
      <td>89.65% Includes estimated scores for questions we did not run. These estimates use item response theory.</td>
      <td>$0.01</td>
      <td>4000</td>
      <td>✔️</td>
      <td>4</td>
    </tr>
  </tbody>
</table>
"""

LEANLEAN_TABLE_HTML = """
<table>
  <thead>
    <tr>
      <th>Rank</th>
      <th>Model Name</th>
      <th>Provider</th>
      <th>Score</th>
      <th>Cost</th>
      <th>Output Tokens</th>
      <th>Open</th>
      <th>Parameters</th>
    </tr>
  </thead>
  <tbody>
    <tr class="model-row" data-config="gpt-55-xhigh">
      <td class="rank">1</td>
      <td class="model-name">
        <a class="model-link" href="/models/openai_gpt_55">GPT-5.5 (xhigh)</a>
      </td>
      <td>OpenAI</td>
      <td>58.97%</td>
      <td>$82.89</td>
      <td>477006</td>
      <td>❌</td>
      <td>—</td>
    </tr>
  </tbody>
</table>
"""


def _sample_snapshot() -> dict:
    return {
        'site_url': adapter.SITE_URL,
        'github_repo': adapter.GITHUB_REPO,
        'github_commit': adapter.DEFAULT_GITHUB_COMMIT,
        'competition_ids': [
            'overall--final_answer_comps',
            'aime--aime_2026',
            'leanlean--oct26',
        ],
        'tables': {
            'aime--aime_2026': AIME_TABLE_HTML,
            'leanlean--oct26': LEANLEAN_TABLE_HTML,
        },
        'competition_configs': {
            'aime/aime_2026': {
                'huggingface_id': 'MathArena/aime_2026',
                'n_problems': 30,
                'date': '2026-02-06',
            },
            'leanlean/october-2026': {
                'dataset_path': 'data/leanlean/oct26',
                'n_problems': 32,
            },
        },
        'model_configs': {
            'openai/gpt-55': {
                'model': 'gpt-5.5--xhigh',
                'api': 'openai',
                'max_tokens': 128000,
                'reasoning': {'summary': 'auto'},
                'date': '2026-04-24',
                'other_params': {'open': False, 'creator': 'OpenAI'},
            },
        },
    }


def test_parse_competition_ids_preserves_order_and_deduplicates() -> None:
    html = (
        '<button data-competition-id="aime--aime_2026"></button>'
        '<div data-competition-id="aime--aime_2026"></div>'
        '<button data-competition-id="imo--imo_2025"></button>'
    )
    assert adapter.parse_competition_ids(html) == [
        'aime--aime_2026',
        'imo--imo_2025',
    ]


def test_convert_snapshot_merges_by_model_slug_and_validates_cleanly(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / 'data' / 'matharena'
    result = adapter.convert_snapshot(
        _sample_snapshot(),
        output_dir,
        '1760000000.0',
        resolve=False,
    )

    assert result.total_records == 3
    assert len(result.failures) == 0
    # 1 composite overall--* table + 1 IRT-imputed row excluded.
    assert len(result.exclusions) == 2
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
    assert payload['model_info']['id'] == 'openai/gpt-5.5'
    assert payload['model_info']['developer'] == 'openai'
    assert payload['model_info']['inference_platform'] == 'openai'
    assert payload['model_info']['additional_details']['deployment_type'] == 'externally_managed'
    assert payload['model_info']['additional_details']['model_availability'] == 'closed_weights'

    by_eval = {r['evaluation_name']: r for r in payload['evaluation_results']}
    assert set(by_eval) == {'aime-2026', 'matharena.leanlean_oct26'}

    aime = by_eval['aime-2026']
    assert aime['metric_config']['metric_id'] == 'accuracy'
    assert aime['score_details']['score'] == pytest.approx(96.67)
    ci = aime['score_details']['uncertainty']['confidence_interval']
    assert ci['lower'] == pytest.approx(93.55)
    assert ci['upper'] == pytest.approx(99.79)
    assert ci['confidence_level'] == 0.95
    assert aime['score_details']['details']['contamination_warning'] == 'true'
    assert 'rank' not in aime['score_details']['details']
    assert aime['source_data']['hf_repo'] == 'MathArena/aime_2026'
    assert aime['source_data']['samples_number'] == 30

    lean = by_eval['matharena.leanlean_oct26']
    assert lean['metric_config']['metric_id'] == 'matharena.leanlean_compression_score'
    assert lean['score_details']['score'] == pytest.approx(58.97)
    assert lean['source_data']['source_type'] == 'url'


def test_source_version_and_fingerprint_ignore_rank_and_retrieval_time(
    tmp_path: Path,
) -> None:
    from every_eval_ever.validator.check_duplicate_entries import (
        normalized_hash,
    )

    snap1 = _sample_snapshot()
    snap2 = _sample_snapshot()
    snap2['tables']['aime--aime_2026'] = AIME_TABLE_HTML.replace(
        '<td class="rank">1</td>', '<td class="rank">7</td>'
    ).replace('$0.16', 'N/A')
    assert adapter.source_version(snap1) == adapter.source_version(snap2)

    r1 = adapter.convert_snapshot(
        snap1, tmp_path / 'r1' / 'data' / 'matharena', '1760000001.0', resolve=False
    )
    snap1_reranked = _sample_snapshot()
    snap1_reranked['tables']['aime--aime_2026'] = AIME_TABLE_HTML.replace(
        '<td class="rank">1</td>', '<td class="rank">9</td>'
    )
    r2 = adapter.convert_snapshot(
        snap1_reranked, tmp_path / 'r2' / 'data' / 'matharena', '1760000999.0', resolve=False
    )
    d1 = r1.records[0].eval_log.model_dump(mode='json', exclude_none=True)
    d2 = r2.records[0].eval_log.model_dump(mode='json', exclude_none=True)
    assert normalized_hash(d1) == normalized_hash(d2)

    r_na = adapter.convert_snapshot(
        snap2, tmp_path / 'r3' / 'data' / 'matharena', '1760000002.0', resolve=False
    )
    aime_res = next(
        res for res in r_na.records[0].eval_log.evaluation_results
        if res.evaluation_name == 'aime-2026'
    )
    assert 'cost_usd_per_problem' not in (aime_res.score_details.details or {})


def test_convert_snapshot_reports_invalid_score_as_failure(tmp_path: Path) -> None:
    snap = _sample_snapshot()
    snap['tables']['aime--aime_2026'] = AIME_TABLE_HTML.replace(
        '96.67% ± 3.12%', '120.50%'
    )
    result = adapter.convert_snapshot(
        snap,
        tmp_path / 'data' / 'matharena',
        '1760000000.0',
        resolve=False,
    )
    assert len(result.failures) == 1
    assert 'outside [0, 100]' in result.failures[0].reason

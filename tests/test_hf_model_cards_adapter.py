"""Offline fixture tests for the Hugging Face Model Cards adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.hf_model_cards import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

SAMPLE_GLM_README = """
# GLM-5.1
## Benchmark
| | GLM-5.1 | GLM-5 | Qwen3.6-Plus | Minimax M2.7 | DeepSeek-V3.2 | Kimi K2.5 | Claude Opus 4.6 | Gemini 3.1 Pro | GPT-5.4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HLE (w/ Tools) | 52.3 | 50.4 | 50.6 | - | 40.8 | 51.8 | **53.1*** | 51.4* | 52.1* |
| Terminal-Bench 2.0 (Best self-reported) | 69.0 (Claude Code) | - | - | - | - | - | - | - | **75.1** (Codex) |
| Vending Bench 2 | $5,634.41 | $4,432.12 | - | - | $1,034.00 | - | **$8,017.59** | $911.21 | $6,144.18 |
"""


def test_convert_snapshot_sets_first_vs_third_party_and_validates(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / 'data' / 'hf-model-cards'
    result = adapter.convert_snapshot(
        {'readmes': {'glm-5.1': SAMPLE_GLM_README}},
        output_dir,
        '1760000000.0',
        resolve=False,
    )
    assert len(result.failures) == 0
    assert len(result.records) == 8  # Minimax M2.7 had all '-' in fixture

    paths = save_evaluation_logs(result.records)
    by_name = {}
    for path in paths:
        report = validate_file(
            path,
            repo_path=path.relative_to(tmp_path).as_posix(),
            run_semantic_checks=True,
        )
        assert report.valid, f'validation errors: {report.errors}'
        assert report.errors == []
        assert report.warnings == []
        payload = json.loads(path.read_text(encoding='utf-8'))
        by_name[payload['model_info']['name']] = payload

    glm = by_name['GLM-5.1']
    assert glm['source_metadata']['evaluator_relationship'] == 'first_party'
    ev_map = {r['evaluation_name']: r for r in glm['evaluation_results']}
    assert ev_map['vending-bench-2']['score_details']['score'] == 5634.41
    assert ev_map['vending-bench-2']['metric_config']['max_score'] == 'Infinity'
    assert ev_map['terminal-bench-2.0.best-self-reported']['score_details']['details']['cell_annotation'] == 'Claude Code'

    gpt = by_name['GPT-5.4']
    assert gpt['source_metadata']['evaluator_relationship'] == 'third_party'
    gpt_hle = next(
        r for r in gpt['evaluation_results']
        if r['evaluation_name'] == 'hle-with-tools'
    )
    assert gpt_hle['score_details']['score'] == 52.1
    assert gpt_hle['score_details']['details']['has_source_footnote'] == 'true'
    assert gpt_hle['source_data']['source_type'] == 'hf_dataset'
    assert gpt_hle['source_data']['hf_repo'] == 'cais/hle'
    assert ev_map['vending-bench-2']['source_data']['source_type'] == 'url'

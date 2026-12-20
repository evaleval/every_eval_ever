"""Offline fixture tests for the CellGemma model-card adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.cellgemma_model_card import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

CARD = """# CellGemma

## Benchmark Results
In the table below, the metric is Pearson Δ.

| **Dataset** | **Split** | **CellGemma** | **Mean Shift Baseline** |
| --- | :---: | :---: | :---: |
| Tahoe | Unseen Pert./Cell | 0.76 ± 0.01 | 0.56 ± 0.02 |
| Norman | Both Genes Unseen | 0.55 ± 0.03 | 0.48 ± 0.05 |

## Model Data
| Not | a | result | row |
"""


def test_parse_table_reads_only_the_benchmark_section() -> None:
    rows = adapter.parse_table(CARD)
    assert [(r['dataset'], r['split'], r['score']) for r in rows] == [
        ('Tahoe', 'Unseen Pert./Cell', '0.76'),
        ('Norman', 'Both Genes Unseen', '0.55'),
    ]


def test_convert_validates_and_flags_a_short_table(tmp_path: Path) -> None:
    result = adapter.convert(
        CARD, tmp_path / 'data' / adapter.COLLECTION, retrieved='1.0'
    )
    # The fixture has 2 of the 32 rows the pinned card carries.
    assert len(result.failures) == 1
    assert 'expected 32' in result.failures[0].reason

    paths = save_evaluation_logs(result.records)
    report = validate_file(
        paths[0],
        repo_path=paths[0].relative_to(tmp_path).as_posix(),
        run_semantic_checks=True,
    )
    assert report.errors == [], report.errors
    assert report.warnings == [], report.warnings

    data = json.loads(paths[0].read_text(encoding='utf-8'))
    assert data['source_metadata']['evaluator_relationship'] == 'first_party'
    first = data['evaluation_results'][0]
    assert first['evaluation_name'] == 'cellgemma_report.tahoe.unseen_pert_cell'
    assert first['score_details']['score'] == 0.76
    assert first['score_details']['details']['mean_shift_baseline'] == '0.56'
    assert first['metric_config']['min_score'] == -1.0

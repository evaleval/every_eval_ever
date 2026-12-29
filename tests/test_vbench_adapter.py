"""Offline unit tests for the VBench leaderboard adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.vbench import adapter
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.validate import main as validate_main

FIXTURE = Path(__file__).resolve().parent / 'data' / 'vbench' / 'table.json'


def _table() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def _logs(table: dict, tmp_path: Path) -> dict:
    result = adapter.convert_table(
        table, tmp_path / 'data' / 'vbench', retrieved_timestamp='1.0'
    )
    assert not result.failures
    return {r.eval_log.model_info.name: r.eval_log for r in result.records}


def _scores(log) -> dict[str, float]:
    return {
        r.evaluation_name: r.score_details.score for r in log.evaluation_results
    }


def test_table_converts_and_passes_datastore_gate(
    tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / 'data' / 'vbench'
    assert (
        adapter.main(
            ['--input-json', str(FIXTURE), '--output-dir', str(out_dir)]
        )
        == 0
    )
    files = sorted(out_dir.rglob('*.json'))
    assert len(files) == len(_table()['data'])

    capsys.readouterr()
    assert validate_main([str(p) for p in files] + ['--format', 'json']) == 0
    reports = json.loads(capsys.readouterr().out)
    assert all(
        r['valid'] and not r['errors'] and not r['warnings'] for r in reports
    )


def test_scores_are_the_published_percentages(tmp_path: Path) -> None:
    log = _logs(_table(), tmp_path)['HiDream-O1-Video']
    scores = _scores(log)

    assert len(scores) == 19
    assert scores['vbench.total_score'] == 89.74
    assert scores['vbench.subject_consistency'] == 99.30
    assert scores['vbench.spatial_relationship'] == 98.06
    assert scores['vbench.overall_consistency'] == 26.68


def test_total_score_matches_the_published_dimension_formula(
    tmp_path: Path,
) -> None:
    """The columns are read in the right order: they rebuild the total."""
    # Minimum and maximum from ``scripts/constant.py`` in the VBench repository.
    quality = {
        'subject_consistency': (0.1462, 1.0, 1.0),
        'background_consistency': (0.2615, 1.0, 1.0),
        'temporal_flickering': (0.6293, 1.0, 1.0),
        'motion_smoothness': (0.706, 0.9975, 1.0),
        'aesthetic_quality': (0.0, 1.0, 1.0),
        'imaging_quality': (0.0, 1.0, 1.0),
        'dynamic_degree': (0.0, 1.0, 0.5),
    }
    semantic = {
        'object_class': (0.0, 1.0, 1.0),
        'multiple_objects': (0.0, 1.0, 1.0),
        'human_action': (0.0, 1.0, 1.0),
        'color': (0.0, 1.0, 1.0),
        'spatial_relationship': (0.0, 1.0, 1.0),
        'scene': (0.0, 0.8222, 1.0),
        'appearance_style': (0.0009, 0.2855, 1.0),
        'temporal_style': (0.0, 0.364, 1.0),
        'overall_consistency': (0.0, 0.364, 1.0),
    }

    def mean(scores: dict[str, float], group: dict) -> float:
        weighted = sum(
            weight * (scores[f'vbench.{name}'] / 100 - low) / (high - low)
            for name, (low, high, weight) in group.items()
        )
        return 100 * weighted / sum(weight for *_, weight in group.values())

    for log in _logs(_table(), tmp_path).values():
        scores = _scores(log)
        total = (4 * mean(scores, quality) + mean(scores, semantic)) / 5
        assert scores['vbench.total_score'] == pytest.approx(total, abs=0.02)


@pytest.mark.parametrize(
    ('label', 'model_id', 'evidence'),
    [
        ('HiDream-O1-Video', 'HiDream-ai/hidream-o1-video', 'github_owner'),
        ('LakeMeow', 'lakemeow/lakemeow', 'website_domain'),
        ('Kling 1.6', 'kuaishou/kling-1.6', 'website_domain'),
        ('STIV (Apple)', 'apple/stiv-apple', 'model_label'),
        ('Wan2.1-T2V-1.3B', 'Wan-AI/Wan2.1-T2V-1.3B', 'huggingface_repo'),
        (
            'Wan2.2-T2V-A14B (Qwen prompt-optimized)',
            'Wan-AI/wan2.2-t2v-a14b',
            'github_owner',
        ),
    ],
)
def test_developer_comes_from_the_rows_own_links(
    tmp_path: Path, label: str, model_id: str, evidence: str
) -> None:
    info = _logs(_table(), tmp_path)[label].model_info

    assert info.id == model_id
    assert info.additional_details['developer_evidence'] == evidence


def test_sampling_settings_share_a_model_but_not_a_record(
    tmp_path: Path,
) -> None:
    logs = _logs(_table(), tmp_path)
    sat = logs['CogVideoX-5B (SAT prompt-optimized)']
    diffusers = logs['CogVideoX-5B (Diffusers)']

    assert (
        sat.model_info.id == diffusers.model_info.id == 'zai-org/cogvideox-5b'
    )
    assert sat.evaluation_id != diffusers.evaluation_id
    settings = [
        log.evaluation_results[0].generation_config.additional_details
        for log in (sat, diffusers)
    ]
    assert settings == [
        {'sampling_setting': 'SAT prompt-optimized'},
        {'sampling_setting': 'Diffusers'},
    ]


@pytest.mark.parametrize(
    ('label', 'expected'),
    [
        ('LTX-2 (Diffusers) (w/o prompt-optimized)', ('LTX-2', 'Diffusers; w/o prompt-optimized')),
        ('LTX-Video (5s 768×512)', ('LTX-Video', '5s 768×512')),
        ('Kling (2024-07 high-performance mode)', ('Kling (2024-07 high-performance mode)', None)),
        ('CausVid(2025-01-02 5s)', ('CausVid(2025-01-02 5s)', None)),
        ('Vchitect-2.0 (VEnhancer)', ('Vchitect-2.0 (VEnhancer)', None)),
    ],
)  # fmt: skip
def test_split_label(label: str, expected: tuple[str, str | None]) -> None:
    assert adapter.split_label(label) == expected


def test_only_the_benchmark_authors_models_are_first_party(
    tmp_path: Path,
) -> None:
    relationships = {
        name: log.source_metadata.evaluator_relationship.value
        for name, log in _logs(_table(), tmp_path).items()
    }

    assert relationships.pop('Vchitect-2.0-2B') == 'first_party'
    assert set(relationships.values()) == {'third_party'}


def test_only_metrics_with_a_fixed_range_declare_bounds(tmp_path: Path) -> None:
    log = _logs(_table(), tmp_path)['Kling 1.6']
    bounds = {
        r.metric_config.metric_id: (
            r.metric_config.min_score,
            r.metric_config.max_score,
        )
        for r in log.evaluation_results
    }

    assert bounds['vbench.color'] == (0.0, 100.0)
    assert bounds['vbench.temporal_style'] == (-100.0, 100.0)
    unbounded = {
        name for name, value in bounds.items() if value == (None, None)
    }
    assert unbounded == {
        'vbench.total_score',
        'vbench.quality_score',
        'vbench.semantic_score',
        'vbench.aesthetic_quality',
        'vbench.imaging_quality',
    }


def test_evaluation_id_ignores_time_and_registry(tmp_path: Path) -> None:
    def ids(**kwargs) -> list[str]:
        result = adapter.convert_table(_table(), tmp_path, **kwargs)
        return [r.eval_log.evaluation_id for r in result.records]

    assert ids(retrieved_timestamp='1.0') == ids(
        retrieved_timestamp='2.0', registry=Registry(enabled=False)
    )


@pytest.mark.parametrize(
    ('column', 'value', 'reason'),
    [
        ('color', 'nan', 'color is not a percentage'),
        ('color', 'nan%', 'color'),
        ('Date', '7/24/24', 'does not match format'),
        (adapter.MODEL_COLUMN, '', adapter.MODEL_COLUMN),
        (adapter.MODEL_COLUMN, 'No link', 'no link names a developer'),
    ],
)
def test_unusable_row_is_reported_and_the_rest_is_kept(
    tmp_path: Path, column: str, value: str, reason: str
) -> None:
    table = _table()
    row = table['data'][1]
    row[table['headers'].index('Accessibility')] = None
    row[table['headers'].index(column)] = value

    result = adapter.convert_table(table, tmp_path)

    assert len(result.records) == len(table['data']) - 1
    assert len(result.failures) == 1
    assert reason in result.failures[0].reason


def test_repeated_row_is_reported(tmp_path: Path) -> None:
    table = _table()
    table['data'].append(copy.deepcopy(table['data'][0]))

    result = adapter.convert_table(table, tmp_path)

    assert [f.reason.split(' for ')[0] for f in result.failures] == [
        'duplicate row'
    ]


def test_missing_column_stops_the_run() -> None:
    table = _table()
    table['headers'][table['headers'].index('scene')] = 'scenery'

    with pytest.raises(ValueError, match="missing columns: \\['scene'\\]"):
        adapter.table_rows(table)


def _config(table: dict) -> dict:
    """A Gradio config where another tab holds a table with the same columns."""

    def frame(node_id: int, value: dict | None) -> dict:
        return {'id': node_id, 'type': 'dataframe', 'props': {'value': value}}

    def tab(node_id: int, label: str) -> dict:
        return {'id': node_id, 'type': 'tabitem', 'props': {'label': label}}

    long_table = {'headers': table['headers'], 'data': []}
    return {
        'components': [
            tab(3, '📊 VBench 1.0'),
            frame(4, table),
            tab(5, '📊 VBench-Long'),
            frame(6, long_table),
        ],
        'layout': {
            'id': 0,
            'children': [
                {'id': 3, 'children': [{'id': 9, 'children': [{'id': 4}]}]},
                {'id': 5, 'children': [{'id': 6}]},
            ],
        },
    }


def test_extract_table_reads_the_right_tab() -> None:
    table = _table()

    assert adapter.extract_table(_config(table)) == table


def test_extract_table_rejects_a_changed_page() -> None:
    config = _config(_table())
    config['components'][0]['props']['label'] = 'VBench'

    with pytest.raises(ValueError, match="one 'VBench 1.0' tab"):
        adapter.extract_table(config)


def test_source_version_follows_content_not_row_order() -> None:
    table = _table()
    reordered = {'headers': table['headers'], 'data': table['data'][::-1]}
    changed = copy.deepcopy(table)
    changed['data'][0][6] = '89.75%'

    assert adapter.source_version(table) == adapter.source_version(reordered)
    assert adapter.source_version(table) != adapter.source_version(changed)

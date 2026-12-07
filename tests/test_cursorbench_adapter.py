"""Offline fixture tests for the CursorBench adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.cursorbench import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

SAMPLE_CHUNK_JS = (
    'function x(){}let s=[{key:"gemini",name:"Gemini",children:['
    '{key:"gemini-4-neon",version:"4 Neon",label:"Gemini 4 Neon",role:"primary",'
    'runs:[{effort:"xhigh",score:65.4,avgCost:10.67,outputTokens:136273,avgSteps:72.5},'
    '{effort:"high",isDefaultEffort:!0,score:63.7,avgCost:.98,outputTokens:88596,avgSteps:55.9}]}]},'
    '{key:"sonnet",name:"Sonnet",children:[{key:"sonnet55",version:"5.5",label:"Sonnet 5.5",'
    'runs:[{effort:"max",score:54.4,avgCost:8.63,outputTokens:342273,avgSteps:198.6}]}]}];export{s};'
)


def test_extract_version_and_families_from_fixtures() -> None:
    assert adapter.extract_version_from_html('<h1>CursorBench 4.1</h1>') == '4.1'
    families = adapter.extract_families_from_chunk(SAMPLE_CHUNK_JS)
    assert len(families) == 2
    assert families[0]['children'][0]['runs'][1]['isDefaultEffort'] is True
    assert families[0]['children'][0]['runs'][1]['avgCost'] == 0.98


def test_convert_snapshot_validates_with_zero_warnings(tmp_path: Path) -> None:
    snapshot = {
        'page_url': adapter.PAGE_URL,
        'chunk_url': 'https://cursor.com/marketing-static/_next/static/immutable/chunks/test.js',
        'benchmark_version': '4.1',
        'families': adapter.extract_families_from_chunk(SAMPLE_CHUNK_JS),
    }
    output_dir = tmp_path / 'data' / 'cursorbench'
    result = adapter.convert_snapshot(
        snapshot,
        output_dir,
        '1760000000.0',
        resolve=False,
    )
    assert result.total_records == 3
    assert len(result.failures) == 0
    assert len(result.records) == 3

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 3
    eval_ids = set()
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
        eval_ids.add(payload['evaluation_id'])
        assert payload['evaluation_results'][0]['evaluation_name'] == 'cursorbench-4.1'
        assert payload['evaluation_results'][0]['metric_config']['metric_id'] == 'cursorbench.score'
        assert payload['model_info']['additional_details']['deployment_type'] == 'externally_managed'
        assert payload['model_info']['additional_details']['model_availability'] == 'closed_weights'

    assert len(eval_ids) == 3


def test_fingerprint_ignores_chunk_url_and_open_family_stays_unknown(
    tmp_path: Path,
) -> None:
    from every_eval_ever.validator.check_duplicate_entries import (
        normalized_hash,
    )

    snap1 = {
        'page_url': adapter.PAGE_URL,
        'chunk_url': 'https://cursor.com/chunk-aaa.js',
        'benchmark_version': '4.1',
        'families': adapter.extract_families_from_chunk(SAMPLE_CHUNK_JS),
    }
    snap2 = {
        **snap1,
        'chunk_url': 'https://cursor.com/chunk-bbb.js',
    }
    assert adapter.source_version(snap1) == adapter.source_version(snap2)
    r1 = adapter.convert_snapshot(
        snap1, tmp_path / 'r1' / 'data' / 'cursorbench', '1760000001.0', resolve=False
    )
    r2 = adapter.convert_snapshot(
        snap2, tmp_path / 'r2' / 'data' / 'cursorbench', '1760000999.0', resolve=False
    )
    h1 = {
        normalized_hash(rec.eval_log.model_dump(mode='json', exclude_none=True))
        for rec in r1.records
    }
    h2 = {
        normalized_hash(rec.eval_log.model_dump(mode='json', exclude_none=True))
        for rec in r2.records
    }
    assert h1 == h2

    # Open/mixed families like deepseek must not be hardcoded as closed_weights.
    snap_ds = {
        'page_url': adapter.PAGE_URL,
        'benchmark_version': '4.1',
        'families': [
            {
                'key': 'deepseek',
                'name': 'DeepSeek',
                'children': [
                    {
                        'key': 'deepseek-v4',
                        'label': 'DeepSeek V4',
                        'runs': [{'effort': 'high', 'score': 50.0}],
                    }
                ],
            }
        ],
    }
    rds = adapter.convert_snapshot(
        snap_ds, tmp_path / 'ds' / 'data' / 'cursorbench', '1760000001.0', resolve=False
    )
    assert (
        rds.records[0].eval_log.model_info.additional_details['model_availability']
        == 'unknown'
    )


def test_convert_snapshot_records_invalid_score_as_failure(tmp_path: Path) -> None:
    snapshot = {
        'page_url': adapter.PAGE_URL,
        'chunk_url': 'https://cursor.com/chunk.js',
        'benchmark_version': '4.1',
        'families': [
            {
                'key': 'gemini',
                'name': 'Gemini',
                'children': [
                    {
                        'key': 'gemini-4-neon',
                        'label': 'Gemini 4 Neon',
                        'runs': [{'effort': 'high', 'score': 150.0}],
                    }
                ],
            }
        ],
    }
    result = adapter.convert_snapshot(
        snapshot,
        tmp_path / 'data' / 'cursorbench',
        '1760000000.0',
        resolve=False,
    )
    assert len(result.failures) == 1
    assert 'outside [0, 100]' in result.failures[0].reason

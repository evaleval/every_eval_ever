"""Offline fixture tests for the SimpleBench adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.simplebench import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

SAMPLE_JS = """
const leaderboardData = [
  { rank: "-", model: "Highest Human Score*", score: "95.4%", organization: "", dateAdded: null },
  { rank: "1st", model: "Claude Fable 5.2", score: "94.9%", organization: "Anthropic", dateAdded: "2026-11-10" },
  { rank: "2nd", model: "GPT-5.6 Luna (xhigh)", score: "72.4%", organization: "OpenAI", dateAdded: "2026-07-09" },
  { rank: "58th", model: "Ox Alpha", score: "55.1%", organization: "Unknown", dateAdded: "2026-08-22" },
];
const openEndedData = [
  { rank: "1st", model: "Claude Fable 5.2", score: "64.8%", organization: "Anthropic", dateAdded: "2026-11-10" },
];
const modelMeta = {
  "GPT-5.6 Luna (xhigh)": { input: 0.2, output: 1.2, released: "2026-07-09", est: false, tout: 585, cpr: 0.16 },
};
"""


def test_convert_leaderboard_excludes_humans_and_validates_cleanly(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / 'data' / 'simplebench'
    result = adapter.convert_leaderboard(
        SAMPLE_JS,
        output_dir,
        '1760000000.0',
        resolve=False,
    )
    assert result.total_records == 5
    assert len(result.exclusions) == 1
    assert len(result.failures) == 0
    assert len(result.records) == 4

    paths = save_evaluation_logs(result.records)
    assert len(paths) == 4
    by_key = {}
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
        ev_name = payload['evaluation_results'][0]['evaluation_name']
        by_key[(ev_name, payload['model_info']['name'])] = payload

    assert ('simplebench', 'Claude Fable 5.2') in by_key
    assert ('simplebench.open_ended', 'Claude Fable 5.2') in by_key
    luna = by_key[('simplebench', 'GPT-5.6 Luna (xhigh)')]
    assert luna['evaluation_results'][0]['score_details']['details']['cost_per_run_usd'] == '0.16'
    assert 'rank' not in luna['evaluation_results'][0]['score_details']['details']
    assert luna['model_info']['additional_details']['deployment_type'] == 'externally_managed'
    assert luna['evaluation_results'][0]['generation_config']['additional_details']['source_variant'] == 'xhigh'
    assert by_key[('simplebench', 'Ox Alpha')]['model_info']['developer'] == 'unattributed'


def test_source_version_and_fingerprint_ignore_rank(tmp_path: Path) -> None:
    from every_eval_ever.validator.check_duplicate_entries import (
        normalized_hash,
    )

    reranked = SAMPLE_JS.replace('"1st"', '"9th"').replace('"2nd"', '"10th"')
    assert adapter.source_version(SAMPLE_JS) == adapter.source_version(reranked)
    r1 = adapter.convert_leaderboard(
        SAMPLE_JS, tmp_path / 'r1' / 'data' / 'simplebench', '1760000001.0', resolve=False
    )
    r2 = adapter.convert_leaderboard(
        reranked, tmp_path / 'r2' / 'data' / 'simplebench', '1760000999.0', resolve=False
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


def test_convert_leaderboard_reports_invalid_score_as_failure(
    tmp_path: Path,
) -> None:
    bad_js = SAMPLE_JS.replace('94.9%', '140.0%')
    result = adapter.convert_leaderboard(
        bad_js,
        tmp_path / 'data' / 'simplebench',
        '1760000000.0',
        resolve=False,
    )
    assert len(result.failures) == 1
    assert 'outside [0, 100]' in result.failures[0].reason

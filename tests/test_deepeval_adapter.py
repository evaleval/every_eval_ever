"""Unit tests for the DeepEval converter.

The committed fixture is a real export: deepeval 4.3.4's
`deepeval test run` over a six-case suite using only deterministic
metrics (ExactMatch, PatternMatch, and ToolCorrectness in exact-match
mode), written to a results folder as test_run_20261122_001137.json.
The smaller payloads built inline below are synthetic examples of the
format, used to reach branches a single real export does not contain
(errored metrics, conversational cases, missing optional fields).
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from every_eval_ever.converters.common.metrics import infer_item_score_type
from every_eval_ever.converters.deepeval.adapter import DeepEvalAdapter
from every_eval_ever.converters.deepeval.instance_level_adapter import (
    DeepEvalInstanceLevelAdapter,
)
from every_eval_ever.converters.deepeval.utils import (
    is_number,
    metric_key,
    parse_run_timestamp,
)
from every_eval_ever.eval_types import EvaluatorRelationship, ItemScoreType
from every_eval_ever.helpers.io import SourceRecordsError

DATA_DIR = Path('tests/data/deepeval')
RUN_FILE = DATA_DIR / 'test_run_20261122_001137.json'
MODEL_ID = 'example/support-agent-7b'


def _make_metadata_args(**overrides):
    args = {
        'source_organization_name': 'TestOrg',
        'evaluator_relationship': EvaluatorRelationship.first_party,
        'model_id': MODEL_ID,
    }
    args.update(overrides)
    return args


def _convert_fixture():
    adapter = DeepEvalAdapter()
    logs = adapter.transform_from_file(RUN_FILE, _make_metadata_args())
    assert len(logs) == 1
    return adapter, logs[0]


# ── Utility tests ──────────────────────────────────────────────────────


def test_metric_key_normalizes_display_names():
    assert metric_key('Exact Match') == 'exact_match'
    assert metric_key('Tool Correctness') == 'tool_correctness'
    assert metric_key('GEval') == 'geval'
    assert metric_key('  Answer Relevancy ') == 'answer_relevancy'


def test_parse_run_timestamp():
    # The file name carries the run's local time with no timezone; the
    # converter reads it as UTC so the same export keys identically on
    # any machine.
    expected = int(
        datetime(2026, 11, 22, 0, 11, 37, tzinfo=timezone.utc).timestamp()
    )
    assert parse_run_timestamp('test_run_20261122_001137.json') == expected
    assert parse_run_timestamp('.latest_run_full.json') is None
    assert parse_run_timestamp('test_run_20261340_001137.json') is None


# ── Aggregate conversion of the real export ────────────────────────────


def test_fixture_maps_run_level_fields():
    _, log = _convert_fixture()
    # The export's file name carries the run time (2026-11-22 00:11:37,
    # read as UTC); the record keys on it rather than on the conversion
    # time, so the same export converts to the same record anywhere.
    run_key = str(
        int(datetime(2026, 11, 22, 0, 11, 37, tzinfo=timezone.utc).timestamp())
    )
    assert log.evaluation_id == (
        f'test_support_agent_eval/{MODEL_ID}/{run_key}'
    )
    assert log.evaluation_timestamp == run_key
    assert log.model_info.id == MODEL_ID
    assert log.model_info.name == MODEL_ID
    assert log.model_info.developer == 'example'
    assert log.eval_library.name == 'deepeval'
    assert log.source_metadata.source_name == 'deepeval'
    # Every fixture metric has known bounds, so no unknown-bounds count
    # is reported (the key is present only when the count is positive);
    # the run's own case-level outcome counts are carried.
    assert log.source_metadata.additional_details == {
        'deepeval_test_passed': '3',
        'deepeval_test_failed': '3',
    }


def test_fixture_maps_one_result_per_metric():
    _, log = _convert_fixture()
    results = {r.evaluation_result_id: r for r in log.evaluation_results}
    assert set(results) == {
        'exact_match',
        'tool_correctness',
        'pattern_match',
    }

    exact = results['exact_match']
    assert exact.evaluation_name == 'test_support_agent_eval'
    assert exact.metric_config.metric_name == 'exact_match'
    # The registry carries exact match, so the id joins across sources.
    assert exact.metric_config.metric_id == 'exact-match'
    assert exact.metric_config.min_score == 0.0
    assert exact.metric_config.max_score == 1.0
    assert exact.metric_config.metric_parameters == {'threshold': 0.5}
    assert (
        exact.metric_config.additional_details['deepeval_metric_name']
        == 'Exact Match'
    )
    assert exact.score_details.score == pytest.approx(2 / 3)
    assert exact.score_details.additional_details == {
        'passes': '2',
        'fails': '1',
        'errors': '0',
    }
    uncertainty = exact.score_details.uncertainty
    assert uncertainty.num_samples == 3
    assert uncertainty.standard_deviation == pytest.approx(0.5773502691896257)
    assert uncertainty.standard_error.value == pytest.approx(1 / 3)
    assert uncertainty.standard_error.method == 'analytic'
    assert exact.source_data.dataset_name == 'test_support_agent_eval'
    assert exact.source_data.additional_details == {
        'test_file': 'test_support_agent_eval.py'
    }

    tool = results['tool_correctness']
    assert tool.metric_config.metric_id == 'deepeval.tool_correctness'
    assert tool.score_details.score == pytest.approx(0.5)
    # The run file names the judge model but carries no judge prompt, so
    # the judge is named in additional_details without an llm_scoring entry.
    assert 'llm_scoring' not in tool.metric_config.additional_details
    assert (
        tool.metric_config.additional_details['evaluation_model'] == 'fake-llm'
    )

    pattern = results['pattern_match']
    assert pattern.metric_config.metric_id == 'deepeval.pattern_match'
    assert pattern.metric_config.metric_parameters == {'threshold': 1.0}


def test_fixture_instance_rows_join_to_results():
    adapter, log = _convert_fixture()
    raw = adapter.raw_by_evaluation_id[log.evaluation_id]
    rows = DeepEvalInstanceLevelAdapter().transform_samples(
        raw,
        evaluation_id=log.evaluation_id,
        model_id=MODEL_ID,
        evaluation_name='test_support_agent_eval',
    )
    # Six test cases, one scored by two metrics.
    assert len(rows) == 7
    by_pair = {(row.sample_id, row.evaluation_result_id): row for row in rows}
    assert by_pair[('0', 'exact_match')].evaluation.score == 1.0
    assert by_pair[('1', 'exact_match')].evaluation.score == 0.0
    assert by_pair[('4', 'pattern_match')].evaluation.score == 1.0
    assert by_pair[('4', 'exact_match')].evaluation.score == 1.0

    row = by_pair[('2', 'tool_correctness')]
    assert row.input.raw == 'Where is my order 12345?'
    assert row.output.raw == ['Your order 12345 is in transit.']
    assert row.metadata['evaluation_model'] == 'fake-llm'
    assert row.metadata['threshold'] == '0.5'
    assert row.metadata['test_case_name'] == 'test_tool_correctness_lookup'
    assert row.sample_hash
    assert row.token_usage is None
    assert row.performance is None


# ── Synthetic payloads: branches the real export does not reach ────────


def _run_payload(**overrides):
    payload = {
        'testFile': 'test_synthetic.py',
        'testCases': [
            {
                'name': 'case_a',
                'input': 'q',
                'actualOutput': 'a',
                'expectedOutput': 'a',
                'success': True,
                'metricsData': [
                    {
                        'name': 'Exact Match',
                        'threshold': 0.5,
                        'success': True,
                        'score': 1.0,
                    }
                ],
                'order': 0,
            }
        ],
        'conversationalTestCases': [],
        'metricsScores': [
            {
                'metric': 'Exact Match',
                'scores': [1.0],
                'passes': 1,
                'fails': 0,
                'errors': 0,
            }
        ],
        'testPassed': 1,
        'testFailed': 0,
    }
    payload.update(overrides)
    return payload


def _convert_payload(payload, tmp_path, name='test_run_20260101_120000.json'):
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding='utf-8')
    adapter = DeepEvalAdapter()
    return adapter, adapter.transform_from_file(path, _make_metadata_args())[0]


def test_model_name_defaults_to_id_and_can_be_overridden(tmp_path):
    _, log = _convert_payload(_run_payload(), tmp_path)
    assert log.model_info.name == MODEL_ID
    assert log.model_info.id == MODEL_ID

    path = tmp_path / 'test_run_20260102_120000.json'
    path.write_text(json.dumps(_run_payload()), encoding='utf-8')
    adapter = DeepEvalAdapter()
    log = adapter.transform_from_file(
        path, _make_metadata_args(model_name='Support Agent 7B (display)')
    )[0]
    assert log.model_info.name == 'Support Agent 7B (display)'
    assert log.model_info.id == MODEL_ID
    assert log.model_info.developer == 'example'


def test_a_run_naming_no_evaluation_fails_instead_of_naming_the_harness(
    tmp_path,
):
    payload = _run_payload()
    payload.pop('testFile')
    with pytest.raises(ValueError, match='datasetAlias'):
        _convert_payload(payload, tmp_path)


def test_dataset_alias_wins_over_test_file_stem(tmp_path):
    payload = _run_payload(
        datasetAlias='support-dataset',
        datasetId='ds-123',
        datasetVersion='3',
    )
    _, log = _convert_payload(payload, tmp_path)
    result = log.evaluation_results[0]
    assert result.evaluation_name == 'support-dataset'
    assert result.source_data.dataset_name == 'support-dataset'
    assert result.source_data.additional_details['dataset_id'] == 'ds-123'
    assert result.source_data.additional_details['dataset_version'] == '3'
    assert log.evaluation_id.startswith(f'support-dataset/{MODEL_ID}/')


def test_wrapped_latest_test_run_payload_is_unwrapped(tmp_path):
    _, log = _convert_payload(
        {'testRunData': _run_payload()}, tmp_path, name='snapshot.json'
    )
    assert log.evaluation_results[0].metric_config.metric_name == (
        'exact_match'
    )
    # No run timestamp in the file name: the record keys on its stem.
    assert log.evaluation_id.endswith('/snapshot')
    assert log.evaluation_timestamp is None


def test_missing_model_id_is_an_error(tmp_path):
    path = tmp_path / 'test_run_20260101_120000.json'
    path.write_text(json.dumps(_run_payload()), encoding='utf-8')
    args = _make_metadata_args()
    del args['model_id']
    with pytest.raises(ValueError, match='model_id is required'):
        DeepEvalAdapter().transform_from_file(path, args)


def test_errored_metric_is_counted_not_published(tmp_path):
    payload = _run_payload()
    payload['metricsScores'].append(
        {
            'metric': 'Answer Relevancy',
            'scores': [],
            'passes': 0,
            'fails': 0,
            'errors': 1,
        }
    )
    _, log = _convert_payload(payload, tmp_path)
    assert len(log.evaluation_results) == 1
    assert log.source_metadata.additional_details == {
        'metrics_without_scores': '1',
        'deepeval_test_passed': '1',
        'deepeval_test_failed': '0',
    }


def test_run_with_no_scored_metric_is_an_error(tmp_path):
    payload = _run_payload(
        metricsScores=[
            {
                'metric': 'Answer Relevancy',
                'scores': [],
                'passes': 0,
                'fails': 0,
                'errors': 2,
            }
        ]
    )
    with pytest.raises(ValueError, match='no metric with a score'):
        _convert_payload(payload, tmp_path)


def test_unknown_metric_keeps_unknown_bounds(tmp_path):
    payload = _run_payload()
    payload['metricsScores'] = [
        {
            'metric': 'My Custom Score',
            'scores': [3.5],
            'passes': 1,
            'fails': 0,
            'errors': 0,
        }
    ]
    payload['testCases'][0]['metricsData'] = [
        {
            'name': 'My Custom Score',
            'threshold': 0.5,
            'success': True,
            'score': 3.5,
        }
    ]
    _, log = _convert_payload(payload, tmp_path)
    result = log.evaluation_results[0]
    assert result.metric_config.metric_name == 'my_custom_score'
    assert result.metric_config.metric_id == 'deepeval.my_custom_score'
    assert result.metric_config.min_score is None
    assert result.metric_config.max_score is None
    assert result.score_details.score == pytest.approx(3.5)
    # A single score has no sample standard deviation or standard error.
    uncertainty = result.score_details.uncertainty
    assert uncertainty.num_samples == 1
    assert uncertainty.standard_deviation is None
    assert uncertainty.standard_error is None
    assert log.source_metadata.additional_details == {
        'metrics_with_unknown_bounds': '1',
        'deepeval_test_passed': '1',
        'deepeval_test_failed': '0',
    }


def test_multiple_judge_models_are_listed(tmp_path):
    payload = _run_payload()
    payload['testCases'][0]['metricsData'][0]['evaluationModel'] = 'gpt-4o'
    second = dict(payload['testCases'][0])
    second['name'] = 'case_b'
    second['order'] = 1
    second['metricsData'] = [
        {
            'name': 'Exact Match',
            'threshold': 0.5,
            'success': True,
            'score': 1.0,
            'evaluationModel': 'claude-3-5-sonnet',
        }
    ]
    payload['testCases'].append(second)
    payload['metricsScores'][0]['scores'] = [1.0, 1.0]
    payload['metricsScores'][0]['passes'] = 2
    _, log = _convert_payload(payload, tmp_path)
    details = log.evaluation_results[0].metric_config.additional_details
    # No single judge to name: the distinct judges are listed instead.
    assert 'evaluation_model' not in details
    assert json.loads(details['evaluation_models']) == [
        'claude-3-5-sonnet',
        'gpt-4o',
    ]


def test_mixed_thresholds_are_not_summarized(tmp_path):
    payload = _run_payload()
    payload['testCases'].append(
        {
            'name': 'case_b',
            'input': 'q2',
            'actualOutput': 'b',
            'expectedOutput': 'b',
            'success': True,
            'metricsData': [
                {
                    'name': 'Exact Match',
                    'threshold': 0.9,
                    'success': True,
                    'score': 1.0,
                }
            ],
            'order': 1,
        }
    )
    payload['metricsScores'][0]['scores'] = [1.0, 1.0]
    payload['metricsScores'][0]['passes'] = 2
    _, log = _convert_payload(payload, tmp_path)
    assert log.evaluation_results[0].metric_config.metric_parameters is None


def test_conversational_cases_are_counted_not_expanded(tmp_path):
    payload = _run_payload()
    payload['conversationalTestCases'] = [
        {
            'name': 'convo',
            'turns': [
                {
                    'role': 'user',
                    'content': 'hi',
                    'metricsData': [
                        {
                            'name': 'Exact Match',
                            'threshold': 0.5,
                            'success': True,
                            'score': 1.0,
                        }
                    ],
                }
            ],
        }
    ]
    adapter, log = _convert_payload(payload, tmp_path)
    assert log.source_metadata.additional_details == {
        'conversational_test_cases': '1',
        'deepeval_test_passed': '1',
        'deepeval_test_failed': '0',
    }
    raw = adapter.raw_by_evaluation_id[log.evaluation_id]
    rows = DeepEvalInstanceLevelAdapter().transform_samples(
        raw, log.evaluation_id, MODEL_ID, 'test_synthetic'
    )
    assert len(rows) == 1  # only the single-turn case produces a row


def test_errored_case_metric_produces_no_row(tmp_path):
    payload = _run_payload()
    payload['testCases'][0]['metricsData'].append(
        {
            'name': 'Answer Relevancy',
            'threshold': 0.5,
            'success': False,
            'score': None,
            'error': 'judge unavailable',
        }
    )
    rows = DeepEvalInstanceLevelAdapter().transform_samples(
        payload, 'eval-id', MODEL_ID, 'test_synthetic'
    )
    assert [row.evaluation_result_id for row in rows] == ['exact_match']


def test_null_order_falls_back_to_case_index():
    payload = _run_payload()
    payload['testCases'][0]['order'] = None
    second = dict(payload['testCases'][0])
    second['name'] = 'case_b'
    second['order'] = None
    payload['testCases'].append(second)
    rows = DeepEvalInstanceLevelAdapter().transform_samples(
        payload, 'eval-id', MODEL_ID, 'test_synthetic'
    )
    # No 'None' sample ids, and the two cases stay distinguishable.
    assert [row.sample_id for row in rows] == ['0', '1']


def test_non_dict_entries_are_skipped():
    payload = _run_payload()
    payload['testCases'][0]['metricsData'].append('not-a-metric')
    payload['testCases'].append('not-a-case')
    rows = DeepEvalInstanceLevelAdapter().transform_samples(
        payload, 'eval-id', MODEL_ID, 'test_synthetic'
    )
    assert [row.evaluation_result_id for row in rows] == ['exact_match']


def test_boolean_values_are_not_numbers():
    """JSON booleans must not pass as ints/floats (bool subclasses int)."""
    payload = _run_payload()
    case = payload['testCases'][0]
    case['order'] = False
    case['inputTokenCount'] = True
    case['outputTokenCount'] = True
    case['completionTime'] = True
    case['metricsData'][0]['threshold'] = True
    rows = DeepEvalInstanceLevelAdapter().transform_samples(
        payload, 'eval-id', MODEL_ID, 'test_synthetic'
    )
    assert rows[0].sample_id == '0'  # index fallback, not 'False'
    assert rows[0].token_usage is None
    assert rows[0].performance is None
    assert 'threshold' not in rows[0].metadata


def test_nonfinite_numbers_and_negative_usage_are_rejected():
    assert is_number(float('nan')) is False
    assert is_number(float('inf')) is False
    assert is_number(float('-inf')) is False

    payload = _run_payload()
    case = payload['testCases'][0]
    case['inputTokenCount'] = -5
    case['outputTokenCount'] = -1
    case['completionTime'] = -0.25
    rows = DeepEvalInstanceLevelAdapter().transform_samples(
        payload, 'eval-id', MODEL_ID, 'test_synthetic'
    )
    assert rows[0].token_usage is None
    assert rows[0].performance is None


def test_case_token_counts_and_latency_reach_rows():
    payload = _run_payload()
    case = payload['testCases'][0]
    case['inputTokenCount'] = 11
    case['outputTokenCount'] = 7
    case['completionTime'] = 0.25
    rows = DeepEvalInstanceLevelAdapter().transform_samples(
        payload, 'eval-id', MODEL_ID, 'test_synthetic'
    )
    assert rows[0].token_usage.input_tokens == 11
    assert rows[0].token_usage.output_tokens == 7
    assert rows[0].token_usage.total_tokens == 18
    assert rows[0].performance.latency_ms == pytest.approx(250.0)


def test_directory_mode_reports_bad_files(tmp_path):
    (tmp_path / 'test_run_20261122_001137.json').write_text(
        RUN_FILE.read_text(encoding='utf-8'), encoding='utf-8'
    )
    (tmp_path / 'test_run_20260101_000000.json').write_text(
        '{"not": "a test run"}', encoding='utf-8'
    )
    adapter = DeepEvalAdapter()
    result = adapter.transform_from_directory_result(
        tmp_path, _make_metadata_args()
    )
    assert len(result.records) == 1
    assert len(result.failures) == 1
    assert 'test_run_20260101_000000.json' in result.failures[0].source_ref
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def test_directory_mode_finds_rolling_snapshot(tmp_path):
    snapshot_dir = tmp_path / '.deepeval'
    snapshot_dir.mkdir()
    (snapshot_dir / '.latest_run_full.json').write_text(
        RUN_FILE.read_text(encoding='utf-8'), encoding='utf-8'
    )
    result = DeepEvalAdapter().transform_from_directory_result(
        tmp_path, _make_metadata_args()
    )
    assert len(result.records) == 1
    assert result.failures == []
    # The snapshot's name carries no run time: the record keys on its stem.
    assert result.records[0].evaluation_id.endswith('/.latest_run_full')


def test_directory_mode_prefers_exports_over_rolling_snapshot(tmp_path):
    (tmp_path / 'test_run_20261122_001137.json').write_text(
        RUN_FILE.read_text(encoding='utf-8'), encoding='utf-8'
    )
    snapshot_dir = tmp_path / '.deepeval'
    snapshot_dir.mkdir()
    (snapshot_dir / '.latest_run_full.json').write_text(
        RUN_FILE.read_text(encoding='utf-8'), encoding='utf-8'
    )
    result = DeepEvalAdapter().transform_from_directory_result(
        tmp_path, _make_metadata_args()
    )
    assert len(result.records) == 1
    assert result.failures == []
    assert not result.records[0].evaluation_id.endswith('/.latest_run_full')


def test_converter_module_entrypoint_converts(tmp_path):
    """The per-converter __main__ runs the same conversion as the CLI."""
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    output_dir = tmp_path / 'data'
    completed = subprocess.run(
        [
            sys.executable,
            '-m',
            'every_eval_ever.converters.deepeval',
            '--log_path',
            str(RUN_FILE),
            '--model_id',
            MODEL_ID,
            '--output_dir',
            str(output_dir),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert len(list(output_dir.rglob('*.json'))) == 1
    assert len(list((tmp_path / 'flat' / 'objects').rglob('*_items.jsonl.zst'))) == 1


def test_cli_directory_mode_publishes_good_and_reports_bad(tmp_path):
    """End-to-end through the real CLI: staging, sidecar, publication.

    The valid export is published; the invalid one produces a failure
    report outside the data tree and a non-zero (raising) exit -- the
    partial conversion is never silent.
    """
    from every_eval_ever import cli

    source_dir = tmp_path / 'exports'
    source_dir.mkdir()
    (source_dir / 'test_run_20261122_001137.json').write_text(
        RUN_FILE.read_text(encoding='utf-8'), encoding='utf-8'
    )
    (source_dir / 'test_run_20260101_000000.json').write_text(
        '{"not": "a test run"}', encoding='utf-8'
    )
    output_dir = tmp_path / 'data'

    with pytest.raises(SourceRecordsError):
        cli.main(
            [
                'convert',
                'deepeval',
                '--log_path',
                str(source_dir),
                '--output_dir',
                str(output_dir),
                '--model_id',
                MODEL_ID,
            ]
        )

    published = sorted(output_dir.rglob('*.json'))
    sidecars = sorted((tmp_path / 'flat' / 'objects').rglob('*_items.jsonl.zst'))
    assert len(published) == 1
    assert len(sidecars) == 1
    record = json.loads(published[0].read_text(encoding='utf-8'))
    # tool_correctness and pattern_match are not known binary item metrics.
    assert (
        record['detailed_evaluation_results']['item_score_type'] == 'continuous'
    )
    reports = list((tmp_path / 'adapter_reports').glob('*deepeval_inputs*'))
    assert len(reports) == 1


# ── Producer-form defects: verdictless metrics and non-finite scores ──


def _instance_rows(payload):
    return DeepEvalInstanceLevelAdapter().transform_samples(
        payload, 'eval-id', MODEL_ID, 'test_synthetic'
    )


def test_score_only_metric_publishes_no_instance_row():
    payload = _run_payload()
    payload['testCases'][0]['metricsData'].append(
        {'name': 'Judge Agreement', 'score': 0.4, 'reason': 'kappa'}
    )
    rows = _instance_rows(payload)
    assert [row.evaluation_result_id for row in rows] == ['exact_match']


def test_score_only_metric_at_score_one_publishes_no_instance_row():
    for score in (1.0, 0.0):
        payload = _run_payload()
        payload['testCases'][0]['metricsData'].append(
            {'name': 'Judge Agreement', 'score': score}
        )
        rows = _instance_rows(payload)
        assert [row.evaluation_result_id for row in rows] == ['exact_match']


def test_threshold_only_metric_publishes_no_instance_row():
    for score in (0.9, 0.4):
        payload = _run_payload()
        payload['testCases'][0]['metricsData'].append(
            {'name': 'Judge Agreement', 'score': score, 'threshold': 0.5}
        )
        rows = _instance_rows(payload)
        assert [row.evaluation_result_id for row in rows] == ['exact_match']


def test_nan_score_excluded_from_aggregate_and_counted(tmp_path):
    payload = _run_payload()
    payload['metricsScores'][0]['scores'] = [0.8, float('nan')]
    _, log = _convert_payload(payload, tmp_path)
    result = log.evaluation_results[0]
    assert result.score_details.score == 0.8
    assert result.score_details.uncertainty.num_samples == 1
    assert (
        result.score_details.additional_details['nonfinite_scores_excluded']
        == '1'
    )
    details = log.source_metadata.additional_details
    assert details['metrics_with_nonfinite_scores'] == '1'
    assert details['nonfinite_scores_excluded'] == '1'
    json.dumps(log.model_dump(mode='json'), allow_nan=False)


def test_all_nan_metric_rejected_with_truthful_reason(tmp_path):
    payload = _run_payload(
        testCases=[],
        metricsScores=[
            {
                'metric': 'GEval',
                'scores': [float('nan')],
                'passes': 0,
                'fails': 0,
                'errors': 0,
            }
        ],
    )
    with pytest.raises(ValueError, match='non-finite'):
        _convert_payload(payload, tmp_path)


def test_all_nan_metric_in_published_run_is_counted(tmp_path):
    payload = _run_payload()
    payload['metricsScores'].append(
        {
            'metric': 'GEval',
            'scores': [float('nan'), float('nan')],
            'passes': 0,
            'fails': 0,
            'errors': 0,
        }
    )
    _, log = _convert_payload(payload, tmp_path)
    assert len(log.evaluation_results) == 1
    details = log.source_metadata.additional_details
    assert details['metrics_with_nonfinite_scores'] == '1'
    assert details['nonfinite_scores_excluded'] == '2'
    assert 'metrics_without_scores' not in details


def test_verdictless_nan_metric_rejected_with_truthful_reason(tmp_path):
    payload = _run_payload(
        testCases=[
            {
                'name': 'case_a',
                'input': 'q',
                'actualOutput': 'a',
                'metricsData': [{'name': 'GEval', 'score': float('nan')}],
                'order': 0,
            }
        ],
        metricsScores=[
            {
                'metric': 'GEval',
                'scores': [],
                'passes': 0,
                'fails': 0,
                'errors': 1,
            }
        ],
    )
    with pytest.raises(ValueError, match='non-finite'):
        _convert_payload(payload, tmp_path)


def test_verdictless_nan_in_published_run_is_counted(tmp_path):
    payload = _run_payload()
    payload['testCases'][0]['metricsData'].append(
        {'name': 'GEval', 'score': float('nan')}
    )
    payload['metricsScores'].append(
        {
            'metric': 'GEval',
            'scores': [],
            'passes': 0,
            'fails': 0,
            'errors': 1,
        }
    )
    _, log = _convert_payload(payload, tmp_path)
    details = log.source_metadata.additional_details
    assert details['metrics_without_scores'] == '1'
    assert details['metrics_with_nonfinite_scores'] == '1'
    assert details['nonfinite_scores_excluded'] == '1'


def test_span_metric_verdictless_nan_is_counted(tmp_path):
    payload = _run_payload()
    payload['testCases'][0]['trace'] = {
        'agentSpans': [
            {
                'name': 'span-a',
                'metricsData': [{'name': 'GEval', 'score': float('nan')}],
            }
        ]
    }
    payload['metricsScores'].append(
        {
            'metric': 'GEval',
            'scores': [],
            'passes': 0,
            'fails': 0,
            'errors': 1,
        }
    )
    _, log = _convert_payload(payload, tmp_path)
    details = log.source_metadata.additional_details
    assert details['metrics_with_nonfinite_scores'] == '1'
    assert details['nonfinite_scores_excluded'] == '1'


def test_span_only_verdictless_nan_rejected_with_truthful_reason(tmp_path):
    payload = _run_payload(
        testCases=[
            {
                'name': 'case_a',
                'input': 'q',
                'actualOutput': 'a',
                'metricsData': [],
                'trace': {
                    'agentSpans': [
                        {
                            'name': 'span-a',
                            'metricsData': [
                                {'name': 'GEval', 'score': float('nan')}
                            ],
                        }
                    ]
                },
                'order': 0,
            }
        ],
        metricsScores=[
            {
                'metric': 'GEval',
                'scores': [],
                'passes': 0,
                'fails': 0,
                'errors': 1,
            }
        ],
    )
    with pytest.raises(ValueError, match='non-finite'):
        _convert_payload(payload, tmp_path)


def test_verdictless_span_entry_does_not_change_published_threshold(tmp_path):
    payload = _run_payload()
    payload['testCases'][0]['trace'] = {
        'agentSpans': [
            {
                'name': 'span-a',
                'metricsData': [
                    {
                        'name': 'Exact Match',
                        'score': float('nan'),
                        'threshold': 0.9,
                        'evaluationModel': 'other-judge',
                    }
                ],
            }
        ]
    }
    _, log = _convert_payload(payload, tmp_path)
    result = log.evaluation_results[0]
    assert result.metric_config.metric_parameters == {'threshold': 0.5}
    config_details = result.metric_config.additional_details or {}
    assert 'evaluation_model' not in config_details
    assert 'evaluation_models' not in config_details


def test_trace_level_metrics_data_is_not_double_counted(tmp_path):
    payload = _run_payload()
    payload['testCases'][0]['metricsData'].append(
        {'name': 'GEval', 'score': float('nan')}
    )
    payload['testCases'][0]['trace'] = {
        'metricsData': [{'name': 'GEval', 'score': float('nan')}]
    }
    payload['metricsScores'].append(
        {
            'metric': 'GEval',
            'scores': [],
            'passes': 0,
            'fails': 0,
            'errors': 1,
        }
    )
    _, log = _convert_payload(payload, tmp_path)
    details = log.source_metadata.additional_details
    assert details['nonfinite_scores_excluded'] == '1'


def test_span_expectations_entry_is_not_counted(tmp_path):
    payload = _run_payload()
    payload['testCases'][0]['trace'] = {
        'agentSpans': [
            {
                'name': 'span-a',
                'metricsData': [
                    {
                        'name': 'Exact Match',
                        'score': float('nan'),
                        'expectationsData': {'expected': 'x'},
                    }
                ],
            }
        ]
    }
    _, log = _convert_payload(payload, tmp_path)
    details = log.source_metadata.additional_details
    assert 'metrics_with_nonfinite_scores' not in details
    assert 'nonfinite_scores_excluded' not in details


def test_nan_instance_score_publishes_no_row():
    payload = _run_payload()
    payload['testCases'][0]['metricsData'].append(
        {'name': 'GEval', 'score': float('nan'), 'success': False}
    )
    rows = _instance_rows(payload)
    assert [row.evaluation_result_id for row in rows] == ['exact_match']


# ── Graded metrics make the samples file continuous ──────────────────


def _item_score_type(rows):
    """What the DeepEval converter declares on the aggregate for these rows."""
    return infer_item_score_type(
        (row.evaluation.score for row in rows),
        (row.evaluation_result_id for row in rows),
    )


def test_graded_metric_pass_is_not_marked_correct():
    payload = _run_payload()
    payload['testCases'][0]['metricsData'].append(
        {
            'name': 'GEval',
            'threshold': 0.5,
            'success': True,
            'score': 0.8,
        }
    )
    rows = _instance_rows(payload)
    by_id = {row.evaluation_result_id: row for row in rows}
    graded = by_id['geval']
    # GEval scores on a graded scale rather than a strict 0 or 1
    # verdict, so a passing case does not make the run binary; the
    # producer pass itself is preserved in the row metadata.
    assert graded.evaluation.score == pytest.approx(0.8)
    assert _item_score_type(rows) is ItemScoreType.continuous
    assert graded.metadata['deepeval_success'] == 'True'


def test_graded_metric_at_full_score_is_not_marked_correct():
    payload = _run_payload()
    payload['testCases'][0]['metricsData'].append(
        {
            'name': 'GEval',
            'threshold': 0.5,
            'success': True,
            'score': 1.0,
        }
    )
    rows = _instance_rows(payload)
    by_id = {row.evaluation_result_id: row for row in rows}
    graded = by_id['geval']
    # A graded metric at the top of its scale is still not a binary
    # verdict: a score of 1.0 alone never makes the run binary.
    assert graded.evaluation.score == 1.0
    assert _item_score_type(rows) is ItemScoreType.continuous
    assert graded.metadata['deepeval_success'] == 'True'


def test_graded_metric_failure_records_the_false_verdict():
    payload = _run_payload()
    payload['testCases'][0]['metricsData'].append(
        {
            'name': 'GEval',
            'threshold': 0.5,
            'success': False,
            'score': 0.3,
        }
    )
    rows = _instance_rows(payload)
    by_id = {row.evaluation_result_id: row for row in rows}
    graded = by_id['geval']
    assert graded.evaluation.score == pytest.approx(0.3)
    assert _item_score_type(rows) is ItemScoreType.continuous
    assert graded.metadata['deepeval_success'] == 'False'

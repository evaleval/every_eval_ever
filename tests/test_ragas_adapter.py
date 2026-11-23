"""Unit tests for the RAGAS converter.

The committed fixture is a real export: ragas 0.4.4's
``EvaluationResult.to_pandas()`` written to CSV over a four-sample
single-turn dataset, with fixed per-sample scores for faithfulness,
context_precision and answer_relevancy (one answer_relevancy cell left
unscored, as a failed metric leaves it). It was generated once, by
running that call in the ragas 0.4.4 environment over the fixed
scores; test_fixture_bytes_match_the_recorded_hash pins the
fixture's sha256, so any later change to its bytes fails the suite
rather than silently changing what the tests exercise. The smaller
payloads written inline below are synthetic examples of the format,
used to reach branches a single real export does not contain (a
metric that scored nothing, a missing model_id, a multi-turn sample).
"""

import hashlib
import math
from pathlib import Path

import pytest

from every_eval_ever.converters.ragas.adapter import RagasAdapter
from every_eval_ever.converters.ragas.utils import parse_score
from every_eval_ever.eval_types import EvaluatorRelationship
from every_eval_ever.helpers.io import SourceRecordsError

DATA_DIR = Path('tests/data/ragas')
RUN_FILE = DATA_DIR / 'ragas_results.csv'
MODEL_ID = 'example/ragas-eval-7b'

# Hand-computed from the fixture's per-sample scores:
#   faithfulness      [1.0, 0.5, 0.0, 1.0]  mean 0.625
#   context_precision [1.0, 0.5, 1.0, 0.0]  mean 0.625
#   answer_relevancy  [0.9, 0.7, --, 0.8]   mean 0.8 over the 3 scored
FAITHFULNESS_SCORES = [1.0, 0.5, 0.0, 1.0]
CONTEXT_PRECISION_SCORES = [1.0, 0.5, 1.0, 0.0]
ANSWER_RELEVANCY_SCORES = [0.9, 0.7, 0.8]


def _make_metadata_args(**overrides):
    args = {
        'source_organization_name': 'TestOrg',
        'evaluator_relationship': EvaluatorRelationship.third_party,
        'model_id': MODEL_ID,
    }
    args.update(overrides)
    return args


def _convert_fixture():
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(RUN_FILE, _make_metadata_args())
    assert len(logs) == 1
    return adapter, logs[0]


def _write_csv(tmp_path: Path, text: str) -> Path:
    path = tmp_path / 'export.csv'
    path.write_text(text, encoding='utf-8')
    return path


# ── Utility tests ──────────────────────────────────────────────────────


def test_parse_score_treats_blanks_and_nan_as_missing():
    assert parse_score('0.5') == 0.5
    assert parse_score('1') == 1.0
    assert parse_score('') is None
    assert parse_score('nan') is None
    assert parse_score('NaN') is None
    assert parse_score(None) is None
    assert parse_score('not-a-score') is None
    assert parse_score('inf') is None
    assert parse_score('-inf') is None


# ── Aggregate conversion of the real export ────────────────────────────


def test_fixture_maps_run_level_fields():
    _, log = _convert_fixture()
    # The export records no run timestamp, so the record keys on a
    # short hash of the export's bytes: re-converting the same export
    # is idempotent under any file name, and a different run exported
    # to the same file name does not collide with this one.
    file_hash = hashlib.sha256(RUN_FILE.read_bytes()).hexdigest()[:16]
    assert log.evaluation_id == f'ragas_results/{MODEL_ID}/{file_hash}'
    assert log.evaluation_timestamp is None
    assert log.model_info.id == MODEL_ID
    assert log.model_info.name == MODEL_ID
    assert log.model_info.developer == 'example'
    assert log.eval_library.name == 'ragas'
    assert log.source_metadata.source_name == 'ragas'
    # answer_relevancy's range is not asserted (RAGAS does not clip the
    # similarity), so exactly one metric reports unknown bounds.
    assert log.source_metadata.additional_details == {
        'metrics_with_unknown_bounds': '1'
    }


def test_fixture_maps_one_result_per_metric():
    _, log = _convert_fixture()
    results = {r.evaluation_result_id: r for r in log.evaluation_results}
    assert set(results) == {
        'faithfulness',
        'context_precision',
        'answer_relevancy',
    }
    for result in log.evaluation_results:
        assert result.evaluation_name == 'ragas_results'
        assert result.source_data.dataset_name == 'ragas_results'


def test_fixture_scores_are_nan_skipping_means():
    _, log = _convert_fixture()
    scores = {
        r.evaluation_result_id: r.score_details.score
        for r in log.evaluation_results
    }
    assert scores['faithfulness'] == pytest.approx(0.625)
    assert scores['context_precision'] == pytest.approx(0.625)
    # The unscored sample is skipped, not counted as zero: (0.9+0.7+0.8)/3.
    assert scores['answer_relevancy'] == pytest.approx(0.8)


def test_fixture_uncertainty_matches_hand_computed_values():
    _, log = _convert_fixture()
    results = {r.evaluation_result_id: r for r in log.evaluation_results}

    faith = results['faithfulness'].score_details.uncertainty
    expected_std = math.sqrt(
        sum((s - 0.625) ** 2 for s in FAITHFULNESS_SCORES) / 3
    )
    assert faith.num_samples == 4
    assert faith.standard_deviation == pytest.approx(expected_std)
    assert faith.standard_error.value == pytest.approx(expected_std / 2)
    assert faith.standard_error.method == 'analytic'

    relevancy = results['answer_relevancy'].score_details.uncertainty
    assert relevancy.num_samples == 3
    assert relevancy.standard_deviation == pytest.approx(0.1)
    assert relevancy.standard_error.value == pytest.approx(0.1 / math.sqrt(3))


def test_fixture_metric_bounds_only_where_ragas_fixes_the_scale():
    _, log = _convert_fixture()
    results = {r.evaluation_result_id: r for r in log.evaluation_results}

    faith = results['faithfulness'].metric_config
    assert faith.min_score == 0.0
    assert faith.max_score == 1.0
    assert faith.metric_unit == 'proportion'
    assert faith.metric_id == 'ragas.faithfulness'
    assert faith.additional_details['metric_id_status'] == 'unregistered'

    relevancy = results['answer_relevancy'].metric_config
    assert relevancy.min_score is None
    assert relevancy.max_score is None
    assert relevancy.additional_details['bounds_status'] == 'unknown'


def test_dataset_name_override_names_the_evaluation():
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(
        RUN_FILE, _make_metadata_args(dataset_name='support_qa_v2')
    )
    file_hash = hashlib.sha256(RUN_FILE.read_bytes()).hexdigest()[:16]
    assert logs[0].evaluation_id == f'support_qa_v2/{MODEL_ID}/{file_hash}'
    assert logs[0].evaluation_results[0].evaluation_name == 'support_qa_v2'


def test_renamed_export_keeps_its_run_segment(tmp_path):
    text = 'user_input,response,faithfulness\nq1,a1,1.0\n'
    first = tmp_path / 'ragas_results.csv'
    second = tmp_path / 'renamed.csv'
    first.write_text(text, encoding='utf-8')
    second.write_text(text, encoding='utf-8')
    adapter = RagasAdapter()
    # With the evaluation named, the identical file yields the
    # identical id under either file name.
    args = _make_metadata_args(dataset_name='run')
    id_first = adapter.transform_from_file(first, args)[0].evaluation_id
    id_second = adapter.transform_from_file(second, args)[0].evaluation_id
    assert id_first == id_second
    # By default the evaluation name comes from the file name, so the
    # name segment differs; the run segment, the part that identifies
    # the run, is the content hash and does not change.
    default_first = adapter.transform_from_file(first, _make_metadata_args())[
        0
    ].evaluation_id
    default_second = adapter.transform_from_file(second, _make_metadata_args())[
        0
    ].evaluation_id
    assert default_first.rsplit('/', 1)[1] == default_second.rsplit('/', 1)[1]
    assert default_first != default_second


def test_supported_versions_claim_only_the_verified_release():
    # The fixture and every test here exercise ragas 0.4.4 exports; the
    # metadata claims that release, not a line it has no evidence for.
    assert RagasAdapter().metadata.supported_library_versions == ['0.4.4']


def test_same_stem_exports_do_not_collide(tmp_path):
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    (tmp_path / 'a' / 'ragas_results.csv').write_text(
        'user_input,response,faithfulness\nq1,a1,1.0\n', encoding='utf-8'
    )
    (tmp_path / 'b' / 'ragas_results.csv').write_text(
        'user_input,response,faithfulness\nq2,a2,0.0\n', encoding='utf-8'
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_directory(tmp_path, _make_metadata_args())
    assert len(logs) == 2
    assert logs[0].evaluation_id != logs[1].evaluation_id
    scores = {log.evaluation_results[0].score_details.score for log in logs}
    assert scores == {0.0, 1.0}


def test_identical_export_twice_in_a_directory_is_reported(tmp_path):
    text = 'user_input,response,faithfulness\nq1,a1,1.0\n'
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    (tmp_path / 'a' / 'ragas_results.csv').write_text(text, encoding='utf-8')
    (tmp_path / 'b' / 'ragas_results.csv').write_text(text, encoding='utf-8')
    adapter = RagasAdapter()
    result = adapter.transform_from_directory_result(
        tmp_path, _make_metadata_args()
    )
    # The same run is one record; the copy is reported, not published
    # a second time under the same evaluation_id.
    assert len(result.records) == 1
    assert len(result.failures) == 1
    assert 'duplicate of' in result.failures[0].reason


def test_model_id_is_required_and_never_inferred():
    adapter = RagasAdapter()
    args = _make_metadata_args()
    del args['model_id']
    with pytest.raises(ValueError, match='model_id is required'):
        adapter.transform_from_file(RUN_FILE, args)


# ── Synthetic exports for branches the fixture does not contain ────────


def test_metric_with_no_scores_is_counted_not_published(tmp_path):
    path = _write_csv(
        tmp_path,
        'user_input,response,faithfulness,context_precision\n'
        'q1,a1,0.5,\n'
        'q2,a2,1.0,\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    results = {r.evaluation_result_id for r in logs[0].evaluation_results}
    assert results == {'faithfulness'}
    assert (
        logs[0].source_metadata.additional_details['metrics_without_scores']
        == '1'
    )


def test_export_with_no_scored_metric_fails(tmp_path):
    path = _write_csv(tmp_path, 'user_input,response,faithfulness\nq1,a1,\n')
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='no metric column with a score'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_empty_export_fails(tmp_path):
    path = _write_csv(tmp_path, 'user_input,response,faithfulness\n')
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='no sample rows'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_legacy_format_export_is_rejected_by_name(tmp_path):
    path = _write_csv(
        tmp_path,
        'question,contexts,answer,ground_truths,faithfulness\n'
        'q1,"[ctx]",a1,gt,0.5\n',
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='pre-0.2 dataset format'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_duplicate_column_header_is_rejected(tmp_path):
    path = _write_csv(
        tmp_path,
        'user_input,response,faithfulness,faithfulness\nq1,a1,0.5,1.0\n',
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='duplicate column'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_row_with_surplus_fields_is_rejected(tmp_path):
    path = _write_csv(
        tmp_path, 'user_input,response,faithfulness\nq1,a1,0.5,extra\n'
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='more fields than the header'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_row_with_missing_fields_is_rejected(tmp_path):
    path = _write_csv(tmp_path, 'user_input,response,faithfulness\nq1,a1\n')
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='fewer fields than the header'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_unrecognized_text_column_is_rejected_by_name(tmp_path):
    path = _write_csv(
        tmp_path,
        'user_input,response,faithfulness,reviewer_note\n'
        'q1,a1,0.5,looks good\n',
    )
    adapter = RagasAdapter()
    with pytest.raises(
        ValueError, match="Column 'reviewer_note' holds a non-numeric"
    ):
        adapter.transform_from_file(path, _make_metadata_args())


def test_malformed_cell_in_a_metric_column_is_rejected(tmp_path):
    # One bad cell must not be quietly dropped: that would change the
    # published mean.
    path = _write_csv(
        tmp_path,
        'user_input,response,faithfulness\nq1,a1,error\nq2,a2,1.0\n',
    )
    adapter = RagasAdapter()
    with pytest.raises(
        ValueError, match="Column 'faithfulness' holds a non-numeric"
    ):
        adapter.transform_from_file(path, _make_metadata_args())


def test_non_finite_score_cell_is_rejected(tmp_path):
    path = _write_csv(tmp_path, 'user_input,response,faithfulness\nq1,a1,inf\n')
    adapter = RagasAdapter()
    with pytest.raises(
        ValueError, match="Column 'faithfulness' holds a non-numeric"
    ):
        adapter.transform_from_file(path, _make_metadata_args())


def test_score_outside_asserted_bounds_is_rejected(tmp_path):
    path = _write_csv(tmp_path, 'user_input,response,faithfulness\nq1,a1,1.5\n')
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='outside its range'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_noise_sensitivity_is_bounded_and_lower_is_better(tmp_path):
    # noise_sensitivity is a mean of a boolean mask in RAGAS' source
    # (statements faithful to a noisy context and incorrect), so it is
    # confined to [0, 1] and higher is worse: the one RAGAS metric here
    # whose direction the record must not state backwards.
    path = _write_csv(
        tmp_path,
        'user_input,response,noise_sensitivity\nq1,a1,0.25\nq2,a2,0.75\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    result = logs[0].evaluation_results[0]
    assert result.score_details.score == pytest.approx(0.5)
    assert result.metric_config.min_score == 0.0
    assert result.metric_config.max_score == 1.0
    assert result.metric_config.lower_is_better is True


def test_multi_turn_export_converts(tmp_path):
    # A MultiTurnSample export carries reference_tool_calls and
    # reference_topics columns; both are dataset fields, not metrics.
    path = _write_csv(
        tmp_path,
        'user_input,reference,reference_tool_calls,reference_topics,'
        'faithfulness\n'
        '"[{""content"": ""hi"", ""role"": ""user""}]",ref,"[]",'
        '"[\'billing\']",1.0\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    results = {r.evaluation_result_id for r in logs[0].evaluation_results}
    assert results == {'faithfulness'}
    assert logs[0].evaluation_results[0].score_details.score == 1.0


def test_mode_qualified_noise_sensitivity_keeps_bounds_and_polarity(tmp_path):
    path = _write_csv(
        tmp_path,
        'user_input,response,noise_sensitivity_relevant\n'
        'q1,a1,0.25\nq2,a2,0.75\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    result = logs[0].evaluation_results[0]
    # The decorated name is published; the undecorated name keys the
    # bounds and polarity.
    assert result.evaluation_result_id == 'noise_sensitivity_relevant'
    assert result.metric_config.metric_id == (
        'ragas.noise_sensitivity_relevant'
    )
    assert result.metric_config.min_score == 0.0
    assert result.metric_config.max_score == 1.0
    assert result.metric_config.lower_is_better is True


def test_rubric_column_is_a_dataset_field(tmp_path):
    # The RAGAS schema documents the single-turn rubric field; an
    # export carrying it converts rather than failing on the column.
    path = _write_csv(
        tmp_path,
        'user_input,response,rubric,faithfulness\n'
        "q1,a1,\"{'accuracy': 'x'}\",1.0\n",
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    results = {r.evaluation_result_id for r in logs[0].evaluation_results}
    assert results == {'faithfulness'}


def test_pandas_index_column_is_dropped_not_published(tmp_path):
    # An export written without index=False carries the row numbers
    # in an unnamed leading column; their mean is not a metric.
    path = _write_csv(
        tmp_path,
        ',user_input,response,faithfulness\n'
        '0,q1,a1,1.0\n'
        '1,q2,a2,0.0\n'
        '2,q3,a3,0.5\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    results = {r.evaluation_result_id for r in logs[0].evaluation_results}
    assert results == {'faithfulness'}
    assert logs[0].evaluation_results[0].score_details.score == 0.5


def test_unnamed_column_that_is_not_an_index_is_rejected(tmp_path):
    path = _write_csv(
        tmp_path,
        ',user_input,response,faithfulness\nx,q1,a1,1.0\n',
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='not a pandas index'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_non_row_sequence_index_values_are_rejected(tmp_path):
    # A filtered frame keeps its original index labels when written
    # without index=False; those values are not the row sequence, so
    # the export is rejected by name rather than misread.
    path = _write_csv(
        tmp_path,
        ',user_input,response,faithfulness\n'
        '0,q1,a1,1.0\n2,q2,a2,0.0\n5,q3,a3,0.5\n',
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='not a pandas index'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_unnamed_index_header_form_is_dropped(tmp_path):
    # The same artifact with the header pandas gives the column when
    # the file is read back: 'Unnamed: 0'.
    path = _write_csv(
        tmp_path,
        'Unnamed: 0,user_input,response,faithfulness\n'
        '0,q1,a1,1.0\n1,q2,a2,0.0\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    results = {r.evaluation_result_id for r in logs[0].evaluation_results}
    assert results == {'faithfulness'}


def test_trailing_unnamed_column_is_rejected(tmp_path):
    # Only the leading column can be the index artifact; an unnamed
    # column anywhere else is rejected by name, never silently dropped.
    path = _write_csv(
        tmp_path,
        'user_input,response,faithfulness,\n'
        'q1,a1,1.0,0\nq2,a2,0.0,1\n',
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='not a pandas index'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_renamed_duplicate_in_one_directory_is_reported(tmp_path):
    text = 'user_input,response,faithfulness\nq1,a1,1.0\n'
    (tmp_path / 'ragas_results.csv').write_text(text, encoding='utf-8')
    (tmp_path / 'copy.csv').write_text(text, encoding='utf-8')
    adapter = RagasAdapter()
    result = adapter.transform_from_directory_result(
        tmp_path, _make_metadata_args()
    )
    # The copy's file name differs, so its evaluation_id does too; the
    # run is still one record, and the copy is reported, not published.
    assert len(result.records) == 1
    assert len(result.failures) == 1
    assert 'duplicate of' in result.failures[0].reason


def test_remaining_bounded_metrics_carry_bounds(tmp_path):
    for metric in ('context_recall', 'factual_correctness'):
        path = _write_csv(
            tmp_path,
            f'user_input,response,{metric}\nq1,a1,0.5\n',
        )
        adapter = RagasAdapter()
        logs = adapter.transform_from_file(path, _make_metadata_args())
        result = logs[0].evaluation_results[0]
        assert result.metric_config.min_score == 0.0
        assert result.metric_config.max_score == 1.0


def test_factual_correctness_out_of_range_is_rejected(tmp_path):
    path = _write_csv(
        tmp_path,
        'user_input,response,factual_correctness\nq1,a1,1.5\n',
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='outside its range'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_answer_similarity_has_unknown_bounds(tmp_path):
    # An embedding similarity is not confined to [0, 1] in ragas'
    # source, so no bounds are asserted and a score above 1 converts.
    path = _write_csv(
        tmp_path,
        'user_input,response,answer_similarity\nq1,a1,1.5\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    result = logs[0].evaluation_results[0]
    assert result.metric_config.min_score is None
    assert result.metric_config.max_score is None
    assert result.score_details.score == 1.5


def test_noise_sensitivity_irrelevant_keeps_bounds_and_polarity(tmp_path):
    path = _write_csv(
        tmp_path,
        'user_input,response,noise_sensitivity_irrelevant\n'
        'q1,a1,0.25\nq2,a2,0.75\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    result = logs[0].evaluation_results[0]
    assert result.evaluation_result_id == 'noise_sensitivity_irrelevant'
    assert result.metric_config.min_score == 0.0
    assert result.metric_config.max_score == 1.0
    assert result.metric_config.lower_is_better is True


def test_none_cell_is_rejected_not_treated_as_unscored(tmp_path):
    # RAGAS writes an unscored sample as an empty cell or nan; the
    # literal text None is a non-numeric cell and is rejected by name.
    path = _write_csv(
        tmp_path,
        'user_input,response,faithfulness\nq1,a1,None\n',
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='non-numeric score cell'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_bom_prefixed_export_converts(tmp_path):
    path = tmp_path / 'export.csv'
    path.write_bytes(
        b'\xef\xbb\xbfuser_input,response,faithfulness\nq1,a1,1.0\n'
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    assert logs[0].evaluation_results[0].score_details.score == 1.0


def test_answer_correctness_keeps_unknown_bounds(tmp_path):
    # answer_correctness averages an F-beta with RAGAS' unclipped
    # embedding similarity, so it is not confined to [0, 1] and must
    # not be published with those bounds.
    path = _write_csv(
        tmp_path,
        'user_input,response,answer_correctness\nq1,a1,0.5\nq2,a2,1.0\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    config = logs[0].evaluation_results[0].metric_config
    assert config.min_score is None
    assert config.max_score is None
    assert config.additional_details['bounds_status'] == 'unknown'


def test_single_sample_metric_has_no_standard_error(tmp_path):
    path = _write_csv(
        tmp_path, 'user_input,response,faithfulness\nq1,a1,0.25\n'
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    uncertainty = logs[0].evaluation_results[0].score_details.uncertainty
    assert uncertainty.num_samples == 1
    assert uncertainty.standard_deviation == 0.0
    assert uncertainty.standard_error is None


def test_directory_conversion_reports_bad_files(tmp_path):
    (tmp_path / 'good.csv').write_text(
        'user_input,response,faithfulness\nq1,a1,1.0\n', encoding='utf-8'
    )
    (tmp_path / 'bad.csv').write_text(
        'user_input,response\nq1,a1\n', encoding='utf-8'
    )
    adapter = RagasAdapter()
    result = adapter.transform_from_directory_result(
        tmp_path, _make_metadata_args()
    )
    assert len(result.records) == 1
    assert len(result.failures) == 1
    with pytest.raises(SourceRecordsError):
        adapter.transform_from_directory(tmp_path, _make_metadata_args())


# ── Sample shapes the aggregates must carry as they are ────────────────


def test_multi_turn_sample_counts_in_the_aggregate(tmp_path):
    path = _write_csv(
        tmp_path,
        'user_input,response,faithfulness\n'
        '"[{""content"": ""hi"", ""role"": ""user""}]",a1,1.0\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    result = logs[0].evaluation_results[0]
    assert result.score_details.score == 1.0
    assert result.score_details.uncertainty.num_samples == 1


def test_bracketed_prompt_is_an_ordinary_sample(tmp_path):
    path = _write_csv(
        tmp_path,
        'user_input,response,faithfulness\n'
        '"[Draft] What changed in v2?",a1,1.0\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    assert logs[0].evaluation_results[0].score_details.score == 1.0


# ── Bounds enforcement covers the table the record asserts ────────────


@pytest.mark.parametrize(
    ('column', 'value'),
    [
        ('accuracy', '2.0'),
        ('acc', '-0.5'),
        ('acc_norm', '1.5'),
        ('em', '2'),
        ('exact_match', '-1'),
        ('f1', '1.5'),
        ('f1_score', '-0.25'),
        ('precision', '2.0'),
        ('recall', '-2'),
        ('mcc', '5.0'),
        ('brier_score', '2.5'),
        ('std', '-0.5'),
        ('stddev', '-1'),
        ('stderr', '-0.1'),
        ('bootstrap_stderr', '-2'),
        ('var', '-0.5'),
    ],
)
def test_shared_bounds_are_enforced(tmp_path, column, value):
    # Every name the shared table bounds: a published record asserts
    # the shared range for it, so an out-of-range score is rejected
    # rather than published carrying bounds it violates.
    path = _write_csv(
        tmp_path, f'user_input,response,{column}\nq1,a1,{value}\n'
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='outside its range'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_shared_name_in_range_publishes_with_asserted_bounds(tmp_path):
    path = _write_csv(tmp_path, 'user_input,response,accuracy\nq1,a1,0.75\n')
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    result = logs[0].evaluation_results[0]
    assert result.metric_config.metric_id == 'accuracy'
    assert 'metric_id_status' not in (
        result.metric_config.additional_details or {}
    )
    assert result.metric_config.min_score == 0.0
    assert result.metric_config.max_score == 1.0
    # accuracy is a user-named column here, not a metric ragas ships;
    # the record names it as outside the catalogue.
    assert logs[0].source_metadata.additional_details[
        'non_catalogue_metric_columns'
    ] == 'accuracy'


def test_shared_dispersion_name_publishes_namespaced_unregistered(tmp_path):
    path = _write_csv(tmp_path, 'user_input,response,std\nq1,a1,0.5\n')
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    result = logs[0].evaluation_results[0]
    assert result.metric_config.metric_id == 'ragas.std'
    assert (
        result.metric_config.additional_details['metric_id_status']
        == 'unregistered'
    )
    assert result.metric_config.min_score == 0.0
    assert result.metric_config.max_score == math.inf


# ── Mangled header names are rejected by name ─────────────────────────


@pytest.mark.parametrize(
    'header', [' faithfulness', 'faithfulness ', 'faithfulness\t']
)
def test_whitespace_metric_header_is_rejected(tmp_path, header):
    path = _write_csv(
        tmp_path, f'user_input,response,{header}\nq1,a1,0.5\n'
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='surrounding whitespace'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_whitespace_dataset_header_is_rejected(tmp_path):
    path = _write_csv(
        tmp_path, ' user_input,response,faithfulness\nq1,a1,0.5\n'
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='surrounding whitespace'):
        adapter.transform_from_file(path, _make_metadata_args())


@pytest.mark.parametrize(
    'header',
    [
        'Faithfulness',
        'GROUND_TRUTHS',
        'Noise_Sensitivity_Relevant',
        'Accuracy',
        'Answer_Relevancy',
        'Answer_Accuracy',
    ],
)
def test_case_variant_metric_header_is_rejected(tmp_path, header):
    path = _write_csv(
        tmp_path, f'user_input,response,{header}\nq1,a1,0.5\n'
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='only by letter case'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_case_variant_dataset_header_is_rejected(tmp_path):
    path = _write_csv(
        tmp_path, 'USER_INPUT,response,faithfulness\nq1,a1,0.5\n'
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='only by letter case'):
        adapter.transform_from_file(path, _make_metadata_args())


@pytest.mark.parametrize('header', ['UNNAMED: 0', 'unnamed: 0'])
def test_index_header_variants_are_rejected(tmp_path, header):
    path = _write_csv(
        tmp_path, f'{header},user_input,response,faithfulness\n0,q1,a1,0.5\n'
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='non-standard form'):
        adapter.transform_from_file(path, _make_metadata_args())


# ── Score cells are plain ASCII decimals ──────────────────────────────


def test_underscore_grouped_score_is_rejected(tmp_path):
    path = _write_csv(
        tmp_path, 'user_input,response,answer_relevancy\nq1,a1,1_0\n'
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='non-numeric score cell'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_non_ascii_digit_score_is_rejected(tmp_path):
    path = _write_csv(
        tmp_path, 'user_input,response,answer_relevancy\nq1,a1,١٢٣\n'
    )
    adapter = RagasAdapter()
    with pytest.raises(ValueError, match='non-numeric score cell'):
        adapter.transform_from_file(path, _make_metadata_args())


def test_plain_decimal_forms_still_parse():
    assert parse_score('1.') == 1.0
    assert parse_score('.5') == 0.5
    assert parse_score('+2') == 2.0
    assert parse_score('-0.25') == -0.25
    assert parse_score('1e-3') == 0.001
    assert parse_score('1_0') is None
    assert parse_score('inf') is None


# ── Signed NaN cells are the missing-score marker ─────────────────────


def test_signed_nan_cells_are_unscored(tmp_path):
    path = _write_csv(
        tmp_path,
        'user_input,response,faithfulness\n'
        'q1,a1,-nan\nq2,a2,0.5\nq3,a3,+nan\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    result = logs[0].evaluation_results[0]
    assert result.score_details.score == 0.5
    assert result.score_details.uncertainty.num_samples == 1


def test_all_signed_nan_column_is_counted_not_published(tmp_path):
    path = _write_csv(
        tmp_path,
        'user_input,response,faithfulness,summary_score\n'
        'q1,a1,0.5,-nan\nq2,a2,0.75,-nan\n',
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    assert [
        r.evaluation_result_id for r in logs[0].evaluation_results
    ] == ['faithfulness']
    assert (
        logs[0].source_metadata.additional_details['metrics_without_scores']
        == '1'
    )


# ── Columns outside the ragas catalogue are named in the record ───────


def test_non_catalogue_column_is_named_in_source_metadata(tmp_path):
    path = _write_csv(tmp_path, 'user_input,response,latency_ms\nq1,a1,1000\n')
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    assert logs[0].source_metadata.additional_details[
        'non_catalogue_metric_columns'
    ] == 'latency_ms'
    assert logs[0].evaluation_results[0].metric_config.metric_id == (
        'ragas.latency_ms'
    )


@pytest.mark.parametrize(
    'column',
    [
        'faithfulness',
        'answer_relevancy',
        'summary_score',
        'tool_call_f1',
        'bleu_score',
        'answer_accuracy',
        'context_relevance',
        'harmfulness',
        'coherence',
        'nv_accuracy',
    ],
)
def test_catalogue_metrics_are_not_flagged(tmp_path, column):
    path = _write_csv(
        tmp_path, f'user_input,response,{column}\nq1,a1,0.5\n'
    )
    adapter = RagasAdapter()
    logs = adapter.transform_from_file(path, _make_metadata_args())
    details = logs[0].source_metadata.additional_details or {}
    assert 'non_catalogue_metric_columns' not in details


# ── The fixture's bytes are pinned ────────────────────────────────────


def test_fixture_bytes_match_the_recorded_hash():
    digest = hashlib.sha256(RUN_FILE.read_bytes()).hexdigest()
    assert digest == (
        '31bd90c8d2e894ee193c5b36a872520dc32a08df2dee2d14d741026313299adf'
    )

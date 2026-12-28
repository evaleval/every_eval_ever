import json
import math
import tempfile
from pathlib import Path

import pytest

from every_eval_ever.converters.lm_eval.adapter import LMEvalAdapter
from every_eval_ever.converters.lm_eval.instance_level_adapter import (
    LMEvalInstanceLevelAdapter,
)
from every_eval_ever.converters.lm_eval.utils import (
    find_samples_file,
    parse_model_args,
)
from every_eval_ever.eval_types import (
    EvaluationLog,
    EvaluatorRelationship,
    ScoreType,
    SourceDataHf,
)
from every_eval_ever.helpers.io import SourceRecordsError

DATA_DIR = Path('tests/data/lm_eval')
RESULTS_FILE = DATA_DIR / 'results_2026-01-21T03-44-18.458309.json'
SAMPLES_FILE = (
    DATA_DIR / 'samples_math_perturbed_full_2026-01-21T03-44-18.458309.jsonl'
)


def _make_metadata_args(**overrides):
    args = {
        'source_organization_name': 'TestOrg',
        'evaluator_relationship': EvaluatorRelationship.first_party,
    }
    args.update(overrides)
    return args


# ── Utility tests ──────────────────────────────────────────────────────


def test_parse_model_args_basic():
    result = parse_model_args('pretrained=EleutherAI/pythia-160m,dtype=float16')
    assert result == {
        'pretrained': 'EleutherAI/pythia-160m',
        'dtype': 'float16',
    }


def test_parse_model_args_empty():
    assert parse_model_args('') == {}
    assert parse_model_args(None) == {}


def test_parse_model_args_complex():
    result = parse_model_args(
        'pretrained=RylanSchaeffer/mem_Qwen3-93M_minerva_math_rep_0_sbst_1.0000_epch_1_ot_1,trust_remote_code=True'
    )
    assert (
        result['pretrained']
        == 'RylanSchaeffer/mem_Qwen3-93M_minerva_math_rep_0_sbst_1.0000_epch_1_ot_1'
    )
    assert result['trust_remote_code'] == 'True'


def test_find_samples_file():
    found = find_samples_file(DATA_DIR, 'math_perturbed_full')
    assert found is not None
    assert found.name.startswith('samples_math_perturbed_full')


def test_find_samples_file_missing():
    assert find_samples_file(DATA_DIR, 'nonexistent_task') is None


def test_find_samples_file_does_not_cross_model_directories(tmp_path):
    nested = tmp_path / 'another-model'
    nested.mkdir()
    (nested / 'samples_shared_task_2026.jsonl').write_text(
        '{}\n', encoding='utf-8'
    )

    assert find_samples_file(tmp_path, 'shared_task') is None


RUN_1 = '2026-01-01T10-00-00.123456'
RUN_2 = '2026-01-02T10-00-00'


@pytest.mark.parametrize('task', ['gsm8k', 'gsm8k_cot'])
@pytest.mark.parametrize('run_date', [RUN_1, RUN_2])
def test_find_samples_file_matches_task_and_run(tmp_path, task, run_date):
    for name in ('gsm8k', 'gsm8k_cot'):
        for date in (RUN_1, RUN_2):
            (tmp_path / f'samples_{name}_{date}.jsonl').touch()

    results_file = tmp_path / f'results_{run_date}.json'
    found = find_samples_file(tmp_path, task, results_file)

    assert found == tmp_path / f'samples_{task}_{run_date}.jsonl'


def test_find_samples_file_without_run_date_returns_latest(tmp_path):
    for date in (RUN_1, RUN_2):
        (tmp_path / f'samples_gsm8k_{date}.jsonl').touch()
    (tmp_path / f'samples_gsm8k_cot_{RUN_2}.jsonl').touch()

    found = find_samples_file(tmp_path, 'gsm8k', tmp_path / 'results.json')

    assert found == tmp_path / f'samples_gsm8k_{RUN_2}.jsonl'


def test_find_samples_file_orders_fractions_within_a_second(tmp_path):
    for date in (RUN_2, f'{RUN_2}.500000'):
        (tmp_path / f'samples_gsm8k_{date}.jsonl').touch()

    found = find_samples_file(tmp_path, 'gsm8k', tmp_path / 'results.json')

    assert found == tmp_path / f'samples_gsm8k_{RUN_2}.500000.jsonl'


def test_find_samples_file_does_not_borrow_another_run(tmp_path):
    (tmp_path / f'samples_gsm8k_{RUN_2}.jsonl').touch()
    results_file = tmp_path / f'results_{RUN_1}.json'

    assert find_samples_file(tmp_path, 'gsm8k', results_file) is None


# ── Adapter: transform_from_file ───────────────────────────────────────


def test_transform_from_file_returns_two_tasks():
    adapter = LMEvalAdapter()
    logs = adapter.transform_from_file(RESULTS_FILE, _make_metadata_args())
    assert len(logs) == 2
    for log in logs:
        assert isinstance(log, EvaluationLog)


def test_transform_from_file_model_info():
    adapter = LMEvalAdapter()
    logs = adapter.transform_from_file(RESULTS_FILE, _make_metadata_args())
    model = logs[0].model_info

    assert (
        model.name
        == 'RylanSchaeffer/mem_Qwen3-93M_minerva_math_rep_0_sbst_1.0000_epch_1_ot_1'
    )
    assert model.id == model.name
    assert model.developer == 'RylanSchaeffer'
    assert model.inference_engine.name == 'transformers'
    assert model.additional_details['num_parameters'] == '93069280'
    assert model.additional_details['dtype'] == 'torch.bfloat16'


def test_transform_from_file_source_metadata():
    adapter = LMEvalAdapter()
    logs = adapter.transform_from_file(RESULTS_FILE, _make_metadata_args())
    src = logs[0].source_metadata

    assert src.source_name == 'lm-evaluation-harness'
    assert src.source_type.value == 'evaluation_run'
    assert src.source_organization_name == 'TestOrg'


def test_transform_from_file_source_data():
    adapter = LMEvalAdapter()
    logs = adapter.transform_from_file(RESULTS_FILE, _make_metadata_args())

    # Both tasks should have HF source data
    for log in logs:
        assert isinstance(log.evaluation_results[0].source_data, SourceDataHf)

    perturbed = logs[0].evaluation_results[0].source_data
    assert perturbed.hf_repo == 'stellaathena/math_perturbed_5000'
    assert perturbed.hf_split == 'test'


def test_transform_from_file_evaluation_results():
    adapter = LMEvalAdapter()
    logs = adapter.transform_from_file(RESULTS_FILE, _make_metadata_args())

    # First task: math_perturbed_full with exact_match = 0.0
    perturbed_results = logs[0].evaluation_results
    assert len(perturbed_results) == 1
    assert perturbed_results[0].score_details.score == 0.0
    assert (
        perturbed_results[0].metric_config.evaluation_description
        == 'exact_match'
    )
    assert perturbed_results[0].metric_config.lower_is_better is False
    assert perturbed_results[0].metric_config.min_score == 0.0
    assert perturbed_results[0].metric_config.max_score == 1.0
    # The metric belongs in metric_name, not only in the description.
    assert perturbed_results[0].metric_config.metric_name == 'exact_match'
    assert perturbed_results[0].evaluation_result_id == 'exact_match'

    # Second task: math_rephrased_full with exact_match = 0.0004
    rephrased_results = logs[1].evaluation_results
    assert rephrased_results[0].score_details.score == 0.0004


def test_transform_from_file_uncertainty():
    """This task aggregates with `mean`, whose standard error lm-eval computes
    analytically (`sample_stddev / sqrt(n)`), never by resampling."""
    adapter = LMEvalAdapter()
    logs = adapter.transform_from_file(RESULTS_FILE, _make_metadata_args())

    uncertainty = logs[1].evaluation_results[0].score_details.uncertainty
    assert uncertainty is not None
    assert uncertainty.standard_error.value == 0.0002828144211304471
    assert uncertainty.standard_error.method == 'analytic'
    assert uncertainty.num_samples == 5000
    # The run configured bootstrap_iters=100000, but none of them were spent on
    # this metric, so claiming them would overstate how the error was obtained.
    assert uncertainty.num_bootstrap_samples is None


def test_bootstrapped_metric_reports_the_resamples_lm_eval_actually_used():
    """Only some aggregations are bootstrapped, and `bleu` is resampled at
    `min(bootstrap_iters, 100)` however many the run configured."""
    adapter = LMEvalAdapter()
    raw_data = {
        'results': {
            'mytask': {
                'bleu,none': 12.5,
                'bleu_stderr,none': 0.4,
                'acc,none': 0.5,
                'acc_stderr,none': 0.01,
            }
        },
        'configs': {
            'mytask': {
                'task': 'mytask',
                'metric_list': [
                    {'metric': 'bleu', 'aggregation': 'bleu'},
                    {'metric': 'acc', 'aggregation': 'mean'},
                ],
            }
        },
        'config': {'bootstrap_iters': 100000},
        'n-samples': {'mytask': {'effective': 40}},
    }

    by_metric = {
        result.metric_config.metric_name: result.score_details.uncertainty
        for result in adapter._build_evaluation_results(raw_data, 'mytask')
    }

    assert by_metric['bleu'].standard_error.method == 'bootstrap'
    assert by_metric['bleu'].num_bootstrap_samples == 100
    assert by_metric['acc'].standard_error.method == 'analytic'
    assert by_metric['acc'].num_bootstrap_samples is None


def test_unstated_aggregation_claims_no_standard_error_method():
    """lm-eval resolves an unstated aggregation from its own registry, which the
    log does not record, so the method is unknown rather than assumed."""
    adapter = LMEvalAdapter()
    raw_data = {
        'results': {'mytask': {'acc,none': 0.5, 'acc_stderr,none': 0.01}},
        'configs': {'mytask': {'task': 'mytask', 'metric_list': ['acc']}},
        'config': {'bootstrap_iters': 100000},
        'n-samples': {'mytask': {'effective': 40}},
    }

    [result] = adapter._build_evaluation_results(raw_data, 'mytask')
    uncertainty = result.score_details.uncertainty

    assert uncertainty.standard_error.value == 0.01
    assert uncertainty.standard_error.method is None
    assert uncertainty.num_bootstrap_samples is None


def test_transform_from_file_generation_config():
    adapter = LMEvalAdapter()
    logs = adapter.transform_from_file(RESULTS_FILE, _make_metadata_args())

    gen = logs[0].evaluation_results[0].generation_config
    assert gen is not None
    assert gen.generation_args.temperature == 0.0
    assert gen.generation_args.max_tokens == 512
    assert gen.generation_args.max_attempts is None
    assert 'max_attempts' not in gen.generation_args.model_dump(
        mode='json', exclude_none=True
    )
    assert gen.additional_details['num_fewshot'] == '0'


def test_transform_from_file_eval_timestamp():
    adapter = LMEvalAdapter()
    logs = adapter.transform_from_file(RESULTS_FILE, _make_metadata_args())
    assert logs[0].evaluation_timestamp == '1768964383'


# ── Adapter: transform_from_directory ──────────────────────────────────


def test_transform_from_directory():
    adapter = LMEvalAdapter()
    logs = adapter.transform_from_directory(DATA_DIR, _make_metadata_args())
    assert len(logs) == 2
    task_names = {
        r.evaluation_name for log in logs for r in log.evaluation_results
    }
    assert 'math_perturbed_full' in task_names
    assert 'math_rephrased_full' in task_names


# ── Adapter: group placeholder filtering ───────────────────────────────


def test_get_tasks_skips_group_placeholders():
    adapter = LMEvalAdapter()
    raw = {
        'results': {
            'group_task': {'alias': 'group_task', ' ': ''},
            'real_task': {'alias': 'real_task', 'acc,none': 0.5},
        }
    }
    tasks = adapter._get_tasks(raw)
    assert tasks == ['real_task']


# ── Adapter: inference engine override ─────────────────────────────────


def test_inference_engine_override():
    adapter = LMEvalAdapter()
    metadata = _make_metadata_args(
        inference_engine='vllm', inference_engine_version='0.6.0'
    )
    logs = adapter.transform_from_file(RESULTS_FILE, metadata)
    assert logs[0].model_info.inference_engine.name == 'vllm'
    assert logs[0].model_info.inference_engine.version == '0.6.0'


# ── Adapter: eval_metadata tracking ───────────────────────────────────


def test_eval_metadata_stored_after_transform():
    adapter = LMEvalAdapter()
    logs = adapter.transform_from_file(RESULTS_FILE, _make_metadata_args())
    for log in logs:
        meta = adapter.get_eval_metadata(log.evaluation_id)
        assert 'task_name' in meta
        assert 'parent_dir' in meta
        assert meta['results_file'] == str(RESULTS_FILE)


# ── Instance-level adapter ─────────────────────────────────────────────


def test_instance_level_transform_samples():
    inst_adapter = LMEvalInstanceLevelAdapter()
    logs = inst_adapter.transform_samples(
        SAMPLES_FILE,
        evaluation_id='test/eval/123',
        model_id='test-model',
        task_name='math_perturbed_full',
    )
    assert len(logs) == 10

    first = logs[0]
    assert first.sample_id == '0'
    assert first.evaluation_name == 'math_perturbed_full'
    assert first.model_id == 'test-model'
    assert first.input.reference == ['3']
    assert first.evaluation.score == 0.0
    assert first.evaluation.is_correct is False
    assert first.input.choices is None  # generation task, not MC
    assert first.sample_hash  # non-empty hash


def test_instance_level_transform_and_save():
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        result = inst_adapter.transform_and_save(
            SAMPLES_FILE,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='math_perturbed_full',
            output_dir=tmpdir,
            file_uuid='123e4567-e89b-42d3-a456-426614174000',
            collection='test',
            developer='dev',
        )
        assert result is not None
        assert result.total_rows == 10
        assert result.format.value == 'jsonl'
        assert result.checksum  # non-empty sha256
        assert (Path(tmpdir) / Path(result.file_path).name).exists()
        assert result.file_path == (
            'data/test/dev/test-model/'
            '123e4567-e89b-42d3-a456-426614174000_samples.jsonl'
        )


def test_instance_level_transform_and_save_no_output_dir():
    inst_adapter = LMEvalInstanceLevelAdapter()
    result = inst_adapter.transform_and_save(
        SAMPLES_FILE,
        evaluation_id='test/eval/123',
        model_id='test-model',
        task_name='math_perturbed_full',
        output_dir=None,
    )
    assert result is None


def _write_samples(tmpdir: str, samples: list[dict]) -> Path:
    path = Path(tmpdir) / 'samples_mytask_2026-01-01T00-00-00.jsonl'
    path.write_text(
        '\n'.join(json.dumps(sample) for sample in samples) + '\n',
        encoding='utf-8',
    )
    return path


def test_instance_level_one_row_per_metric():
    """A sample scored by several metrics becomes one row per metric.

    Each row carries its own metric's score and the evaluation_result_id of the
    aggregate result that score feeds, so the sidecar joins back per metric
    rather than attributing one metric's value to all of them.
    """
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': 0,
                    'target': '3',
                    'filter': 'flexible-extract',
                    'metrics': ['acc', 'acc_norm', 'brier_score'],
                    'acc': 1.0,
                    'acc_norm': 0.0,
                    'brier_score': 0.25,
                    'arguments': {'gen_args_0': {'arg_0': 'What is 1 + 2?'}},
                    'filtered_resps': ['3'],
                }
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='mytask',
        )

    assert [
        (log.evaluation_result_id, log.evaluation.score) for log in logs
    ] == [
        ('acc:flexible-extract', 1.0),
        ('acc_norm:flexible-extract', 0.0),
        ('brier_score:flexible-extract', 0.25),
    ]
    assert [log.evaluation.is_correct for log in logs] == [True, False, False]
    # One underlying interaction, so the rows share a sample id and hash.
    assert {log.sample_id for log in logs} == {'0'}
    assert len({log.sample_hash for log in logs}) == 1
    assert {log.evaluation_name for log in logs} == {'mytask/flexible-extract'}


def test_instance_level_acc_norm_row_carries_the_choice_acc_norm_picked():
    """acc and acc_norm can pick different choices for the same sample."""
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': 0,
                    'target': '1',
                    'filter': 'none',
                    'metrics': ['acc', 'acc_norm'],
                    'acc': 0.0,
                    'acc_norm': 1.0,
                    'arguments': {
                        'gen_args_0': {'arg_0': 'Where?', 'arg_1': ' piano'},
                        'gen_args_1': {
                            'arg_0': 'Where?',
                            'arg_1': " producer's desk",
                        },
                    },
                    'filtered_resps': [['-5.0', 'False'], ['-6.0', 'False']],
                }
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='mytask',
        )

    assert [
        (log.output.raw, log.answer_attribution[0].extracted_value)
        for log in logs
    ] == [
        (['piano'], 'piano'),
        (["producer's desk"], "producer's desk"),
    ]
    assert [log.evaluation.is_correct for log in logs] == [False, True]


def test_instance_level_list_valued_metric_scores_mean_of_parts():
    """A list-valued per-part metric scores the mean of its parts.

    LingOly ``exact_match`` is a list of per-part scores per problem sheet;
    the row must carry that mean instead of falling through to the
    unscored synthetic 0.0 row. ``is_correct`` follows the existing rule:
    true only for a known binary correctness metric, and for a list only
    when every part is 1, so [2, 0] at mean 1.0 is not correct. The raw
    list stays in metadata.
    """
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': 0,
                    'target': 'a',
                    'filter': 'none',
                    'metrics': ['exact_match'],
                    'exact_match': [1.0, 1.0, 1.0],
                    'arguments': {'gen_args_0': {'arg_0': 'sheet one'}},
                    'filtered_resps': ['a'],
                },
                {
                    'doc_id': 1,
                    'target': 'a',
                    'filter': 'none',
                    'metrics': ['exact_match'],
                    'exact_match': [1.0, 0.0],
                    'arguments': {'gen_args_0': {'arg_0': 'sheet two'}},
                    'filtered_resps': ['a'],
                },
                {
                    'doc_id': 2,
                    'target': 'a',
                    'filter': 'none',
                    'metrics': ['exact_match'],
                    'exact_match': [],
                    'arguments': {'gen_args_0': {'arg_0': 'sheet three'}},
                    'filtered_resps': ['a'],
                },
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='lingoly_context',
        )

    assert [
        (log.evaluation_result_id, log.evaluation.score) for log in logs
    ] == [
        ('exact_match', 1.0),
        ('exact_match', 0.5),
        (None, 0.0),
    ]
    assert [log.evaluation.is_correct for log in logs] == [
        True,
        False,
        False,
    ]
    assert json.loads(logs[1].metadata['lm_eval_metrics']) == {
        'exact_match': [1.0, 0.0]
    }


def test_instance_level_bool_parts_score_and_nonfinite_are_unscored():
    """Bool parts score as 1.0/0.0; non-finite values have no score.

    A boolean inside a per-part list gets the same canonicalization as a
    scalar boolean. NaN and infinities, scalar or in a list, fall through
    to the unscored row, flagged in metadata so its 0.0 is not read as
    measured. A list averaging 1.0 from out of range parts, [2, 0], is
    scored but is not correct.
    """
    values = [
        [1.0, math.nan],
        [math.inf],
        [-math.inf, 1.0],
        math.nan,
        math.inf,
        -math.inf,
    ]
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': index,
                    'target': 'a',
                    'filter': 'none',
                    'metrics': ['exact_match'],
                    'exact_match': value,
                    'arguments': {'gen_args_0': {'arg_0': f'sheet {index}'}},
                    'filtered_resps': ['a'],
                }
                for index, value in enumerate(values)
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='lingoly_context',
        )

    assert [
        (log.evaluation_result_id, log.evaluation.score) for log in logs
    ] == [(None, 0.0)] * len(values)
    assert [log.evaluation.is_correct for log in logs] == [False] * len(values)
    assert all(log.metadata['lm_eval_unscored'] is True for log in logs)

    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': index,
                    'target': 'a',
                    'filter': 'none',
                    'metrics': ['exact_match'],
                    'exact_match': value,
                    'arguments': {'gen_args_0': {'arg_0': f'sheet {index}'}},
                    'filtered_resps': ['a'],
                }
                for index, value in enumerate(
                    [[True, 1.0], [True, False], [2, 0], True]
                )
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='lingoly_context',
        )

    assert [
        (log.evaluation.score, log.evaluation.is_correct) for log in logs
    ] == [(1.0, True), (0.5, False), (1.0, False), (1.0, True)]
    assert all('lm_eval_unscored' not in log.metadata for log in logs)


def test_instance_level_list_mean_overflow_and_int_parts():
    """Finite parts whose sum overflows still score their finite mean."""
    values = [
        ([1e308, 1e308], 1e308),
        ([-1e308, 1e308], 0.0),
        ([1, 0], 0.5),
        ([0.25], 0.25),
    ]
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': index,
                    'target': 'a',
                    'filter': 'none',
                    'metrics': ['exact_match'],
                    'exact_match': value,
                    'arguments': {'gen_args_0': {'arg_0': f'sheet {index}'}},
                    'filtered_resps': ['a'],
                }
                for index, (value, _) in enumerate(values)
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='lingoly_context',
        )

    assert [
        (log.evaluation_result_id, log.evaluation.score) for log in logs
    ] == [('exact_match', expected) for _, expected in values]


def test_instance_level_malformed_list_parts_are_unscored():
    """Huge, nested, or mixed values never become a row score.

    A scalar huge integer is unscored too, instead of raising
    OverflowError when converted to float.
    """
    values = [[10**400], 10**400, [[1.0]], [1.0, 'x']]
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': index,
                    'target': 'a',
                    'filter': 'none',
                    'metrics': ['exact_match'],
                    'exact_match': value,
                    'arguments': {'gen_args_0': {'arg_0': f'sheet {index}'}},
                    'filtered_resps': ['a'],
                }
                for index, value in enumerate(values)
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='lingoly_context',
        )

    assert [
        (log.evaluation_result_id, log.evaluation.score) for log in logs
    ] == [(None, 0.0)] * len(values)
    assert [log.evaluation.is_correct for log in logs] == [False] * len(values)


def test_instance_level_non_numeric_metrics_only():
    """A sample whose metrics are all non-numeric still reaches the sidecar.

    It has no aggregate result to point at, so it gets a single row with no
    evaluation_result_id rather than being dropped.
    """
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': 7,
                    'target': 'yes',
                    'filter': 'none',
                    'metrics': ['verdict', 'rationale'],
                    'verdict': 'correct',
                    'rationale': 'looks right',
                    'arguments': {'gen_args_0': {'arg_0': 'Is this right?'}},
                    'filtered_resps': ['yes'],
                }
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='mytask',
        )

    assert len(logs) == 1
    assert logs[0].evaluation_result_id is None
    assert logs[0].sample_id == '7'
    # The unscored values are still recoverable from the row.
    assert json.loads(logs[0].metadata['lm_eval_metrics']) == {
        'verdict': 'correct',
        'rationale': 'looks right',
    }


def test_instance_level_bool_metric_is_canonicalized_to_float():
    """A per-sample boolean metric joins like the aggregate path.

    Python bool is a subclass of int, so the aggregate adapter already stores
    True/False as 1.0/0.0. The sidecar mirrors that: a boolean value
    canonicalizes to a real scored row that joins on its evaluation_result_id,
    not a synthetic 0.0 row with no result to point at.
    """
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': 0,
                    'target': 'yes',
                    'filter': 'none',
                    'metrics': ['passed', 'failed'],
                    'passed': True,
                    'failed': False,
                    'arguments': {'gen_args_0': {'arg_0': 'Is this right?'}},
                    'filtered_resps': ['yes'],
                }
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='mytask',
        )

    assert [
        (log.evaluation_result_id, log.evaluation.score) for log in logs
    ] == [
        ('passed', 1.0),
        ('failed', 0.0),
    ]
    assert [log.evaluation.is_correct for log in logs] == [True, False]
    # No unjoined synthetic row was emitted.
    assert all(log.evaluation_result_id is not None for log in logs)


def test_instance_level_continuous_and_graded_metrics_set_is_correct_false():
    """Graded/continuous lm-eval metrics never claim is_correct=True, even at 1.0."""
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': 0,
                    'target': 'hello world',
                    'filter': 'none',
                    'metrics': [
                        'acc',
                        'exact_match',
                        'bleu',
                        'rougeL',
                        'f1',
                        'chrf',
                        'ter',
                        'perplexity',
                        'bits_per_byte',
                        'brier_score',
                    ],
                    'acc': 1.0,
                    'exact_match': 0.5,
                    'bleu': 1.0,
                    'rougeL': 1.0,
                    'f1': 1.0,
                    'chrf': 1.0,
                    'ter': 1.0,
                    'perplexity': 1.0,
                    'bits_per_byte': 1.0,
                    'brier_score': 1.0,
                    'arguments': {'gen_args_0': {'arg_0': 'Translate'}},
                    'filtered_resps': ['hello world'],
                }
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='mytask',
        )

    by_metric = {log.evaluation_result_id: log for log in logs}
    assert by_metric['acc'].evaluation.is_correct is True
    assert by_metric['exact_match'].evaluation.is_correct is False
    for graded in (
        'bleu',
        'rougeL',
        'f1',
        'chrf',
        'ter',
        'perplexity',
        'bits_per_byte',
        'brier_score',
    ):
        assert by_metric[graded].evaluation.score == 1.0
        assert by_metric[graded].evaluation.is_correct is False, graded


def test_instance_level_failure_and_non_correctness_bools_never_set_is_correct_true():
    """Failure/error/unclassified boolean metrics must never emit is_correct=True."""
    inst_adapter = LMEvalInstanceLevelAdapter()
    with tempfile.TemporaryDirectory() as tmpdir:
        samples_path = _write_samples(
            tmpdir,
            [
                {
                    'doc_id': 0,
                    'target': 'yes',
                    'filter': 'none',
                    'metrics': [
                        'passed',
                        'failed',
                        'errored',
                        'timed_out',
                        'custom_flag',
                    ],
                    'passed': True,
                    'failed': True,
                    'errored': True,
                    'timed_out': True,
                    'custom_flag': True,
                    'arguments': {'gen_args_0': {'arg_0': 'Test'}},
                    'filtered_resps': ['yes'],
                },
                {
                    'doc_id': 1,
                    'target': 'yes',
                    'filter': 'none',
                    'metrics': ['failed'],
                    'failed': 1.0,
                    'arguments': {'gen_args_0': {'arg_0': 'Test 2'}},
                    'filtered_resps': ['no'],
                },
            ],
        )
        logs = inst_adapter.transform_samples(
            samples_path,
            evaluation_id='test/eval/123',
            model_id='test-model',
            task_name='mytask',
        )

    by_key = {(log.sample_id, log.evaluation_result_id): log for log in logs}
    assert by_key[('0', 'passed')].evaluation.is_correct is True
    assert by_key[('0', 'failed')].evaluation.is_correct is False
    assert by_key[('0', 'errored')].evaluation.is_correct is False
    assert by_key[('0', 'timed_out')].evaluation.is_correct is False
    assert by_key[('0', 'custom_flag')].evaluation.is_correct is False
    assert by_key[('1', 'failed')].evaluation.is_correct is False


def test_na_stderr_treated_as_absent():
    """lm-eval reports stderr as the string 'N/A' for non-bootstrapped metrics
    (aggregated/grouped or custom metrics, e.g. ECLeKTic). Conversion must not
    crash, and the StandardError (which requires a float) must be omitted rather
    than coerced to 0."""
    adapter = LMEvalAdapter()
    raw_data = {
        'results': {'mytask': {'acc,none': 0.5, 'acc_stderr,none': 'N/A'}},
        'n-samples': {'mytask': {'effective': 100}},
    }
    results = adapter._build_evaluation_results(raw_data, 'mytask')
    assert len(results) == 1
    uncertainty = results[0].score_details.uncertainty
    assert uncertainty is not None
    assert uncertainty.standard_error is None
    assert uncertainty.num_samples == 100


def test_unbounded_metric_uses_quoted_infinity():
    adapter = LMEvalAdapter()
    raw_data = {
        'results': {'mytask': {'word_perplexity,none': 2.0}},
    }

    [result] = adapter._build_evaluation_results(raw_data, 'mytask')

    assert result.metric_config.score_type == ScoreType.continuous
    assert result.metric_config.min_score == 1.0
    assert result.metric_config.max_score == float('inf')
    assert '"max_score":"Infinity"' in result.model_dump_json()


def test_unknown_metric_is_preserved_without_invented_bounds():
    adapter = LMEvalAdapter()
    raw_data = {
        'results': {'mytask': {'custom_metric,none': 2.0}},
    }

    [result] = adapter._build_evaluation_results(raw_data, 'mytask')

    assert result.score_details.score == 2.0
    assert result.metric_config.score_type is None
    assert result.metric_config.min_score is None
    assert result.metric_config.max_score is None
    assert result.metric_config.additional_details['bounds_status'] == 'unknown'


def test_unknown_metric_count_is_recorded_on_the_log():
    adapter = LMEvalAdapter()
    raw_data = {
        'results': {
            'mytask': {
                'custom_metric,none': 2.0,
                'another_custom_metric,none': 3.0,
            }
        },
        'configs': {'mytask': {'task': 'mytask'}},
    }

    log = adapter._transform_single(
        raw_data,
        {
            'task_name': 'mytask',
            'source_organization_name': 'TestOrg',
            'evaluator_relationship': 'first_party',
        },
    )

    assert log.source_metadata.additional_details == {
        'metrics_with_unknown_bounds': '2'
    }


def test_directory_conversion_retains_good_files_and_reports_bad_files(
    tmp_path, monkeypatch
):
    good_path = tmp_path / 'results_good.json'
    bad_path = tmp_path / 'results_bad.json'
    good_path.write_text('{}', encoding='utf-8')
    bad_path.write_text('{}', encoding='utf-8')
    adapter = LMEvalAdapter()
    good_log = object()

    def fake_transform(path, _metadata):
        if Path(path).name == 'results_bad.json':
            raise ValueError('broken lm-eval result')
        return [good_log]

    monkeypatch.setattr(adapter, 'transform_from_file', fake_transform)

    result = adapter.transform_from_directory_result(tmp_path, {})

    assert result.records == [good_log]
    assert result.total_records == 2
    assert len(result.failures) == 1
    assert result.failures[0].source_ref == str(bad_path)
    assert result.failures[0].source_record == {'path': str(bad_path)}
    with pytest.raises(SourceRecordsError, match='broken lm-eval result'):
        result.raise_if_incomplete()


def test_directory_conversion_tracks_each_results_file_parent(tmp_path):
    adapter = LMEvalAdapter()
    source = json.loads(RESULTS_FILE.read_text(encoding='utf-8'))
    model_a = tmp_path / 'model-a'
    model_b = tmp_path / 'model-b'
    model_a.mkdir()
    model_b.mkdir()
    first = model_a / 'results_first.json'
    second = model_b / 'results_second.json'
    first.write_text(json.dumps(source), encoding='utf-8')
    second_source = json.loads(json.dumps(source))
    second_source['config']['model_args'] = 'pretrained=test/model-b'
    second.write_text(json.dumps(second_source), encoding='utf-8')

    result = adapter.transform_from_directory_result(
        tmp_path, {'parent_eval_output_dir': str(tmp_path)}
    )

    parents = {
        adapter.get_eval_metadata(log.evaluation_id)['parent_dir']
        for log in result.records
    }
    assert parents == {str(model_a), str(model_b)}

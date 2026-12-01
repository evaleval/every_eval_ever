"""Unit tests for detailed_evaluation_results.item_score_type inference."""

from __future__ import annotations

import json
import uuid

import pytest

from every_eval_ever.converters.common.metrics import (
    infer_item_score_type,
    is_binary_item_metric,
)
from every_eval_ever.converters.lm_eval.instance_level_adapter import (
    LMEvalInstanceLevelAdapter,
)
from every_eval_ever.eval_types import ItemScoreType


@pytest.mark.parametrize(
    'name',
    [
        'accuracy',
        'acc',
        'acc_norm',
        'exact_match',
        'exact_match,strict-match',
        'exact_match@5',
        'quasi_exact_match:test',
        'ifeval_strict_accuracy',
        'pass@1',
        'pass_at_10',
        'choice',
        'match',
    ],
)
def test_binary_item_metrics_recognized(name: str):
    assert is_binary_item_metric(name) is True


@pytest.mark.parametrize(
    'name',
    [
        'f1',
        'f1_score',
        'macro_f1',
        'bleu',
        'bleu_4',
        'rouge1',
        'rougeL',
        'perplexity',
        'brier_score',
        'wer',
        'std',
        'model_graded_qa',
        None,
        '',
    ],
)
def test_non_binary_item_metrics_rejected(name: str | None):
    assert is_binary_item_metric(name) is False


def test_an_unscored_attempt_does_not_decide_the_score_type():
    assert (
        infer_item_score_type([1.0, None, 0.0], ['accuracy'] * 3)
        is ItemScoreType.binary
    )
    assert infer_item_score_type([None]) is ItemScoreType.continuous


def test_infer_item_score_type_requires_binary_scores_and_binary_metrics():
    assert (
        infer_item_score_type(
            [0.0, 1.0, 1.0],
            ['exact_match,strict-match', 'acc,none', 'exact_match,strict-match'],
        )
        is ItemScoreType.binary
    )
    # Multi-epoch averaged or fractional scores are always continuous.
    assert (
        infer_item_score_type([0.0, 0.5, 1.0], ['accuracy', 'accuracy', 'accuracy'])
        is ItemScoreType.continuous
    )
    # Continuous metrics remain continuous even when a small sample only hits {0, 1}.
    assert (
        infer_item_score_type([0.0, 1.0], ['f1', 'f1'])
        is ItemScoreType.continuous
    )
    # Mixed binary + continuous metrics in one sidecar must be marked continuous.
    assert (
        infer_item_score_type([0.0, 1.0], ['accuracy', 'macro_f1'])
        is ItemScoreType.continuous
    )
    # Dispersion companions (Inspect `std`) do not demote a binary scorer,
    # while a continuous scorer with `std` stays continuous.
    assert (
        infer_item_score_type(
            [0.0, 1.0],
            ['accuracy', 'std'],
            ignore_dispersion_metrics=True,
        )
        is ItemScoreType.binary
    )
    assert (
        infer_item_score_type(
            [0.0, 1.0],
            ['f1', 'std'],
            ignore_dispersion_metrics=True,
        )
        is ItemScoreType.continuous
    )
    assert infer_item_score_type([], ['accuracy']) is ItemScoreType.continuous


def test_lm_eval_transform_and_save_sets_item_score_type(tmp_path):
    adapter = LMEvalInstanceLevelAdapter()
    base_sample = {
        'doc_id': 0,
        'doc': {'question': '2+2?'},
        'target': '4',
        'arguments': {'gen_args_0': {'arg_0': '2+2?'}},
        'resps': [['4']],
        'filtered_resps': ['4'],
        'filter': 'strict-match',
    }

    binary_samples = tmp_path / 'binary.jsonl'
    binary_samples.write_text(
        json.dumps(
            {**base_sample, 'metrics': ['exact_match'], 'exact_match': 1.0}
        )
        + '\n',
        encoding='utf-8',
    )
    binary_detail = adapter.transform_and_save(
        samples_path=binary_samples,
        evaluation_id='lm_eval/dev_model/123',
        model_id='dev/model',
        task_name='math',
        output_dir=tmp_path / 'out_bin',
        file_uuid=str(uuid.uuid4()),
        collection='math',
        developer='dev',
    )
    assert binary_detail is not None
    assert binary_detail.item_score_type is ItemScoreType.binary

    cont_samples = tmp_path / 'continuous.jsonl'
    cont_samples.write_text(
        json.dumps({**base_sample, 'metrics': ['f1'], 'f1': 1.0}) + '\n',
        encoding='utf-8',
    )
    cont_detail = adapter.transform_and_save(
        samples_path=cont_samples,
        evaluation_id='lm_eval/dev_model/123',
        model_id='dev/model',
        task_name='squad',
        output_dir=tmp_path / 'out_cont',
        file_uuid=str(uuid.uuid4()),
        collection='squad',
        developer='dev',
    )
    assert cont_detail is not None
    assert cont_detail.item_score_type is ItemScoreType.continuous

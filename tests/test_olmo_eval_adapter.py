"""Exercise the ARC-Easy export using synthetic likelihood predictions."""

import json
from types import SimpleNamespace

import pytest

from every_eval_ever.adapters.olmo_eval import adapter


@pytest.fixture
def likelihood_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(adapter, 'EXPECTED_ROWS', 1)
    sample_id = 'fixture-0'
    for kind, row in (
        (
            'requests',
            {
                'native_id': sample_id,
                'request_type': 'loglikelihood',
                'request': {
                    'context': 'Question: Choose one.\nAnswer:',
                    'continuations': [' A', ' BB'],
                    'provider_request': {'provider': 'HGptProvider'},
                },
                'doc': {
                    'query': 'Choose one.',
                    'gold_idx': 1,
                    'choices': ['First', 'Second'],
                },
            },
        ),
        (
            'predictions',
            {
                'native_id': sample_id,
                'label': 1,
                'final_output': ' A',
                'model_output': [
                    {'text': ' A', 'sum_logits': -2.0, 'num_chars': 2},
                    {'text': ' BB', 'sum_logits': -2.4, 'num_chars': 3},
                ],
                'instance_metrics': {'accuracy': {'logprob': 1.0}},
            },
        ),
    ):
        directory = tmp_path / kind / 'fixture_model'
        directory.mkdir(parents=True)
        (directory / f'arc_easy_mc_olmo3base_abcdef-{kind}.jsonl').write_text(
            json.dumps(row) + '\n', encoding='utf-8'
        )
    return tmp_path


def fixture_log(score):
    return SimpleNamespace(
        evaluation_id='fixture/run',
        model_info=adapter.ModelInfo(name='fixture', id='fixture/model'),
        evaluation_results=[
            SimpleNamespace(score_details=adapter.ScoreDetails(score=score))
        ],
    )


def test_likelihood_selection_uses_char_normalization(likelihood_rows):
    [record] = adapter.sample_rows(likelihood_rows, 'abcdef', fixture_log(1.0))
    assert record.output.raw == [' BB']
    assert record.input.raw == 'Choose one.'
    assert record.input.reference == [' BB']
    assert record.evaluation.is_correct


def test_aggregate_accuracy_must_reconcile(likelihood_rows):
    with pytest.raises(ValueError, match='do not reproduce'):
        adapter.sample_rows(likelihood_rows, 'abcdef', fixture_log(0.5))

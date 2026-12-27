"""Regression tests for failed model calls in Inspect logs (follow-up to #418).

Each case below is one row of the 860-row failed-calls list attached to #418
(Arcadia Impact inspect_evals runs in EEE_datastore at revision 0f1419d4: a
call that returned an empty reply, 0 output tokens and stop reason "unknown",
scored 0). `published_raw` is what `output.raw` held at that revision.

On the code before #418, the 106 MathVista rows carried the scorer's note
("Scoring pattern not matched in output: ") in `output.raw`; the 749 MMLU-Pro
and 5 CommonsenseQA rows already carried "". These tests pin both: an empty
reply stays empty whatever the scorer wrote, and the score is unchanged.
"""

import pytest

pytest.importorskip(
    'inspect_ai',
    reason='inspect-ai not installed; install with: uv sync --extra inspect',
)

from types import SimpleNamespace

from tests.test_inspect_instance_level_adapter import (
    _convert_single_synthetic_sample,
    _make_synthetic_sample,
)

MATCH_NOTE = 'Scoring pattern not matched in output: '

# (row id in the 860-row list, task, sample_id, epoch, reference, scorer,
#  scorer explanation, published output.raw at 0f1419d4)
FAILED_CALL_ROWS = [
    (
        'qwen__qwen-2.5-vl-72b-instruct__9b2e17ab|q006cbfc130db7113|1',
        'mathvista',
        '609',
        1,
        '1',
        'match',
        MATCH_NOTE,
        MATCH_NOTE,
    ),
    (
        'qwen__qwen-2.5-vl-72b-instruct__9b2e17ab|q0314183898c2e544|1',
        'mathvista',
        '800',
        1,
        'B',
        'match',
        MATCH_NOTE,
        MATCH_NOTE,
    ),
    (
        'qwen__qwen-2.5-vl-72b-instruct__9b2e17ab|q034261fae4601215|1',
        'mathvista',
        '286',
        1,
        'D',
        'match',
        MATCH_NOTE,
        MATCH_NOTE,
    ),
    (
        'qwen__qwen-2.5-vl-72b-instruct__9b2e17ab|q039c8581444dcb39|1',
        'mathvista',
        '18',
        1,
        'B',
        'match',
        MATCH_NOTE,
        MATCH_NOTE,
    ),
    (
        'qwen__qwen-2.5-vl-72b-instruct__9b2e17ab|q03a30491879649cf|1',
        'mathvista',
        '669',
        1,
        'D',
        'match',
        MATCH_NOTE,
        MATCH_NOTE,
    ),
    (
        'qwen__qwen-2.5-vl-72b-instruct__9b2e17ab|q0481082e1888ddbd|1',
        'mathvista',
        '187',
        1,
        '9015',
        'match',
        MATCH_NOTE,
        MATCH_NOTE,
    ),
    (
        'qwen__qwen-2.5-vl-72b-instruct__9c455b8c|q00152e65181e5422|1',
        'mmlu_pro',
        '6636',
        1,
        'B',
        'choice',
        '',
        '',
    ),
    (
        'qwen__qwen-2.5-vl-72b-instruct__9c455b8c|q00c084e6fc07ec3f|1',
        'mmlu_pro',
        '1043',
        1,
        'G',
        'choice',
        '',
        '',
    ),
    (
        'qwen__qwen-2.5-vl-72b-instruct__9c455b8c|q00dd3c2134c251ed|1',
        'mmlu_pro',
        '9786',
        1,
        'A',
        'choice',
        '',
        '',
    ),
    (
        'qwen__qwen-2.5-vl-72b-instruct__1c5685aa|q61d1a24897b99a00|1',
        'commonsense_qa',
        '277',
        1,
        'C',
        'choice',
        '',
        '',
    ),
    (
        'qwen__qwen-2.5-vl-72b-instruct__1c5685aa|q63423947747e6c9a|1',
        'commonsense_qa',
        '276',
        1,
        'B',
        'choice',
        '',
        '',
    ),
    (
        'meta-llama__llama-3.3-70b-instruct__54d9d765|qe55510261c9c9977|1',
        'mmlu_pro',
        '4605',
        1,
        'B',
        'choice',
        '',
        '',
    ),
]


def _failed_call(sample_id, epoch, reference, scorer, explanation, content=''):
    sample = _make_synthetic_sample(
        sample_id=sample_id,
        target=reference,
        response_content=content,
        score_value='I',
        score_explanation=explanation,
        scorer_name=scorer,
    )
    sample.epoch = epoch
    sample.output.stop_reason = 'unknown'
    sample.output.usage = None
    return sample


@pytest.mark.parametrize(
    'row_id,task,sample_id,epoch,reference,scorer,explanation,published_raw',
    FAILED_CALL_ROWS,
    ids=[r[0] for r in FAILED_CALL_ROWS],
)
def test_failed_call_row_keeps_empty_reply(
    row_id,
    task,
    sample_id,
    epoch,
    reference,
    scorer,
    explanation,
    published_raw,
):
    log = _convert_single_synthetic_sample(
        _failed_call(sample_id, epoch, reference, scorer, explanation)
    )

    assert log.output.raw == ['']
    assert log.evaluation.score == 0.0
    assert log.evaluation.is_correct is False
    assert log.metadata['stop_reason'] == 'unknown'
    assert log.metadata['epoch'] == str(epoch)


def test_only_the_match_scorer_rows_change_from_published():
    changed = []
    for (
        row_id,
        _,
        sample_id,
        epoch,
        reference,
        scorer,
        explanation,
        published_raw,
    ) in FAILED_CALL_ROWS:
        log = _convert_single_synthetic_sample(
            _failed_call(sample_id, epoch, reference, scorer, explanation)
        )
        if log.output.raw != [published_raw]:
            changed.append(row_id)

    assert changed == [r[0] for r in FAILED_CALL_ROWS if r[5] == 'match']


def test_answered_row_still_reports_what_the_scorer_graded():
    sample = _make_synthetic_sample(
        sample_id='800',
        target='B',
        response_content='Reasoning ... ANSWER: B',
        score_value='C',
        score_answer='B',
        scorer_name='choice',
    )

    log = _convert_single_synthetic_sample(sample)

    assert log.output.raw == ['B']
    assert log.evaluation.score == 1.0


def test_reasoning_only_reply_is_empty_not_a_crash():
    # A reply whose content holds only a reasoning block (for example a
    # reasoning model cut off before its answer) has no text part, so the
    # parsed response is None. With #418 as opened, the guard returns that
    # None and Output(raw=list(None)) raises TypeError; before #418 the row
    # got the scorer's note. The empty reply should convert to [''].
    sample = _failed_call('609', 1, '1', 'match', MATCH_NOTE)
    sample.output.choices[0].message.content = [
        SimpleNamespace(type='reasoning', reasoning='thinking', text=None)
    ]

    log = _convert_single_synthetic_sample(sample)

    assert log.output.raw == ['']
    assert log.output.reasoning_trace == ['thinking']
    assert log.evaluation.score == 0.0

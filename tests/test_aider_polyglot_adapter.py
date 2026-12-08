"""Offline tests for the Aider Polyglot adapter."""

from pathlib import Path

import pytest

from every_eval_ever.adapters.aider_polyglot import adapter
from every_eval_ever.helpers.io import SourceRecordsError

YAML = """\
- dirname: 2025-02-25-gemini
  test_cases: 225
  model: Gemini 2.0 Pro exp-02-05
  edit_format: whole
  pass_rate_1: 20.4
  pass_rate_2: 35.6
  date: 2025-02-25
  total_cost: 0.0
- dirname: 2025-01-17-sonnet
  test_cases: 225
  model: claude-3-5-sonnet-20241022
  edit_format: diff
  pass_rate_2: 51.6
"""

REAL_RESOLUTION = adapter.model_resolution

#: What the live registry answers for the fixture's model names.
RESOLVED = {
    'Gemini 2.0 Pro exp-02-05': 'google/gemini-2-0-pro-exp-02-05',
    'claude-3-5-sonnet-20241022': 'anthropic/claude-3-5-sonnet-20241022',
    'claude-sonnet-4-20250514': 'anthropic/claude-sonnet-4-20250514',
    'gemini-2.5-flash-preview-05-20': 'google/gemini-2.5-flash-preview-05-20',
    'o3': 'openai/o3',
    'Qwen3 32B': 'Qwen/Qwen3-32B',
}


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    def resolve(name, enabled):
        if name in RESOLVED:
            return RESOLVED[name], {'model_registry_strategy': 'exact'}
        return name, {'model_registry_strategy': 'no_canonical'}

    monkeypatch.setattr(adapter, 'model_resolution', resolve)


def _convert(text, tmp_path):
    return adapter.convert_rows(
        adapter.parse_rows(text), tmp_path, '1', resolve=False
    )


def test_scores_protocol_and_no_invention(tmp_path: Path):
    result = _convert(YAML, tmp_path)
    assert not result.failures
    first, second = [o.eval_log for o in result.records]
    assert [r.score_details.score for r in first.evaluation_results] == [
        20.4,
        35.6,
    ]
    assert first.evaluation_results[0].metric_config.max_score == 100.0
    assert first.evaluation_results[0].generation_config.additional_details == {
        'edit_format': 'whole'
    }
    assert [r.metric_config.metric_id for r in second.evaluation_results] == [
        'aider-polyglot.pass_rate_2'
    ]
    assert first.model_info.id == 'google/gemini-2-0-pro-exp-02-05'
    assert first.model_info.developer == 'google'
    assert first.evaluation_id != second.evaluation_id


def _row(model, **fields):
    lines = [
        f'- dirname: {model}',
        f'  model: {model}',
        '  edit_format: diff',
        '  pass_rate_2: 50.0',
    ]
    lines += [f'  {key}: {value}' for key, value in fields.items()]
    return '\n'.join(lines) + '\n'


@pytest.mark.parametrize(
    'row, model_id, developer, settings',
    [
        (
            _row('o3 (high)', reasoning_effort='high'),
            'openai/o3',
            'openai',
            {'reasoning_effort': 'high'},
        ),
        (
            _row(
                'claude-sonnet-4-20250514 (32k thinking)', thinking_tokens=32000
            ),
            'anthropic/claude-sonnet-4-20250514',
            'anthropic',
            {'reasoning': 'true', 'thinking_budget': '32000'},
        ),
        (
            _row(
                'gemini-2.5-flash-preview-05-20 (24k think)',
                thinking_tokens=24576,
            ),
            'google/gemini-2.5-flash-preview-05-20',
            'google',
            {'reasoning': 'true', 'thinking_budget': '24576'},
        ),
        (
            _row('claude-sonnet-4-20250514 (no thinking)'),
            'anthropic/claude-sonnet-4-20250514',
            'anthropic',
            {'reasoning': 'false'},
        ),
        (_row('Qwen3 32B'), 'Qwen/Qwen3-32B', 'alibaba', {}),
    ],
)
def test_run_settings_leave_the_model_name(
    tmp_path, row, model_id, developer, settings
):
    result = _convert(row, tmp_path)
    assert not result.failures
    output = result.records[0]
    info = output.eval_log.model_info
    assert (info.id, info.developer) == (model_id, developer)
    for key, value in settings.items():
        assert info.additional_details[key] == value
    if settings:
        assert info.additional_details['raw_model_id'] == info.name
    assert output.developer == model_id.split('/')[0]


def test_architect_pairs_and_unresolved_models_are_failures(tmp_path):
    text = _row('o3 (high) + gpt-4.1', editor_model='gpt-4.1') + _row(
        'Quasar Alpha'
    )
    result = _convert(text, tmp_path)
    assert result.records == []
    reasons = [f.reason for f in result.failures]
    assert 'architect' in reasons[0]
    assert 'Quasar Alpha' in reasons[1]


def test_bad_rows_are_reported_not_dropped(tmp_path: Path):
    bad = YAML + (
        '- dirname: x\n  model: o3\n  edit_format: diff\n  pass_rate_2: 140\n'
        '- dirname: y\n  model: o3\n  edit_format: diff\n'
        '- dirname: 2025-01-17-sonnet\n  model: o3\n  edit_format: diff\n'
        '  pass_rate_2: 1\n'
    )
    result = _convert(bad, tmp_path)
    assert len(result.records) == 2
    assert len(result.failures) == 3
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def test_resolver_never_creates_entries(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {'canonical_id': 'openai/o3', 'created_new': True}

    calls = []
    monkeypatch.setattr(
        adapter.requests,
        'post',
        lambda *a, **kw: calls.append(kw) or Response(),
    )
    model, provenance = REAL_RESOLUTION('o3', True)
    assert calls[0]['json']['mode'] == 'exact'
    assert model == 'o3'
    assert provenance['model_registry_strategy'] == 'no_canonical'


def test_shape_drift_fails_closed():
    with pytest.raises(ValueError, match='non-empty'):
        adapter.parse_rows('model: x')

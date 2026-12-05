"""The one-time repair of published livebench records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.livebench.repair import fix_record
from every_eval_ever.helpers.io import datastore_path_components
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'livebench'
COLLECTION = 'livebench'


def _records() -> dict[str, dict]:
    return {
        path.stem: core.upgrade_legacy(json.loads(path.read_text('utf-8')))
        for path in sorted(FIXTURES.glob('*.json'))
    }


def _by_name(name: str) -> dict:
    return next(
        r for r in _records().values() if r['model_info']['name'] == name
    )


def test_effort_budget_and_thinking_leave_the_id():
    record = _by_name('claude-opus-4-5-20251101-thinking-64k-high-effort')
    fixed = fix_record(record)
    info = fixed['model_info']
    assert info['id'] == 'anthropic/claude-opus-4-5-20251101'
    assert info['developer'] == 'anthropic'
    assert info['name'] == record['model_info']['name']
    details = info['additional_details']
    assert details['reasoning_effort'] == 'high'
    assert details['thinking_budget'] == '64k'
    assert details['reasoning'] == 'true'
    assert details['livebench_organization'] == 'Anthropic'
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_a_pinned_mode_id_is_replaced():
    fixed = fix_record(_by_name('gemini-3.1-pro-preview-high'))
    info = fixed['model_info']
    assert info['id'] == 'google/gemini-3.1-pro-preview'
    assert 'model_registry_id' not in info['additional_details']
    assert info['additional_details']['reasoning_effort'] == 'high'


def test_hybrid_qwen3_thinking_is_a_mode():
    fixed = fix_record(_by_name('qwen3-32b-thinking'))
    assert fixed['model_info']['id'] == 'alibaba/qwen3-32b'
    assert fixed['model_info']['developer'] == 'alibaba'


def test_nemotron_goes_to_nvidia():
    fixed = fix_record(_by_name('Llama-3.1-Nemotron-70B-Instruct-HF'))
    assert fixed['model_info']['id'] == (
        'nvidia/Llama-3.1-Nemotron-70B-Instruct-HF'
    )
    assert fixed['model_info']['developer'] == 'nvidia'


def test_a_case_only_difference_keeps_the_directory():
    record = _by_name('reflection-llama-3.1-70b')
    fixed = fix_record(record)
    assert fixed['model_info']['id'] == record['model_info']['id']
    assert fixed['model_info']['developer'] == 'meta'


def test_a_shipped_thinking_model_keeps_its_id():
    record = _by_name('qwen3-235b-a22b-thinking-2507')
    fixed = fix_record(record)
    assert fixed['model_info']['id'] == record['model_info']['id']
    assert fixed['model_info']['developer'] == 'alibaba'


def test_an_unattributed_record_is_removed():
    assert fix_record(_by_name('Starling-LM-7B-beta')) is None


@pytest.mark.parametrize(
    'uuid', sorted(p.stem for p in FIXTURES.glob('*.json'))
)
def test_fix_is_idempotent_and_does_not_mutate(uuid):
    record = _records()[uuid]
    before = json.dumps(record, sort_keys=True)
    once = fix_record(record)
    assert json.dumps(record, sort_keys=True) == before
    if once is not None:
        assert fix_record(once) == once


def test_fixed_records_pass_the_validator(tmp_path):
    data_root = tmp_path / 'data'
    for uuid, record in _records().items():
        info = record['model_info']
        try:
            _, dev, model = datastore_path_components(
                COLLECTION, info['id'], info.get('developer')
            )
        except ValueError:
            dev, model = 'unknown', info['id']
        target = data_root / COLLECTION / dev / model / f'{uuid}.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record), encoding='utf-8')
    actions = core.plan_collection(data_root, COLLECTION, fixer=fix_record)
    core.stage(actions, data_root, tmp_path / 'staging')
    core.apply_validation(actions, tmp_path / 'staging')
    assert 'failed' not in {a.action for a in actions}, [
        a.reason for a in actions
    ]
    assert sorted(a.action for a in actions) == ['delete'] + ['rewrite'] * 6

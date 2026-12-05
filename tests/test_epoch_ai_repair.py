"""The one-time repair of published epoch-ai-benchmarking records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.epoch_ai.repair import fix_record
from every_eval_ever.helpers.io import datastore_path_components
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'epoch_ai'
COLLECTION = 'epoch-ai-benchmarking'


def _records() -> dict[str, dict]:
    return {
        path.stem: core.upgrade_legacy(json.loads(path.read_text('utf-8')))
        for path in sorted(FIXTURES.glob('*.json'))
    }


def _by_id(model_id: str) -> dict:
    return next(
        r for r in _records().values() if r['model_info']['id'] == model_id
    )


def test_thinking_budget_leaves_the_id_and_google_deepmind_becomes_google():
    record = _by_id(
        'google-deepmind/gemini-2.5-flash-preview-04-17 (16K thinking)'
    )
    fixed = fix_record(record)
    info = fixed['model_info']
    assert info['id'] == 'google/gemini-2.5-flash-preview-04-17'
    assert info['name'] == 'gemini-2.5-flash-preview-04-17'
    assert info['developer'] == 'google-deepmind'
    details = info['additional_details']
    assert details['thinking_budget'] == '16K'
    assert details['reasoning'] == 'true'
    assert details['epoch_variant_suffix'] == '16K thinking'
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_underscore_thinking_suffix_leaves_the_id():
    fixed = fix_record(_by_id('deepseek-ai/DeepSeek-V3.1_thinking'))
    assert fixed['model_info']['id'] == 'deepseek-ai/DeepSeek-V3.1'
    assert fixed['model_info']['additional_details']['reasoning'] == 'true'


def test_display_name_becomes_a_slug():
    fixed = fix_record(_by_id('google/PaLM 540B'))
    assert fixed['model_info']['id'] == 'google/palm-540b'
    details = fixed['model_info']['additional_details']
    assert details['epoch_display_name'] == 'PaLM 540B'


def test_open_weights_gemma_takes_the_google_prefix():
    fixed = fix_record(_by_id('google-deepmind/gemma-4-31b-it'))
    assert fixed['model_info']['id'] == 'google/gemma-4-31b-it'


def test_a_record_needing_nothing_is_unchanged():
    record = _by_id('openai/gpt-5-2025-08-07')
    assert fix_record(record) == record


@pytest.mark.parametrize(
    'uuid', sorted(p.stem for p in FIXTURES.glob('*.json'))
)
def test_fix_is_idempotent_and_does_not_mutate(uuid):
    record = _records()[uuid]
    before = json.dumps(record, sort_keys=True)
    once = fix_record(record)
    assert json.dumps(record, sort_keys=True) == before
    assert fix_record(once) == once


def test_fixed_records_pass_the_validator(tmp_path):
    data_root = tmp_path / 'data'
    for uuid, record in _records().items():
        info = record['model_info']
        _, dev, model = datastore_path_components(
            COLLECTION, info['id'], info.get('developer')
        )
        target = data_root / COLLECTION / dev / model / f'{uuid}.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record), encoding='utf-8')
    actions = core.plan_collection(data_root, COLLECTION, fixer=fix_record)
    core.stage(actions, data_root, tmp_path / 'staging')
    core.apply_validation(actions, tmp_path / 'staging')
    outcome = {a.old_path.split('/')[-1]: a.action for a in actions}
    assert 'failed' not in outcome.values(), [a.reason for a in actions]
    assert sorted(outcome.values()) == ['rewrite'] * 4 + ['unchanged']

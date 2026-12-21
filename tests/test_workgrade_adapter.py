"""Offline checks for Workgrade's aggregate release."""

import hashlib
import json
from copy import deepcopy

import pytest

from every_eval_ever.adapters.workgrade import adapter as wg
from every_eval_ever.eval_types import EvaluationLog

NEON = 'gemini-4-neon'
CARBON = 'gemini-4-carbon'
WHEN = '2026-12-10T23:59:33.014Z'
LATER = '2026-12-11T19:22:03.502Z'


@pytest.fixture()
def catalog():
    suites = {}
    for idx, key in enumerate(sorted(wg.SUITES)):
        base = {
            'status': 'measured',
            'source': 'eval_live',
            'model_id': NEON,
            'display_name': 'Gemini 4 Neon',
            'verified_at': WHEN,
            'equipped_verified_at': LATER,
            'bare_score': [80, 85, 90, 91][idx],
            'equipped_score': [95, 94, 95, 91][idx],
            'effort_tier': 'xhigh',
            'equipped_effort_tier': 'high',
            'judge_models': ['claude-opus-5-5', 'gpt-6.2-astra'],
            'quantization': None,
        }
        carbon = dict(
            base,
            model_id=CARBON,
            display_name='Gemini 4 Carbon',
            equipped_score=None,
            equipped_verified_at=None,
            equipped_effort_tier=None,
        )
        gap = dict(
            carbon,
            model_id='untested',
            status='untested_gap',
            source='untested',
            bare_score=None,
            verified_at=None,
        )
        suites[str(idx)] = {
            'workgrade_id': key,
            'models': {NEON: base, CARBON: carbon, 'untested': gap},
        }
    return {
        'catalog_release': wg.RELEASE,
        'schema_version': 'workgrade-catalog/v1',
        'preview_only': False,
        'suites': suites,
    }


def test_settings_and_exclusions(catalog):
    result = wg.convert_source(catalog, retrieved='11')
    assert result.total_records == 6
    assert not result.failures
    assert {entry.source_ref for entry in result.exclusions} == {
        f'{CARBON}/equipped',
        'untested/bare',
        'untested/equipped',
    }
    assert len(result.records) == 3
    records = [log for log in result.records if log.model_info.name == NEON]
    assert len(records) == 2
    bare, equipped = records
    assert bare.evaluation_id != equipped.evaluation_id
    assert bare.evaluation_timestamp == WHEN
    assert equipped.evaluation_timestamp == LATER
    assert (
        bare.model_info.id == equipped.model_info.id == 'google/gemini-4-neon'
    )
    assert bare.model_info.additional_details['deployment_type'] == 'unknown'
    assert (
        bare.model_info.additional_details['model_availability']
        == 'closed_weights'
    )
    first = bare.evaluation_results[0]
    second = equipped.evaluation_results[0]
    assert first.score_details.score == 86.5
    assert second.score_details.score == 93.75
    assert len(first.score_details.additional_details) == 4
    assert first.generation_config.additional_details == {
        'tool_condition': 'bare',
        'effort_tier': 'xhigh',
    }
    assert second.generation_config.additional_details['effort_tier'] == 'high'
    assert first.source_data.samples_number == 12
    assert first.source_data.hf_repo == 'Cryptojim/workgrade'
    assert first.metric_config.metric_unit == 'points'
    assert first.metric_config.max_score == 100
    assert first.metric_config.min_score == 0
    assert not first.metric_config.lower_is_better
    assert 'llm_scoring' not in (first.metric_config.additional_details or {})
    assert bare.detailed_evaluation_results is None
    assert {log.evaluation_id for log in result.records} == {
        log.evaluation_id
        for log in wg.convert_source(catalog, retrieved='99').records
    }


@pytest.mark.parametrize(
    ('key', 'bad'),
    [
        ('bare_score', None),
        ('bare_score', True),
        ('bare_score', -1),
        ('bare_score', 101),
        ('verified_at', None),
        ('effort_tier', 'low'),
    ],
)
def test_bad_cell_keeps_good_setting(catalog, key, bad):
    catalog['suites']['2']['models'][NEON][key] = bad
    result = wg.convert_source(catalog)
    assert [f.source_ref for f in result.failures] == [f'{NEON}/bare']
    assert len(result.records) == 2
    json.dumps(result.failure_report(), allow_nan=False)


def test_modified_weights_have_no_stock_identity(catalog):
    for suite in catalog['suites'].values():
        suite['models'][wg.MODIFIED] = dict(
            suite['models'][NEON],
            model_id=wg.MODIFIED,
            display_name='Qwen3.8 Flash Next (UD-Q4_K_XL Local)',
            quantization='UD-Q4_K_XL (Unsloth GGUF, abliterated, enable_thinking=false)',
            organization='Alibaba Qwen',
        )
    result = wg.convert_source(catalog)
    assert not result.failures
    logs = [
        entry
        for entry in result.records
        if entry.model_info.name == wg.MODIFIED
    ]
    assert len(logs) == 2
    for log in logs:
        model = log.model_info
        assert model.id == 'workgrade/' + wg.MODIFIED
        assert model.developer is None
        assert model.additional_details['registry_status'] == 'unverified'
        assert model.additional_details['deployment_type'] == 'self_deployed'
        assert 'abliterated' in model.additional_details['source_quantization']


def test_missing_member_and_missing_suite(catalog):
    del catalog['suites']['0']['models'][NEON]
    result = wg.convert_source(catalog)
    assert len(result.failures) == 2
    del catalog['suites']['0']
    with pytest.raises(ValueError, match='four distinct'):
        wg.convert_source(catalog)


def test_preview_and_digest(catalog, tmp_path):
    preview = deepcopy(catalog)
    preview['preview_only'] = True
    with pytest.raises(ValueError, match='live catalog'):
        wg.convert_source(preview)
    path = tmp_path / 'input.json'
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match='differs'):
        wg.read_catalog(path, None)


def test_replay_to_disk(catalog, tmp_path, monkeypatch):
    payload = json.dumps(catalog)
    monkeypatch.setattr(
        wg, 'CATALOG_SHA256', hashlib.sha256(payload.encode()).hexdigest()
    )
    monkeypatch.setattr(wg, 'fetch_text', lambda url: payload)
    path = tmp_path / 'input.json'
    assert wg.read_catalog(None, path) == catalog
    monkeypatch.setattr(
        wg, 'fetch_text', lambda url: pytest.fail('Network used on replay')
    )
    root = tmp_path / 'data'
    wg.main(['--input-json', str(path), '--output-dir', str(root)])
    files = list(root.glob('workgrade/google/*/*.json'))
    assert len(files) == 3
    logs = [EvaluationLog.model_validate_json(f.read_text()) for f in files]
    assert len({log.evaluation_id for log in logs}) == 3
    assert (
        len(next((tmp_path / 'adapter_reports').glob('*.json')).read_text()) > 0
    )

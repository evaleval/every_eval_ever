"""The one-time repair of published Artificial Analysis records, on real records."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.adapters.artificial_analysis.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'artificial_analysis'
COLLECTION = 'artificial-analysis-llms'


def _load(relative: str) -> dict:
    record = json.loads((FIXTURES / relative).read_text(encoding='utf-8'))
    return core.upgrade_legacy(record)


GPT_OSS_HIGH = 'openai/gpt-oss-120b/258db6d1-037e-451d-9d15-249f7d9f3dbe.json'
GPT_OSS_LOW = (
    'openai/gpt-oss-120b-low/66e11a3c-d176-4269-ad27-13f20f8e9bcb.json'
)
SONNET = (
    'anthropic/claude-sonnet-4-6-non-reasoning-low-effort/'
    '00fee807-24ba-46df-a12d-865f5ef4641e.json'
)
NOVA_AWS = 'aws/nova-2-0-lite-reasoning-medium/4ffcef81-d8c2-4c83-942a-2214160a92d5.json'
NOVA_AMAZON = (
    'amazon/nova-2-0-lite-reasoning-medium/'
    'b41b4381-6ccd-41b9-9ccb-1ac1af59f26b.json'
)
EXAONE_ALL_ZERO = (
    'lg/exaone-4-5-33b-non-reasoning/03996632-304b-4238-a79a-10c43e91d93b.json'
)
OLMO_LEGACY = 'ai2/olmo-3-7b-instruct/53dcde3f-1bb3-4763-b445-d1c9f0d411fe.json'
ALL = [
    GPT_OSS_HIGH,
    GPT_OSS_LOW,
    SONNET,
    NOVA_AWS,
    NOVA_AMAZON,
    EXAONE_ALL_ZERO,
    OLMO_LEGACY,
]


def _results(record: dict) -> dict:
    return {r['evaluation_name']: r for r in record['evaluation_results']}


def test_default_tier_stated_only_in_the_name_is_recorded():
    high = fix_record(_load(GPT_OSS_HIGH))
    low = fix_record(_load(GPT_OSS_LOW))

    assert (
        high['model_info']['id']
        == low['model_info']['id']
        == ('openai/gpt-oss-120b')
    )
    assert (
        high['model_info']['additional_details']['reasoning_effort'] == 'high'
    )
    assert low['model_info']['additional_details']['reasoning_effort'] == 'low'


def test_settings_leave_the_id_and_zero_speeds_are_dropped():
    original = _load(SONNET)
    fixed = fix_record(original)

    info = fixed['model_info']
    assert info['id'] == 'anthropic/claude-sonnet-4-6'
    assert info['additional_details']['reasoning'] == 'false'
    assert info['additional_details']['reasoning_effort'] == 'low'
    assert info['additional_details']['raw_model_slug'] == (
        'claude-sonnet-4-6-non-reasoning-low-effort'
    )
    assert fixed['evaluation_id'] == original['evaluation_id']
    assert sorted(_results(fixed)) == [
        'artificial_analysis.artificial_analysis_intelligence_index',
        'artificial_analysis.gpqa',
        'artificial_analysis.price_1m_blended_3_to_1',
    ]


def test_bounds_are_the_index_scale_and_open_for_prices_and_speeds():
    results = _results(fix_record(_load(GPT_OSS_HIGH)))

    index = results[
        'artificial_analysis.artificial_analysis_intelligence_index'
    ]
    assert index['metric_config']['max_score'] == 100.0
    assert index['metric_config']['additional_details']['bound_strategy'] == (
        'fixed'
    )
    for name in (
        'artificial_analysis.price_1m_blended_3_to_1',
        'artificial_analysis.median_output_tokens_per_second',
        'artificial_analysis.median_time_to_first_token_seconds',
    ):
        config = results[name]['metric_config']
        assert config['max_score'] == 'Infinity'
        assert config['additional_details']['bound_strategy'] == 'unbounded'
    assert results['artificial_analysis.mmlu_pro']['metric_config'][
        'max_score'
    ] == (1.0)


def test_creator_slug_drift_converges_on_the_registry_org():
    from_aws = fix_record(_load(NOVA_AWS))['model_info']
    from_amazon = fix_record(_load(NOVA_AMAZON))['model_info']

    assert from_aws['id'] == from_amazon['id'] == 'amazon/nova-2-0-lite'
    assert from_aws['developer'] == from_amazon['developer'] == 'amazon'
    for info in (from_aws, from_amazon):
        assert info['additional_details']['reasoning'] == 'true'
        assert info['additional_details']['reasoning_effort'] == 'medium'


def test_zero_benchmark_scores_are_kept():
    fixed = fix_record(_load(NOVA_AMAZON))
    assert _results(fixed)['artificial_analysis.critpt']['score_details'][
        'score'
    ] == (0.0)
    legacy = fix_record(_load(OLMO_LEGACY))
    assert legacy['model_info']['id'] == 'allenai/olmo-3-7b-instruct'
    assert _results(legacy)['artificial_analysis.lcr']['score_details'][
        'score'
    ] == (0.0)


def test_a_record_of_only_unreported_zeros_is_removed():
    assert fix_record(_load(EXAONE_ALL_ZERO)) is None


@pytest.mark.parametrize('relative', ALL)
def test_fix_is_idempotent_and_does_not_mutate(relative):
    record = _load(relative)
    before = json.dumps(record, sort_keys=True)
    fixed = fix_record(record)
    assert json.dumps(record, sort_keys=True) == before
    if fixed is not None:
        assert fix_record(fixed) == fixed


def test_fixed_records_pass_validation(tmp_path):
    data_root = tmp_path / 'data'
    for relative in ALL:
        target = data_root / COLLECTION / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(FIXTURES / relative, target)

    actions = core.plan_collection(data_root, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, data_root, staging)
    core.apply_validation(actions, staging)

    by_old = {Path(a.old_path).name: a for a in actions}
    assert not [a.reason for a in actions if a.action == 'failed']
    assert by_old[Path(EXAONE_ALL_ZERO).name].action == 'delete'
    rewritten = {
        a.new_path.split('/')[2] + '/' + a.new_path.split('/')[3]
        for a in actions
        if a.action == 'rewrite'
    }
    assert rewritten == {
        'openai/gpt-oss-120b',
        'anthropic/claude-sonnet-4-6',
        'amazon/nova-2-0-lite',
        'allenai/olmo-3-7b-instruct',
    }

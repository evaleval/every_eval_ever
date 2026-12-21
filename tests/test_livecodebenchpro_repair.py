"""The one-time repair of published LiveCodeBench Pro records."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.livecodebenchpro.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = (
    Path(__file__).parent / 'fixtures' / 'repair' / 'livecodebenchpro' / 'data'
)
COLLECTION = 'livecodebenchpro'


def _records() -> dict[str, dict]:
    return {
        '/'.join(path.parts[-3:-1]): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


def test_an_endpoint_handle_is_deleted():
    assert fix_record(_records()['ark/ep-20250603132404-cgpjm']) is None


def test_a_platform_prefix_moves_to_inference_platform():
    record = _records()['aliyun/qwen3-next-80b-a3b-thinking']
    fixed = fix_record(record)
    info = fixed['model_info']
    assert info['id'] == 'alibaba/qwen3-next-80b-a3b-thinking'
    assert info['developer'] == 'alibaba'
    assert info['inference_platform'] == 'aliyun'
    assert (
        info['additional_details']['raw_model_id']
        == 'aliyun/qwen3-next-80b-a3b-thinking'
    )
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_a_display_name_developer_becomes_the_registry_org():
    info = fix_record(_records()['z-ai/glm-4.5'])['model_info']
    assert (info['id'], info['developer']) == ('zai/glm-4.5', 'zai')


def test_difficulty_splits_get_registry_benchmark_ids():
    fixed = fix_record(_records()['openai/gpt-oss-120b'])
    assert fixed['model_info']['id'] == 'openai/gpt-oss-120b'
    names = {r['evaluation_name'] for r in fixed['evaluation_results']}
    assert names == {
        'livecodebench-pro-hard',
        'livecodebench-pro-medium',
        'livecodebench-pro-easy',
    }
    for result in fixed['evaluation_results']:
        assert result['metric_config']['additional_details'][
            'raw_evaluation_name'
        ]


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records().values():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        if once is not None:
            assert fix_record(once) == once


def test_the_fixed_records_validate(tmp_path):
    actions = core.plan_collection(DATA, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    assert not [a for a in actions if a.action == 'failed'], [
        a.summary() for a in actions if a.action == 'failed'
    ]
    assert [a.action for a in actions].count('delete') == 1
    paths = {a.new_path.rsplit('/', 1)[0] for a in actions if a.new_path}
    assert 'data/livecodebenchpro/alibaba/qwen3-next-80b-a3b-thinking' in paths
    assert 'data/livecodebenchpro/zai/glm-4.5' in paths

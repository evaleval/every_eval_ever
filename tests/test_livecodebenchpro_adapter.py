"""LiveCodeBench Pro legacy-record migration."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.adapters.livecodebenchpro import adapter

FIXTURES = (
    Path(__file__).parent
    / 'fixtures'
    / 'repair'
    / 'livecodebenchpro'
    / 'data'
    / 'livecodebenchpro'
)


def _legacy(tmp_path: Path, folder: str) -> Path:
    [source] = (FIXTURES / folder).glob('*.json')
    target = tmp_path / source.name
    shutil.copy(source, target)
    return target


@pytest.mark.parametrize(
    'model_info, expected',
    [
        (
            {'id': 'aliyun/qwen3-max', 'developer': 'aliyun'},
            ('alibaba/qwen3-max', 'alibaba', {'inference_platform': 'aliyun'}),
        ),
        (
            {'id': 'z-ai/glm-4.5', 'developer': 'Z.ai'},
            ('zai/glm-4.5', 'zai', {}),
        ),
        (
            {'id': 'openai/gpt-oss-120b', 'developer': 'openai'},
            ('openai/gpt-oss-120b', 'openai', {}),
        ),
        ({'id': 'ark/ep-20250603132404-cgpjm', 'developer': 'ark'}, None),
    ],
)
def test_model_identity(model_info, expected):
    assert adapter.model_identity(model_info) == expected


def test_migration_moves_the_platform_prefix_and_names_registry_splits(
    tmp_path,
):
    path = _legacy(tmp_path, 'aliyun/qwen3-next-80b-a3b-thinking')
    assert adapter.migrate_file(path)
    data = json.loads(path.read_text())
    info = data['model_info']
    assert info['id'] == 'alibaba/qwen3-next-80b-a3b-thinking'
    assert info['developer'] == 'alibaba'
    assert info['inference_platform'] == 'aliyun'
    assert info['additional_details']['raw_model_id'] == (
        'aliyun/qwen3-next-80b-a3b-thinking'
    )
    assert {r['evaluation_name'] for r in data['evaluation_results']} == {
        'livecodebench-pro-hard',
        'livecodebench-pro-medium',
        'livecodebench-pro-easy',
    }


def test_an_endpoint_handle_is_refused(tmp_path):
    path = _legacy(tmp_path, 'ark/ep-20250603132404-cgpjm')
    with pytest.raises(ValueError, match='no attributable model'):
        adapter.migrate_file(path)

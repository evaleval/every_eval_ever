"""The one-time repair of published SciArena records."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.sciarena.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'sciarena' / 'data'
COLLECTION = 'sciarena'


def _records() -> dict[str, dict]:
    return {
        '/'.join(path.parts[-3:-1]): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


@pytest.mark.parametrize(
    'folder, model_id, developer',
    [
        ('zhipu/glm-4.5', 'zai-org/GLM-4.5', 'zai'),
        (
            'anthropic/claude-3-7-sonnet',
            'anthropic/claude-sonnet-3.7',
            'anthropic',
        ),
        (
            'qwen/qwen3-235b-a22b-2507',
            'alibaba/qwen3-235b-a22b-2507',
            'alibaba',
        ),
    ],
)
def test_models_resolve_to_registry_ids(folder, model_id, developer):
    record = _records()[folder]
    fixed = fix_record(record)
    info = fixed['model_info']
    assert info['id'] == model_id
    assert info['developer'] == developer
    assert fixed['evaluation_id'] == record['evaluation_id']


def test_elo_rank_and_cost_have_no_observed_caps():
    for record in _records().values():
        for result in fix_record(record)['evaluation_results']:
            config = result['metric_config']
            assert result['evaluation_name'] == 'sciarena'
            assert 'metric_type' not in config
            kind = config['metric_kind']
            if kind == 'elo':
                assert (config['min_score'], config['max_score']) == (
                    '-Infinity',
                    'Infinity',
                )
            elif kind == 'rank':
                assert config['metric_id'] == 'sciarena.rank'
                assert (config['min_score'], config['max_score']) == (
                    1.0,
                    'Infinity',
                )
            elif kind == 'cost':
                assert config['max_score'] == 'Infinity'


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records().values():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        assert fix_record(once) == once


def test_the_fixed_records_validate(tmp_path):
    actions = core.plan_collection(DATA, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    assert not [a for a in actions if a.action == 'failed'], [
        a.summary() for a in actions if a.action == 'failed'
    ]
    paths = {a.new_path.rsplit('/', 1)[0] for a in actions if a.new_path}
    assert 'data/sciarena/zai-org/GLM-4.5' in paths

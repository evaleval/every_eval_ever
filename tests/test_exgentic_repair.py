"""The one-time repair of published Exgentic records."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.exgentic.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'exgentic' / 'data'
COLLECTION = 'exgentic'


def _records() -> dict[str, dict]:
    return {
        str(path.relative_to(DATA)): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


def test_id_takes_the_hf_namespace_and_developer_the_registry_org():
    seen = {}
    for record in _records().values():
        info = fix_record(record)['model_info']
        seen[info['id']] = info['developer']
    assert seen == {
        'moonshotai/Kimi-K2.5': 'moonshotai',
        'deepseek-ai/DeepSeek-V3.2': 'deepseek',
    }


def test_results_name_their_metric_and_lose_the_scrape_time():
    for record in _records().values():
        fixed = fix_record(record)
        assert fixed['evaluation_id'] == record['evaluation_id']
        for result in fixed['evaluation_results']:
            assert (
                result['metric_config']['metric_id'] == 'exgentic.success_rate'
            )
            assert result['metric_config']['metric_name'] == 'Success rate'
            assert 'evaluation_timestamp' not in result


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records().values():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        assert fix_record(once) == once


def test_daily_republications_converge_and_the_fix_validates(tmp_path):
    actions = core.plan_collection(DATA, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    kimi = sorted(a.action for a in actions if '/moonshot/' in a.old_path)
    assert kimi == ['delete', 'delete', 'rewrite']
    rewrites = [a for a in actions if a.action == 'rewrite']
    assert {a.new_path.split('/')[2] for a in rewrites} == {
        'moonshotai',
        'deepseek-ai',
    }
    assert not [a for a in actions if a.action == 'failed']

"""The one-time repair of published LM-Harmony records."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from every_eval_ever.adapters.lm_harmony.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'lm_harmony' / 'data'
COLLECTION = 'lm-harmony'


def _records() -> dict[str, dict]:
    return {
        str(path.relative_to(DATA)): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


def test_developer_is_the_registry_org_of_the_namespace():
    for path, record in _records().items():
        fixed = fix_record(record)
        assert fixed['model_info']['id'] == record['model_info']['id']
        assert fixed['evaluation_id'] == record['evaluation_id']
        if '/Qwen/' in path:
            assert fixed['model_info']['developer'] == 'alibaba'
        else:
            # A deferred fold: kept as the registry resolves it today.
            assert fixed['model_info']['developer'] == 'openai-community'


def test_a_record_without_a_namespace_is_removed():
    record = copy.deepcopy(next(iter(_records().values())))
    record['model_info']['id'] = 'flat-model'
    record['model_info']['additional_details']['source_model_string'] = (
        'flat-model'
    )
    assert fix_record(record) is None


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records().values():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        assert fix_record(once) == once


def test_cron_restamped_copies_converge_and_the_fix_validates(tmp_path):
    actions = core.plan_collection(DATA, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    by_model = {}
    for action in actions:
        by_model.setdefault(action.old_path.split('/')[3], []).append(
            action.action
        )
    assert sorted(by_model['Qwen1.5-1.8B-Chat']) == ['delete', 'rewrite']
    assert by_model['gpt2-large'] == ['unchanged']
    assert not [a for a in actions if a.action == 'failed']

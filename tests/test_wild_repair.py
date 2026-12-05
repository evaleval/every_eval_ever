"""The one-time repair of published WILD records."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from every_eval_ever.adapters.wild.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

DATA = Path(__file__).parent / 'fixtures' / 'repair' / 'wild' / 'data'
COLLECTION = 'wild'


def _records() -> dict[str, dict]:
    return {
        str(path.relative_to(DATA)): core.upgrade_legacy(
            json.loads(path.read_text('utf-8'))
        )
        for path in sorted((DATA / COLLECTION).glob('*/*/*.json'))
    }


def test_developer_is_the_registry_org():
    developers = {
        path.split('/')[1]: fix_record(record)['model_info']['developer']
        for path, record in _records().items()
    }
    assert developers == {
        'Qwen': 'alibaba',
        'meta-llama': 'meta',
        'meta': 'meta',
    }


def test_ids_are_unchanged_and_an_unattributable_model_is_removed():
    for record in _records().values():
        fixed = fix_record(record)
        assert fixed['model_info']['id'] == record['model_info']['id']
        assert fixed['evaluation_id'] == record['evaluation_id']
    record = copy.deepcopy(next(iter(_records().values())))
    record['model_info']['id'] = 'entirely-novel-model'
    record['model_info']['additional_details']['wild_model_id'] = (
        'entirely-novel-model'
    )
    assert fix_record(record) is None


def test_the_fix_is_idempotent_and_does_not_mutate_its_input():
    for record in _records().values():
        before = json.dumps(record, sort_keys=True)
        once = fix_record(record)
        assert json.dumps(record, sort_keys=True) == before
        assert fix_record(once) == once


def test_the_meta_llama_copy_converges_on_meta_and_the_fix_validates(tmp_path):
    actions = core.plan_collection(DATA, COLLECTION)
    staging = tmp_path / 'staging'
    core.stage(actions, DATA, staging)
    core.apply_validation(actions, staging)
    outcome = {a.old_path.split('/')[2]: a for a in actions}
    assert outcome['meta'].action == 'unchanged'
    assert outcome['meta-llama'].action == 'delete'
    assert (
        outcome['meta-llama'].reason
        == f'duplicate of {outcome["meta"].old_path}'
    )
    assert outcome['Qwen'].action == 'rewrite'
    assert outcome['Qwen'].new_path.startswith(
        'data/wild/Qwen/Qwen2.5-7B-Instruct/'
    )

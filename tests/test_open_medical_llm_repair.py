"""One-time repair of published Open Medical-LLM records, on real published records."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from every_eval_ever.adapters.open_medical_llm.repair import fix_record
from every_eval_ever.tools.repair_normalization import core

FIXTURES = Path(__file__).parent / 'fixtures' / 'repair' / 'open_medical_llm'

AYA = (
    'data/open-medical-llm/CohereLabs/aya-23-8B/'
    '7060ad48-6bae-40ae-992b-9b09274e4231.json'
)


def _load(path: str) -> dict:
    return json.loads((FIXTURES / path).read_text(encoding='utf-8'))


def test_developer_is_the_registry_org_of_the_resolved_id():
    original = _load(AYA)
    assert original['model_info']['developer'] == 'CohereForAI'
    fixed = fix_record(original)
    info = fixed['model_info']
    assert info['id'] == 'CohereLabs/aya-23-8B'
    assert info['developer'] == 'cohere'
    assert info['additional_details']['raw_developer'] == 'CohereForAI'
    assert fixed['evaluation_id'] == original['evaluation_id']


def test_the_repair_is_idempotent_and_does_not_mutate():
    record = _load(AYA)
    before = copy.deepcopy(record)
    once = fix_record(record)
    assert record == before
    assert fix_record(once) == once


def test_repaired_records_pass_validation(tmp_path):
    shutil.copytree(FIXTURES / 'data', tmp_path / 'data')
    data_root = tmp_path / 'data'
    actions = core.plan_collection(
        data_root, 'open-medical-llm', fixer=fix_record
    )
    staging = tmp_path / 'staging'
    core.stage(actions, data_root, staging)
    core.apply_validation(actions, staging)
    assert [a.reason for a in actions if a.action == 'failed'] == []
    assert [a.action for a in actions] == ['rewrite']

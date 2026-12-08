"""The one-time normalization repair: planning, de-duplication, staging, commit batching."""

from __future__ import annotations

import copy
import importlib
import json
import shutil
from pathlib import Path

import pytest

from every_eval_ever.tools.repair_normalization import core, fixes, hub

FIXTURE = (
    Path(__file__).parent / 'data' / '98ea850e-7019-4728-a558-8b1819ec47c2.json'
)
COLLECTION = 'hfopenllm_v2'
OLD_UUID = '98ea850e-7019-4728-a558-8b1819ec47c2'


def _tree(tmp_path: Path, records: dict[str, dict]) -> Path:
    data_root = tmp_path / 'data'
    for repo_path, record in records.items():
        target = tmp_path / repo_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record), encoding='utf-8')
    return data_root


def _record() -> dict:
    return json.loads(FIXTURE.read_text(encoding='utf-8'))


def _path(uuid: str = OLD_UUID, dev: str = 'TencentARC') -> str:
    return f'data/{COLLECTION}/{dev}/LLaMA-Pro-8B-Instruct/{uuid}.json'


def test_every_registered_collection_has_a_fixer_module():
    for collection, module_name in core.COLLECTION_REPAIRS.items():
        module = importlib.import_module(module_name)
        assert callable(module.fix_record), collection


def test_legacy_records_are_upgraded_without_invented_values():
    upgraded = core.upgrade_legacy(_record())
    details = upgraded['model_info']['additional_details']
    assert upgraded['schema_version'] != '0.2.0'
    assert details['deployment_type'] == 'unknown'
    assert details['model_availability'] == 'unknown'
    assert 'inference_platform' not in upgraded['model_info']
    assert core.upgrade_legacy(upgraded) == upgraded


def test_an_unchanged_record_is_left_alone(tmp_path):
    record = core.upgrade_legacy(_record())
    data_root = _tree(tmp_path, {_path(): record})
    actions = core.plan_collection(data_root, COLLECTION, fixer=lambda r: r)
    assert [a.action for a in actions] == ['unchanged']


def test_a_changed_record_moves_to_a_fresh_uuid_with_its_sidecar(tmp_path):
    record = core.upgrade_legacy(_record())
    record['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': _path().replace('.json', '_samples.jsonl'),
    }
    data_root = _tree(tmp_path, {_path(): record})
    (tmp_path / _path().replace('.json', '_samples.jsonl')).write_text('{}\n')

    def fixer(r):
        out = copy.deepcopy(r)
        out['model_info']['developer'] = 'tencent'
        return out

    [action] = core.plan_collection(data_root, COLLECTION, fixer=fixer)
    assert action.action == 'rewrite'
    assert action.new_path != _path()
    assert OLD_UUID not in action.new_path
    [(old_sidecar, new_sidecar)] = action.sidecars.items()
    assert old_sidecar.endswith(f'{OLD_UUID}_samples.jsonl')
    assert (
        action.record['detailed_evaluation_results']['file_path'] == new_sidecar
    )

    staging = tmp_path / 'staging'
    core.stage([action], data_root, staging)
    assert (staging / action.new_path).is_file()
    assert (staging / new_sidecar).is_file()


def test_a_record_the_fixer_drops_is_deleted_with_its_sidecars(tmp_path):
    data_root = _tree(tmp_path, {_path(): core.upgrade_legacy(_record())})
    (tmp_path / _path().replace('.json', '_traces.jsonl')).write_text('{}\n')
    [action] = core.plan_collection(data_root, COLLECTION, fixer=lambda r: None)
    assert action.action == 'delete'
    assert action.delete_sidecars == [_path().replace('.json', '_traces.jsonl')]


def test_unrepairable_records_are_left_in_place(tmp_path):
    data_root = _tree(tmp_path, {_path(): _record()})

    def fixer(r):
        raise core.Unrepairable('needs the source')

    [action] = core.plan_collection(data_root, COLLECTION, fixer=fixer)
    assert action.action == 'failed'
    assert 'needs the source' in action.reason


def test_duplicates_that_converge_after_the_fix_keep_the_earliest(tmp_path):
    early = core.upgrade_legacy(_record())
    late = copy.deepcopy(early)
    early['retrieved_timestamp'] = '100'
    late['retrieved_timestamp'] = '200'
    late['evaluation_id'] = 'another-id'
    other = 'aaaaaaaa-1111-4111-8111-111111111111'
    data_root = _tree(
        tmp_path, {_path(): late, _path(other, dev='tencentarc-old'): early}
    )
    actions = {
        a.old_path: a
        for a in core.plan_collection(data_root, COLLECTION, fixer=lambda r: r)
    }
    assert actions[_path(other, dev='tencentarc-old')].action == 'unchanged'
    assert actions[_path()].action == 'delete'
    assert 'duplicate of' in actions[_path()].reason


def test_cron_stamps_do_not_make_two_records_different():
    a = core.upgrade_legacy(_record())
    b = copy.deepcopy(a)
    b['source_metadata'].setdefault('additional_details', {})[
        'cron_run_date'
    ] = '2026-01-01'
    assert core.content_key(a) == core.content_key(b)


def test_validation_failures_keep_the_original(tmp_path):
    record = core.upgrade_legacy(_record())
    data_root = _tree(tmp_path, {_path(): record})

    def breaks_it(r):
        out = copy.deepcopy(r)
        out['model_info']['developer'] = 'tencent'
        out['evaluation_results'][0]['score_details']['score'] = 'not a number'
        return out

    actions = core.plan_collection(data_root, COLLECTION, fixer=breaks_it)
    staging = tmp_path / 'staging'
    core.stage(actions, data_root, staging)
    core.apply_validation(actions, staging)
    assert actions[0].action == 'failed'
    assert actions[0].reason.startswith('validation:')


def test_commit_batches_never_split_a_record(tmp_path):
    record = core.upgrade_legacy(_record())
    actions = []
    for i in range(5):
        action = core.RecordAction(
            COLLECTION,
            _path(f'{i:08d}-0000-4000-8000-000000000000'),
            'rewrite',
            record=record,
        )
        action.new_path = _path(f'{i:08d}-1111-4111-8111-111111111111')
        (tmp_path / action.new_path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / action.new_path).write_text('{}')
        actions.append(action)

    class FakeApi:
        def __init__(self):
            self.commits = []

        def create_commit(self, operations, **kwargs):
            self.commits.append(operations)

        def file_exists(self, **kwargs):
            return True

    api = FakeApi()
    assert hub.commit(api, 'x/y', actions, tmp_path, ops_per_commit=3) == 5
    for operations in api.commits:
        assert len(operations) == 2  # one add, one delete: the same record


def test_peel_run_settings_is_idempotent_and_keeps_the_raw_id():
    record = core.upgrade_legacy(_record())
    record['model_info']['id'] = 'openai/gpt-oss-120b-high'
    once = fixes.peel_run_settings(record)
    assert once['model_info']['id'] == 'openai/gpt-oss-120b'
    details = once['model_info']['additional_details']
    assert details['reasoning_effort'] == 'high'
    assert details['raw_model_id'] == 'openai/gpt-oss-120b-high'
    assert fixes.peel_run_settings(once) == once


def test_canonicalize_developer_is_idempotent():
    record = core.upgrade_legacy(_record())
    record['model_info']['developer'] = 'Qwen'
    once = fixes.canonicalize_developer(record)
    assert once['model_info']['developer'] == 'alibaba'
    assert fixes.canonicalize_developer(once) == once


@pytest.mark.parametrize(
    'name,expected',
    [
        ('openai/GPT-J-6B', 'EleutherAI/GPT-J-6B'),
        ('google/Palmyra-X-43B', 'Writer/Palmyra-X-43B'),
    ],
)
def test_reattribute_bare_name_fixes_lookalike_families(name, expected):
    record = core.upgrade_legacy(_record())
    record['model_info']['id'] = name
    fixed = fixes.reattribute_bare_name(record)
    assert fixed['model_info']['id'] == expected
    assert fixes.reattribute_bare_name(fixed) == fixed


def test_the_cli_dry_run_writes_a_report_and_commits_nothing(
    tmp_path, monkeypatch
):
    from every_eval_ever.tools.repair_normalization import __main__ as cli

    record = core.upgrade_legacy(_record())
    data_root = _tree(tmp_path / 'mirror', {_path(): record})
    monkeypatch.setattr(core, 'load_fixer', lambda c: lambda r: r)
    report = tmp_path / 'report.json'
    code = cli.main(
        [
            '--collection',
            COLLECTION,
            '--local-data',
            str(data_root),
            '--workdir',
            str(tmp_path / 'work'),
            '--report',
            str(report),
        ]
    )
    assert code == 0
    assert json.loads(report.read_text())['counts'] == {
        COLLECTION: {'unchanged': 1}
    }
    shutil.rmtree(tmp_path / 'work')


def test_moved_sidecar_rows_follow_the_corrected_model_id(tmp_path):
    import hashlib

    record = core.upgrade_legacy(_record())
    sidecar = _path().replace('.json', '_samples.jsonl')
    record['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': sidecar,
        'checksum': 'stale',
    }
    data_root = _tree(tmp_path, {_path(): record})
    (tmp_path / sidecar).write_text(
        json.dumps({'model_id': 'TencentARC/LLaMA-Pro-8B-Instruct', 'x': 1})
        + '\n'
    )

    def fixer(r):
        out = copy.deepcopy(r)
        out['model_info']['id'] = 'tencent/LLaMA-Pro-8B-Instruct'
        return out

    [action] = core.plan_collection(data_root, COLLECTION, fixer=fixer)
    staging = tmp_path / 'staging'
    core.stage([action], data_root, staging)
    [new_sidecar] = action.sidecars.values()
    content = (staging / new_sidecar).read_bytes()
    assert json.loads(content)['model_id'] == 'tencent/LLaMA-Pro-8B-Instruct'
    detailed = action.record['detailed_evaluation_results']
    assert detailed['checksum'] == hashlib.sha256(content).hexdigest()


def test_leave_in_place_is_flagged_not_failed(tmp_path):
    data_root = _tree(tmp_path, {_path(): _record()})

    def fixer(r):
        raise core.LeaveInPlace('maybe the host is the developer')

    [action] = core.plan_collection(data_root, COLLECTION, fixer=fixer)
    assert action.action == 'flagged'


def test_legacy_judges_get_the_deployment_axes():
    record = _record()
    record['evaluation_results'][0].setdefault('metric_config', {})[
        'llm_scoring'
    ] = {'judges': [{'model_info': {'id': 'openai/gpt-4o', 'name': 'gpt-4o'}}]}
    upgraded = core.upgrade_legacy(record)
    judge = upgraded['evaluation_results'][0]['metric_config']['llm_scoring'][
        'judges'
    ][0]
    assert (
        judge['model_info']['additional_details']['deployment_type']
        == 'unknown'
    )


def test_a_bare_sidecar_file_name_follows_the_move_and_odd_separators_survive(
    tmp_path,
):
    record = core.upgrade_legacy(_record())
    sidecar = _path().replace('.json', '_samples.jsonl')
    record['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': f'{OLD_UUID}_samples.jsonl',
    }
    data_root = _tree(tmp_path, {_path(): record})
    row = {'model_id': 'TencentARC/LLaMA-Pro-8B-Instruct', 'text': 'a b\x85c'}
    (tmp_path / sidecar).write_text(json.dumps(row, ensure_ascii=False) + '\n')

    def fixer(r):
        out = copy.deepcopy(r)
        out['model_info']['id'] = 'tencent/LLaMA-Pro-8B-Instruct'
        return out

    [action] = core.plan_collection(data_root, COLLECTION, fixer=fixer)
    [new_sidecar] = action.sidecars.values()
    assert (
        action.record['detailed_evaluation_results']['file_path'] == new_sidecar
    )
    core.stage([action], data_root, tmp_path / 'staging')
    staged = json.loads((tmp_path / 'staging' / new_sidecar).read_text())
    assert staged['text'] == 'a b\x85c'
    assert staged['model_id'] == 'tencent/LLaMA-Pro-8B-Instruct'


def test_a_dedupe_view_ignores_provenance_that_changes_per_republication(
    tmp_path,
):
    early = core.upgrade_legacy(_record())
    late = copy.deepcopy(early)
    early['retrieved_timestamp'] = '100'
    late['retrieved_timestamp'] = '200'
    late['evaluation_id'] = 'another-id'
    early['model_info']['additional_details'] = {'commit': 'aaa'}
    late['model_info']['additional_details'] = {'commit': 'bbb'}
    other = 'aaaaaaaa-1111-4111-8111-111111111111'
    data_root = _tree(tmp_path, {_path(): late, _path(other): early})

    def view(record):
        out = copy.deepcopy(record)
        out['model_info'].pop('additional_details')
        return out

    plain = core.plan_collection(data_root, COLLECTION, fixer=lambda r: r)
    assert [a.action for a in plain].count('delete') == 0
    viewed = {
        a.old_path: a
        for a in core.plan_collection(
            data_root, COLLECTION, fixer=lambda r: r, dedupe_view=view
        )
    }
    assert viewed[_path(other)].action == 'unchanged'
    assert viewed[_path()].action == 'delete'


def test_copies_stored_at_two_schema_versions_compare_equal():
    from every_eval_ever.tools.migrate_v040 import migrate_aggregate

    stored = core.upgrade_legacy(_record())
    assert stored['schema_version'] == core.FIXER_SCHEMA_VERSION
    assert core.content_key(stored) == core.content_key(
        migrate_aggregate(stored)
    )

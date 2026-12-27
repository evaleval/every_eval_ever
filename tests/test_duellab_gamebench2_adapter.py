import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.duellab_gamebench2 import adapter
from every_eval_ever.validate import validate_file

FIXTURES = Path(__file__).parent / 'data' / 'duellab_gamebench2'
REVISION = '88086344c4ed0669dcbc298c49272463c58a2163'


def _read_json(name: str):
    return json.loads((FIXTURES / name).read_text(encoding='utf-8'))


@pytest.fixture
def payload():
    return _read_json('reasoning-variants.json')


def _convert(payload, registry_models):
    release = {
        'public_release_id': payload['public_release_id'],
        'revision': REVISION,
        'source_file': adapter.source_url(
            REVISION, 'leaderboard/reasoning-variants.json'
        ),
    }
    return adapter.convert_release(
        payload, release, registry_models, '1234567890.0'
    )


@pytest.fixture
def converted(payload):
    return _convert(payload, _read_json('registry_models.json'))


def _by_name(converted):
    return {log.model_info.name: log for log, _, _ in converted.records}


def _scores(log):
    return {
        result.evaluation_name: result.score_details.score
        for result in log.evaluation_results
    }


def test_ranked_rows_become_logs_and_provisional_rows_exclusions(converted):
    assert converted.total_records == 4
    assert len(converted.records) == 3
    assert not converted.failures
    (exclusion,) = converted.exclusions
    assert exclusion.source_record['ranking_status'] == 'provisional'


def test_a_log_carries_the_overall_and_per_game_scores(payload, converted):
    row = payload['rows'][0]
    log = _by_name(converted)[row['model_display_name']]
    scores = _scores(log)

    assert log.evaluation_id == (
        f'duellab-gamebench-2/{payload["public_release_id"]}/'
        f'{row["canonical_public_row_identity"]}'
    )
    assert scores['duellab-gamebench-2/overall'] == row['score']
    assert (
        scores['duellab-gamebench-2/go']
        == row['headline_games']['GB2-01']['score']
    )
    assert len(scores) == 1 + len(row['headline_games'])
    details = log.evaluation_results[0].score_details.details
    assert json.loads(details['rank']) == row['rank'] == 1
    generation = log.evaluation_results[0].generation_config
    assert (
        generation.additional_details['reasoning_setting']
        == (row['reasoning_level'])
    )


def test_registry_matches_set_the_model_id(converted):
    (log, developer, model) = next(
        bundle
        for bundle in converted.records
        if bundle[0].model_info.name == 'Claude Fable 5.2'
    )
    assert log.model_info.id == 'anthropic/claude-fable-5.2'
    assert (developer, model) == ('anthropic', 'claude-fable-5.2')
    assert log.model_info.additional_details['model_availability'] == 'unknown'


def test_a_model_the_registry_lacks_keeps_its_source_id(converted):
    log = _by_name(converted)['GPT-6.3 Astra']

    assert log.model_info.id == 'openai/gpt-6.3-astra'
    assert log.model_info.additional_details['model_registry_id'] == (
        'unverified'
    )


def test_a_route_price_suffix_is_not_part_of_the_model_id(payload):
    row = next(
        r for r in payload['rows'] if r['model_display_name'].startswith('Ling')
    )
    assert adapter.fallback_model_id(row) == 'inclusionai/ling-3.2-flash'


def test_records_name_the_pinned_source_and_licence(converted):
    log = converted.records[0][0]
    details = log.source_metadata.additional_details

    assert details['source_revision'] == REVISION
    assert REVISION in details['source_file']
    assert details['license'] == 'MIT'


def test_namespace_spellings_are_unified():
    casing = adapter.namespace_casing(
        ['Qwen/a', 'Qwen/b', 'qwen/c', 'zai/d', 'ZAI/e']
    )
    assert adapter.with_namespace_casing('qwen/c', casing) == 'Qwen/c'
    assert adapter.with_namespace_casing('ZAI/e', casing) == 'zai/e'


def test_exported_logs_validate(converted, tmp_path):
    paths = adapter.export(
        converted.records, tmp_path / 'data' / adapter.COLLECTION
    )

    assert len(paths) == 3
    for path in paths:
        report = validate_file(path)
        assert report.valid, report.errors

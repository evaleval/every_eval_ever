"""Focused coverage for the scoped validator rules retained from PR #194."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft7Validator
from pydantic import ValidationError

from every_eval_ever.converters import (
    SCHEMA_VERSION as CONVERTER_SCHEMA_VERSION,
)
from every_eval_ever.eval_types import (
    DetailedEvaluationResults,
    ModelInfo,
)
from every_eval_ever.helpers import SCHEMA_VERSION as ADAPTER_SCHEMA_VERSION
from every_eval_ever.schema import get_schema_version, schema_json
from every_eval_ever.validate import (
    check_model_identity_path,
    check_path_structure,
    check_score_metadata,
    validate_aggregate,
    validate_instance_file,
)
from every_eval_ever.validate import (
    main as validate_main,
)

UUID = '550e8400-e29b-41d4-a716-446655440000'
AGGREGATE_REPO_PATH = f'data/bench/dev/model/{UUID}.json'
COMPANION_REPO_PATH = f'flat/objects/{UUID[:2]}/{UUID[2:4]}/{UUID}_items.jsonl'
LEGACY_COMPANION_REPO_PATH = f'data/bench/dev/model/{UUID}_samples.jsonl'
CURRENT_SCHEMA_VERSION = get_schema_version()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def test_schema_versions_are_consistent():
    assert ADAPTER_SCHEMA_VERSION == CURRENT_SCHEMA_VERSION
    assert CONVERTER_SCHEMA_VERSION == CURRENT_SCHEMA_VERSION
    assert (
        schema_json('instance_level_eval.schema.json')['version']
        == CURRENT_SCHEMA_VERSION
    )


def valid_aggregate() -> dict:
    return {
        'schema_version': CURRENT_SCHEMA_VERSION,
        'evaluation_id': 'bench/dev_model/123',
        'retrieved_timestamp': '123',
        'source_metadata': {
            'source_type': 'evaluation_run',
            'source_organization_name': 'Test',
            'evaluator_relationship': 'third_party',
        },
        'eval_library': {'name': 'unknown', 'version': 'unknown'},
        'model_info': {
            'name': 'model',
            'id': 'dev/model',
            'additional_details': {
                'deployment_type': 'unknown',
                'model_availability': 'unknown',
            },
        },
        'evaluation_results': [
            {
                'evaluation_name': 'bench',
                'source_data': {
                    'dataset_name': 'bench',
                    'source_type': 'other',
                },
                'metric_config': {
                    'lower_is_better': False,
                    'score_type': 'binary',
                },
                'score_details': {'score': 1.0},
            }
        ],
    }


def write_aggregate(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / UUID / f'{UUID}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


def valid_sample() -> dict:
    return {
        'schema_version': CURRENT_SCHEMA_VERSION,
        'run_uuid': UUID,
        'evaluation_id': valid_aggregate()['evaluation_id'],
        'model_id': valid_aggregate()['model_info']['id'],
        'evaluation_name': 'bench',
        'sample_id': 'sample-1',
        'interaction_type': 'single_turn',
        'input': {'raw': 'question', 'reference': ['answer']},
        'output': {'raw': ['answer']},
        'answer_attribution': [
            {
                'source': 'output.raw',
                'extracted_value': 'answer',
                'extraction_method': 'exact_match',
                'is_terminal': True,
            }
        ],
        'evaluation': {'score': 1.0},
    }


def write_samples(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / UUID / f'{UUID}_items.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(f'{json.dumps(row)}\n' for row in rows),
        encoding='utf-8',
    )
    return path


def test_path_components_cannot_use_reserved_data_name():
    for repo_path in (
        f'data/data/dev/model/{UUID}.json',
        f'data/bench/data/model/{UUID}.json',
        f'data/bench/dev/data/{UUID}.json',
    ):
        errors = check_path_structure(repo_path)
        assert len(errors) == 1
        assert 'reserved datastore name' in errors[0]


def test_path_components_reject_nonportable_windows_names():
    for component in ('bad:name', 'CON', 'model.', 'bad\x01name'):
        repo_path = f'data/bench/dev/{component}/{UUID}.json'
        errors = check_path_structure(repo_path)
        assert len(errors) == 1
        assert 'portable filesystem names' in errors[0]


def validate_data(
    tmp_path: Path,
    data: dict,
    *,
    available_files: set[str] | None = None,
    repo_files: dict[str, str] | None = None,
):
    available = available_files or {AGGREGATE_REPO_PATH}
    if repo_files is None:
        repo_files = (
            {COMPANION_REPO_PATH: ''}
            if COMPANION_REPO_PATH in available
            else {}
        )
    return validate_aggregate(
        write_aggregate(tmp_path, data),
        repo_path=AGGREGATE_REPO_PATH,
        available_files=available,
        read_repo_file=repo_files.__getitem__,
        run_semantic_checks=True,
    )


def test_path_structure_accepts_only_datastore_file_conventions():
    assert check_path_structure(AGGREGATE_REPO_PATH) == []
    assert check_path_structure(COMPANION_REPO_PATH) == []
    assert check_path_structure(f'data/bench/dev/model/{UUID}.jsonl')
    assert check_path_structure(f'data/bench/dev/model/{UUID}_samples.json')
    assert check_path_structure(f'data/bench/sub/dev/model/{UUID}.json')
    assert check_path_structure(f'/data/bench/dev/model/{UUID}.json')
    assert check_path_structure(f'data/bench/../model/{UUID}.json')
    assert check_path_structure(f'data/bench/dev/model/{UUID}_Samples.jsonl')


def test_companion_check_uses_declared_path(tmp_path):
    samples_text = json.dumps(valid_sample()) + '\n'
    data = valid_aggregate()
    data['run_uuid'] = UUID
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': 'different_items.jsonl',
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': _text_sha256(samples_text),
    }
    report = validate_data(
        tmp_path,
        data,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        repo_files={COMPANION_REPO_PATH: samples_text},
    )
    assert report.valid is False
    assert any(
        'different_items.jsonl' in error['msg'] for error in report.errors
    )


def test_companion_check_accepts_existing_declared_repository_path(tmp_path):
    samples_text = json.dumps(valid_sample()) + '\n'
    data = valid_aggregate()
    data['run_uuid'] = UUID
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': COMPANION_REPO_PATH,
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': _text_sha256(samples_text),
    }
    report = validate_data(
        tmp_path,
        data,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        repo_files={COMPANION_REPO_PATH: samples_text},
    )
    assert report.valid is True, report.errors


def test_companion_rows_split_only_on_newlines(tmp_path):
    # JSON allows a raw U+2028 inside strings; it must not end a JSONL row.
    sample = valid_sample()
    sample['output']['raw'] = ['line one\u2028line two']
    samples_text = json.dumps(sample, ensure_ascii=False) + '\n'
    data = valid_aggregate()
    data['run_uuid'] = UUID
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': COMPANION_REPO_PATH,
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': _text_sha256(samples_text),
    }
    report = validate_data(
        tmp_path,
        data,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        repo_files={COMPANION_REPO_PATH: samples_text},
    )
    assert report.valid is True, report.errors


def test_aggregate_requires_tag_when_samples_sibling_exists(tmp_path):
    data = valid_aggregate()
    data['schema_version'] = '0.3.0'
    report = validate_data(
        tmp_path,
        data,
        available_files={AGGREGATE_REPO_PATH, LEGACY_COMPANION_REPO_PATH},
    )

    assert report.valid is False
    assert any(
        'detailed_evaluation_results is required' in error['msg']
        for error in report.errors
    )


def test_companion_must_use_full_path_same_folder_and_uuid(tmp_path):
    other_uuid = '550e8400-e29b-41d4-a716-446655440001'
    for reference in (
        f'{UUID}_items.jsonl',
        f'flat/objects/{other_uuid[:2]}/{other_uuid[2:4]}/{other_uuid}_items.jsonl',
        f'flat/objects/aa/bb/{UUID}_items.jsonl',
        f'data/bench/dev/model/{UUID}_samples.jsonl',
    ):
        data = valid_aggregate()
        data['run_uuid'] = UUID
        data['detailed_evaluation_results'] = {
            'format': 'jsonl',
            'file_path': reference,
            'item_score_type': 'binary',
            'hash_algorithm': 'sha256',
            'checksum': '0' * 64,
        }
        report = validate_data(tmp_path, data)

        assert report.valid is False
        assert any(
            'expected exactly' in error['msg']
            or '_samples.jsonl' in error['msg']
            for error in report.errors
        )


def test_pair_ids_and_total_rows_must_match(tmp_path):
    sample = valid_sample()
    sample['run_uuid'] = '550e8400-e29b-41d4-a716-446655440001'
    sample['model_id'] = 'different/model'
    samples_text = f'{json.dumps(sample)}\n'
    data = valid_aggregate()
    data['run_uuid'] = UUID
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': COMPANION_REPO_PATH,
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': _text_sha256(samples_text),
        'total_rows': 2,
    }

    report = validate_data(
        tmp_path,
        data,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        repo_files={COMPANION_REPO_PATH: samples_text},
    )

    assert report.valid is False
    messages = [error['msg'] for error in report.errors]
    assert any('run_uuid' in message for message in messages)
    assert any('samples model_id' in message for message in messages)
    assert any('total_rows' in error['loc'] for error in report.errors)


def test_samples_requires_aggregate_that_points_back(tmp_path):
    sample_path = write_samples(tmp_path, [valid_sample()])
    report = validate_instance_file(
        sample_path,
        repo_path=COMPANION_REPO_PATH,
        available_files={COMPANION_REPO_PATH},
        read_repo_file={}.get,
        aggregates_by_run_uuid={},
        run_semantic_checks=True,
    )
    assert report.valid is False
    assert any(
        'requires a referencing aggregate' in error['msg']
        for error in report.errors
    )

    aggregate = valid_aggregate()
    aggregate['run_uuid'] = UUID
    report = validate_instance_file(
        sample_path,
        repo_path=COMPANION_REPO_PATH,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        read_repo_file={
            AGGREGATE_REPO_PATH: json.dumps(aggregate),
        }.__getitem__,
        aggregates_by_run_uuid={UUID: [AGGREGATE_REPO_PATH]},
        run_semantic_checks=True,
    )
    assert report.valid is False
    assert any(
        'must declare detailed_evaluation_results' in error['msg']
        for error in report.errors
    )

    aggregate['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': COMPANION_REPO_PATH,
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': hashlib.sha256(sample_path.read_bytes()).hexdigest(),
        'total_rows': 1,
    }
    report = validate_instance_file(
        sample_path,
        repo_path=COMPANION_REPO_PATH,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        read_repo_file={
            AGGREGATE_REPO_PATH: json.dumps(aggregate),
        }.__getitem__,
        aggregates_by_run_uuid={UUID: [AGGREGATE_REPO_PATH]},
        run_semantic_checks=True,
    )
    assert report.valid is True, report.errors


def test_samples_reject_aggregate_pointing_to_another_full_path(tmp_path):
    sample_path = write_samples(tmp_path, [valid_sample()])
    other_uuid = '550e8400-e29b-41d4-a716-446655440001'
    aggregate = valid_aggregate()
    aggregate['run_uuid'] = UUID
    aggregate['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': f'flat/objects/{other_uuid[:2]}/{other_uuid[2:4]}/{other_uuid}_items.jsonl',
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': '0' * 64,
        'total_rows': 1,
    }

    report = validate_instance_file(
        sample_path,
        repo_path=COMPANION_REPO_PATH,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        read_repo_file={
            AGGREGATE_REPO_PATH: json.dumps(aggregate),
        }.__getitem__,
        aggregates_by_run_uuid={UUID: [AGGREGATE_REPO_PATH]},
        run_semantic_checks=True,
    )

    assert report.valid is False
    assert any('expected exactly' in error['msg'] for error in report.errors)


def test_companion_check_supports_bot_file_lookup(tmp_path):
    class BotFileLookup:
        def __contains__(self, path: object) -> bool:
            return path == COMPANION_REPO_PATH

    samples_text = json.dumps(valid_sample()) + '\n'
    data = valid_aggregate()
    data['run_uuid'] = UUID
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': COMPANION_REPO_PATH,
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': _text_sha256(samples_text),
    }
    report = validate_aggregate(
        write_aggregate(tmp_path, data),
        repo_path=AGGREGATE_REPO_PATH,
        available_files=BotFileLookup(),
        read_repo_file=lambda path: samples_text,
        run_semantic_checks=True,
    )

    assert report.valid is True, report.errors


def test_companion_check_enforces_companion_path_convention(tmp_path):
    data = valid_aggregate()
    data['run_uuid'] = UUID
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': 'details.jsonl',
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': '0' * 64,
    }
    report = validate_data(
        tmp_path,
        data,
        available_files={
            AGGREGATE_REPO_PATH,
            'data/bench/dev/model/details.jsonl',
        },
    )

    assert report.valid is False
    assert any('expected exactly' in error['msg'] for error in report.errors)


def test_companion_check_rejects_absolute_and_parent_paths(tmp_path):
    for file_path in (
        '/tmp/details.jsonl',
        '../details.jsonl',
        r'C:\tmp\details.jsonl',
    ):
        data = valid_aggregate()
        data['run_uuid'] = UUID
        data['detailed_evaluation_results'] = {
            'format': 'jsonl',
            'file_path': file_path,
            'item_score_type': 'binary',
            'hash_algorithm': 'sha256',
            'checksum': '0' * 64,
        }
        report = validate_data(tmp_path, data)
        assert report.valid is False
        assert any(
            'expected exactly' in error['msg']
            or '_samples.jsonl' in error['msg']
            for error in report.errors
        )


def test_score_bounds_are_required_only_for_continuous_metrics():
    data = valid_aggregate()
    metric = data['evaluation_results'][0]['metric_config']
    assert check_score_metadata(data) == []

    metric.pop('score_type')
    assert check_score_metadata(data) == []

    metric['score_type'] = 'continuous'
    findings = check_score_metadata(data)
    assert any('min_score' in finding for finding in findings)
    assert any('max_score' in finding for finding in findings)


def test_score_bounds_accept_infinity_and_reject_reversed_ranges():
    data = valid_aggregate()
    metric = data['evaluation_results'][0]['metric_config']
    metric.update(
        {
            'score_type': 'continuous',
            'min_score': '-Infinity',
            'max_score': 'Infinity',
        }
    )
    assert check_score_metadata(data) == []

    metric.update({'min_score': 2, 'max_score': 1})
    assert any(
        'greater than max_score' in finding
        for finding in check_score_metadata(data)
    )


def test_model_identity_must_match_its_datastore_directory():
    data = valid_aggregate()
    assert check_model_identity_path(AGGREGATE_REPO_PATH, data) == []

    # Developer-slug drift: dev/ holding a model whose id says otherwise.
    data['model_info']['id'] = 'dev-labs/model'
    findings = check_model_identity_path(AGGREGATE_REPO_PATH, data)
    assert len(findings) == 1
    assert 'bench/dev-labs/model/' in findings[0]

    # A flat id falls back to model_info.developer, same as the publisher.
    data['model_info'].update({'id': 'model', 'developer': 'dev'})
    assert check_model_identity_path(AGGREGATE_REPO_PATH, data) == []


def test_an_identity_that_names_no_directory_is_reported_not_raised():
    """The publisher's own reason is the message, for each way it can fail.

    Three of the four occur in the published datastore: 92 records carry a flat
    id with no ``developer``, 81 an ``unknown`` one, and 96 an id prefixed
    ``unknown``. The fourth, a component that is not a portable path name, is
    unpublished but the publisher still refuses it. In each case no path follows
    from the identity at all.
    """
    data = valid_aggregate()
    for model_info in (
        {'name': 'model', 'id': 'model'},  # flat id, no developer
        {'name': 'model', 'id': 'model', 'developer': 'unknown'},
        {'name': 'model', 'id': 'unknown/model'},
        {'name': 'model', 'id': 'dev/model.'},  # not a portable component
    ):
        data['model_info'] = model_info
        findings = check_model_identity_path(AGGREGATE_REPO_PATH, data)
        assert len(findings) == 1, model_info
        assert findings[0].startswith('model_info: '), model_info
        # The id is quoted because 'model developer must be known' means the
        # prefix of the id, not model_info.developer — different fix, and the
        # publisher's wording alone does not distinguish them.
        assert repr(model_info['id']) in findings[0], model_info
        assert 'cannot find this record' in findings[0], model_info


def test_a_collection_directory_is_never_reported_under_model_info():
    """A collection the publisher would refuse is not this check's finding.

    ``data/unknown/...`` passes the path-structure check but the publisher
    rejects the collection, and blaming ``model_info`` for the directory above
    it would send the reader to the wrong field.
    """
    data = valid_aggregate()
    path = 'data/unknown/dev/model/f82b2807-fb31-4e42-a4a4-497d7d7a7e61.json'
    assert check_model_identity_path(path, data) == []


def test_model_identity_path_defers_to_the_schema_on_a_missing_id():
    """A file with no ``model_info.id`` already fails; do not warn as well."""
    data = valid_aggregate()
    data['model_info'] = {'name': 'model'}
    assert check_model_identity_path(AGGREGATE_REPO_PATH, data) == []


def test_a_non_string_developer_is_left_to_the_schema(tmp_path):
    """A flat id whose ``developer`` is the wrong type already fails.

    Warning as well would restate that schema error as ``model_info.developer
    is required``, about a field that is populated.
    """
    data = valid_aggregate()
    data['model_info'].update({'id': 'model', 'developer': 1})
    assert check_model_identity_path(AGGREGATE_REPO_PATH, data) == []

    report = validate_data(tmp_path, data)
    assert report.valid is False
    assert [error['loc'] for error in report.errors] == [
        'model_info -> developer'
    ]
    assert report.warnings == []

    # A slash-separated id takes its developer from the id, so the same value
    # leaves its drift reportable.
    data['model_info']['id'] = 'dev-labs/model'
    findings = check_model_identity_path(AGGREGATE_REPO_PATH, data)
    assert len(findings) == 1
    assert 'bench/dev-labs/model/' in findings[0]


def test_a_blank_id_is_reported_because_the_schema_accepts_it():
    """``id`` is required but unconstrained, so ``'  '`` reaches the datastore.

    It names no directory, which is the disagreement this check reports seen
    from the other side.
    """
    data = valid_aggregate()
    data['model_info'] = {'name': 'model', 'id': '  '}
    warning = check_model_identity_path(AGGREGATE_REPO_PATH, data)[0]
    assert 'names no datastore directory' in warning


def test_the_drift_warning_names_both_directories_without_choosing_one():
    """Neither side of the disagreement is presumed correct.

    A message telling the record where it "belongs" would ask for a second
    directory for a model that already has one — the split this check reports.
    """
    data = valid_aggregate()
    data['model_info']['id'] = 'dev-labs/model'
    warning = check_model_identity_path(AGGREGATE_REPO_PATH, data)[0]
    assert 'bench/dev-labs/model/' in warning
    assert 'bench/dev/model/' in warning
    assert 'rather than publishing under both' in warning
    assert 'belongs' not in warning


def test_model_identity_path_defers_to_the_path_structure_check():
    """Malformed paths get one complaint, from the check that owns them.

    Every path that check rejects, not only the wrong-depth ones: a warning
    about which directory the identity addresses is noise on a path that is not
    a datastore path at all.
    """
    for path in (
        'data/bench/model.json',
        'notdata/bench/dev/model/f82b2807-fb31-4e42-a4a4-497d7d7a7e61.json',
        'data/bench/data/model/f82b2807-fb31-4e42-a4a4-497d7d7a7e61.json',
    ):
        assert check_model_identity_path(path, valid_aggregate()) == [], path


def test_identity_path_drift_warns_without_failing_validation(tmp_path):
    data = valid_aggregate()
    data['model_info']['id'] = 'dev-labs/model'
    report = validate_data(tmp_path, data)
    assert report.valid is True
    assert any('dev-labs' in warning['msg'] for warning in report.warnings)


def test_model_unknown_placeholders_pass_but_missing_raw_fields_fail(tmp_path):
    assert validate_data(tmp_path, valid_aggregate()).valid is True

    missing = valid_aggregate()
    missing['model_info'].pop('additional_details')
    report = validate_data(tmp_path, missing)
    assert report.valid is False
    assert any('deployment_type' in error['msg'] for error in report.errors)
    assert any('model_availability' in error['msg'] for error in report.errors)


def test_model_info_objects_default_new_fields_to_unknown():
    model = ModelInfo(name='model', id='dev/model')
    assert model.additional_details == {
        'deployment_type': 'unknown',
        'model_availability': 'unknown',
    }
    with pytest.raises(ValidationError, match='deployment_type'):
        ModelInfo(
            name='model',
            id='dev/model',
            additional_details={
                'deployment_type': 'banana',
                'model_availability': 'unknown',
            },
        )


def test_judge_models_require_raw_deployment_metadata(tmp_path):
    data = valid_aggregate()
    data['evaluation_results'][0]['metric_config']['additional_details'] = {
        'llm_scoring': json.dumps(
            {
                'judges': [
                    {
                        'model_info': {
                            'name': 'judge',
                            'id': 'dev/judge',
                            'developer': 'dev',
                        }
                    }
                ]
            }
        )
    }

    report = validate_data(tmp_path, data)

    assert report.valid is False
    assert any(
        'llm_scoring.judges[0].model_info.additional_details' in error['loc']
        for error in report.errors
    )


def test_judge_configuration_must_be_a_json_object(tmp_path):
    data = valid_aggregate()
    data['evaluation_results'][0]['metric_config']['additional_details'] = {
        'llm_scoring': 'gpt-4o with the default prompt'
    }

    report = validate_data(tmp_path, data)

    assert report.valid is False
    assert any('JSON-encoded object' in error['msg'] for error in report.errors)


REMOVED_FIELDS = {
    'evaluation_timestamp': lambda result: result.update(
        evaluation_timestamp='123'
    ),
    'score_details.details': lambda result: result['score_details'].update(
        details={'n': '1'}
    ),
    'metric_config.llm_scoring': lambda result: result['metric_config'].update(
        llm_scoring={'judges': [], 'input_prompt': 'p'}
    ),
}


@pytest.mark.parametrize('field', sorted(REMOVED_FIELDS))
def test_a_removed_field_is_rejected_on_a_current_record(tmp_path, field):
    data = valid_aggregate()
    REMOVED_FIELDS[field](data['evaluation_results'][0])

    report = validate_data(tmp_path, data)

    assert report.valid is False
    assert any(
        field in error['loc'] and 'removed in schema 0.4.0' in error['msg']
        for error in report.errors
    ), report.errors


def test_a_removed_field_is_left_alone_on_a_record_stamped_with_an_older_version(
    tmp_path,
):
    data = valid_aggregate()
    data['schema_version'] = '0.3.0'
    for add_field in REMOVED_FIELDS.values():
        add_field(data['evaluation_results'][0])

    report = validate_data(tmp_path, data)

    assert not any(
        'removed in schema 0.4.0' in error['msg'] for error in report.errors
    )


def test_json_schema_requires_and_constrains_model_metadata():
    schema = json.loads(
        Path('every_eval_ever/schemas/eval.schema.json').read_text(
            encoding='utf-8'
        )
    )
    validator = Draft7Validator(schema)

    assert list(validator.iter_errors(valid_aggregate())) == []

    missing = valid_aggregate()
    missing['model_info'].pop('additional_details')
    messages = [error.message for error in validator.iter_errors(missing)]
    assert any('additional_details' in message for message in messages)

    invalid = valid_aggregate()
    invalid['model_info']['additional_details']['deployment_type'] = 'banana'
    messages = [error.message for error in validator.iter_errors(invalid)]
    assert any('banana' in message for message in messages)


def test_json_schema_accepts_metric_with_unknown_bounds():
    schema = json.loads(
        Path('every_eval_ever/schemas/eval.schema.json').read_text(
            encoding='utf-8'
        )
    )
    data = valid_aggregate()
    metric = data['evaluation_results'][0]['metric_config']
    metric.pop('score_type')

    assert list(Draft7Validator(schema).iter_errors(data)) == []


def test_detailed_results_requires_jsonl_path():
    with pytest.raises(ValidationError):
        DetailedEvaluationResults()
    with pytest.raises(ValidationError):
        DetailedEvaluationResults(
            format='json',
            file_path='details.json',
            item_score_type='binary',
            hash_algorithm='sha256',
            checksum='0' * 64,
        )
    with pytest.raises(ValidationError):
        DetailedEvaluationResults(
            format='jsonl',
            file_path=f'{UUID}_items.jsonl',
            item_score_type='binary',
            hash_algorithm='sha256',
            checksum='0' * 64,
        )
    with pytest.raises(ValidationError):
        DetailedEvaluationResults(
            format='jsonl',
            file_path=COMPANION_REPO_PATH,
            hash_algorithm='sha256',
            checksum='0' * 64,
        )

    detailed = DetailedEvaluationResults(
        format='jsonl',
        file_path=COMPANION_REPO_PATH,
        item_score_type='binary',
        hash_algorithm='sha256',
        checksum='0' * 64,
    )
    assert detailed.file_path == COMPANION_REPO_PATH
    assert detailed.item_score_type.value == 'binary'


def test_strict_json_rejects_nonfinite_tokens_and_duplicate_keys(tmp_path):
    path = write_aggregate(tmp_path, valid_aggregate())
    path.write_text('{"score": NaN}', encoding='utf-8')
    report = validate_aggregate(path, repo_path=AGGREGATE_REPO_PATH)
    assert report.valid is False
    assert 'non-finite JSON number' in report.errors[0]['msg']

    path.write_text('{"score": 1e999}', encoding='utf-8')
    report = validate_aggregate(path, repo_path=AGGREGATE_REPO_PATH)
    assert report.valid is False
    assert 'non-finite JSON number' in report.errors[0]['msg']

    path.write_text('{"x": 1, "x": 2}', encoding='utf-8')
    report = validate_aggregate(path, repo_path=AGGREGATE_REPO_PATH)
    assert report.valid is False
    assert 'duplicate JSON object key' in report.errors[0]['msg']


def test_uncertainty_values_must_be_raw_finite_numbers():
    data = valid_aggregate()
    data['evaluation_results'][0]['score_details']['uncertainty'] = {
        'standard_deviation': 'Infinity',
        'standard_error': {'value': '0.1'},
        'confidence_interval': {'lower': 0.1, 'upper': 'inf'},
    }

    findings = check_score_metadata(data)

    assert len(findings) == 3
    assert all('expected a finite number' in finding for finding in findings)


def test_empty_samples_companion_is_rejected(tmp_path):
    data = valid_aggregate()
    data['run_uuid'] = UUID
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': COMPANION_REPO_PATH,
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': _text_sha256(''),
    }

    report = validate_data(
        tmp_path,
        data,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        repo_files={COMPANION_REPO_PATH: ''},
    )

    assert report.valid is False
    assert any(
        'at least one JSONL row' in error['msg'] for error in report.errors
    )


def test_repository_checks_require_a_repository_path(tmp_path):
    report = validate_aggregate(
        write_aggregate(tmp_path, valid_aggregate()),
        run_semantic_checks=True,
    )

    assert report.valid is False
    assert any(
        'repo_path is required' in error['msg'] for error in report.errors
    )


def test_local_command_runs_the_same_repository_checks(
    tmp_path, monkeypatch, capsys
):
    aggregate_path = (
        tmp_path / 'data' / 'bench' / 'dev' / 'model' / f'{UUID}.json'
    )
    aggregate_path.parent.mkdir(parents=True)
    companion_path = tmp_path / COMPANION_REPO_PATH
    companion_path.parent.mkdir(parents=True)
    samples_text = json.dumps(valid_sample()) + '\n'
    companion_path.write_text(samples_text, encoding='utf-8')
    data = valid_aggregate()
    data['run_uuid'] = UUID
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': COMPANION_REPO_PATH,
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': _text_sha256(samples_text),
    }
    aggregate_path.write_text(json.dumps(data), encoding='utf-8')
    monkeypatch.chdir(tmp_path)

    exit_code = validate_main(
        ['--format', 'json', aggregate_path.relative_to(tmp_path).as_posix()]
    )

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out)[0]['valid'] is True

    exit_code = validate_main(
        ['--format', 'json', '--repo-root', str(tmp_path), '--mode', 'staging']
    )
    reports = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert len(reports) == 2
    assert all(report['valid'] for report in reports)

    companion_path.unlink()
    exit_code = validate_main(
        ['--format', 'json', aggregate_path.relative_to(tmp_path).as_posix()]
    )

    assert exit_code == 1
    errors = json.loads(capsys.readouterr().out)[0]['errors']
    assert any('was not found' in error['msg'] for error in errors)


def _validate_samples_with_aggregate(tmp_path: Path, rows: list[dict]):
    sample_path = write_samples(tmp_path, rows)
    aggregate = valid_aggregate()
    aggregate['run_uuid'] = UUID
    aggregate['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': COMPANION_REPO_PATH,
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': hashlib.sha256(sample_path.read_bytes()).hexdigest(),
        'total_rows': len(rows),
    }
    return validate_instance_file(
        sample_path,
        repo_path=COMPANION_REPO_PATH,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        read_repo_file={
            AGGREGATE_REPO_PATH: json.dumps(aggregate),
        }.__getitem__,
        aggregates_by_run_uuid={UUID: [AGGREGATE_REPO_PATH]},
        run_semantic_checks=True,
    )


def test_redacted_sample_ids_warn_without_failing_validation(tmp_path):
    # A secret scrubber matched the 40-hex commit hash in SWE-Bench Pro ids,
    # so two different tasks now share one sample_id.
    rows = [valid_sample(), valid_sample()]
    for row in rows:
        row['sample_id'] = 'instance_future-architect__vuls-<AWS-SECRET-KEY>'

    report = _validate_samples_with_aggregate(tmp_path, rows)

    assert report.valid is True, report.errors
    messages = [warning['msg'] for warning in report.warnings]
    assert len(messages) == 1, messages
    assert '1 distinct sample_id(s)' in messages[0]
    assert 'instance_future-architect__vuls-<AWS-SECRET-KEY>' in messages[0]
    assert (
        'Scrub text fields only, or restore the source ids afterwards.'
        in messages[0]
    )

    for placeholder in (
        '<REDACTED>',
        '<EMAIL_ADDRESS>',
        '<PASSWORD>',
        '<SECRET>',
        '<TOKEN>',
    ):
        row = valid_sample()
        row['sample_id'] = f'item-{placeholder}'
        placeholder_report = _validate_samples_with_aggregate(tmp_path, [row])
        assert placeholder_report.valid is True, placeholder_report.errors
        assert len(placeholder_report.warnings) == 1, placeholder


def test_source_sample_ids_do_not_warn(tmp_path):
    rows = []
    for sample_id in (
        'instance_future-architect__vuls-'
        '50580f6e98eeb36f53f27222f7f4fdfea0b21e8d',
        'gsm8k_0001',
        'what is <b>bold</b>?',
        'pick <A> or <B>',
        'token <UNK> <BOS> <EOS> <MASK>',
        'html <BR> <H1> <DIV>',
    ):
        row = valid_sample()
        row['sample_id'] = sample_id
        rows.append(row)

    report = _validate_samples_with_aggregate(tmp_path, rows)

    assert report.valid is True, report.errors
    assert report.warnings == []
def test_evaluation_rejects_extra_keys(tmp_path):
    sample = valid_sample()
    sample['evaluation']['extra_flag'] = True
    sample_path = write_samples(tmp_path, [sample])

    report = validate_instance_file(sample_path)

    assert report.valid is False
    assert any('extra_flag' in error['loc'] for error in report.errors)


def test_binary_aggregate_rejects_non_binary_sample_scores(tmp_path):
    # Even when metric_config.score_type is 'continuous' (the normal setting for
    # accuracy proportions), item_score_type='binary' enforces {0, 1} sample scores.
    sample = valid_sample()
    sample['evaluation']['score'] = 0.5
    samples_text = f'{json.dumps(sample)}\n'
    data = valid_aggregate()
    data['run_uuid'] = UUID
    data['evaluation_results'][0]['metric_config'].update(
        {'score_type': 'continuous', 'min_score': 0.0, 'max_score': 1.0}
    )
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': COMPANION_REPO_PATH,
        'item_score_type': 'binary',
        'hash_algorithm': 'sha256',
        'checksum': _text_sha256(samples_text),
        'total_rows': 1,
    }

    agg_report = validate_data(
        tmp_path,
        data,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        repo_files={COMPANION_REPO_PATH: samples_text},
    )
    assert agg_report.valid is False
    assert any(
        'binary sidecar' in error['msg'] and '0.5' in error['msg']
        for error in agg_report.errors
    )

    sample_path = write_samples(tmp_path, [sample])
    inst_report = validate_instance_file(
        sample_path,
        repo_path=COMPANION_REPO_PATH,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        read_repo_file={AGGREGATE_REPO_PATH: json.dumps(data)}.__getitem__,
        aggregates_by_run_uuid={UUID: [AGGREGATE_REPO_PATH]},
        run_semantic_checks=True,
    )
    assert inst_report.valid is False
    assert any(
        'binary sidecar' in error['msg'] and '0.5' in error['msg']
        for error in inst_report.errors
    )

    # Continuous sidecars allow fractional per-sample scores.
    data['detailed_evaluation_results']['item_score_type'] = 'continuous'
    cont_report = validate_data(
        tmp_path,
        data,
        available_files={AGGREGATE_REPO_PATH, COMPANION_REPO_PATH},
        repo_files={COMPANION_REPO_PATH: samples_text},
    )
    assert cont_report.valid is True, cont_report.errors


def test_legacy_030_is_correct_tolerated_under_040_validator(
    tmp_path, monkeypatch
):
    from every_eval_ever.validator import legacy_schemas

    monkeypatch.setattr(legacy_schemas, 'get_schema_version', lambda: '0.4.0')

    legacy = valid_sample()
    legacy.pop('run_uuid', None)
    legacy['schema_version'] = '0.3.0'
    legacy['answer_attribution'][0]['turn_idx'] = 0
    legacy['evaluation']['is_correct'] = True
    legacy_report = validate_instance_file(write_samples(tmp_path, [legacy]))
    assert legacy_report.valid is True, legacy_report.errors

    v04 = valid_sample()
    v04['schema_version'] = '0.4.0'
    v04['evaluation']['is_correct'] = True
    v04_report = validate_instance_file(write_samples(tmp_path, [v04]))
    assert v04_report.valid is False
    assert any('is_correct' in error['loc'] for error in v04_report.errors)

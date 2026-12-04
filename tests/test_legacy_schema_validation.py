"""Tests for version-dispatched validation against archived legacy schemas."""

from __future__ import annotations

import copy
import json
import tomllib
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft7Validator

from every_eval_ever.validator import legacy_schemas
from every_eval_ever.validator.legacy_schemas import (
    LEGACY_AGGREGATE_SCHEMA_VERSIONS,
    LEGACY_INSTANCE_SCHEMA_VERSIONS,
    get_legacy_aggregate_validator,
    get_legacy_instance_validator,
    is_legacy_aggregate_version,
    is_legacy_instance_version,
    validate_legacy_aggregate,
    validate_legacy_instance_row,
)
from every_eval_ever.validator.validation_core import (
    validate_aggregate,
    validate_file,
    validate_instance_file,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MIGRATE_FIXTURES_ROOT = REPO_ROOT / 'tests' / 'data' / 'migrate_v040' / 'data'


def _valid_030_single_turn_row(version: str = '0.3.0') -> dict[str, Any]:
    return {
        'schema_version': version,
        'evaluation_id': 'demo/org_model/1750000000',
        'model_id': 'org/model',
        'evaluation_name': 'demo.bench',
        'evaluation_result_id': 'demo.bench.accuracy',
        'sample_id': 'sample_001',
        'interaction_type': 'single_turn',
        'input': {'raw': 'What is 2 + 2?', 'reference': ['4']},
        'output': {'raw': ['4']},
        'answer_attribution': [
            {
                'turn_idx': 0,
                'source': 'output.raw',
                'extracted_value': '4',
                'extraction_method': 'exact_match',
                'is_terminal': True,
            }
        ],
        'evaluation': {'score': 1.0, 'is_correct': True},
    }


def _valid_030_agentic_row(
    version: str = '0.3.0',
    interaction_type: str = 'agentic',
) -> dict[str, Any]:
    return {
        'schema_version': version,
        'evaluation_id': 'demo/org_model/1750000000',
        'model_id': 'org/model',
        'evaluation_name': 'demo.agentic',
        'sample_id': 'task-1',
        'interaction_type': interaction_type,
        'input': {'raw': 'Find the answer.', 'reference': ['42']},
        'output': None,
        'messages': [
            {'turn_idx': 0, 'role': 'user', 'content': 'Find the answer.'},
            {
                'turn_idx': 1,
                'role': 'assistant',
                'content': 'Running tool.',
                'tool_calls': [
                    {
                        'id': 'call_1',
                        'name': 'bash',
                        'arguments': {'cmd': 'cat answer.txt'},
                    }
                ],
            },
            {
                'turn_idx': 2,
                'role': 'tool',
                'content': '42',
                'tool_call_id': ['call_1'],
            },
            {'turn_idx': 3, 'role': 'assistant', 'content': '42'},
        ],
        'answer_attribution': [
            {
                'turn_idx': 3,
                'source': 'messages[3].content',
                'extracted_value': '42',
                'extraction_method': 'regex',
                'is_terminal': True,
            }
        ],
        'evaluation': {
            'score': 1.0,
            'is_correct': True,
            'num_turns': 4,
            'tool_calls_count': 1,
        },
    }


def _valid_022_aggregate() -> dict[str, Any]:
    return {
        'schema_version': '0.2.2',
        'evaluation_id': 'demo/org_model/1750000000',
        'retrieved_timestamp': '1750000000',
        'source_metadata': {
            'source_type': 'evaluation_run',
            'source_organization_name': 'Demo Org',
            'evaluator_relationship': 'third_party',
        },
        'eval_library': {'name': 'inspect_ai', 'version': '0.3.0'},
        'model_info': {'name': 'model', 'id': 'org/model'},
        'evaluation_results': [
            {
                'evaluation_name': 'demo.bench',
                'evaluation_timestamp': '1750000000',
                'source_data': {
                    'dataset_name': 'demo',
                    'source_type': 'other',
                },
                'metric_config': {
                    'lower_is_better': False,
                    'score_type': 'continuous',
                    'min_score': 0.0,
                    'max_score': 1.0,
                },
                'score_details': {
                    'score': 0.75,
                    'details': {'note': 'historical'},
                },
            }
        ],
        'detailed_evaluation_results': {
            'format': 'json',
            'file_path': 'legacy_samples.json',
        },
    }


def _valid_030_aggregate() -> dict[str, Any]:
    data = _valid_022_aggregate()
    data['schema_version'] = '0.3.0'
    data['model_info']['additional_details'] = {
        'deployment_type': 'self_deployed',
        'model_availability': 'open_weights',
    }
    data['detailed_evaluation_results'] = {
        'format': 'jsonl',
        'file_path': (
            'data/demo/org/model/'
            'f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40_samples.jsonl'
        ),
    }
    return data


# ===================================================================
# Archived schema integrity, packaging, and caching
# ===================================================================


@pytest.mark.parametrize(
    ('version_dir', 'filename', 'expected_declared_version'),
    [
        ('0.2.2', 'eval.schema.json', '0.2.2'),
        (
            '0.2.2',
            'instance_level_eval.schema.json',
            'instance_level_eval_0.2.2',
        ),
        ('0.3.0', 'eval.schema.json', '0.3.0'),
        ('0.3.0', 'instance_level_eval.schema.json', '0.3.0'),
    ],
)
def test_archived_legacy_schemas_are_valid_draft7_and_bundled(
    version_dir: str,
    filename: str,
    expected_declared_version: str,
):
    resource = resources.files('every_eval_ever.schemas').joinpath(
        'legacy', version_dir, filename
    )
    schema = json.loads(resource.read_text(encoding='utf-8'))
    Draft7Validator.check_schema(schema)
    assert schema['version'] == expected_declared_version


def test_pyproject_packages_legacy_schemas():
    pyproject = tomllib.loads(
        (REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    )
    package_data = pyproject['tool']['setuptools']['package-data'][
        'every_eval_ever'
    ]
    assert 'schemas/legacy/**/*.json' in package_data


def test_legacy_validators_are_cached():
    assert get_legacy_instance_validator(
        '0.3.0'
    ) is get_legacy_instance_validator('0.3.0')
    assert get_legacy_instance_validator(
        '0.2.2'
    ) is get_legacy_instance_validator('instance_level_eval_0.2.2')
    assert get_legacy_aggregate_validator(
        '0.3.0'
    ) is get_legacy_aggregate_validator('0.3.0')
    assert get_legacy_aggregate_validator(
        '0.2.2'
    ) is get_legacy_aggregate_validator('0.2.2')


# ===================================================================
# Version dispatch helpers
# ===================================================================


def test_legacy_version_constants_and_predicates(monkeypatch):
    assert LEGACY_INSTANCE_SCHEMA_VERSIONS == frozenset(
        {'0.2.2', 'instance_level_eval_0.2.2', '0.3.0'}
    )
    assert LEGACY_AGGREGATE_SCHEMA_VERSIONS == frozenset({'0.2.2', '0.3.0'})

    monkeypatch.setattr(legacy_schemas, 'get_schema_version', lambda: '0.4.0')
    assert is_legacy_instance_version('0.3.0') is True
    assert is_legacy_instance_version('0.2.2') is True
    assert is_legacy_instance_version('instance_level_eval_0.2.2') is True
    assert is_legacy_instance_version('0.4.0') is False
    assert is_legacy_instance_version('0.1.0') is False
    assert is_legacy_instance_version(' 0.3.0 ') is False
    assert is_legacy_instance_version(None) is False
    assert is_legacy_instance_version(3) is False
    assert is_legacy_instance_version(['0.3.0']) is False

    assert is_legacy_aggregate_version('0.3.0') is True
    assert is_legacy_aggregate_version('0.2.2') is True
    assert is_legacy_aggregate_version('instance_level_eval_0.2.2') is False
    assert is_legacy_aggregate_version('0.4.0') is False
    assert is_legacy_aggregate_version(None) is False
    assert is_legacy_aggregate_version({'version': '0.3.0'}) is False

    monkeypatch.setattr(legacy_schemas, 'get_schema_version', lambda: '0.3.0')
    assert is_legacy_instance_version('0.3.0') is False
    assert is_legacy_aggregate_version('0.3.0') is False
    assert is_legacy_instance_version('0.2.2') is True
    assert is_legacy_instance_version('instance_level_eval_0.2.2') is True
    assert is_legacy_aggregate_version('0.2.2') is True

    monkeypatch.setattr(legacy_schemas, 'get_schema_version', lambda: '0.2.2')
    assert is_legacy_instance_version('0.2.2') is False
    assert is_legacy_instance_version('instance_level_eval_0.2.2') is False
    assert is_legacy_aggregate_version('0.2.2') is False


def test_unsupported_versions_raise_value_error():
    with pytest.raises(ValueError, match='Unsupported legacy instance'):
        get_legacy_instance_validator('0.4.0')
    with pytest.raises(ValueError, match='Unsupported legacy aggregate'):
        get_legacy_aggregate_validator('0.4.0')
    with pytest.raises(ValueError, match='Unsupported legacy instance'):
        validate_legacy_instance_row({'schema_version': '0.4.0'})
    with pytest.raises(ValueError, match='Unsupported legacy instance'):
        validate_legacy_instance_row(['not', 'a', 'dict'])
    with pytest.raises(ValueError, match='Unsupported legacy aggregate'):
        validate_legacy_aggregate({'schema_version': '0.4.0'})


# ===================================================================
# Instance-level legacy validation (0.3.0 and 0.2.2)
# ===================================================================


@pytest.mark.parametrize(
    'version', ['0.3.0', '0.2.2', 'instance_level_eval_0.2.2']
)
def test_valid_legacy_instance_rows_pass(version: str):
    assert (
        validate_legacy_instance_row(_valid_030_single_turn_row(version)) == []
    )
    assert (
        validate_legacy_instance_row(
            _valid_030_agentic_row(version, 'multi_turn')
        )
        == []
    )
    assert (
        validate_legacy_instance_row(_valid_030_agentic_row(version, 'agentic'))
        == []
    )


def test_migrate_v040_030_fixtures_pass_legacy_validators():
    agg_files = sorted(MIGRATE_FIXTURES_ROOT.rglob('*.json'))
    sample_files = sorted(MIGRATE_FIXTURES_ROOT.rglob('*_samples.jsonl'))
    assert agg_files
    assert sample_files

    for agg_path in agg_files:
        data = json.loads(agg_path.read_text(encoding='utf-8'))
        assert validate_legacy_aggregate(data) == [], agg_path

    for sample_path in sample_files:
        for line_num, line in enumerate(
            sample_path.read_text(encoding='utf-8').splitlines(), start=1
        ):
            row = json.loads(line)
            assert validate_legacy_instance_row(row, line_num=line_num) == [], (
                sample_path,
                line_num,
            )


@pytest.mark.parametrize('interaction_type', ['multi_turn', 'agentic'])
@pytest.mark.parametrize('version', ['0.3.0', 'instance_level_eval_0.2.2'])
def test_legacy_multi_call_row_requires_non_null_messages(
    interaction_type: str,
    version: str,
):
    missing = _valid_030_agentic_row(version, interaction_type)
    del missing['messages']
    errors = validate_legacy_instance_row(missing, line_num=3)
    assert errors
    assert all(err['type'] == 'json_schema_error' for err in errors)
    assert any(err['loc'] == 'line 3 -> messages' for err in errors)

    null_messages = _valid_030_agentic_row(version, interaction_type)
    null_messages['messages'] = None
    null_errors = validate_legacy_instance_row(null_messages, line_num=4)
    assert null_errors
    assert any(err['loc'] == 'line 4 -> messages' for err in null_errors)


@pytest.mark.parametrize('interaction_type', ['multi_turn', 'agentic'])
def test_legacy_multi_call_row_rejects_non_null_output(interaction_type: str):
    row = _valid_030_agentic_row('0.3.0', interaction_type)
    row['output'] = {'raw': ['42']}
    errors = validate_legacy_instance_row(row)
    assert errors
    assert any(err['loc'] == 'output' for err in errors)


def test_legacy_single_turn_requires_output_and_rejects_messages():
    missing_output = _valid_030_single_turn_row()
    del missing_output['output']
    errors = validate_legacy_instance_row(missing_output)
    assert any(err['loc'] == 'output' for err in errors)

    null_output = _valid_030_single_turn_row()
    null_output['output'] = None
    assert any(
        err['loc'] == 'output'
        for err in validate_legacy_instance_row(null_output)
    )

    with_messages = _valid_030_single_turn_row()
    with_messages['messages'] = [
        {'turn_idx': 0, 'role': 'user', 'content': 'hi'}
    ]
    assert any(
        err['loc'] == 'messages'
        for err in validate_legacy_instance_row(with_messages)
    )


def test_legacy_row_rejects_malformed_messages():
    missing_role = _valid_030_agentic_row()
    del missing_role['messages'][0]['role']
    errors = validate_legacy_instance_row(missing_role, line_num=2)
    assert any(err['loc'] == 'line 2 -> messages[0] -> role' for err in errors)

    negative_turn = _valid_030_agentic_row()
    negative_turn['messages'][0]['turn_idx'] = -1
    errors = validate_legacy_instance_row(negative_turn)
    assert any(err['loc'] == 'messages[0] -> turn_idx' for err in errors)

    bool_turn = _valid_030_agentic_row()
    bool_turn['messages'][0]['turn_idx'] = True
    errors = validate_legacy_instance_row(bool_turn)
    assert any(
        err['loc'] == 'messages[0] -> turn_idx' and "'boolean'" in err['msg']
        for err in errors
    )

    bad_tool_arg = _valid_030_agentic_row()
    bad_tool_arg['messages'][1]['tool_calls'][0]['arguments'] = {'cmd': 123}
    errors = validate_legacy_instance_row(bad_tool_arg)
    assert any(
        err['loc'] == 'messages[1] -> tool_calls[0] -> arguments -> cmd'
        for err in errors
    )


def test_legacy_row_requires_is_correct_and_numeric_score():
    missing_is_correct = _valid_030_single_turn_row()
    del missing_is_correct['evaluation']['is_correct']
    errors = validate_legacy_instance_row(missing_is_correct, line_num=7)
    assert errors == [
        {
            'loc': 'line 7 -> evaluation -> is_correct',
            'msg': "'is_correct' is a required property",
            'type': 'json_schema_error',
        }
    ]

    bad_is_correct = _valid_030_single_turn_row()
    bad_is_correct['evaluation']['is_correct'] = 'yes'
    errors = validate_legacy_instance_row(bad_is_correct)
    assert any(err['loc'] == 'evaluation -> is_correct' for err in errors)

    null_score = _valid_030_single_turn_row()
    null_score['evaluation']['score'] = None
    errors = validate_legacy_instance_row(null_score)
    assert any(err['loc'] == 'evaluation -> score' for err in errors)


@pytest.mark.parametrize(
    'version', ['0.3.0', '0.2.2', 'instance_level_eval_0.2.2']
)
def test_legacy_row_rejects_v040_only_fields(version: str):
    with_rollout_id = _valid_030_single_turn_row(version)
    with_rollout_id['rollout_id'] = '1'
    errors = validate_legacy_instance_row(with_rollout_id, line_num=5)
    assert errors == [
        {
            'loc': 'line 5 -> rollout_id',
            'msg': (
                "Additional properties are not allowed ('rollout_id' was "
                'unexpected)'
            ),
            'type': 'json_schema_error',
        }
    ]

    with_step_id_only = _valid_030_single_turn_row(version)
    with_step_id_only['answer_attribution'] = [
        {
            'step_id': 1,
            'source': 'trace.steps[1].message',
            'extracted_value': '4',
            'extraction_method': 'exact_match',
            'is_terminal': True,
        }
    ]
    step_errors = validate_legacy_instance_row(with_step_id_only)
    assert step_errors == [
        {
            'loc': 'answer_attribution[0] -> turn_idx',
            'msg': "'turn_idx' is a required property",
            'type': 'json_schema_error',
        }
    ]


def test_legacy_row_rejects_invalid_turn_idx_on_attribution():
    row = _valid_030_single_turn_row()
    row['answer_attribution'][0]['turn_idx'] = -2
    errors = validate_legacy_instance_row(row)
    assert any(
        err['loc'] == 'answer_attribution[0] -> turn_idx' for err in errors
    )


def test_explicit_schema_version_validates_non_dict_input_cleanly():
    errors = validate_legacy_instance_row(
        ['not-an-object'], line_num=9, schema_version='0.3.0'
    )
    assert errors == [
        {
            'loc': 'line 9 -> (root)',
            'msg': "Expected type 'object', got 'array'",
            'type': 'json_schema_error',
        }
    ]


def test_error_messages_do_not_leak_huge_dicts_or_strings():
    sentinel = 'SECRET_PAYLOAD_SHOULD_NOT_APPEAR'
    huge_dict = {f'k{i}': f'{sentinel}_{i}' for i in range(100)}

    bad_row = _valid_030_agentic_row()
    bad_row['messages'][0]['turn_idx'] = huge_dict
    row_errors = validate_legacy_instance_row(bad_row, line_num=1)
    assert row_errors
    for err in row_errors:
        assert sentinel not in err['msg']
        assert len(err['msg']) < 250

    bad_agg = _valid_030_aggregate()
    bad_agg['evaluation_results'][0]['source_data'] = {
        'dataset_name': 'demo',
        'source_type': 'url',
        'huge': huge_dict,
    }
    agg_errors = validate_legacy_aggregate(bad_agg)
    assert agg_errors
    for err in agg_errors:
        assert sentinel not in err['msg']
        assert len(err['msg']) < 250

    huge_pattern_agg = _valid_030_aggregate()
    huge_pattern_agg['detailed_evaluation_results']['file_path'] = (
        f'{sentinel}_' + 'x' * 500
    )
    pat_errors = validate_legacy_aggregate(huge_pattern_agg)
    assert pat_errors
    assert all(len(err['msg']) < 250 for err in pat_errors)


# ===================================================================
# Aggregate legacy validation (0.3.0 vs 0.2.2 differences)
# ===================================================================


def test_valid_022_and_030_aggregates_pass():
    assert validate_legacy_aggregate(_valid_022_aggregate()) == []
    assert validate_legacy_aggregate(_valid_030_aggregate()) == []


def test_030_aggregate_enforces_deployment_metadata_and_canonical_path():
    missing_deploy = _valid_030_aggregate()
    del missing_deploy['model_info']['additional_details']['deployment_type']
    errors = validate_legacy_aggregate(missing_deploy)
    assert errors == [
        {
            'loc': 'model_info -> additional_details -> deployment_type',
            'msg': "'deployment_type' is a required property",
            'type': 'json_schema_error',
        }
    ]

    relative_path = _valid_030_aggregate()
    relative_path['detailed_evaluation_results']['file_path'] = 'samples.jsonl'
    path_errors = validate_legacy_aggregate(relative_path)
    assert any(
        err['loc'] == 'detailed_evaluation_results -> file_path'
        for err in path_errors
    )

    json_format = _valid_030_aggregate()
    json_format['detailed_evaluation_results']['format'] = 'json'
    fmt_errors = validate_legacy_aggregate(json_format)
    assert any(
        err['loc'] == 'detailed_evaluation_results -> format'
        for err in fmt_errors
    )


def test_deployment_metadata_is_checked_only_from_030():
    from every_eval_ever.validator.validation_core import check_model_deployment

    legacy = _valid_022_aggregate()
    assert 'additional_details' not in legacy['model_info']
    # 0.2.2 predates the deployment axes, so their absence is not an error.
    assert check_model_deployment(legacy) == []

    current = copy.deepcopy(legacy)
    current['schema_version'] = '0.3.0'
    assert any(
        'deployment_type' in msg for msg in check_model_deployment(current)
    )


def test_030_aggregate_rejects_v040_only_fields():
    with_traces = _valid_030_aggregate()
    with_traces['detailed_traces'] = {
        'format': 'jsonl',
        'file_path': (
            'data/demo/org/model/'
            'f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40_traces.jsonl'
        ),
        'trace_format': 'ATIF',
    }
    errors = validate_legacy_aggregate(with_traces)
    assert errors == [
        {
            'loc': 'detailed_traces',
            'msg': (
                "Additional properties are not allowed ('detailed_traces' was "
                'unexpected)'
            ),
            'type': 'json_schema_error',
        }
    ]


def test_022_vs_030_schema_differences_dispatched_by_version():
    # String "Infinity" bounds were introduced in 0.3.0; 0.2.2 requires numbers.
    agg_030 = _valid_030_aggregate()
    agg_030['evaluation_results'][0]['metric_config']['max_score'] = 'Infinity'
    assert validate_legacy_aggregate(agg_030) == []

    agg_022 = copy.deepcopy(_valid_022_aggregate())
    agg_022['evaluation_results'][0]['metric_config']['max_score'] = 'Infinity'
    errors = validate_legacy_aggregate(agg_022)
    assert any(
        err['loc'] == 'evaluation_results[0] -> metric_config -> max_score'
        for err in errors
    )


def test_oneof_nested_sub_error_includes_relative_path():
    agg = _valid_030_aggregate()
    agg['evaluation_results'][0]['source_data'] = {
        'dataset_name': 'demo',
        'source_type': 'url',
        'url': [123],
    }
    errors = validate_legacy_aggregate(agg)
    assert len(errors) == 1
    assert errors[0]['loc'] == 'evaluation_results[0] -> source_data'
    assert 'url[0]' in errors[0]['msg']
    assert "'string'" in errors[0]['msg']


# ===================================================================
# End-to-end validation_core dispatch (validate_file / aggregate / instance)
# ===================================================================


def _write_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')
    return path


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(f'{json.dumps(row)}\n' for row in rows), encoding='utf-8'
    )
    return path


@pytest.mark.parametrize(
    'version', ['0.3.0', '0.2.2', 'instance_level_eval_0.2.2']
)
def test_validate_file_accepts_valid_legacy_samples_rows(
    tmp_path: Path, version: str
):
    rows = [
        _valid_030_single_turn_row(version=version),
        _valid_030_agentic_row(version=version),
    ]
    samples_path = _write_jsonl(
        tmp_path / 'f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40_samples.jsonl', rows
    )
    report = validate_file(samples_path)
    assert report.valid is True, report.errors
    assert report.file_type == 'instance'
    assert report.line_count == 2


def test_validate_instance_file_rejects_030_agentic_missing_or_malformed_messages(
    tmp_path: Path,
):
    missing_messages = _valid_030_agentic_row()
    del missing_messages['messages']
    missing_path = _write_jsonl(
        tmp_path / 'missing_messages_samples.jsonl', [missing_messages]
    )
    missing_report = validate_instance_file(missing_path)
    assert missing_report.valid is False
    assert any(
        'line 1 -> messages' in err['loc'] for err in missing_report.errors
    ), missing_report.errors

    malformed_messages = _valid_030_agentic_row()
    malformed_messages['messages'] = [{'turn_idx': -1, 'content': 'no role'}]
    malformed_path = _write_jsonl(
        tmp_path / 'malformed_messages_samples.jsonl', [malformed_messages]
    )
    malformed_report = validate_file(malformed_path)
    assert malformed_report.valid is False
    assert any(
        'line 1 -> messages[0] -> role' in err['loc']
        for err in malformed_report.errors
    ), malformed_report.errors
    assert any(
        'line 1 -> messages[0] -> turn_idx' in err['loc']
        for err in malformed_report.errors
    ), malformed_report.errors


def test_validate_instance_file_rejects_030_row_with_v040_rollout_id(
    tmp_path: Path,
):
    row = _valid_030_single_turn_row()
    row['rollout_id'] = '1'
    path = _write_jsonl(tmp_path / 'with_rollout_samples.jsonl', [row])
    report = validate_file(path)
    assert report.valid is False
    assert any(
        err['loc'] == 'line 1 -> rollout_id'
        and 'Additional properties are not allowed' in err['msg']
        for err in report.errors
    ), report.errors


def test_validate_file_accepts_valid_legacy_022_and_030_aggregates(
    tmp_path: Path,
):
    agg_022_path = _write_json(
        tmp_path / 'f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40.json',
        _valid_022_aggregate(),
    )
    report_022 = validate_file(agg_022_path)
    assert report_022.valid is True, report_022.errors
    assert report_022.file_type == 'aggregate'

    agg_030_path = _write_json(
        tmp_path / '2c6f8a1e-7b3d-4f59-9a1c-5e0d8b7c4a31.json',
        _valid_030_aggregate(),
    )
    report_030 = validate_aggregate(agg_030_path)
    assert report_030.valid is True, report_030.errors


def test_validate_aggregate_rejects_030_with_v040_detailed_traces(
    tmp_path: Path,
):
    agg = _valid_030_aggregate()
    agg['detailed_traces'] = {
        'format': 'jsonl',
        'file_path': (
            'data/demo/org/model/'
            'f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40_traces.jsonl'
        ),
        'trace_format': 'ATIF',
    }
    agg_path = _write_json(
        tmp_path / 'f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40.json', agg
    )
    report = validate_file(agg_path)
    assert report.valid is False
    assert any(
        err['loc'] == 'detailed_traces'
        and 'Additional properties are not allowed' in err['msg']
        for err in report.errors
    ), report.errors


@pytest.mark.parametrize('version', ['0.2.2', 'instance_level_eval_0.2.2'])
def test_legacy_022_agentic_samples_need_no_trace_under_semantic_checks(
    tmp_path: Path, version: str
):
    agg_repo = 'data/demo/org/model/f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40.json'
    samples_repo = (
        'data/demo/org/model/f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40_samples.jsonl'
    )
    agg = _valid_030_aggregate()
    agg['detailed_evaluation_results']['file_path'] = samples_repo
    row = _valid_030_agentic_row(version=version)
    samples_path = _write_jsonl(tmp_path / samples_repo, [row])
    repo_files = {
        agg_repo: json.dumps(agg),
        samples_repo: samples_path.read_text(encoding='utf-8'),
    }

    report = validate_instance_file(
        samples_path,
        repo_path=samples_repo,
        available_files=frozenset(repo_files),
        read_repo_file=repo_files.__getitem__,
        run_semantic_checks=True,
    )
    assert report.valid is True, report.errors


def test_real_030_migrate_fixtures_pass_validate_file_with_semantic_checks():
    agg_files = sorted(MIGRATE_FIXTURES_ROOT.rglob('*.json'))
    assert agg_files
    all_files = {
        p.relative_to(MIGRATE_FIXTURES_ROOT.parent).as_posix(): p
        for p in MIGRATE_FIXTURES_ROOT.rglob('*')
        if p.is_file()
    }
    available = frozenset(all_files)

    def reader(rel: str) -> str:
        return all_files[rel].read_text(encoding='utf-8')

    for rel, path in sorted(all_files.items()):
        report = validate_file(
            path,
            repo_path=rel,
            available_files=available,
            read_repo_file=reader,
            run_semantic_checks=True,
        )
        assert report.valid is True, (rel, report.errors)

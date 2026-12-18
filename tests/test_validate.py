"""Tests for validate.py — Pydantic-based EEE schema validation."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog
from every_eval_ever.schema import get_schema_version
from every_eval_ever.validate import (
    ValidationReport,
    expand_paths,
    main,
    render_report_github,
    render_report_json,
    render_report_rich,
    render_summary_rich,
)
from every_eval_ever.validate import (
    validate_aggregate as _validate_aggregate,
)
from every_eval_ever.validate import (
    validate_file as _validate_file,
)
from every_eval_ever.validate import (
    validate_instance_file as _validate_instance_file,
)

CURRENT_SCHEMA_VERSION = get_schema_version()

# ---------------------------------------------------------------------------
# Helpers — minimal valid data fixtures
# ---------------------------------------------------------------------------


def validate_aggregate(file_path: Path, **kwargs):
    """Keep legacy schema tests independent from the new semantic rules."""
    kwargs.setdefault('run_semantic_checks', False)
    return _validate_aggregate(file_path, **kwargs)


def validate_instance_file(file_path: Path, *args, **kwargs):
    kwargs.setdefault('run_semantic_checks', False)
    return _validate_instance_file(file_path, *args, **kwargs)


def validate_file(file_path: Path, *args, **kwargs):
    kwargs.setdefault('run_semantic_checks', False)
    return _validate_file(file_path, *args, **kwargs)


VALID_AGGREGATE: dict = {
    'schema_version': CURRENT_SCHEMA_VERSION,
    'evaluation_id': 'test/model/123',
    'retrieved_timestamp': '1234567890',
    'source_metadata': {
        'source_type': 'evaluation_run',
        'source_organization_name': 'TestOrg',
        'evaluator_relationship': 'first_party',
    },
    'eval_library': {'name': 'inspect_ai', 'version': '0.3.0'},
    'model_info': {'name': 'test-model', 'id': 'org/test-model'},
    'evaluation_results': [
        {
            'evaluation_name': 'test_eval',
            'source_data': {
                'dataset_name': 'test_ds',
                'source_type': 'hf_dataset',
                'hf_repo': 'org/test-ds',
            },
            'metric_config': {
                'lower_is_better': False,
                'score_type': 'binary',
            },
            'score_details': {'score': 0.95},
        }
    ],
}

VALID_SINGLE_TURN: dict = {
    'schema_version': CURRENT_SCHEMA_VERSION,
    'run_uuid': '550e8400-e29b-41d4-a716-446655440000',
    'evaluation_id': 'test/model/123',
    'model_id': 'org/test-model',
    'evaluation_name': 'test_eval',
    'sample_id': 'sample_001',
    'interaction_type': 'single_turn',
    'input': {'raw': 'What is 2+2?', 'reference': ['4']},
    'output': {'raw': ['4']},
    'answer_attribution': [
        {
            'source': 'output.raw',
            'extracted_value': '4',
            'extraction_method': 'exact_match',
            'is_terminal': True,
        }
    ],
    'evaluation': {'score': 1.0},
}

VALID_MULTI_TURN: dict = {
    'schema_version': CURRENT_SCHEMA_VERSION,
    'run_uuid': '550e8400-e29b-41d4-a716-446655440000',
    'evaluation_id': 'test/model/123',
    'model_id': 'org/test-model',
    'evaluation_name': 'test_eval',
    'sample_id': 'sample_002',
    'interaction_type': 'multi_turn',
    'input': {'raw': 'Solve this problem', 'reference': ['42']},
    'rollout_id': '1',
    'output': {'raw': ['The answer is 42']},
    'answer_attribution': [
        {
            'step_id': 4,
            'source': 'trace.steps[4].message',
            'extracted_value': '42',
            'extraction_method': 'regex',
            'is_terminal': True,
        }
    ],
    'evaluation': {'score': 1.0},
}


def _write_json(tmp_path: Path, name: str, data: dict) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(data), encoding='utf-8')
    return p


def _write_jsonl(tmp_path: Path, name: str, lines: list[dict | str]) -> Path:
    p = tmp_path / name
    text_lines = []
    for item in lines:
        if isinstance(item, str):
            text_lines.append(item)
        else:
            text_lines.append(json.dumps(item))
    p.write_text('\n'.join(text_lines) + '\n', encoding='utf-8')
    return p


# ===================================================================
# Aggregate validation tests
# ===================================================================


class TestAggregateValidation:
    def test_valid_json_passes(self, tmp_path: Path):
        fp = _write_json(tmp_path, 'valid.json', VALID_AGGREGATE)
        report = validate_aggregate(fp)
        assert report.valid is True
        assert report.errors == []
        assert report.file_type == 'aggregate'

    def test_missing_required_field(self, tmp_path: Path):
        data = {**VALID_AGGREGATE}
        del data['evaluation_id']
        fp = _write_json(tmp_path, 'missing.json', data)
        report = validate_aggregate(fp)
        assert report.valid is False
        assert any('evaluation_id' in e['loc'] for e in report.errors)

    def test_extra_field_on_evaluation_log_fails(self, tmp_path: Path):
        data = {**VALID_AGGREGATE, 'unexpected_field': 'oops'}
        fp = _write_json(tmp_path, 'extra.json', data)
        report = validate_aggregate(fp)
        assert report.valid is False
        assert any('unexpected_field' in e['loc'] for e in report.errors)

    def test_extra_field_on_generation_args_fails(self, tmp_path: Path):
        data = json.loads(json.dumps(VALID_AGGREGATE))
        data['evaluation_results'][0]['generation_config'] = {
            'generation_args': {'temperature': 0.7, 'unknown_param': 'bad'}
        }
        fp = _write_json(tmp_path, 'extra_gen.json', data)
        report = validate_aggregate(fp)
        assert report.valid is False
        assert any('unknown_param' in e['loc'] for e in report.errors)

    def test_score_type_levels_without_level_names_fails(self, tmp_path: Path):
        data = json.loads(json.dumps(VALID_AGGREGATE))
        data['evaluation_results'][0]['metric_config'] = {
            'lower_is_better': False,
            'score_type': 'levels',
            # missing level_names and has_unknown_level
        }
        fp = _write_json(tmp_path, 'levels.json', data)
        report = validate_aggregate(fp)
        assert report.valid is False
        assert any('level_names' in e['msg'] for e in report.errors)

    def test_score_type_continuous_without_min_score_fails(
        self, tmp_path: Path
    ):
        data = json.loads(json.dumps(VALID_AGGREGATE))
        data['evaluation_results'][0]['metric_config'] = {
            'lower_is_better': False,
            'score_type': 'continuous',
            # missing min_score and max_score
        }
        fp = _write_json(tmp_path, 'continuous.json', data)
        report = validate_aggregate(fp)
        assert report.valid is False
        assert any('min_score' in e['msg'] for e in report.errors)

    def test_source_data_discriminated_error(self, tmp_path: Path):
        data = json.loads(json.dumps(VALID_AGGREGATE))
        data['evaluation_results'][0]['source_data'] = {
            'dataset_name': 'test',
            'source_type': 'hf_dataset',
            # valid hf_dataset, should pass
        }
        fp = _write_json(tmp_path, 'disc.json', data)
        report = validate_aggregate(fp)
        assert report.valid is True

    def test_source_data_wrong_source_type_fails(self, tmp_path: Path):
        data = json.loads(json.dumps(VALID_AGGREGATE))
        data['evaluation_results'][0]['source_data'] = {
            'dataset_name': 'test',
            'source_type': 'invalid_type',
        }
        fp = _write_json(tmp_path, 'bad_source.json', data)
        report = validate_aggregate(fp)
        assert report.valid is False

    def test_additional_details_non_string_values_fail(self, tmp_path: Path):
        data = json.loads(json.dumps(VALID_AGGREGATE))
        data['model_info']['additional_details'] = {'params_billions': 8.357}
        fp = _write_json(tmp_path, 'nonstr.json', data)
        report = validate_aggregate(fp)
        assert report.valid is False
        assert any('string' in e['msg'] for e in report.errors)

    def test_json_parse_error(self, tmp_path: Path):
        fp = tmp_path / 'bad.json'
        fp.write_text('{invalid json}', encoding='utf-8')
        report = validate_aggregate(fp)
        assert report.valid is False
        assert report.errors[0]['type'] == 'json_parse_error'


# ===================================================================
# Instance-level validation tests
# ===================================================================


class TestInstanceLevelValidation:
    def test_valid_single_turn_passes(self, tmp_path: Path):
        fp = _write_jsonl(tmp_path, 'valid.jsonl', [VALID_SINGLE_TURN])
        report = validate_instance_file(fp)
        assert report.valid is True
        assert report.line_count == 1

    def test_valid_multi_turn_passes(self, tmp_path: Path):
        fp = _write_jsonl(tmp_path, 'multi.jsonl', [VALID_MULTI_TURN])
        report = validate_instance_file(fp)
        assert report.valid is True

    @pytest.mark.parametrize('row', [VALID_SINGLE_TURN, VALID_MULTI_TURN])
    def test_a_row_with_messages_is_pointed_at_the_traces_file(
        self, tmp_path: Path, row: dict
    ):
        data = json.loads(json.dumps(row))
        data['messages'] = [
            {'turn_idx': 0, 'role': 'user', 'content': 'hi'},
        ]
        fp = _write_jsonl(tmp_path, 'messages.jsonl', [data])
        report = validate_instance_file(fp)
        assert report.valid is False
        assert any('messages was removed' in e['msg'] for e in report.errors)
        assert any('_traces.jsonl' in e['msg'] for e in report.errors)

    def test_answer_attribution_by_turn_index_fails(self, tmp_path: Path):
        data = json.loads(json.dumps(VALID_MULTI_TURN))
        data['answer_attribution'][0]['turn_idx'] = 3
        fp = _write_jsonl(tmp_path, 'turn_idx.jsonl', [data])
        report = validate_instance_file(fp)
        assert report.valid is False
        assert any('use step_id' in e['msg'] for e in report.errors)

    def test_single_turn_without_output_fails(self, tmp_path: Path):
        data = json.loads(json.dumps(VALID_SINGLE_TURN))
        del data['output']
        fp = _write_jsonl(tmp_path, 'no_output.jsonl', [data])
        report = validate_instance_file(fp)
        assert report.valid is False
        assert any('requires output' in e['msg'] for e in report.errors)

    def test_an_unscored_attempt_records_why(self, tmp_path: Path):
        data = json.loads(json.dumps(VALID_MULTI_TURN))
        data['evaluation']['score'] = None
        data['answer_attribution'] = []
        fp = _write_jsonl(tmp_path, 'unscored.jsonl', [data])
        report = validate_instance_file(fp)
        assert report.valid is False
        assert any('error must say why' in e['msg'] for e in report.errors)

        data['error'] = 'AgentTimeoutError: agent exceeded 900s'
        fp = _write_jsonl(tmp_path, 'unscored_with_error.jsonl', [data])
        report = validate_instance_file(fp)
        assert report.valid is True, report.errors

    def test_a_null_score_survives_dropping_unset_fields(self):
        data = json.loads(json.dumps(VALID_MULTI_TURN))
        data['evaluation'] = {'score': None, 'num_turns': None}
        data['error'] = 'AgentTimeoutError: agent exceeded 900s'

        dumped = InstanceLevelEvaluationLog.model_validate(data).model_dump(
            mode='json', exclude_none=True
        )

        assert dumped['evaluation'] == {'score': None}
        InstanceLevelEvaluationLog.model_validate(dumped)

    def test_multi_turn_without_a_final_output_passes(self, tmp_path: Path):
        data = json.loads(json.dumps(VALID_MULTI_TURN))
        del data['output']
        data['answer_attribution'] = []
        fp = _write_jsonl(tmp_path, 'no_output.jsonl', [data])
        report = validate_instance_file(fp)
        assert report.valid is True, report.errors

    def test_a_row_stored_as_030_keeps_its_messages(self, tmp_path: Path):
        data = json.loads(json.dumps(VALID_MULTI_TURN))
        data['schema_version'] = '0.3.0'
        data.pop('run_uuid', None)
        del data['output'], data['rollout_id']
        data['messages'] = [
            {'turn_idx': 0, 'role': 'user', 'content': 'Solve this problem'},
            {'turn_idx': 1, 'role': 'assistant', 'content': 'The answer is 42'},
        ]
        data['answer_attribution'] = [
            {
                'turn_idx': 1,
                'source': 'messages[1].content',
                'extracted_value': '42',
                'extraction_method': 'regex',
                'is_terminal': True,
            }
        ]
        data['evaluation']['is_correct'] = True
        fp = _write_jsonl(tmp_path, 'legacy.jsonl', [data])
        report = validate_instance_file(fp)
        assert report.valid is True, report.errors

    def test_invalid_line_in_middle_reports_correct_line_number(
        self, tmp_path: Path
    ):
        bad_line = {**VALID_SINGLE_TURN}
        del bad_line['evaluation_id']
        fp = _write_jsonl(
            tmp_path,
            'mid.jsonl',
            [VALID_SINGLE_TURN, bad_line, VALID_SINGLE_TURN],
        )
        report = validate_instance_file(fp)
        assert report.valid is False
        assert any('line 2' in e['loc'] for e in report.errors)

    def test_json_parse_error_reports_line_number(self, tmp_path: Path):
        fp = _write_jsonl(
            tmp_path, 'parse.jsonl', [VALID_SINGLE_TURN, '{bad json}']
        )
        report = validate_instance_file(fp)
        assert report.valid is False
        assert report.errors[0]['type'] == 'json_parse_error'
        assert 'line 2' in report.errors[0]['loc']

    def test_empty_jsonl_passes(self, tmp_path: Path):
        fp = tmp_path / 'empty.jsonl'
        fp.write_text('', encoding='utf-8')
        report = validate_instance_file(fp)
        assert report.valid is True
        assert report.line_count == 0

    def test_blank_lines_skipped(self, tmp_path: Path):
        lines = [
            json.dumps(VALID_SINGLE_TURN),
            '',
            '  ',
            json.dumps(VALID_SINGLE_TURN),
        ]
        fp = tmp_path / 'blanks.jsonl'
        fp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        report = validate_instance_file(fp)
        assert report.valid is True
        assert report.line_count == 2


# ===================================================================
# File dispatch and CLI tests
# ===================================================================


class TestFileDispatch:
    def test_json_dispatches_to_aggregate(self, tmp_path: Path):
        fp = _write_json(tmp_path, 'test.json', VALID_AGGREGATE)
        report = validate_file(fp)
        assert report.file_type == 'aggregate'

    def test_jsonl_dispatches_to_instance(self, tmp_path: Path):
        fp = _write_jsonl(tmp_path, 'test.jsonl', [VALID_SINGLE_TURN])
        report = validate_file(fp)
        assert report.file_type == 'instance'

    def test_unsupported_extension(self, tmp_path: Path):
        fp = tmp_path / 'test.csv'
        fp.write_text('a,b,c', encoding='utf-8')
        report = validate_file(fp)
        assert report.valid is False
        assert report.errors[0]['type'] == 'unsupported_extension'

    def test_fixed_depth_glob_expands_files_without_nested_matches(
        self, tmp_path: Path
    ):
        sub = tmp_path / 'sub'
        sub.mkdir()
        direct_json = _write_json(sub, 'a.json', VALID_AGGREGATE)
        direct_jsonl = _write_jsonl(sub, 'b.jsonl', [VALID_SINGLE_TURN])
        (sub / 'c.txt').write_text('ignored')
        nested = sub / 'nested'
        nested.mkdir()
        nested_json = _write_json(nested, 'hidden.json', VALID_AGGREGATE)

        paths = expand_paths([f'{sub}/*.json*'])

        assert direct_json in paths
        assert direct_jsonl in paths
        assert nested_json not in paths
        assert all(path.parent == sub for path in paths)

    def test_directory_arguments_are_rejected(self, tmp_path: Path):
        with pytest.raises(ValueError, match='directory arguments'):
            expand_paths([str(tmp_path)])

    def test_cli_accepts_absolute_local_datastore_path(self, tmp_path: Path):
        path = (
            tmp_path
            / 'local-output'
            / 'data'
            / 'benchmark'
            / 'org'
            / 'test-model'
            / 'f82b2807-fb31-4e42-a4a4-497d7d7a7e61.json'
        )
        path.parent.mkdir(parents=True)
        payload = {
            **VALID_AGGREGATE,
            'model_info': {
                'name': 'test-model',
                'id': 'org/test-model',
                'developer': 'org',
                'additional_details': {
                    'deployment_type': 'unknown',
                    'model_availability': 'unknown',
                },
            },
        }
        path.write_text(json.dumps(payload), encoding='utf-8')

        assert main([str(path), '--format', 'json']) == 0

    def test_explicit_recursive_glob_is_honored(self, tmp_path: Path):
        direct = _write_json(tmp_path, 'direct.json', VALID_AGGREGATE)
        nested_dir = tmp_path / 'nested'
        nested_dir.mkdir()
        nested = _write_json(nested_dir, 'nested.json', VALID_AGGREGATE)

        paths = expand_paths([f'{tmp_path}/**/*.json'])

        assert paths == [direct, nested]


class TestMaxErrors:
    def test_max_errors_caps_output(self, tmp_path: Path):
        bad_line = {**VALID_SINGLE_TURN}
        del bad_line['evaluation_id']
        lines = [bad_line] * 100
        fp = _write_jsonl(tmp_path, 'many.jsonl', lines)
        report = validate_instance_file(fp, max_errors=5)
        assert report.valid is False
        # Should have at most 5 real errors + 1 truncation message
        assert len(report.errors) <= 6
        assert any(e['type'] == 'truncated' for e in report.errors)


class TestOutputFormats:
    def test_json_output_is_valid_json(self, tmp_path: Path):
        fp = _write_json(tmp_path, 'test.json', VALID_AGGREGATE)
        report = validate_file(fp)
        output = render_report_json([report])
        parsed = json.loads(output)
        assert isinstance(parsed, list)
        assert len(parsed) == 1
        assert parsed[0]['valid'] is True

    def test_github_output_format(self, tmp_path: Path):
        data = {**VALID_AGGREGATE}
        del data['evaluation_id']
        fp = _write_json(tmp_path, 'fail.json', data)
        report = validate_file(fp)
        output = render_report_github([report])
        assert output.startswith('::error file=')

    def test_github_output_empty_on_pass(self, tmp_path: Path):
        fp = _write_json(tmp_path, 'pass.json', VALID_AGGREGATE)
        report = validate_file(fp)
        output = render_report_github([report])
        assert output == ''


class TestWarningVisibility:
    @staticmethod
    def render(report: ValidationReport, *, color: bool = False) -> str:
        stream = io.StringIO()
        console = Console(
            file=stream,
            width=100,
            no_color=not color,
            force_terminal=color,
            # force_terminal alone still drops color when TERM=dumb, which made every
            # color assertion depend on the terminal the suite happened to run in.
            color_system='standard' if color else None,
            legacy_windows=False,
        )
        render_report_rich(report, console)
        render_summary_rich([report], console)
        return stream.getvalue()

    @staticmethod
    def passing_report(
        warnings: list[dict[str, str]],
    ) -> ValidationReport:
        return ValidationReport(
            file_path=Path('data/bench/dev/model/x.json'),
            valid=True,
            file_type='aggregate',
            warnings=warnings,
        )

    def test_warning_only_file_is_visible_as_warn(self):
        output = self.render(
            self.passing_report(
                [
                    {
                        'loc': 'evaluation_results[0].metric_config',
                        'msg': 'something worth a second look',
                        'type': 'semantic_warning',
                    }
                ]
            )
        )

        assert 'WARN' in output
        assert 'PASS' not in output
        assert 'something worth a second look' in output
        assert 'evaluation_results[0].metric_config' in output

    def test_warning_summary_matches_local_validator_states(self):
        output = self.render(
            self.passing_report(
                [{'loc': '', 'msg': 'first', 'type': 'semantic_warning'}]
            )
        )

        assert '0 passed, 1 warning-only, 0 failed' in output
        assert '1 warnings' in output
        assert 'not merge-ready' in output

    def test_clean_pass_stays_clean(self):
        output = self.render(self.passing_report([]))

        assert 'PASS' in output
        assert 'WARN' not in output
        assert '1 passed, 0 warning-only, 0 failed' in output

    def test_failure_with_warning_stays_red(self):
        report = ValidationReport(
            file_path=Path('data/bench/dev/model/x.json'),
            valid=False,
            file_type='aggregate',
            errors=[
                {'loc': 'model_info', 'msg': 'boom', 'type': 'value_error'}
            ],
            warnings=[{'loc': '', 'msg': 'first', 'type': 'semantic_warning'}],
        )

        output = self.render(report, color=True)

        assert 'FAIL' in output
        assert '0 passed, 0 warning-only, 1 failed' in output
        assert '1 warnings' in output
        assert '\x1b[1;31m' in output
        assert '\x1b[1;33m' not in output


class TestExitCode:
    def test_exit_code_0_on_clean_pass(self, tmp_path: Path):
        path = (
            tmp_path
            / 'data'
            / 'benchmark'
            / 'org'
            / 'test-model'
            / 'f82b2807-fb31-4e42-a4a4-497d7d7a7e61.json'
        )
        path.parent.mkdir(parents=True)
        payload = {
            **VALID_AGGREGATE,
            'model_info': {
                'name': 'test-model',
                'id': 'org/test-model',
                'developer': 'org',
                'additional_details': {
                    'deployment_type': 'unknown',
                    'model_availability': 'unknown',
                },
            },
        }
        path.write_text(json.dumps(payload), encoding='utf-8')

        assert main([str(path), '--format', 'json']) == 0

    def test_exit_code_2_on_warning_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        fp = _write_json(tmp_path, 'warning.json', VALID_AGGREGATE)
        report = ValidationReport(
            file_path=fp,
            valid=True,
            file_type='aggregate',
            warnings=[
                {'loc': 'model_info', 'msg': 'fix me', 'type': 'warning'}
            ],
        )
        monkeypatch.setattr(
            'every_eval_ever.validator.validate.validate_file',
            lambda *args, **kwargs: report,
        )

        assert main([str(fp), '--format', 'json']) == 2

    def test_exit_code_1_on_failure(self, tmp_path: Path):
        data = {**VALID_AGGREGATE}
        del data['evaluation_id']
        fp = _write_json(tmp_path, 'fail.json', data)

        assert main([str(fp), '--format', 'json']) == 1

    def test_cli_rejects_single_turn_step_id_without_traces_file(
        self, tmp_path: Path
    ):
        uuid = 'f82b2807-fb31-4e42-a4a4-497d7d7a7e61'
        folder = tmp_path / 'data' / 'benchmark' / 'org' / 'test-model'
        folder.mkdir(parents=True)
        agg_path = folder / f'{uuid}.json'
        samples_path = folder / f'{uuid}_samples.jsonl'

        agg = {
            **VALID_AGGREGATE,
            'model_info': {
                'name': 'test-model',
                'id': 'org/test-model',
                'developer': 'org',
                'additional_details': {
                    'deployment_type': 'unknown',
                    'model_availability': 'unknown',
                },
            },
            'detailed_evaluation_results': {
                'format': 'jsonl',
                'file_path': f'data/benchmark/org/test-model/{uuid}_samples.jsonl',
                'item_score_type': 'binary',
                'total_rows': 1,
            },
        }
        sample = json.loads(json.dumps(VALID_SINGLE_TURN))
        sample['answer_attribution'][0]['step_id'] = 1

        agg_path.write_text(json.dumps(agg), encoding='utf-8')
        samples_path.write_text(json.dumps(sample) + '\n', encoding='utf-8')

        assert main([str(agg_path), str(samples_path), '--format', 'json']) == 1

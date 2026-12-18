import json

import pytest
import yaml

from every_eval_ever.adapters.multi_swe_bench import adapter
from every_eval_ever.adapters.multi_swe_bench.adapter import convert_submissions


def _submission(root, name, total_instances, submission_name='Agent + gpt-5'):
    submission = root / name
    (submission / 'results').mkdir(parents=True)
    (submission / 'metadata.yaml').write_text(
        yaml.safe_dump({'name': submission_name}),
        encoding='utf-8',
    )
    (submission / 'results' / 'results.json').write_text(
        json.dumps(
            {
                'total_instances': total_instances,
                'resolved': ['one'],
            }
        ),
        encoding='utf-8',
    )
    return submission


def _convert(tmp_path, submissions):
    return convert_submissions(
        [(submission, 'python') for submission in submissions],
        retrieved_timestamp='1234',
        output_dir=str(tmp_path / 'data' / 'multi-swe-bench'),
    )


def test_bad_submission_does_not_discard_valid_submission(tmp_path):
    good = _submission(tmp_path, '20260101_gpt-5_agent', 2)
    bad = _submission(tmp_path, '20260101_gpt-5_broken', 0)

    result = _convert(tmp_path, [good, bad])

    assert len(result.records) == 1
    assert len(result.failures) == 1
    assert result.failures[0].source_record['submission_dir'] == str(bad)


def test_nested_model_identity_does_not_fail_publication_batch(
    tmp_path, monkeypatch
):
    good = _submission(tmp_path, '20260101_agent_gpt-5', 2)
    nested = _submission(
        tmp_path, '20260101_agent_gpt-5-nested', 2, 'Agent + gpt-5-nested'
    )
    original = adapter.resolve_model_identity

    def resolve(model_name):
        if model_name == 'gpt-5-nested':
            return 'org/family/model:revision', 'org', {}
        return original(model_name)

    monkeypatch.setattr(adapter, 'resolve_model_identity', resolve)

    result = _convert(tmp_path, [good, nested])

    assert not result.failures
    assert len(result.records) == 2
    nested_output = next(
        record
        for record in result.records
        if record.eval_log.model_info.id == 'org/family/model:revision'
    )
    assert nested_output.developer == 'org'
    assert nested_output.model_name == 'family_model_revision'


@pytest.mark.parametrize(
    'submission_name',
    ['iSWE-Agent', 'CodeArts Agent + CodeArts-GLM-5.1', 'A + B + C'],
)
def test_submission_without_one_attributable_model_is_a_failure(
    tmp_path, submission_name
):
    submission = _submission(
        tmp_path, '20260101_some_agent', 2, submission_name
    )

    result = _convert(tmp_path, [submission])

    assert result.records == []
    assert len(result.failures) == 1


def test_identity_metric_and_agent_follow_the_conventions(tmp_path):
    submission = _submission(
        tmp_path,
        '20250329_MSWE-agent_OpenAI-o3-mini-high',
        4,
        'MSWE-agent + OpenAI-o3-mini-high',
    )

    [output] = _convert(tmp_path, [submission]).records
    log = output.eval_log

    assert log.model_info.id == 'openai/OpenAI-o3-mini'
    assert log.model_info.developer == 'openai'
    details = log.model_info.additional_details
    assert details['reasoning_effort'] == 'high'
    assert details['raw_model_id'] == 'OpenAI-o3-mini-high'
    assert 'agent' not in details
    [result] = log.evaluation_results
    assert result.metric_config.metric_id == 'multi_swe_bench.resolved_rate'
    agentic = result.generation_config.generation_args.agentic_eval_config
    assert agentic.additional_details == {'agent': 'MSWE-agent'}
    assert agentic.available_tools is None


def test_namespace_developer_is_the_canonical_org(tmp_path):
    submission = _submission(
        tmp_path, '20250329_MSWE-agent_Qwen', 4, 'MSWE-agent + Qwen2.5-72B'
    )

    [output] = _convert(tmp_path, [submission]).records

    assert output.eval_log.model_info.id == 'Qwen/Qwen2.5-72B'
    assert output.eval_log.model_info.developer == 'alibaba'

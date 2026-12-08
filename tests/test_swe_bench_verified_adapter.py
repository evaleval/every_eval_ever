import json

import yaml

from every_eval_ever.adapters.swe_bench_verified.adapter import (
    convert_submissions,
)


def _submission(root, name, model):
    submission = root / name
    (submission / 'results').mkdir(parents=True)
    (submission / 'metadata.yaml').write_text(
        yaml.safe_dump(
            {
                'tags': {'model': [model]} if model is not None else {},
                'info': {},
            }
        ),
        encoding='utf-8',
    )
    (submission / 'results' / 'results.json').write_text(
        json.dumps({'resolved': ['one']}),
        encoding='utf-8',
    )
    return submission


def test_missing_model_does_not_discard_valid_submission(tmp_path):
    good = _submission(tmp_path, 'good', 'openai/gpt-5')
    bad = _submission(tmp_path, 'bad', None)

    result = convert_submissions(
        [good, bad],
        retrieved_timestamp='1234',
        total_instances=2,
        output_dir=str(tmp_path / 'data' / 'swe-bench'),
    )

    assert len(result.records) == 1
    assert len(result.failures) == 1
    assert result.failures[0].source_record['submission_dir'] == str(bad)


def test_nested_model_identity_is_flattened_only_for_output_path(tmp_path):
    nested = _submission(tmp_path, 'nested', 'org/family/model:revision')

    result = convert_submissions(
        [nested],
        retrieved_timestamp='1234',
        total_instances=2,
        output_dir=str(tmp_path / 'data' / 'swe-bench'),
    )

    assert not result.failures
    assert len(result.records) == 1
    output = result.records[0]
    assert output.developer == 'org'
    assert output.model_name == 'family_model_revision'
    assert output.eval_log.model_info.id == 'org/family/model:revision'


def _convert_one(tmp_path, name, model):
    submission = _submission(tmp_path, name, model)
    return convert_submissions(
        [submission],
        retrieved_timestamp='1234',
        total_instances=2,
        output_dir=str(tmp_path / 'data' / 'swe-bench'),
    )


def test_display_name_and_second_org_spelling_are_normalized(tmp_path):
    [qwen] = _convert_one(tmp_path, 'qwen', 'Qwen 2.5').records
    assert qwen.eval_log.model_info.id == 'Qwen/Qwen-2.5'
    assert qwen.eval_log.model_info.developer == 'alibaba'
    assert qwen.eval_log.model_info.name == 'Qwen 2.5'

    [kimi] = _convert_one(
        tmp_path, 'kimi', 'moonshot/kimi-k2-0711-preview'
    ).records
    assert kimi.eval_log.model_info.id == 'moonshotai/kimi-k2-0711-preview'
    assert kimi.eval_log.model_info.developer == 'moonshotai'


def test_finetune_is_credited_to_its_author_not_the_base_lab(tmp_path):
    [record] = _convert_one(tmp_path, 'swellama', 'SWE-Llama').records
    assert record.eval_log.model_info.id == 'princeton-nlp/SWE-Llama'


def test_unattributable_model_is_a_failure(tmp_path):
    result = _convert_one(tmp_path, 'doubao', 'Doubao-Seed-Code')
    assert result.records == []
    assert 'no developer could be attributed' in result.failures[0].reason


def test_metric_id_and_system_details_in_agentic_config(tmp_path):
    [record] = _convert_one(tmp_path, 'gpt', 'gpt-4o-2024-08-06').records
    [result] = record.eval_log.evaluation_results
    assert result.metric_config.metric_id == 'swe_bench_verified.resolved_rate'
    agentic = json.loads(
        result.generation_config.additional_details['agentic_eval_config']
    )
    assert 'available_tools' not in agentic
    assert set(agentic['additional_details']) == {
        'submission_name',
        'agent_organization',
        'open_source_system',
        'attempts',
    }
    assert (
        'submission_name' not in record.eval_log.model_info.additional_details
    )

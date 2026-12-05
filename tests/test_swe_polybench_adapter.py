import json
from collections import Counter

import yaml

from every_eval_ever.adapters.swe_polybench.adapter import (
    process_submission_result,
)


def test_unknown_instance_is_reported_without_discarding_known_language(
    tmp_path,
):
    submission = tmp_path / '20260101_agent_gpt-5'
    logs = submission / 'logs'
    logs.mkdir(parents=True)
    (submission / 'metadata.yaml').write_text(
        yaml.safe_dump({'name': 'submission'}),
        encoding='utf-8',
    )
    (logs / 'known_result.json').write_text(
        json.dumps(
            {
                'instance_id': 'known',
                'resolved': True,
            }
        ),
        encoding='utf-8',
    )
    (logs / 'unknown_result.json').write_text(
        json.dumps(
            {
                'instance_id': 'unknown',
                'resolved': True,
            }
        ),
        encoding='utf-8',
    )

    result = process_submission_result(
        submission,
        'PB',
        {'known': 'python'},
        Counter({'python': 2}),
        '1234',
        yaml,
    )

    assert len(result.records) == 1
    assert result.records[0][1] == 'python'
    assert len(result.failures) == 1
    assert result.failures[0].source_record['instance_id'] == 'unknown'


def _single_result_submission(root, dir_name):
    submission = root / dir_name
    logs = submission / 'logs'
    logs.mkdir(parents=True)
    (submission / 'metadata.yaml').write_text(
        yaml.safe_dump({'name': 'Some Agent'}), encoding='utf-8'
    )
    (logs / 'known_result.json').write_text(
        json.dumps({'instance_id': 'known', 'resolved': True}),
        encoding='utf-8',
    )
    return submission


def _process(submission):
    return process_submission_result(
        submission, 'PB', {'known': 'python'}, Counter({'python': 2}), '1', yaml
    )


def test_directory_without_a_model_is_a_failure(tmp_path):
    for dir_name in ('20251208_atlassian-rovo-dev', '20260201_iswe_agent'):
        result = _process(_single_result_submission(tmp_path, dir_name))
        assert result.records == []
        assert 'names no model' in result.failures[0].reason


def test_record_carries_metric_id_and_agent_in_agentic_config(tmp_path):
    result = _process(
        _single_result_submission(tmp_path, '20260430_kodah_gpt-5-mini')
    )
    [(log, _)] = result.records
    assert log.model_info.id == 'openai/gpt-5-mini'
    assert 'agent' not in log.model_info.additional_details
    [evaluation] = log.evaluation_results
    assert evaluation.metric_config.metric_id == 'swe_polybench.resolved_rate'
    agentic = json.loads(
        evaluation.generation_config.additional_details['agentic_eval_config']
    )
    assert agentic == {'additional_details': {'agent': 'kodah'}}

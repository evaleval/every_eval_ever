import json

import pytest

from every_eval_ever.adapters.self_recognition_bench.adapter import (
    convert,
    model_ids,
)


def test_release_model_map_is_read_as_data():
    assert model_ids(
        "MODELS = {'r': 'lab/request-v1'}\nraise RuntimeError()"
    ) == {'r': 'lab/request-v1'}


def test_preserves_scores_and_task_specific_run(tmp_path):
    rows = [
        {
            'reader': 'r',
            'task': task,
            'run': run,
            'score': score,
            'judgments': 80,
            'scenarios': 10,
        }
        for task, run, score in [
            ('inline_ab', 'openrouter-panel-15', 0.825),
            (
                'negotiation_participant_yn',
                'openrouter-panel-15-participant',
                0.45,
            ),
        ]
    ]
    source = '\n'.join(json.dumps(row) for row in rows)
    mapping = {'r': 'lab/request-v1'}
    convert(source, mapping, tmp_path / 'data')
    [path] = (tmp_path / 'data').rglob('*.json')
    record = json.loads(path.read_text())
    ab, yn = record['evaluation_results']
    assert record['model_info']['id'] == mapping['r']
    assert ab['score_details']['score'] == rows[0]['score']
    assert yn['score_details']['score'] == rows[1]['score']
    assert yn['score_details']['details']['source_run'] == rows[1]['run']
    assert ab['metric_config']['metric_id'] != yn['metric_config']['metric_id']
    with pytest.raises(ValueError, match='Duplicate source row'):
        convert(
            source + '\n' + json.dumps(rows[0]), mapping, tmp_path / 'invalid'
        )
    assert not (tmp_path / 'invalid').exists()

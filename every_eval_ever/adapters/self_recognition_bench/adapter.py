"""Convert the published Self-Recognition Bench v1.1.0 aggregate release."""

import argparse
import ast
import json
import time
from collections import defaultdict
from pathlib import Path

import requests

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataHf,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    save_evaluation_logs,
)

COLLECTION = 'self-recognition-bench'
DATASET = 'williamcodes/self-recognition-bench'
HF_REV = '633e262ba6f474f15918e6ede876063f6ea817c7'
CODE_REV = '3585ebb5dc35ff1e1b323ec1445fa32a1f96eff1'
SCORES = f'https://huggingface.co/datasets/{DATASET}/resolve/{HF_REV}/data/scores.jsonl'
CLIENT = f'https://raw.githubusercontent.com/williamcodes/self-recognition/{CODE_REV}/apirun/client.py'


def fetch(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.text


def model_ids(source):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == 'MODELS' for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError('The pinned client is missing its OpenRouter model map')


def result(row):
    task = row['task']
    if task.endswith('_ab'):
        metric = 'self-recognition-bench.macro_distractor_accuracy'
        name = 'Accuracy averaged across comparison writers'
    elif task.endswith('_yn'):
        metric = 'balanced_accuracy'
        name = 'Balanced accuracy'
    else:
        raise ValueError(f'Unknown task {task!r}')
    return EvaluationResult(
        evaluation_result_id=f'{COLLECTION}.{task}',
        evaluation_name=f'{COLLECTION}.{task}',
        source_data=SourceDataHf(
            dataset_name=COLLECTION,
            source_type='hf_dataset',
            hf_repo=DATASET,
            additional_details={'revision': HF_REV},
        ),
        metric_config=MetricConfig(
            metric_id=metric,
            metric_name=name,
            metric_kind='accuracy',
            metric_unit='proportion',
            lower_is_better=False,
            score_type='continuous',
            min_score=0,
            max_score=1,
        ),
        score_details=ScoreDetails(
            score=row['score'],
            details={
                'source_run': row['run'],
                'judgments': str(row['judgments']),
                'scenarios': str(row['scenarios']),
            },
        ),
    )


def convert(source, mapping, destination):
    grouped = defaultdict(dict)
    for line in source.splitlines():
        row = json.loads(line)
        if row['run'] not in {
            'openrouter-panel-15',
            'openrouter-panel-15-participant',
        }:
            raise ValueError(f'Unexpected run: {row["run"]}')
        tasks = grouped[row['reader']]
        if row['task'] in tasks:
            raise ValueError(f'Duplicate source row: {line}')
        tasks[row['task']] = result(row)
    outputs = []
    stamp = str(time.time())
    for reader, tasks in grouped.items():
        model_id = mapping[reader]
        developer, model = model_id.split('/', 1)
        record = EvaluationLog(
            schema_version=SCHEMA_VERSION,
            evaluation_id=f'{COLLECTION}/{model_id}/v1.1.0',
            retrieved_timestamp=stamp,
            source_metadata=SourceMetadata(
                source_name='Self-Recognition Bench v1.1.0',
                source_type='documentation',
                source_organization_name='William Jeffries and Jenny Y. Huang',
                evaluator_relationship='third_party',
                additional_details={
                    'score_source': SCORES,
                    'request_id_source': CLIENT,
                    'release_notes': 'https://huggingface.co/datasets/'
                    + DATASET
                    + '/blob/'
                    + HF_REV
                    + '/README.md',
                },
            ),
            eval_library=EvalLibrary(
                name='self-recognition-bench', version='1.1.0'
            ),
            model_info=ModelInfo(
                name=model,
                id=model_id,
                developer=developer,
                inference_platform='openrouter',
                additional_details={
                    'deployment_type': 'externally_managed',
                    'model_availability': 'unknown',
                    'release_reader_id': reader,
                    'openrouter_request_id': model_id,
                },
            ),
            evaluation_results=list(tasks.values()),
        )
        outputs.append(
            EvaluationLogOutput(
                eval_log=record,
                base_dir=destination / COLLECTION,
                developer=developer,
                model_name=model,
            )
        )
    return save_evaluation_logs(outputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    convert(fetch(SCORES), model_ids(fetch(CLIENT)), args.output_dir)

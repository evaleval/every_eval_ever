"""Convert a complete OlmoEval ARC-Easy run into Every Eval Ever records."""

import argparse
import hashlib
import json
import math
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path

from every_eval_ever.converters.common.publication import (
    publish_evaluation_logs,
)
from every_eval_ever.eval_types import (
    DetailedEvaluationResults,
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    GenerationConfig,
    InferenceEngine,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataHf,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordFailure,
    default_failure_report_path,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.io import (
    datastore_output_dir,
    datastore_repo_file_path,
)
from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog

COLLECTION = 'olmo-eval'
TASK = 'arc_easy:mc:olmo3base'
BENCHMARK = 'ai2-reasoning-challenge-arc'
METRIC = 'accuracy:logprob'
RESULT_ID = f'{TASK}/{METRIC}'
EXPECTED_ROWS = 2376


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_rows(run_dir, kind, task_hash):
    suffix = f'arc_easy_mc_olmo3base_{task_hash[-6:]}-{kind}.jsonl'
    [path] = list((run_dir / kind).glob(f'*/{suffix}'))
    with path.open(encoding='utf-8') as reader:
        return [json.loads(line) for line in reader]


def metadata(run_dir):
    manifest = read_json(run_dir / 'manifest.json')
    metrics = read_json(run_dir / 'metrics.json')
    run = manifest['run']
    model = manifest['model']
    [task] = metrics['tasks']
    config = task['config']
    dataset = config['data_source']
    score = task['metrics']['accuracy']['logprob']
    if (
        run['status'] != 'complete'
        or run['errors']
        or metrics['errors']
        or run['run_id'] != metrics['experiment_id']
        or run['git']['dirty']
        or task['task'] != TASK
        or task['primary_metric'] != METRIC
        or task['instances_failed'] != 0
        or task.get('scoring_failures')
        or any(
            task[key] != EXPECTED_ROWS
            for key in (
                'num_instances',
                'instances_saved',
                'instances_processed',
            )
        )
        or config['limit'] is not None
        or config['num_fewshot'] != 5
        or (dataset['path'], dataset['subset'], dataset['split'])
        != ('allenai/ai2_arc', 'ARC-Easy', 'test')
        or metrics['summary'][TASK] != {'metric': METRIC, 'score': score}
        or not model['revision']
    ):
        raise ValueError(
            'Input is not a complete standalone OlmoEval ARC-Easy run'
        )
    return run, model, task, score


def build_log(run_dir, checkpoint_path, retrieved_timestamp, source_url=None):
    run, model, task, score = metadata(run_dir)
    checkpoint = read_json(checkpoint_path)
    config = task['config']
    dataset = config['data_source']
    raw_id = model['path']
    developer = raw_id.split('/', 1)[0]
    training = checkpoint['train_state']
    if training['hf_repo_id'] != raw_id:
        raise ValueError('Checkpoint metadata model does not match the run')
    timestamp = str(datetime.fromisoformat(run['finished_at']).timestamp())
    source_details = {
        'scope': 'Complete ARC-Easy split using the OlmoBaseEval task configuration',
        'olmo_eval_run_id': run['run_id'],
        'task_hash': task['task_hash'],
        'gpu_type': run['environment']['gpu_type'],
        'gpu_count': str(run['environment']['gpu_count']),
        'duration_seconds': str(run['duration_seconds']),
        'environment': json.dumps(
            run['environment']['packages'], sort_keys=True
        ),
        'model_registry_status': 'unverified_exact_hugging_face_id',
        'harness_registry_status': 'unverified_upstream_repository_slug',
    }
    parity_path = run_dir / 'official-request-parity.json'
    if parity_path.is_file():
        parity = read_json(parity_path)
        if (
            parity['total'] != EXPECTED_ROWS
            or parity[
                'exact_native_id_doc_id_label_context_continuations_matches'
            ]
            != EXPECTED_ROWS
        ):
            raise ValueError(
                'Archived official requests do not match the local run'
            )
        source_details['official_request_parity'] = json.dumps(
            parity, sort_keys=True
        )
        source_details['official_request_parity_sha256'] = hashlib.sha256(
            parity_path.read_bytes(), usedforsecurity=False
        ).hexdigest()
    if source_url is not None:
        source_details['source_url'] = source_url
    return EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=f'{COLLECTION}/{raw_id}/{model["revision"]}/{run["run_id"]}',
        retrieved_timestamp=retrieved_timestamp,
        evaluation_timestamp=timestamp,
        source_metadata=SourceMetadata(
            source_name='OlmoEval standalone ARC-Easy evaluation',
            source_type='evaluation_run',
            source_organization_name=developer,
            source_organization_url=f'https://huggingface.co/{developer}',
            evaluator_relationship='first_party',
            additional_details=source_details,
        ),
        eval_library=EvalLibrary(
            name='olmo-eval',
            version=run['olmo_eval_version'],
            additional_details={
                'commit': run['git']['commit'],
                'repository': 'https://github.com/allenai/olmo-eval',
            },
        ),
        model_info=ModelInfo(
            name=model['name'],
            id=raw_id,
            developer=developer,
            inference_engine=InferenceEngine(
                name='HGptProvider (native HGpt PyTorch)',
                version=run['environment']['packages']['torch'],
            ),
            additional_details={
                'deployment_type': 'self_deployed',
                'model_availability': 'open_weights',
                'model_type': 'base',
                'revision': model['revision'],
                'checkpoint_directory': f'checkpoints/{checkpoint["name"]}',
                'checkpoint_step': str(checkpoint['step']),
                'parameters': str(training['total_params']),
                'training_tokens': str(training['tokens_seen']),
                'dtype': model['provider_config']['dtype'],
                'checkpoint_url': (
                    f'https://huggingface.co/{raw_id}/tree/{model["revision"]}'
                    f'/checkpoints/{checkpoint["name"]}'
                ),
            },
        ),
        evaluation_results=[
            EvaluationResult(
                evaluation_result_id=RESULT_ID,
                evaluation_name=BENCHMARK,
                source_data=SourceDataHf(
                    dataset_name='ARC-Easy',
                    source_type='hf_dataset',
                    hf_repo=dataset['path'],
                    hf_split=dataset['split'],
                    samples_number=EXPECTED_ROWS,
                    additional_details={
                        'configuration': dataset['subset'],
                        'license': 'CC-BY-SA-4.0',
                        'attribution': 'Peter Clark et al., Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge',
                        'citation': 'https://arxiv.org/abs/1803.05457',
                    },
                ),
                evaluation_timestamp=timestamp,
                metric_config=MetricConfig(
                    metric_id='accuracy',
                    metric_name='Accuracy',
                    metric_kind='accuracy',
                    metric_unit='proportion',
                    score_type='continuous',
                    lower_is_better=False,
                    min_score=0.0,
                    max_score=1.0,
                    metric_parameters={
                        'choice_scoring': 'sum log probability per character'
                    },
                ),
                score_details=ScoreDetails(
                    score=score, details={'num_instances': str(EXPECTED_ROWS)}
                ),
                generation_config=GenerationConfig(
                    additional_details={
                        'task_spec': TASK,
                        'request_type': 'loglikelihood',
                        'task_config': json.dumps(config, sort_keys=True),
                    }
                ),
            )
        ],
    ), task['task_hash']


def sample_rows(run_dir, task_hash, log):
    requests = read_rows(run_dir, 'requests', task_hash)
    predictions = read_rows(run_dir, 'predictions', task_hash)
    by_id = {row['native_id']: row for row in predictions}
    if len(by_id) != len(predictions) or len(
        {row['native_id'] for row in requests}
    ) != len(requests):
        raise ValueError('Input has duplicate ARC native IDs')
    if (
        set(by_id) != {row['native_id'] for row in requests}
        or len(by_id) != EXPECTED_ROWS
    ):
        raise ValueError('ARC prediction and request coverage is incomplete')
    samples = []
    for request in requests:
        row = by_id[request['native_id']]
        doc = request['doc']
        outputs = row['model_output']
        if (
            request['request_type'] != 'loglikelihood'
            or request['request']['provider_request']['provider']
            != 'HGptProvider'
            or row['label'] != doc['gold_idx']
            or [output['text'] for output in outputs]
            != request['request']['continuations']
        ):
            raise ValueError(
                f'Inconsistent request and prediction for {row["native_id"]}'
            )
        normalized = [
            output['sum_logits'] / max(output['num_chars'], 1)
            for output in outputs
        ]
        selected = max(range(len(normalized)), key=normalized.__getitem__)
        score = row['instance_metrics']['accuracy']['logprob']
        if not all(map(math.isfinite, normalized)) or score != float(
            selected == row['label']
        ):
            raise ValueError(
                f'Choice or metric mismatch for {row["native_id"]}'
            )
        answer = outputs[selected]['text']
        raw = doc['query']
        reference = [outputs[row['label']]['text']]
        payload = json.dumps(
            {'raw': raw, 'reference': reference},
            sort_keys=True,
            separators=(',', ':'),
        )
        samples.append(
            InstanceLevelEvaluationLog.model_validate(
                {
                    'schema_version': SCHEMA_VERSION,
                    'evaluation_id': log.evaluation_id,
                    'evaluation_result_id': RESULT_ID,
                    'evaluation_name': BENCHMARK,
                    'model_id': log.model_info.id,
                    'sample_id': row['native_id'],
                    'sample_hash': hashlib.sha256(
                        payload.encode('utf-8')
                    ).hexdigest(),
                    'interaction_type': 'single_turn',
                    'input': {
                        'raw': raw,
                        'reference': reference,
                        'choices': doc['choices'],
                        'formatted': request['request']['context'],
                    },
                    'output': {'raw': [answer]},
                    'answer_attribution': [
                        {
                            'turn_idx': 0,
                            'source': 'output.raw',
                            'extracted_value': answer,
                            'extraction_method': 'argmax_logprob_per_character',
                            'is_terminal': True,
                        }
                    ],
                    'evaluation': {'score': score, 'is_correct': score == 1.0},
                    'metadata': {
                        'evaluated_continuations': json.dumps(
                            [output['text'] for output in outputs]
                        ),
                        'logprob_per_character': json.dumps(normalized),
                        'request_type': 'loglikelihood',
                    },
                }
            )
        )
    accuracy = sum(sample.evaluation.score for sample in samples) / len(samples)
    if not math.isclose(
        accuracy, log.evaluation_results[0].score_details.score, abs_tol=1e-15
    ):
        raise ValueError(
            'Instance scores do not reproduce the reported accuracy'
        )
    return samples


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--checkpoint-metadata', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--source-url')
    parser.add_argument('--include-instances', action='store_true')
    return parser.parse_args()


def run(args):
    try:
        log, task_hash = build_log(
            args.run_dir,
            args.checkpoint_metadata,
            str(time.time()),
            args.source_url,
        )
        samples = sample_rows(args.run_dir, task_hash, log)
        if not args.include_instances:
            return save_evaluation_logs(
                [
                    EvaluationLogOutput(
                        eval_log=log,
                        base_dir=args.output_dir / COLLECTION,
                        developer=log.model_info.developer,
                        model_name=log.model_info.name,
                    )
                ]
            )
        file_id = str(uuid.uuid4())
        sample_name = f'{file_id}_samples.jsonl'
        model = log.model_info
        with tempfile.TemporaryDirectory() as temporary:
            staged = Path(temporary) / 'data'
            path = (
                datastore_output_dir(
                    staged, COLLECTION, model.id, model.developer
                )
                / sample_name
            )
            path.parent.mkdir(parents=True)
            digest = hashlib.sha256()
            with path.open('wb') as stream:
                for item in samples:
                    line = (
                        item.model_dump_json(exclude_none=True) + '\n'
                    ).encode('utf-8')
                    stream.write(line)
                    digest.update(line)
            log.detailed_evaluation_results = DetailedEvaluationResults(
                format='jsonl',
                hash_algorithm='sha256',
                checksum=digest.hexdigest(),
                file_path=datastore_repo_file_path(
                    COLLECTION, model.id, model.developer, sample_name
                ),
                total_rows=len(samples),
            )
            return publish_evaluation_logs(
                [log],
                args.output_dir,
                [file_id],
                staged_output_dir=staged,
                collection_override=COLLECTION,
            )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        failure = SourceRecordFailure(
            source_ref=str(args.run_dir), reason=str(exc)
        )
        result = SourceConversionResult(
            source_name=COLLECTION,
            total_records=1,
            records=[],
            failures=[failure],
        )
        report = save_failure_report(
            result, default_failure_report_path(args.output_dir / COLLECTION)
        )
        print(f'Failure report: {report}')
        result.raise_if_incomplete()


if __name__ == '__main__':
    run(parse_args())

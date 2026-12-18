from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from every_eval_ever.adapters.openeval import adapter
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog
from every_eval_ever.validate import validate_file


def sample_payload() -> dict:
    return {
        'bench': [
            {
                'benchmark_name': 'ifeval',
                'benchmark_version': 'v1',
                'paper_url': 'https://arxiv.org/abs/2311.07911',
                'dataset_url': 'https://huggingface.co/datasets/google/IFEval',
                'benchmark_tags': ['instruction following'],
            },
            {
                'benchmark_name': 'mmlu_pro',
                'benchmark_version': '',
                'paper_url': 'https://neurips.cc/virtual/2024/poster/97435',
                'dataset_url': 'https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro',
                'benchmark_tags': ['knowledge', 'multiple_choice'],
            },
        ],
        'item': [
            {
                'item_id': 'ifeval_20260305T211125Z_0',
                'schema_version': '1.0',
                'item_metadata': {'source': 'ifeval'},
                'item_content': {
                    'input': ['Write one sentence.'],
                    'references': ['{"output":{"text":"A sentence."}}'],
                },
            },
            {
                'item_id': 'ifeval_20260305T211125Z_1',
                'schema_version': '1.0',
                'item_metadata': {'source': 'ifeval'},
                'item_content': {
                    'input': ['Write two words.'],
                    'references': ['{"output":{"text":"two words"}}'],
                },
            },
            {
                'item_id': 'mmlu-pro_20260305T211125Z_0',
                'schema_version': '1.0',
                'item_metadata': {'source': 'mmlu_pro'},
                'item_content': {
                    'input': ['Which answer is correct?'],
                    'references': ['{"output":{"text":"B"}}'],
                },
            },
        ],
        'response': [
            {
                'response_id': 'ifeval_20260305T211125Z_0_gemma-2b-it_0',
                'model': {
                    'name': 'gemma-2b-it',
                    'size': '2b',
                    'model_adaptation': {
                        'generation_parameters': (
                            '{"temperature": 0.0, "top_p": 1, '
                            '"top_k": 1, "max_tokens": 4096, '
                            '"do_sample": false}'
                        )
                    },
                },
                'scores': {
                    'metric': [{'name': 'ifeval_strict_accuracy'}],
                    'value': [0.0],
                },
                'response_content': ['{"text":"One sentence."}'],
                'item_adaptation': {'request_input': ['Write one sentence.']},
            },
            {
                'response_id': 'ifeval_20260305T211125Z_1_gemma-2b-it_0',
                'model': {
                    'name': 'gemma-2b-it',
                    'size': '2b',
                    'model_adaptation': {
                        'generation_parameters': (
                            '{"temperature": 0.0, "top_p": 1, '
                            '"top_k": 1, "max_tokens": 4096, '
                            '"do_sample": false}'
                        )
                    },
                },
                'scores': {
                    'metric': [{'name': 'ifeval_strict_accuracy'}],
                    'value': [1.0],
                },
                'response_content': ['two words'],
                'item_adaptation': {'request_input': ['Write two words.']},
            },
            {
                'response_id': 'mmlu-pro_20260305T211125Z_0_gpt-4o_0',
                'model': {
                    'name': 'gpt-4o',
                    'model_adaptation': {
                        'generation_parameters': '{"temperature": 0.0}'
                    },
                },
                'scores': {
                    'metric': [
                        {
                            'name': 'accuracy',
                            'models': ['judge-model'],
                            'extra_artifacts': {'type': ['judge_trace']},
                        },
                        {'name': 'macro_f1'},
                    ],
                    'value': [0.75, 0.6],
                },
                'response_content': ['B'],
                'item_adaptation': {
                    'request_input': ['Which answer is correct?']
                },
            },
        ],
    }


def logs_by_model() -> dict[str, EvaluationLog]:
    bundles = adapter.make_logs(
        sample_payload(),
        retrieved_timestamp='1234567890.0',
        revision='test-revision',
    )
    return {bundle.log.model_info.name: bundle.log for bundle in bundles}


def test_make_logs_validate_against_schema():
    logs = logs_by_model()

    assert set(logs) == {'gemma-2b-it', 'gpt-4o'}
    for log in logs.values():
        validated = EvaluationLog.model_validate(log.model_dump())
        assert validated.source_metadata.source_name == 'OpenEval'
        assert validated.source_metadata.source_type.value == 'evaluation_run'
        assert (
            validated.source_metadata.source_organization_name
            == 'Open Eval Commons'
        )
        assert (
            validated.source_metadata.additional_details['hf_repo']
            == 'Open-Eval-Commons/OpenEval'
        )
        assert (
            validated.source_metadata.additional_details['partial_export']
            == 'false'
        )


def test_scores_are_aggregated_by_model_benchmark_and_metric():
    gemma = logs_by_model()['gemma-2b-it']

    assert gemma.model_info.developer == 'google'
    assert gemma.model_info.id == 'google/gemma-2b-it'
    assert len(gemma.evaluation_results) == 1

    result = gemma.evaluation_results[0]
    assert result.evaluation_name == 'openeval.ifeval.ifeval-strict-accuracy'
    assert result.metric_config.metric_id == (
        'openeval.ifeval.ifeval-strict-accuracy'
    )
    assert result.score_details.score == 0.5
    assert result.score_details.uncertainty.num_samples == 2
    assert result.metric_config.min_score == 0.0
    assert result.metric_config.max_score == 1.0
    assert result.metric_config.metric_unit == 'proportion'
    assert (
        result.metric_config.additional_details['score_values_are_binary']
        == 'true'
    )
    assert result.source_data.source_type == 'hf_dataset'
    assert result.source_data.hf_repo == 'Open-Eval-Commons/OpenEval'
    assert result.source_data.dataset_name == 'ifeval'


def test_benchmark_prefix_matching_handles_underscores():
    gpt = logs_by_model()['gpt-4o']

    assert len(gpt.evaluation_results) == 2
    names = {result.evaluation_name for result in gpt.evaluation_results}
    assert names == {
        'openeval.mmlu-pro.accuracy',
        'openeval.mmlu-pro.macro-f1',
    }
    for result in gpt.evaluation_results:
        assert result.source_data.dataset_name == 'mmlu_pro'

    accuracy = {
        result.metric_config.metric_name: result
        for result in gpt.evaluation_results
    }['accuracy']
    assert (
        accuracy.metric_config.additional_details['metric_models_json']
        == '["judge-model"]'
    )
    assert (
        accuracy.metric_config.additional_details['extra_artifact_types_json']
        == '["judge_trace"]'
    )
    # accuracy's range comes from its definition, not from the 0.75 observed
    assert accuracy.metric_config.metric_unit == 'proportion'
    assert (
        accuracy.metric_config.min_score,
        accuracy.metric_config.max_score,
    ) == (
        0.0,
        1.0,
    )
    assert (
        accuracy.metric_config.additional_details['score_values_are_binary']
        == 'false'
    )
    assert accuracy.metric_config.additional_details['bounds_source'] == (
        'metric_definition'
    )


def test_a_metric_of_unknown_range_and_direction_is_marked_not_guessed():
    gpt = logs_by_model()['gpt-4o']
    macro_f1 = {
        result.metric_config.metric_name: result.metric_config
        for result in gpt.evaluation_results
    }['macro_f1']
    assert macro_f1.min_score is None and macro_f1.max_score is None
    assert macro_f1.score_type is None and macro_f1.metric_unit is None
    assert macro_f1.additional_details['bounds_status'] == 'unknown'
    assert macro_f1.additional_details['polarity'] == 'unknown'
    assert 'bounds_source' not in macro_f1.additional_details


@pytest.mark.parametrize(
    'name,model_id,developer,settings',
    [
        ('palmyra-x-004', 'Writer/palmyra-x-004', 'writer', {}),
        (
            'DeepSeek-R1-Distill-Qwen-7B',
            'deepseek-ai/deepseek-r1-distill-qwen-7b',
            'deepseek',
            {},
        ),
        (
            'deepseek-r1-distill-llama-70b',
            'deepseek-ai/deepseek-r1-distill-llama-70b',
            'deepseek',
            {},
        ),
        ('gpt-j-6b', 'EleutherAI/gpt-j-6b', 'eleutherai', {}),
        ('gpt-neox-20b', 'EleutherAI/gpt-neox-20b', 'eleutherai', {}),
        (
            'hermes-3-llama-3.1-70b',
            'NousResearch/hermes-3-llama-3.1-70b',
            'nous-research',
            {},
        ),
        (
            'llama-3.3-nemotron-super-49b-v1.5',
            'nvidia/llama-3.3-nemotron-super-49b-v1.5',
            'nvidia',
            {},
        ),
        ('Claude Haiku 4.5', 'anthropic/claude-haiku-4.5', 'anthropic', {}),
        ('Command A+', 'CohereForAI/command-a+', 'cohere', {}),
        ('Qwen2-7B-Instruct', 'Qwen/qwen2-7b-instruct', 'alibaba', {}),
        (
            'claude-opus-4-20250514-thinking-10k',
            'anthropic/claude-opus-4-20250514',
            'anthropic',
            {'thinking_budget': '10k', 'reasoning': 'true'},
        ),
    ],
)
def test_model_identity(name, model_id, developer, settings):
    identity = adapter.model_identity(name)
    assert identity.model_id == model_id
    assert identity.developer == developer
    assert identity.settings == settings


def test_an_unattributable_model_is_reported_not_published():
    payload = sample_payload()
    payload['response'][2]['model']['name'] = 'stablelm-base-alpha-3b'
    result = adapter.make_logs_result(payload, retrieved_timestamp='1.0')
    assert {b.log.model_info.name for b in result.records} == {'gemma-2b-it'}
    assert [f.source_record['model_name'] for f in result.failures] == [
        'stablelm-base-alpha-3b'
    ]


def test_settings_in_the_name_leave_the_id_and_keep_runs_apart():
    payload = sample_payload()
    thinking = json.loads(json.dumps(payload['response'][2]))
    thinking['response_id'] = 'mmlu-pro_20260305T211125Z_0_gpt-4o-x_0'
    payload['response'][2]['model']['name'] = 'claude-opus-4-20250514'
    thinking['model']['name'] = 'claude-opus-4-20250514-thinking-10k'
    payload['response'].append(thinking)
    logs = [
        b.log
        for b in adapter.make_logs(payload, retrieved_timestamp='1.0')
        if b.log.model_info.id == 'anthropic/claude-opus-4-20250514'
    ]
    assert len(logs) == 2
    assert len({log.evaluation_id for log in logs}) == 2
    budgets = {
        log.model_info.additional_details.get('thinking_budget') for log in logs
    }
    assert budgets == {None, '10k'}


def test_generation_config_hash_is_preserved():
    log = logs_by_model()['gemma-2b-it']

    assert '/default/' not in log.evaluation_id
    result = log.evaluation_results[0]
    assert result.generation_config.additional_details['generation_config_hash']


def test_extract_collection_accepts_hf_rows_shape():
    rows = {
        'rows': [
            {'row_idx': 0, 'row': {'benchmark_name': 'ifeval'}},
            {'row_idx': 1, 'row': {'benchmark_name': 'mmlu_pro'}},
        ]
    }

    assert adapter.extract_collection(rows, 'bench') == [
        {'benchmark_name': 'ifeval'},
        {'benchmark_name': 'mmlu_pro'},
    ]


def test_partial_exports_are_marked_in_source_metadata():
    payload = sample_payload() | {
        'source_metadata': {
            'hf_commit': 'abc123',
            'downloaded_response_shards': 1,
            'total_response_shards': 13,
        }
    }

    bundles = adapter.make_logs(
        payload,
        retrieved_timestamp='1234567890.0',
    )

    details = bundles[0].log.source_metadata.additional_details
    assert details['hf_commit'] == 'abc123'
    assert details['partial_export'] == 'true'
    assert details['downloaded_response_shards'] == '1'
    assert details['total_response_shards'] == '13'


def test_unknown_benchmark_ids_raise_by_default():
    payload = {
        'bench': [{'benchmark_name': 'ifeval'}],
        'response': [
            {
                'response_id': 'newbench_20260305T211125Z_0_gpt-4o_0',
                'model': {'name': 'gpt-4o'},
                'scores': {
                    'metric': [{'name': 'accuracy'}],
                    'value': [1.0],
                },
            }
        ],
    }

    try:
        adapter.make_logs(payload, retrieved_timestamp='1234567890.0')
    except ValueError as exc:
        assert 'Could not match OpenEval response_id' in str(exc)
    else:
        raise AssertionError('Expected unmatched benchmark to raise')


def test_malformed_metric_is_reported_without_dropping_valid_metric():
    payload = sample_payload()
    payload['response'][0]['scores'] = {
        'metric': [
            {'name': 'ifeval_strict_accuracy'},
            {'name': 'broken_metric'},
        ],
        'value': [0.0, 'not-a-number'],
    }

    result = adapter.make_logs_result(
        payload, retrieved_timestamp='1234567890.0'
    )

    assert len(result.records) == 2
    assert len(result.failures) == 1
    assert result.failures[0].source_record == {
        'metric': {'name': 'broken_metric'},
        'value': 'not-a-number',
    }
    gemma = next(
        bundle
        for bundle in result.records
        if bundle.log.model_info.name == 'gemma-2b-it'
    )
    strict_result = next(
        evaluation
        for evaluation in gemma.log.evaluation_results
        if evaluation.evaluation_name
        == 'openeval.ifeval.ifeval-strict-accuracy'
    )
    assert strict_result.score_details.score == 0.5


def test_non_object_response_is_reported_without_dropping_valid_responses():
    payload = sample_payload()
    payload['response'].append('broken response')

    result = adapter.make_logs_result(
        payload, retrieved_timestamp='1234567890.0'
    )

    assert len(result.records) == 2
    assert len(result.failures) == 1
    assert result.failures[0].source_ref == 'OpenEval response row 4'
    assert result.failures[0].source_record == 'broken response'


def test_run_publishes_valid_models_then_reports_malformed_response(tmp_path):
    payload = sample_payload()
    bad_response = {
        'response_id': 'ifeval_20260305T211125Z_bad_broken-model_0',
        'model': {'name': 'broken-model'},
        'scores': {
            'metric': [{'name': 'ifeval_strict_accuracy'}],
            'value': ['not-a-number'],
        },
    }
    payload['response'].append(bad_response)
    input_path = tmp_path / 'openeval.json'
    input_path.write_text(json.dumps(payload), encoding='utf-8')
    output_dir = tmp_path / 'data' / 'openeval'
    args = SimpleNamespace(
        input_json=input_path,
        max_response_shards=None,
        revision='test-revision',
        include_instances=False,
        limit_responses=None,
        allow_unknown_benchmark=False,
        output_dir=output_dir,
    )

    with pytest.raises(SourceRecordsError, match='not-a-number'):
        adapter.run(args)

    assert len(list(output_dir.rglob('*.json'))) == 2
    report = json.loads(
        (tmp_path / 'adapter_reports' / 'openeval_failures.json').read_text(
            encoding='utf-8'
        )
    )
    assert report['failed_record_count'] == 1
    assert report['failed_records'][0]['source_record'] == {
        'metric': {'name': 'ifeval_strict_accuracy'},
        'value': 'not-a-number',
    }


def test_model_group_failure_does_not_discard_other_model(monkeypatch):
    original = adapter._make_log_bundle

    def fail_gemma(name, *args, **kwargs):
        if name == 'gemma-2b-it':
            raise ValueError('broken model group')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(adapter, '_make_log_bundle', fail_gemma)

    result = adapter.make_logs_result(
        sample_payload(), retrieved_timestamp='1234567890.0'
    )

    assert [bundle.log.model_info.name for bundle in result.records] == [
        'gpt-4o'
    ]
    assert len(result.failures) == 1
    assert result.failures[0].source_ref.startswith(
        "OpenEval model group 'gemma-2b-it'/"
    )
    assert result.failures[0].reason == 'broken model group'


def test_export_paths_follow_datastore_layout(tmp_path: Path):
    output_dir = tmp_path / 'data' / 'openeval'
    bundles = adapter.make_logs(
        sample_payload(), retrieved_timestamp='1234567890.0'
    )
    paths = adapter.export_logs(bundles, output_dir)

    assert len(paths) == 2
    for path in paths:
        assert path.suffix == '.json'
        assert path.parent.parent.parent == output_dir
        report = validate_file(path)
        assert report.valid, report.errors

    assert (output_dir / 'google' / 'gemma-2b-it').is_dir()
    assert (output_dir / 'openai' / 'gpt-4o').is_dir()


def test_include_instances_writes_valid_jsonl_sidecar(tmp_path: Path):
    output_dir = tmp_path / 'data' / 'openeval'
    bundles = adapter.make_logs(
        sample_payload(),
        retrieved_timestamp='1234567890.0',
        include_instances=True,
    )

    gemma_bundle = next(
        bundle
        for bundle in bundles
        if bundle.log.model_info.name == 'gemma-2b-it'
    )
    assert gemma_bundle.instance_count == 2
    assert gemma_bundle.instance_path is not None
    assert (
        gemma_bundle.log.source_metadata.additional_details['include_instances']
        == 'true'
    )
    first = adapter.pending_instance_from_json(
        gemma_bundle.instance_path.read_text(encoding='utf-8').splitlines()[0]
    )
    first_log = adapter.make_instance_log(
        first,
        gemma_bundle.log.evaluation_id,
        gemma_bundle.log.model_info.id,
        gemma_bundle.binary_result_ids,
    )
    assert first_log.evaluation_id == gemma_bundle.log.evaluation_id
    assert first_log.evaluation_result_id == 'ifeval::ifeval-strict-accuracy'
    assert first_log.evaluation.is_correct is False
    assert first_log.metadata['is_correct_applicable'] == 'true'
    assert first.sample_id == 'ifeval_20260305T211125Z_0'
    assert first.raw_input == 'Write one sentence.'
    assert first.references == ['A sentence.']
    assert first.output == ['One sentence.']

    paths = adapter.export_logs([gemma_bundle], output_dir)
    aggregate_path = paths[0]
    sample_path = aggregate_path.with_name(
        f'{aggregate_path.stem}_samples.jsonl'
    )
    assert sample_path.exists()

    aggregate = EvaluationLog.model_validate(
        json.loads(aggregate_path.read_text(encoding='utf-8'))
    )
    assert aggregate.detailed_evaluation_results is not None
    assert aggregate.detailed_evaluation_results.total_rows == 2
    assert aggregate.detailed_evaluation_results.format.value == 'jsonl'
    assert aggregate.detailed_evaluation_results.file_path == (
        f'data/openeval/{gemma_bundle.developer}/{gemma_bundle.model}/'
        f'{sample_path.name}'
    )
    assert aggregate.detailed_evaluation_results.checksum

    report = validate_file(sample_path)
    assert report.valid, report.errors
    rows = [
        InstanceLevelEvaluationLog.model_validate(json.loads(line))
        for line in sample_path.read_text(encoding='utf-8').splitlines()
    ]
    assert {row.evaluation_id for row in rows} == {aggregate.evaluation_id}


def test_include_instances_requires_item_records():
    payload = sample_payload()
    payload.pop('item')

    try:
        adapter.make_logs(
            payload,
            retrieved_timestamp='1234567890.0',
            include_instances=True,
        )
    except ValueError as exc:
        assert 'requires item records' in str(exc)
    else:
        raise AssertionError('Expected missing item records to raise')


def test_duplicate_response_metrics_are_deduped():
    payload = sample_payload()
    payload['response'].append(dict(payload['response'][0]))

    bundles = adapter.make_logs(
        payload,
        retrieved_timestamp='1234567890.0',
        include_instances=True,
    )
    gemma_bundle = next(
        bundle
        for bundle in bundles
        if bundle.log.model_info.name == 'gemma-2b-it'
    )

    assert gemma_bundle.instance_count == 2
    result = gemma_bundle.log.evaluation_results[0]
    assert result.score_details.uncertainty.num_samples == 2
    assert result.source_data.samples_number == 2


def test_non_binary_instance_scores_do_not_claim_correctness():
    bundles = adapter.make_logs(
        sample_payload(),
        retrieved_timestamp='1234567890.0',
        include_instances=True,
    )
    gpt_bundle = next(
        bundle for bundle in bundles if bundle.log.model_info.name == 'gpt-4o'
    )
    rows = [
        adapter.pending_instance_from_json(line)
        for line in gpt_bundle.instance_path.read_text(
            encoding='utf-8'
        ).splitlines()
    ]
    accuracy = next(row for row in rows if row.metric_name == 'accuracy')

    instance = adapter.make_instance_log(
        accuracy,
        gpt_bundle.log.evaluation_id,
        gpt_bundle.log.model_info.id,
        gpt_bundle.binary_result_ids,
    )

    assert instance.evaluation.score == 0.75
    assert instance.evaluation.is_correct is False
    assert instance.metadata['is_correct_applicable'] == 'false'


def test_export_rollback_does_not_delete_competing_file(
    tmp_path: Path, monkeypatch
):
    output_dir = tmp_path / 'data' / 'openeval'
    bundles = adapter.make_logs(
        sample_payload(), retrieved_timestamp='1234567890.0'
    )
    generated_ids = iter(
        [
            uuid.UUID('00000000-0000-4000-8000-000000000001'),
            uuid.UUID('00000000-0000-4000-8000-000000000002'),
        ]
    )
    monkeypatch.setattr(adapter.uuid, 'uuid4', lambda: next(generated_ids))

    second = bundles[1]
    competing_path = (
        output_dir
        / second.developer
        / second.model
        / '00000000-0000-4000-8000-000000000002.json'
    )
    original_open = Path.open

    def racing_open(path: Path, mode='r', *args, **kwargs):
        if path == competing_path and mode == 'xb':
            with original_open(path, 'xb') as handle:
                handle.write(b'competing process')
            raise FileExistsError(path)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', racing_open)

    try:
        adapter.export_logs(bundles, output_dir)
    except FileExistsError:
        pass
    else:
        raise AssertionError('Expected simulated exclusive-create race')

    first = bundles[0]
    first_path = (
        output_dir
        / first.developer
        / first.model
        / '00000000-0000-4000-8000-000000000001.json'
    )
    assert not first_path.exists()
    assert competing_path.read_text(encoding='utf-8') == 'competing process'


def test_full_export_omits_volatile_commit_and_shard_counts():
    payload = sample_payload() | {
        'source_metadata': {
            'hf_commit': 'abc123',
            'downloaded_response_shards': 13,
            'total_response_shards': 13,
        }
    }
    bundles = adapter.make_logs(payload, retrieved_timestamp='1234567890.0')
    details = bundles[0].log.source_metadata.additional_details
    assert details['partial_export'] == 'false'
    assert 'hf_commit' not in details
    assert 'downloaded_response_shards' not in details
    assert 'total_response_shards' not in details
    assert '1234567890.0' not in bundles[0].log.evaluation_id


def test_fetch_payload_accepts_all_benchmarks_directory(monkeypatch, tmp_path):
    duckdb = pytest.importorskip('duckdb')

    bench_parquet = tmp_path / 'bench.parquet'
    resp_parquet = tmp_path / 'resp.parquet'
    con = duckdb.connect()
    con.execute(
        f"COPY (SELECT 'ifeval' AS benchmark_name, '1.0' AS benchmark_version) "
        f"TO '{bench_parquet}' (FORMAT PARQUET)"
    )
    con.execute(
        f"COPY (SELECT 'ifeval_2026_0_gpt-4o_0' AS response_id, "
        f"{{'name': 'gpt-4o'}} AS model, "
        f"{{'metric': [{{'name': 'accuracy'}}], 'value': [0.9]}} AS scores, "
        f"'{{}}' AS generation_params) TO '{resp_parquet}' (FORMAT PARQUET)"
    )

    class FakeApi:
        def __init__(self, token=None):
            self.token = token

        def dataset_info(self, repo_id, revision=None):
            return type('Info', (), {'sha': 'a' * 40})()

        def list_repo_files(self, repo_id, repo_type=None, revision=None):
            return [
                '_all_benchmarks/train-00000-of-00001.parquet',
                'response/train-00000-of-00001.parquet',
            ]

    def fake_download(repo_id, path, **kwargs):
        return str(
            bench_parquet
            if path.startswith('_all_benchmarks/')
            else resp_parquet
        )

    monkeypatch.setattr('huggingface_hub.HfApi', FakeApi)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', fake_download)

    fetched = adapter.fetch_payload()
    assert fetched['bench'][0]['benchmark_name'] == 'ifeval'
    assert len(list(fetched['response'])) == 1


def test_openeval_emit_source_version(monkeypatch, capsys):
    sha = 'd' * 40

    class FakeApi:
        def __init__(self, token=None):
            self.token = token

        def dataset_info(self, repo_id, revision=None):
            assert repo_id == adapter.HF_REPO_ID
            return type('Info', (), {'sha': sha})()

    monkeypatch.setattr('huggingface_hub.HfApi', FakeApi)
    assert adapter.run(adapter.parse_args(['--emit-source-version'])) == 0
    assert capsys.readouterr().out.strip() == sha


def test_fetch_payload_reads_the_gated_dataset_with_its_own_token(
    monkeypatch,
):
    seen = {}

    class FakeApi:
        def __init__(self, token=None):
            seen['api'] = token

        def dataset_info(self, repo_id, revision=None):
            return type('Info', (), {'sha': 'a' * 40})()

        def list_repo_files(self, repo_id, repo_type=None, revision=None):
            return []

    monkeypatch.setenv(adapter.HF_TOKEN_ENV, 'gated-read-token')
    monkeypatch.setattr('huggingface_hub.HfApi', FakeApi)

    with pytest.raises(ValueError, match='Could not find'):
        adapter.fetch_payload()
    assert seen['api'] == 'gated-read-token'


def test_cron_hands_openeval_its_token_but_not_the_publish_token(tmp_path):
    from every_eval_ever.adapters import catalog
    from every_eval_ever.cron import runner

    env = runner.adapter_environment(
        catalog.get('openeval'),
        raw_dir=tmp_path / 'raw',
        base_env={'HF_TOKEN': 'write-token', 'OPENEVAL_HF_TOKEN': 'read'},
    )

    assert env['OPENEVAL_HF_TOKEN'] == 'read'
    assert 'HF_TOKEN' not in env

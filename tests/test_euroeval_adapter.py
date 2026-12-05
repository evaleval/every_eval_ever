"""Offline tests for the EuroEval results-bucket adapter."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.euroeval import adapter
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers import SCHEMA_VERSION, SourceRecordsError
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.validator.validation_core import validate_file

#: A EuroEval 0.2.1 record as the bucket serves it, with a negative MCC that
#: EuroEval's older exporter bounded at [0, 100].
OPEN_MODEL_RECORD = {
    'eval_library': {
        'additional_details': {
            'dataset': 'angry-tweets',
            'few_shot': 'true',
            'languages': '["da"]',
            'litellm_version': None,
            'raw_results': '[{"mcc": -0.02, "macro_f1": 0.31}]',
            'task': 'sentiment-classification',
            'validation_split': 'false',
            'vllm_version': '0.8.4',
        },
        'name': 'euroeval',
        'version': '15.8.2.dev0',
    },
    'evaluation_id': 'angry-tweets/01-ai/Yi-1.5-34B/1781766559',
    'evaluation_results': [
        {
            'evaluation_name': 'test_mcc',
            'metric_config': {
                'lower_is_better': False,
                'max_score': 100,
                'min_score': 0,
                'score_type': 'continuous',
            },
            'score_details': {
                'details': {'num_failed_instances': '0.0'},
                'score': -2.5,
                'uncertainty': {
                    'confidence_interval': {
                        'confidence_level': 0.95,
                        'lower': -4.0,
                        'method': 'bootstrap',
                        'upper': -1.0,
                    },
                    'num_samples': 10,
                },
            },
            'source_data': {
                'dataset_name': 'angry-tweets',
                'source_type': 'hf_dataset',
            },
        },
        {
            'evaluation_name': 'test_macro_f1',
            'metric_config': {
                'lower_is_better': False,
                'max_score': 100,
                'min_score': 0,
                'score_type': 'continuous',
            },
            'score_details': {
                'details': {'num_failed_instances': '0.0'},
                'score': 31.0,
            },
            'source_data': {
                'dataset_name': 'angry-tweets',
                'source_type': 'hf_dataset',
            },
        },
    ],
    'evaluation_timestamp': '2026-06-18T07:09:19.104844+00:00',
    'model_info': {
        'additional_details': {
            'commercially_licensed': True,
            'generative': 'true',
            'generative_type': None,
            'max_sequence_length': '4096',
            'model_url': 'https://hf.co/01-ai/Yi-1.5-34B',
            'num_model_parameters': '34388917248',
            'open': True,
            'trained_from_scratch': False,
            'vocabulary_size': '64000',
        },
        'id': '01-ai/Yi-1.5-34B',
        'inference_engine': {'name': 'vllm', 'version': '0.8.4'},
        'name': '01-ai/Yi-1.5-34B',
    },
    'retrieved_timestamp': '1781766559',
    'schema_version': '0.2.1',
    'source_metadata': {
        'evaluator_relationship': 'third_party',
        'source_name': 'EuroEval',
        'source_organization_name': 'EuroEval',
        'source_organization_url': 'https://euroeval.com',
        'source_type': 'evaluation_run',
    },
}


def _api_record() -> dict:
    """A closed API model run through LiteLLM, with a ``#high`` parameter."""
    record = copy.deepcopy(OPEN_MODEL_RECORD)
    record['evaluation_id'] = (
        'angry-tweets/openai/gpt-5.4-mini-2026-03-17#high/1790000000'
    )
    record['model_info'] = {
        'additional_details': {
            'commercially_licensed': True,
            'generative': 'true',
            'generative_type': 'reasoning',
            'max_sequence_length': '400000',
            'model_url': 'https://platform.openai.com/docs/models',
            'num_model_parameters': '-1',
            'open': False,
            'trained_from_scratch': True,
            'vocabulary_size': '-1',
        },
        'id': 'openai/gpt-5.4-mini-2026-03-17#high',
        'inference_engine': {'name': 'litellm', 'version': '1.104.0'},
        'name': 'openai/gpt-5.4-mini-2026-03-17#high',
    }
    record['eval_library']['additional_details']['few_shot'] = 'false'
    return record


def _speed_record() -> dict:
    record = copy.deepcopy(OPEN_MODEL_RECORD)
    record['evaluation_id'] = 'speed/01-ai/Yi-1.5-34B/1781766000'
    record['eval_library']['additional_details']['dataset'] = 'speed'
    record['evaluation_results'] = [
        {
            'evaluation_name': 'test_speed',
            'metric_config': {'lower_is_better': False},
            'score_details': {'score': 16956.683},
            'source_data': {
                'dataset_name': 'speed',
                'source_type': 'hf_dataset',
            },
        }
    ]
    return record


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class FakeRegistrySession:
    """Answers ``/resolve/batch`` from a fixed table, like the exact mode."""

    def __init__(self, table: dict[tuple[str, str], dict]):
        self.table = table
        self.requests: list[list[dict]] = []

    def post(self, url, json, timeout):
        assert url == adapter.RESOLVER_BATCH_URL
        assert all(item['mode'] == 'exact' for item in json)
        self.requests.append(json)
        return _Response(
            [
                self.table.get(
                    (item['entity_type'], item['raw_value']),
                    {'canonical_id': None, 'strategy': 'no_match'},
                )
                for item in json
            ]
        )


REGISTRY_TABLE = {
    ('model', '01-ai/Yi-1.5-34B'): {
        'canonical_id': '01-ai/Yi-1.5-34B',
        'strategy': 'exact',
        'review_status': 'reviewed',
    },
    ('model', 'gpt-5.4-mini-2026-03-17'): {
        'canonical_id': 'openai/gpt-5.4-mini-2026-03-17',
        'strategy': 'exact',
        'review_status': 'draft',
    },
    ('metric', 'mcc'): {
        'canonical_id': 'matthews-correlation',
        'strategy': 'exact',
        'review_status': 'draft',
    },
}


def _resolver(table=REGISTRY_TABLE) -> adapter.EntityResolver:
    return adapter.EntityResolver(
        session=FakeRegistrySession(table), snapshot=Registry()
    )


def _entry(path: str) -> adapter.BucketEntry:
    return adapter.BucketEntry(path=path, xet_hash='abc', uploaded_at='t')


def _convert(records: dict[str, dict], tmp_path: Path, resolver=None):
    converter = adapter.Converter(
        output_dir=tmp_path / 'data' / adapter.COLLECTION,
        resolver=resolver or _resolver(),
    )
    items = [
        (_entry(path), json.dumps(record).encode(), None)
        for path, record in records.items()
    ]
    converter.publish(converter.convert_chunk(items))
    return converter


def _written(converter) -> dict[str, dict]:
    return {
        json.loads(path.read_text())['evaluation_id']: json.loads(
            path.read_text()
        )
        for path in converter.written
    }


def _assert_gate_clean(converter, tmp_path: Path) -> None:
    for path in converter.written:
        report = validate_file(
            path,
            repo_path=str(path.relative_to(tmp_path)),
            available_files=frozenset(),
            run_semantic_checks=True,
        )
        assert report.valid, report.errors
        assert not report.warnings, report.warnings


def test_open_model_record_keeps_euroeval_values(tmp_path):
    converter = _convert(
        {
            '01-ai_Yi-1.5-34B/angry-tweets__test__fewshot.json': OPEN_MODEL_RECORD
        },
        tmp_path,
    )
    assert not converter.failures
    _assert_gate_clean(converter, tmp_path)
    record = _written(converter)[
        'angry-tweets/01-ai/Yi-1.5-34B/1781766559/test/fewshot'
    ]
    assert record['schema_version'] == SCHEMA_VERSION
    assert record['retrieved_timestamp'] == '1781766559'
    assert (
        record['evaluation_timestamp']
        == OPEN_MODEL_RECORD['evaluation_timestamp']
    )
    assert record['source_metadata']['evaluator_relationship'] == 'third_party'
    assert record['source_metadata']['source_type'] == 'evaluation_run'

    mcc, f1 = record['evaluation_results']
    assert mcc['evaluation_result_id'] == 'test_mcc'
    assert mcc['evaluation_name'] == 'angry-tweets'
    assert mcc['source_data']['dataset_name'] == 'angry-tweets'
    assert mcc['source_data']['additional_details'] == {
        'benchmark_registry_strategy': 'no_match'
    }
    assert mcc['score_details'] == {
        'score': -2.5,
        'details': {'num_failed_instances': '0.0'},
        'uncertainty': {
            'confidence_interval': {
                'lower': -4.0,
                'upper': -1.0,
                'confidence_level': 0.95,
                'method': 'bootstrap',
            },
            'num_samples': 10,
        },
    }
    config = mcc['metric_config']
    assert (config['min_score'], config['max_score']) == (-100.0, 100.0)
    assert config['metric_id'] == 'matthews-correlation'
    assert config['metric_name'] == 'mcc'
    assert config['additional_details']['euroeval_stored_min_score'] == '0'
    assert f1['metric_config']['min_score'] == 0.0
    assert f1['metric_config']['metric_id'] == 'euroeval.macro_f1'
    assert f1['generation_config'] == {
        'additional_details': {'few_shot': 'true', 'validation_split': 'false'}
    }

    model = record['model_info']
    assert model['name'] == '01-ai/Yi-1.5-34B'
    assert model['id'] == '01-ai/Yi-1.5-34B'
    assert model['developer'] == '01-ai'
    details = model['additional_details']
    assert details['open'] == 'true'
    assert details['commercially_licensed'] == 'true'
    assert 'generative_type' not in details  # null dropped
    assert details['deployment_type'] == 'self_deployed'
    assert details['model_availability'] == 'open_weights'
    assert details['model_registry_review_status'] == 'reviewed'

    library = record['eval_library']
    assert library['name'] == 'euroeval'
    assert 'litellm_version' not in library['additional_details']
    assert (
        library['additional_details']['raw_results']
        == (
            OPEN_MODEL_RECORD['eval_library']['additional_details'][
                'raw_results'
            ]
        )
    )
    path = Path(converter.written[0]).relative_to(tmp_path)
    assert path.parts[:4] == ('data', 'euroeval', '01-ai', 'Yi-1.5-34B')


def test_dataset_on_a_canonical_benchmark_gets_a_euroeval_scoped_name(
    tmp_path,
):
    record = copy.deepcopy(OPEN_MODEL_RECORD)
    record['evaluation_id'] = 'mmlu/01-ai/Yi-1.5-34B/1781766559'
    record['eval_library']['additional_details']['dataset'] = 'mmlu'
    for result in record['evaluation_results']:
        result['source_data']['dataset_name'] = 'mmlu'
    table = {
        **REGISTRY_TABLE,
        ('benchmark', 'mmlu'): {
            'canonical_id': 'mmlu',
            'strategy': 'exact',
            'review_status': 'reviewed',
        },
    }
    converter = _convert(
        {
            '01-ai_Yi-1.5-34B/mmlu__test__fewshot.json': record,
            '01-ai_Yi-1.5-34B/angry-tweets__test__fewshot.json': (
                OPEN_MODEL_RECORD
            ),
        },
        tmp_path,
        resolver=_resolver(table),
    )
    assert not converter.failures
    _assert_gate_clean(converter, tmp_path)
    written = _written(converter)
    mmlu = written['mmlu/01-ai/Yi-1.5-34B/1781766559/test/fewshot']
    for result in mmlu['evaluation_results']:
        assert result['evaluation_name'] == 'euroeval.mmlu'
        assert result['source_data']['dataset_name'] == 'mmlu'
        assert result['source_data']['additional_details'] == {
            'benchmark_registry_strategy': 'exact',
            'benchmark_registry_id': 'mmlu',
            'benchmark_registry_review_status': 'reviewed',
            'variant_of_benchmark': 'mmlu',
        }
    other = written['angry-tweets/01-ai/Yi-1.5-34B/1781766559/test/fewshot']
    assert {r['evaluation_name'] for r in other['evaluation_results']} == {
        'angry-tweets'
    }
    assert (
        'variant_of_benchmark'
        not in (
            other['evaluation_results'][0]['source_data']['additional_details']
        )
    )


def test_api_variant_keeps_run_settings_out_of_the_model_id(tmp_path):
    converter = _convert(
        {
            'openai_gpt-5.4-mini-2026-03-17#high/angry-tweets__test__zeroshot.json': (
                _api_record()
            )
        },
        tmp_path,
    )
    assert not converter.failures
    _assert_gate_clean(converter, tmp_path)
    record = next(iter(_written(converter).values()))
    model = record['model_info']
    assert model['name'] == 'openai/gpt-5.4-mini-2026-03-17#high'
    assert model['id'] == 'openai/gpt-5.4-mini-2026-03-17'
    details = model['additional_details']
    assert details['euroeval_model_parameter'] == 'high'
    assert details['model_registry_query'] == 'gpt-5.4-mini-2026-03-17'
    assert details['deployment_type'] == 'externally_managed'
    assert details['model_availability'] == 'closed_weights'
    assert 'num_model_parameters' not in details  # EuroEval's -1 = unknown
    assert 'vocabulary_size' not in details
    assert record['evaluation_results'][0]['generation_config'] == {
        'additional_details': {
            'few_shot': 'false',
            'validation_split': 'false',
            'euroeval_model_parameter': 'high',
        }
    }
    assert record['evaluation_id'].endswith('#high/1790000000/test/zeroshot')
    assert (
        record['source_metadata']['additional_details'][
            'euroeval_evaluation_id'
        ]
        == _api_record()['evaluation_id']
    )


def test_unbounded_speed_metric_stays_unbounded(tmp_path):
    converter = _convert(
        {'01-ai_Yi-1.5-34B/speed__test__fewshot.json': _speed_record()},
        tmp_path,
    )
    _assert_gate_clean(converter, tmp_path)
    config = next(iter(_written(converter).values()))['evaluation_results'][0][
        'metric_config'
    ]
    assert 'score_type' not in config
    assert 'min_score' not in config and 'max_score' not in config
    assert config['metric_id'] == 'euroeval.speed'


def test_malformed_unattributable_and_unmapped_records_fail(tmp_path):
    anchored = copy.deepcopy(OPEN_MODEL_RECORD)
    anchored['model_info']['id'] = (
        "<a href='https://hf.co/TurkuNLP/x'>TurkuNLP/x</a>"
    )
    anchored['evaluation_id'] = 'angry-tweets/anchored/1'
    flat = copy.deepcopy(OPEN_MODEL_RECORD)
    flat['model_info']['id'] = flat['model_info']['name'] = 'gpt-4.1-2025-04-14'
    flat['evaluation_id'] = 'angry-tweets/flat/2'
    unmapped = copy.deepcopy(OPEN_MODEL_RECORD)
    unmapped['evaluation_results'][0]['score_details']['new_field'] = 1
    unmapped['evaluation_id'] = 'angry-tweets/unmapped/3'
    provider = copy.deepcopy(OPEN_MODEL_RECORD)
    provider['model_info']['id'] = 'ollama_chat/gemma3:12b-it-fp16'
    provider['evaluation_id'] = 'angry-tweets/provider/4'
    converter = _convert(
        {
            'a/x.json': anchored,
            'b/x.json': flat,
            'c/x.json': unmapped,
            'd/x.json': provider,
        },
        tmp_path,
    )
    assert not converter.written
    reasons = {f.source_ref: f.reason for f in converter.failures}
    assert 'malformed EuroEval model id' in reasons['a/x.json']
    assert 'cannot attribute model' in reasons['b/x.json']
    assert 'unmapped field(s): new_field' in reasons['c/x.json']
    assert 'names a LiteLLM provider' in reasons['d/x.json']


def test_canary_and_empty_records_are_exclusions(tmp_path):
    canary = copy.deepcopy(OPEN_MODEL_RECORD)
    canary['eval_library']['additional_details']['dataset'] = (
        'contamination-canary-da'
    )
    empty = copy.deepcopy(OPEN_MODEL_RECORD)
    empty['evaluation_results'] = []
    converter = _convert({'a/c.json': canary, 'a/e.json': empty}, tmp_path)
    assert not converter.failures and not converter.written
    assert len(converter.exclusions) == 2
    assert converter.total == 2


def test_duplicate_evaluation_id_is_a_failure(tmp_path):
    converter = _convert(
        {
            'a/one.json': OPEN_MODEL_RECORD,
            'a/two.json': OPEN_MODEL_RECORD,
        },
        tmp_path,
    )
    assert len(converter.written) == 1
    assert 'also in a/one.json' in converter.failures[0].reason


def test_registry_unreachable_falls_back_to_raw_ids(tmp_path):
    class DownSession:
        def post(self, *args, **kwargs):
            raise ConnectionError('resolver asleep')

    resolver = adapter.EntityResolver(
        session=DownSession(), snapshot=Registry()
    )
    converter = _convert(
        {'a/x.json': OPEN_MODEL_RECORD}, tmp_path, resolver=resolver
    )
    _assert_gate_clean(converter, tmp_path)
    model = next(iter(_written(converter).values()))['model_info']
    assert model['id'] == '01-ai/Yi-1.5-34B'
    assert model['additional_details']['model_id_verified'] == 'false'
    assert (
        model['additional_details']['model_registry_strategy']
        == 'registry_unavailable'
    )
    assert resolver.summary()['model'] == {'resolved': 0, 'unresolved': 1}


def test_split_model_id():
    assert adapter.split_model_id('PleIAs/Baguettotron@refs/pr/6#thinking') == (
        'PleIAs/Baguettotron',
        'refs/pr/6',
        'thinking',
    )
    assert adapter.split_model_id('gpt-4o') == ('gpt-4o', None, None)
    assert adapter.model_queries('gemini/gemini-2.5-flash') == [
        'gemini/gemini-2.5-flash',
        'gemini-2.5-flash',
    ]
    assert adapter.model_queries('Qwen/Qwen3-32B') == ['Qwen/Qwen3-32B']


@pytest.mark.parametrize(
    'raw_id, model_id, parameter',
    [
        # Thinking modes and effort tiers the bucket carries as `#parameter`.
        ('Qwen/Qwen3-8B#no-thinking', 'Qwen/Qwen3-8B', 'no-thinking'),
        ('zai-org/GLM-4.5-Air#thinking', 'zai-org/GLM-4.5-Air', 'thinking'),
        (
            'openai/gpt-5.4-nano-2026-03-17#none',
            'openai/gpt-5.4-nano-2026-03-17',
            'none',
        ),
        ('gpt-5-2025-08-07#minimal', None, 'minimal'),
        # Published checkpoints whose names only look like settings.
        ('Qwen/Qwen3-4B-Thinking-2507', 'Qwen/Qwen3-4B-Thinking-2507', None),
        ('microsoft/Phi-4-reasoning', 'microsoft/Phi-4-reasoning', None),
        ('ordbogen/odin-medium', 'ordbogen/odin-medium', None),
    ],
)
def test_thinking_and_effort_parameters_stay_out_of_the_model_id(
    raw_id, model_id, parameter
):
    table = {
        ('model', 'gpt-5-2025-08-07'): {
            'canonical_id': 'openai/gpt-5-2025-08-07',
            'strategy': 'exact',
            'review_status': 'reviewed',
        }
    }
    resolver = _resolver(table)
    base_id = adapter.split_model_id(raw_id)[0]
    resolver.prefetch(
        [('model', q) for q in adapter.model_queries(base_id)]
        + [('org', base_id.split('/', 1)[0])]
    )
    identity = adapter.model_identity(raw_id, resolver)
    assert identity.model_id == (model_id or 'openai/gpt-5-2025-08-07')
    assert '#' not in identity.model_id
    assert identity.details['euroeval_model_id'] == raw_id
    assert identity.details.get('euroeval_model_parameter') == parameter


def test_hosting_api_prefix_is_never_the_developer():
    raw_id = 'alx/qwen3.5-397b'
    resolver = _resolver({})
    resolver.prefetch(
        [('model', q) for q in adapter.model_queries(raw_id)] + [('org', 'alx')]
    )
    with pytest.raises(ValueError, match='names a LiteLLM provider'):
        adapter.model_identity(raw_id, resolver)

    resolved = _resolver(
        {
            ('model', 'qwen3.5-397b'): {
                'canonical_id': 'Qwen/Qwen3.5-397B-A17B',
                'strategy': 'normalized',
                'review_status': 'reviewed',
            }
        }
    )
    resolved.prefetch(
        [('model', q) for q in adapter.model_queries(raw_id)]
        + [('org', 'Qwen')]
    )
    identity = adapter.model_identity(raw_id, resolved)
    assert identity.model_id == 'Qwen/Qwen3.5-397B-A17B'
    assert identity.developer == 'alibaba'
    assert identity.details['model_registry_query'] == 'qwen3.5-397b'


def test_cli_replays_a_local_mirror_and_reports_failures(tmp_path):
    mirror = tmp_path / 'mirror'
    good = mirror / '01-ai_Yi-1.5-34B' / 'angry-tweets__test__fewshot.json'
    bad = mirror / 'gpt-4.1-2025-04-14' / 'angry-tweets__test__fewshot.json'
    flat = copy.deepcopy(OPEN_MODEL_RECORD)
    flat['model_info']['id'] = 'gpt-4.1-2025-04-14'
    flat['evaluation_id'] = 'angry-tweets/gpt-4.1-2025-04-14/1'
    for path, record in ((good, OPEN_MODEL_RECORD), (bad, flat)):
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(record))
    output = tmp_path / 'data' / adapter.COLLECTION
    argv = [
        '--input-dir',
        str(mirror),
        '--output-dir',
        str(output),
        '--no-registry-resolve',
    ]
    with pytest.raises(SourceRecordsError):
        adapter.main(argv)
    files = sorted(output.glob('*/*/*.json'))
    assert len(files) == 1
    EvaluationLog.model_validate(json.loads(files[0].read_text()))
    report = json.loads(
        (tmp_path / 'adapter_reports' / 'euroeval_failures.json').read_text()
    )
    assert report['total_source_records'] == 2
    assert report['failed_record_count'] == 1

    only_one = adapter.parse_args(argv + ['--model', '01-ai/Yi-1.5-34B'])
    assert adapter.list_local(mirror, {'01-ai_Yi-1.5-34B'}) == [
        adapter.BucketEntry(
            path='01-ai_Yi-1.5-34B/angry-tweets__test__fewshot.json',
            size=good.stat().st_size,
        )
    ]
    assert only_one.model == ['01-ai/Yi-1.5-34B']


def test_language_filter_skips_other_languages(tmp_path):
    converter = adapter.Converter(
        output_dir=tmp_path / 'data' / adapter.COLLECTION,
        resolver=_resolver(),
        languages={'sv'},
    )
    items = [(_entry('a/x.json'), json.dumps(OPEN_MODEL_RECORD).encode(), None)]
    assert converter.convert_chunk(items) == []
    assert converter.language_filtered == 1
    assert converter.total == 0


def test_emit_source_version_for_a_local_mirror(tmp_path, capsys):
    mirror = tmp_path / 'mirror' / 'm'
    mirror.mkdir(parents=True)
    (mirror / 'x.json').write_text('{}')
    argv = ['--input-dir', str(tmp_path / 'mirror'), '--emit-source-version']
    assert adapter.main(argv) == 0
    first = capsys.readouterr().out
    assert adapter.main(argv) == 0
    assert capsys.readouterr().out == first
    assert first.startswith('local-mirror sha256=')


def test_same_second_test_and_val_runs_get_distinct_ids(tmp_path):
    val = copy.deepcopy(OPEN_MODEL_RECORD)
    val['eval_library']['additional_details']['validation_split'] = 'true'
    val['evaluation_results'][1]['score_details']['score'] = 40.0
    converter = _convert(
        {
            'a/angry-tweets__test__fewshot.json': OPEN_MODEL_RECORD,
            'a/angry-tweets__val__fewshot.json': val,
        },
        tmp_path,
    )
    assert not converter.failures
    assert sorted(_written(converter)) == [
        'angry-tweets/01-ai/Yi-1.5-34B/1781766559/test/fewshot',
        'angry-tweets/01-ai/Yi-1.5-34B/1781766559/val/fewshot',
    ]


def test_stored_revision_moves_to_additional_details(tmp_path):
    record = copy.deepcopy(OPEN_MODEL_RECORD)
    record['model_info']['name'] = '01-ai/Yi-1.5-34B@4adf157'
    record['model_info']['revision'] = '4adf157'
    converter = _convert({'a/x.json': record}, tmp_path)
    _assert_gate_clean(converter, tmp_path)
    model = next(iter(_written(converter).values()))['model_info']
    assert model['name'] == '01-ai/Yi-1.5-34B@4adf157'
    assert model['id'] == '01-ai/Yi-1.5-34B'
    assert model['additional_details']['euroeval_model_revision'] == '4adf157'


def test_fresh_baselines_and_history_are_exclusions(tmp_path):
    fresh = copy.deepcopy(OPEN_MODEL_RECORD)
    fresh['model_info']['id'] = fresh['model_info']['name'] = (
        'fresh-electra-small'
    )
    converter = _convert({'fresh-electra-small/x.json': fresh}, tmp_path)
    converter.exclude_history([_entry('_history/abc.bin')])
    assert not converter.failures and not converter.written
    assert [e.reason for e in converter.exclusions] == [
        'EuroEval randomly initialised baseline (fresh model)',
        'superseded record EuroEval archived under _history/',
    ]
    assert converter.total == 2


def test_negative_bias_score_gets_the_signed_bound(tmp_path):
    record = copy.deepcopy(OPEN_MODEL_RECORD)
    record['evaluation_results'][1]['evaluation_name'] = 'test_bias_ambig'
    record['evaluation_results'][1]['score_details']['score'] = -9.45
    converter = _convert({'a/x.json': record}, tmp_path)
    _assert_gate_clean(converter, tmp_path)
    config = next(iter(_written(converter).values()))['evaluation_results'][1][
        'metric_config'
    ]
    assert config['min_score'] == -100.0
    assert 'score_extraction.py' in config['additional_details']['bounds_note']

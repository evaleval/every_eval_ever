"""Offline tests for the EvalPlus leaderboard adapter.

The fixture is five rows shaped like ``https://evalplus.github.io/results.json``:
a Hugging Face-linked model, a first-party (``ise-uiuc``) model, a closed
model reachable only by its display name, a row that names no resolvable
identity, and a row with no scores at all.
"""

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.evalplus import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validator import validate_file

RETRIEVED = '1700000000.0'

PAYLOAD = {
    'OpenCoder-8B-Instruct': {
        'link': 'https://huggingface.co/infly/OpenCoder-8B-Instruct',
        'open-data': 'NONE',
        'pass@1': {
            'humaneval': 81.7,
            'humaneval+': 77.4,
            'mbpp': 82.0,
            'mbpp+': 71.4,
        },
        'prompted': True,
        'size': 8.0,
    },
    'Magicoder-S-DS-6.7B': {
        'link': 'https://huggingface.co/ise-uiuc/Magicoder-S-DS-6.7B',
        'open-data': 'Full',
        'pass@1': {
            'humaneval': 76.8,
            'humaneval+': 71.3,
            'mbpp': None,
            'mbpp+': None,
        },
        'prompted': True,
        'size': 6.7,
    },
    'Gemini 1.5 Pro 002': {
        'link': 'https://ai.google.dev/',
        'open-data': 'NONE',
        'pass@1': {
            'humaneval': 89.0,
            'humaneval+': 79.3,
            'mbpp': 89.7,
            'mbpp+': 74.6,
        },
        'prompted': True,
        'size': None,
    },
    'GPT 4o (Aug 2024)': {
        'link': 'https://platform.openai.com/docs/models/',
        'open-data': 'NONE',
        'pass@1': {
            'humaneval': 92.7,
            'humaneval+': 87.2,
            'mbpp': 87.6,
            'mbpp+': 72.2,
        },
        'prompted': True,
        'size': None,
    },
    'Empty-1B': {
        'link': 'https://huggingface.co/example/Empty-1B',
        'open-data': 'NONE',
        'pass@1': {
            'humaneval': None,
            'humaneval+': None,
            'mbpp': None,
            'mbpp+': None,
        },
        'prompted': False,
        'size': 1.0,
    },
}

PINS = {
    'ise-uiuc/Magicoder-S-DS-6.7B': (
        'ise-uiuc/Magicoder-S-DS-6.7B',
        'exact',
        1.0,
        'reviewed',
        True,
        'hf',
    ),
    'Gemini 1.5 Pro 002': (
        'google/gemini-1.5-pro-002',
        'exact',
        1.0,
        'draft',
        False,
        'inferred',
    ),
}


@pytest.fixture
def payload() -> dict:
    return copy.deepcopy(PAYLOAD)


def _convert(payload, tmp_path, pins=PINS):
    return adapter.convert_payload(
        payload,
        tmp_path / 'data' / adapter.COLLECTION,
        retrieved_timestamp=RETRIEVED,
        pins=pins,
    )


def _log(result, name):
    for output in result.records:
        if output.eval_log.model_info.name == name:
            return output.eval_log
    raise AssertionError(f'no converted log for {name!r}')


def test_coverage_is_accounted_for(payload, tmp_path):
    result = _convert(payload, tmp_path)

    assert result.total_records == 5
    assert sorted(o.eval_log.model_info.name for o in result.records) == [
        'Gemini 1.5 Pro 002',
        'Magicoder-S-DS-6.7B',
        'OpenCoder-8B-Instruct',
    ]
    assert [f.source_ref for f in result.failures] == [
        "results.json['GPT 4o (Aug 2024)']"
    ]
    assert 'no canonical model' in result.failures[0].reason
    assert [e.source_ref for e in result.exclusions] == [
        "results.json['Empty-1B']"
    ]
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def test_records_pass_the_datastore_gate(payload, tmp_path):
    """Semantic checks on, at the final data/<collection>/<dev>/<model> path."""
    result = _convert(payload, tmp_path)
    paths = save_evaluation_logs(result.records)
    assert len(paths) == 3
    for path in paths:
        repo_path = str(path.relative_to(tmp_path))
        assert len(Path(repo_path).parts) == 5, repo_path
        report = validate_file(
            path,
            repo_path=repo_path,
            available_files=frozenset(),
            run_semantic_checks=True,
        )
        assert report.valid, report.errors
        assert report.warnings == [], report.warnings
    dirs = {
        str(p.parent.relative_to(tmp_path / 'data' / 'evalplus')) for p in paths
    }
    assert dirs == {
        'infly/OpenCoder-8B-Instruct',
        'ise-uiuc/Magicoder-S-DS-6.7B',
        'google/gemini-1.5-pro-002',
    }


def test_scores_are_kept_on_the_published_percent_scale(payload, tmp_path):
    log = _log(_convert(payload, tmp_path), 'OpenCoder-8B-Instruct')
    by_name = {r.evaluation_name: r for r in log.evaluation_results}

    assert list(by_name) == ['humaneval', 'humaneval-plus', 'mbpp', 'mbpp-plus']
    assert by_name['humaneval'].score_details.score == 81.7
    assert by_name['mbpp-plus'].score_details.score == 71.4
    for result in by_name.values():
        config = result.metric_config
        assert config.metric_id == 'pass-at-1'
        assert (config.min_score, config.max_score) == (0.0, 100.0)
        assert config.metric_unit == 'percent'
        assert result.generation_config.additional_details == {
            'decoding': 'greedy',
            'prompted': 'true',
            'prompting_mode': 'chat',
        }
    assert by_name['humaneval'].source_data.hf_repo == 'openai/openai_humaneval'
    assert by_name['humaneval-plus'].source_data.hf_repo == (
        'evalplus/humanevalplus'
    )
    assert by_name['mbpp'].source_data.hf_repo == 'evalplus/mbppplus'
    assert by_name['mbpp'].source_data.additional_details['tests'] == 'base'


def test_no_average_is_emitted(payload, tmp_path):
    result = _convert(payload, tmp_path)
    names = {
        r.evaluation_name
        for o in result.records
        for r in o.eval_log.evaluation_results
    }
    assert not any('average' in name for name in names)


def test_a_null_cell_gets_no_result(payload, tmp_path):
    log = _log(_convert(payload, tmp_path), 'Magicoder-S-DS-6.7B')
    assert [r.evaluation_name for r in log.evaluation_results] == [
        'humaneval',
        'humaneval-plus',
    ]


def test_identity_and_relationship(payload, tmp_path):
    result = _convert(payload, tmp_path)

    hf = _log(result, 'OpenCoder-8B-Instruct')
    assert hf.model_info.id == 'infly/OpenCoder-8B-Instruct'
    assert hf.model_info.additional_details['model_id_source'] == 'hf_link'
    assert hf.model_info.additional_details['model_id_verified'] == 'false'
    assert hf.model_info.additional_details['model_availability'] == (
        'open_weights'
    )
    assert hf.model_info.additional_details['deployment_type'] == 'unknown'
    assert hf.source_metadata.evaluator_relationship.value == 'third_party'

    own = _log(result, 'Magicoder-S-DS-6.7B')
    assert own.source_metadata.evaluator_relationship.value == 'first_party'

    closed = _log(result, 'Gemini 1.5 Pro 002')
    details = closed.model_info.additional_details
    assert closed.model_info.id == 'google/gemini-1.5-pro-002'
    assert details['model_id_source'] == 'registry_name'
    assert details['model_registry_review_status'] == 'draft'
    assert details['model_availability'] == 'closed_weights'
    assert details['deployment_type'] == 'externally_managed'


def test_evaluation_id_is_stable_and_tracks_row_content(payload, tmp_path):
    first = _log(_convert(payload, tmp_path), 'OpenCoder-8B-Instruct')
    again = _log(_convert(payload, tmp_path), 'OpenCoder-8B-Instruct')
    assert first.evaluation_id == again.evaluation_id
    assert first.evaluation_id.startswith('evalplus/OpenCoder-8B-Instruct/')

    payload['OpenCoder-8B-Instruct']['pass@1']['mbpp'] = 82.1
    changed = _log(_convert(payload, tmp_path), 'OpenCoder-8B-Instruct')
    assert changed.evaluation_id != first.evaluation_id


def test_out_of_range_score_fails_the_row(payload, tmp_path):
    payload['OpenCoder-8B-Instruct']['pass@1']['humaneval'] = 0.817e3
    result = _convert(payload, tmp_path)
    assert "results.json['OpenCoder-8B-Instruct']" in {
        f.source_ref for f in result.failures
    }


def test_no_registry_resolve_keeps_hf_rows_only(payload, tmp_path):
    result = _convert(payload, tmp_path, pins=None)
    assert sorted(o.eval_log.model_info.name for o in result.records) == [
        'Magicoder-S-DS-6.7B',
        'OpenCoder-8B-Instruct',
    ]
    log = _log(result, 'Magicoder-S-DS-6.7B')
    assert log.model_info.additional_details['model_registry_strategy'] == (
        'registry_disabled'
    )


def test_hf_link_parsing():
    assert adapter.hf_repo_id('https://huggingface.co/a/b-1.5') == 'a/b-1.5'
    assert adapter.hf_repo_id('deepseek-ai/DeepSeek-V2.5-1210') == (
        'deepseek-ai/DeepSeek-V2.5-1210'
    )
    assert adapter.hf_repo_id('https://x.ai/blog/grok-2') is None
    assert adapter.hf_repo_id('https://arxiv.org/abs/2203.13474') is None
    assert adapter.hf_repo_id(None) is None


def test_namespace_casing_prefers_the_majority_spelling():
    casing = adapter.namespace_casing(
        ['Qwen/Qwen2.5-7B', 'Qwen/Qwen2-7B', 'qwen/qwen2.5-max']
    )
    assert casing == {'qwen': 'Qwen'}


def test_source_version_tracks_content(payload):
    token = adapter.source_version(payload)
    assert token == adapter.source_version(copy.deepcopy(payload))
    payload['Empty-1B']['size'] = 2.0
    assert adapter.source_version(payload) != token


def test_main_replays_a_saved_payload(payload, tmp_path, capsys):
    source = tmp_path / 'raw' / 'results.json'
    source.parent.mkdir()
    source.write_text(json.dumps(payload), encoding='utf-8')

    assert (
        adapter.main(['--input-json', str(source), '--emit-source-version'])
        == 0
    )
    assert capsys.readouterr().out.strip() == adapter.source_version(payload)

    output_dir = tmp_path / 'data' / 'evalplus'
    with pytest.raises(SourceRecordsError):
        adapter.main(
            ['--input-json', str(source), '--output-dir', str(output_dir)]
        )
    assert len(list(output_dir.rglob('*.json'))) >= 2
    report = tmp_path / 'adapter_reports' / 'evalplus_failures.json'
    assert report.exists()


def test_benchmark_metric_and_harness_come_from_registry_pins(
    payload, tmp_path
):
    log = _log(_convert(payload, tmp_path), 'OpenCoder-8B-Instruct')
    result = {r.evaluation_name: r for r in log.evaluation_results}['mbpp-plus']

    source = result.source_data.additional_details
    assert source['benchmark_registry_query'] == 'mbpp+'
    assert source['benchmark_registry_id'] == 'mbpp-plus'
    metric = result.metric_config.additional_details
    assert metric['metric_registry_id'] == 'pass-at-1'
    # The registry's own scale, recorded beside the source's percent bounds.
    assert (
        metric['metric_registry_min_score'],
        metric['metric_registry_max_score'],
    ) == (
        '0.0',
        '1.0',
    )
    # No harness canonical exists for EvalPlus; the record says so.
    assert log.eval_library.additional_details['harness_registry_strategy'] == (
        'no_canonical'
    )


def test_unresolved_entities_are_never_given_a_canonical(payload, tmp_path):
    result = adapter.convert_payload(
        payload,
        tmp_path / 'data' / adapter.COLLECTION,
        retrieved_timestamp=RETRIEVED,
        pins=PINS,
        entity_pins={},
    )
    log = _log(result, 'OpenCoder-8B-Instruct')
    names = [r.evaluation_name for r in log.evaluation_results]
    assert names == ['humaneval', 'humaneval+', 'mbpp', 'mbpp+']
    assert {r.metric_config.metric_id for r in log.evaluation_results} == {
        'evalplus.pass_at_1'
    }


def test_developer_is_the_registry_org_of_the_hf_namespace(tmp_path):
    payload = {
        'Qwen2.5-Coder-32B-Instruct': {
            'link': 'https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct',
            'open-data': 'NONE',
            'pass@1': {
                'humaneval': 92.1,
                'humaneval+': 87.2,
                'mbpp': 90.2,
                'mbpp+': 75.1,
            },
            'prompted': True,
            'size': 32,
        }
    }
    log = _log(_convert(payload, tmp_path), 'Qwen2.5-Coder-32B-Instruct')
    # The id keeps the Hugging Face namespace (and so the folder); the
    # developer is the registry's canonical organization for it.
    assert log.model_info.id == 'Qwen/Qwen2.5-Coder-32B-Instruct'
    assert log.model_info.developer == 'alibaba'

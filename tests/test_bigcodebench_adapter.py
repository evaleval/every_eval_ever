"""Offline tests for the BigCodeBench leaderboard adapter.

The fixture is shaped like ``results.json`` / ``results-hard.json`` from
https://bigcode-bench.github.io: a BigCode (first-party) model scored on all
four (set, split) pairs, an API model scored on the hard set only under
three name-encoded settings, a model present only in the hard file, and an
unattributable stealth model.
"""

import copy
import json
from pathlib import Path

import pytest

from every_eval_ever.adapters.bigcodebench import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validator import validate_file

RETRIEVED = '1700000000.0'


def _row(link, instruct, complete, **meta):
    row = {
        'link': link,
        'open-data': 'None',
        'pass@1': {'instruct': instruct, 'complete': complete},
        'prompted': True,
        'moe': False,
        'size': None,
        'act_param': None,
        'date': '2025-01-01',
        'prefill': True,
    }
    row.update(meta)
    return row


STARCODER = 'https://huggingface.co/bigcode/starcoder2-15b-instruct-v0.1'
GROK = 'https://x.ai/news/grok-3'

FULL = {
    'StarCoder2-15B-Instruct-v0.1': _row(
        STARCODER, 37.6, 45.1, size=15, act_param=15, date='2024-04-30'
    ),
    'Grok-3-Mini-Beta (temperature=1, reasoning=low)': _row(
        GROK, None, None, prefill=False, date='2025-04-11'
    ),
    'Grok-3-Mini-Beta (temperature=1, reasoning=high)': _row(
        GROK, None, None, prefill=False, date='2025-04-11'
    ),
    'Quasar-Alpha': _row(
        'https://openrouter.ai/openrouter/quasar-alpha', 49.6, 60.6
    ),
}
HARD = {
    'StarCoder2-15B-Instruct-v0.1': _row(
        STARCODER, 12.2, 14.9, size=15, act_param=15, date='2024-04-30'
    ),
    'Grok-3-Mini-Beta (temperature=1, reasoning=low)': _row(
        GROK, 31.1, 31.1, prefill=False, date='2025-04-11'
    ),
    'Grok-3-Mini-Beta (temperature=1, reasoning=high)': _row(
        GROK, 23.6, 29.7, prefill=False, date='2025-04-11'
    ),
    'Quasar-Alpha': _row(
        'https://openrouter.ai/openrouter/quasar-alpha', 31.8, 37.8
    ),
    'DeepSeek-V2.5-1210': _row(
        'deepseek-ai/DeepSeek-V2.5-1210', 27.0, 25.7, size=236, act_param=21
    ),
}

PINS = {
    'Grok-3-Mini-Beta': (
        'xai/grok-3-mini-beta',
        'normalized',
        0.95,
        'draft',
        False,
        'inferred',
    ),
}


@pytest.fixture
def payloads():
    return copy.deepcopy(FULL), copy.deepcopy(HARD)


def _convert(payloads, tmp_path, pins=PINS):
    full, hard = payloads
    return adapter.convert_payloads(
        full,
        hard,
        tmp_path / 'data' / adapter.COLLECTION,
        retrieved_timestamp=RETRIEVED,
        pins=pins,
    )


def _log(result, name):
    for output in result.records:
        if output.eval_log.model_info.name == name:
            return output.eval_log
    raise AssertionError(f'no converted log for {name!r}')


def _scores(log):
    return {
        r.evaluation_name: r.score_details.score for r in log.evaluation_results
    }


def test_coverage_is_accounted_for(payloads, tmp_path):
    result = _convert(payloads, tmp_path)

    assert result.total_records == 5
    assert len(result.records) == 4
    assert [f.source_ref for f in result.failures] == ["model 'Quasar-Alpha'"]
    assert 'no canonical model' in result.failures[0].reason
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def test_records_pass_the_datastore_gate(payloads, tmp_path):
    result = _convert(payloads, tmp_path)
    paths = save_evaluation_logs(result.records)
    assert len(paths) == 4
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


def test_full_and_hard_rows_merge_into_one_log(payloads, tmp_path):
    log = _log(_convert(payloads, tmp_path), 'StarCoder2-15B-Instruct-v0.1')

    assert _scores(log) == {
        'bigcodebench.complete': 45.1,
        'bigcodebench.instruct': 37.6,
        'bigcodebench-hard.complete': 14.9,
        'bigcodebench-hard.instruct': 12.2,
    }
    by_name = {r.evaluation_name: r for r in log.evaluation_results}
    full = by_name['bigcodebench.complete']
    assert full.source_data.hf_repo == 'bigcode/bigcodebench'
    assert full.source_data.samples_number == 1140
    hard = by_name['bigcodebench-hard.instruct']
    assert hard.source_data.hf_repo == 'bigcode/bigcodebench-hard'
    assert hard.source_data.samples_number is None
    for result in log.evaluation_results:
        config = result.metric_config
        assert config.metric_id == 'pass-at-1'
        assert (config.min_score, config.max_score) == (0.0, 100.0)
        assert config.metric_parameters['calibrated'] is True
    assert log.model_info.id == 'bigcode/starcoder2-15b-instruct-v0.1'
    assert log.source_metadata.evaluator_relationship.value == 'first_party'
    details = log.model_info.additional_details
    assert details['params_billions'] == '15'
    assert details['leaderboard_date'] == '2024-04-30'


def test_null_cells_and_hard_only_models(payloads, tmp_path):
    result = _convert(payloads, tmp_path)

    hard_only = _log(result, 'DeepSeek-V2.5-1210')
    assert set(_scores(hard_only)) == {
        'bigcodebench-hard.complete',
        'bigcodebench-hard.instruct',
    }
    # A bare "<ns>/<name>" link is a Hugging Face repo id.
    assert hard_only.model_info.id == 'deepseek-ai/DeepSeek-V2.5-1210'

    grok = _log(result, 'Grok-3-Mini-Beta (temperature=1, reasoning=low)')
    assert set(_scores(grok)) == {
        'bigcodebench-hard.complete',
        'bigcodebench-hard.instruct',
    }


def test_name_settings_become_generation_config(payloads, tmp_path):
    result = _convert(payloads, tmp_path)
    low = _log(result, 'Grok-3-Mini-Beta (temperature=1, reasoning=low)')
    high = _log(result, 'Grok-3-Mini-Beta (temperature=1, reasoning=high)')

    assert low.model_info.id == high.model_info.id == 'xai/grok-3-mini-beta'
    assert low.evaluation_id != high.evaluation_id
    config = low.evaluation_results[0].generation_config
    assert config.generation_args.temperature == 1.0
    assert config.generation_args.reasoning is True
    assert config.additional_details['reasoning_effort'] == 'low'
    assert config.additional_details['response_prefill'] == 'false'
    assert 'decoding' not in config.additional_details
    details = low.model_info.additional_details
    assert details['model_availability'] == 'closed_weights'
    assert details['deployment_type'] == 'externally_managed'

    plain = _log(result, 'StarCoder2-15B-Instruct-v0.1')
    plain_config = plain.evaluation_results[0].generation_config
    assert plain_config.generation_args is None
    assert plain_config.additional_details['decoding'] == 'greedy'


@pytest.mark.parametrize(
    'name, base, settings',
    [
        (
            'o1-2024-12-17 (temperature=1, reasoning=medium)',
            'o1-2024-12-17',
            {
                'temperature': 1.0,
                'reasoning': True,
                'reasoning_effort': 'medium',
            },
        ),
        (
            'Claude-3.7-Sonnet-20250219 (temperature=1, length=12800, '
            'reasoning=3200)',
            'Claude-3.7-Sonnet-20250219',
            {
                'temperature': 1.0,
                'reasoning': True,
                'max_reasoning_tokens': 3200,
            },
        ),
        (
            'DeepCoder-14B-Preview (w/ Reasoning, 64k tokens, temperature=0.6)',
            'DeepCoder-14B-Preview',
            {'reasoning': True, 'temperature': 0.6},
        ),
        (
            'WarriorCoder-6.7B (Reproduced)',
            'WarriorCoder-6.7B',
            {'reproduced': True},
        ),
        # Every R1 effort tier is a setting, not part of the model name.
        (
            'gpt-5-2025-08-07 (reasoning=minimal)',
            'gpt-5-2025-08-07',
            {'reasoning': True, 'reasoning_effort': 'minimal'},
        ),
        (
            'gpt-5.2 (temperature=1, reasoning=xhigh)',
            'gpt-5.2',
            {
                'temperature': 1.0,
                'reasoning': True,
                'reasoning_effort': 'xhigh',
            },
        ),
        (
            'gpt-5.4 (reasoning=none)',
            'gpt-5.4',
            {'reasoning': False, 'reasoning_effort': 'none'},
        ),
        # Not settings: a date stays part of the name.
        (
            'DeepSeek-V2-Chat (2024-06-28)',
            'DeepSeek-V2-Chat (2024-06-28)',
            {},
        ),
        ('Grok-3-Beta', 'Grok-3-Beta', {}),
    ],
)
def test_parse_name_settings(name, base, settings):
    got_base, got_settings, _ = adapter.parse_name_settings(name)
    assert got_base == base
    assert got_settings == settings


def test_disagreeing_metadata_fails_the_model(payloads, tmp_path):
    full, hard = payloads
    hard['StarCoder2-15B-Instruct-v0.1']['size'] = 16
    result = _convert((full, hard), tmp_path)
    failed = {f.source_ref: f.reason for f in result.failures}
    assert "model 'StarCoder2-15B-Instruct-v0.1'" in failed
    assert 'disagree' in failed["model 'StarCoder2-15B-Instruct-v0.1'"]


def test_evaluation_id_is_stable(payloads, tmp_path):
    first = _log(_convert(payloads, tmp_path), 'StarCoder2-15B-Instruct-v0.1')
    again = _log(_convert(payloads, tmp_path), 'StarCoder2-15B-Instruct-v0.1')
    assert first.evaluation_id == again.evaluation_id
    full, hard = payloads
    hard['StarCoder2-15B-Instruct-v0.1']['pass@1']['instruct'] = 12.3
    changed = _log(
        _convert((full, hard), tmp_path), 'StarCoder2-15B-Instruct-v0.1'
    )
    assert changed.evaluation_id != first.evaluation_id


def test_source_version_tracks_both_files(payloads):
    full, hard = payloads
    token = adapter.source_version(full, hard)
    hard['Quasar-Alpha']['pass@1']['instruct'] = 31.9
    assert adapter.source_version(full, hard) != token


def test_main_replays_saved_payloads(payloads, tmp_path, capsys):
    full, hard = payloads
    raw = tmp_path / 'raw'
    raw.mkdir()
    (raw / 'results.json').write_text(json.dumps(full), encoding='utf-8')
    (raw / 'results-hard.json').write_text(json.dumps(hard), encoding='utf-8')
    argv = [
        '--input-json',
        str(raw / 'results.json'),
        '--input-hard-json',
        str(raw / 'results-hard.json'),
    ]

    assert adapter.main([*argv, '--emit-source-version']) == 0
    assert capsys.readouterr().out.strip() == adapter.source_version(full, hard)

    output_dir = tmp_path / 'data' / 'bigcodebench'
    with pytest.raises(SourceRecordsError):
        adapter.main([*argv, '--output-dir', str(output_dir)])
    assert len(list(output_dir.rglob('*.json'))) == 4
    assert (
        tmp_path / 'adapter_reports' / 'bigcodebench_failures.json'
    ).exists()


def test_input_files_go_together():
    with pytest.raises(SystemExit):
        adapter.parse_args(['--input-json', 'results.json'])


def test_a_missing_split_is_omitted_never_zero(payloads, tmp_path):
    log = _log(
        _convert(payloads, tmp_path),
        'Grok-3-Mini-Beta (temperature=1, reasoning=high)',
    )
    assert not any(n.startswith('bigcodebench.') for n in _scores(log))
    assert 0.0 not in _scores(log).values()


def test_benchmarks_resolve_under_their_parent(payloads, tmp_path):
    log = _log(_convert(payloads, tmp_path), 'StarCoder2-15B-Instruct-v0.1')
    result = {r.evaluation_name: r for r in log.evaluation_results}[
        'bigcodebench-hard.complete'
    ]
    details = result.source_data.additional_details
    assert details['benchmark_registry_id'] == 'bigcodebench-hard'
    # The registry has no split-level child, so the split hangs off the parent.
    assert details['split_benchmark_registry_strategy'] == 'no_canonical'
    assert result.metric_config.metric_id == 'pass-at-1'
    assert result.metric_config.additional_details['metric_registry_id'] == (
        'pass-at-1'
    )


def test_a_split_level_canonical_is_used_when_the_registry_has_one(
    payloads, tmp_path
):
    entity_pins = dict(adapter.ENTITY_PINS)
    entity_pins[('benchmark', 'bigcodebench-hard-instruct')] = (
        'bigcodebench-hard-instruct',
        'exact',
        1.0,
        'draft',
        None,
        None,
    )
    full, hard = payloads
    result = adapter.convert_payloads(
        full,
        hard,
        tmp_path / 'data' / adapter.COLLECTION,
        retrieved_timestamp=RETRIEVED,
        pins=PINS,
        entity_pins=entity_pins,
    )
    log = _log(result, 'StarCoder2-15B-Instruct-v0.1')
    assert 'bigcodebench-hard-instruct' in _scores(log)


def test_distill_models_keep_their_publisher(payloads, tmp_path):
    full, hard = payloads
    hard['DeepSeek-R1-Distill-Llama-70B'] = _row(
        'https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B',
        30.4,
        35.1,
        size=70,
        act_param=70,
        prefill=False,
    )
    log = _log(
        _convert((full, hard), tmp_path), 'DeepSeek-R1-Distill-Llama-70B'
    )
    assert log.model_info.id == 'deepseek-ai/DeepSeek-R1-Distill-Llama-70B'
    assert log.model_info.developer == 'deepseek'

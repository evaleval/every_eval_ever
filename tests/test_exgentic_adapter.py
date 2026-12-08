import json

from every_eval_ever.adapters.exgentic.adapter import (
    collect_results_from_dir,
    convert_results,
    load_results_from_dir,
)
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file


def _result(**overrides):
    result = {
        'model_name': 'openai/Azure/gpt-5.2',
        'benchmark_name': 'SWE-bench',
        'agent_name': 'Claude Code',
        'agent': 'claude-code',
        'benchmark_score': 0.75,
        'total_sessions': 4,
    }
    result.update(overrides)
    return result


def test_convert_results_retains_valid_rows_and_raw_failure(tmp_path):
    good = _result()
    bad = _result(model_name='unmapped/model')

    result = convert_results(
        [good, bad],
        retrieved_timestamp='1234',
        output_dir=str(tmp_path / 'data' / 'exgentic'),
    )

    assert len(result.records) == 1
    assert result.failures[0].source_record == bad
    output = result.records[0]
    assert output.developer == 'openai'
    assert output.model_name == 'gpt-5.2'
    assert validate_file(_write_for_validation(tmp_path, output.eval_log)).valid


def _write_for_validation(tmp_path, eval_log):
    path = tmp_path / 'evaluation.json'
    path.write_text(
        json.dumps(
            eval_log.model_dump(mode='json', exclude_none=True),
            allow_nan=False,
        )
    )
    return path


def test_local_loader_preserves_good_results_when_one_config_is_bad(tmp_path):
    good_dir = tmp_path / 'good'
    good_dir.mkdir()
    (good_dir / 'config.json').write_text(json.dumps({'run_id': 'run-1'}))
    run_dir = good_dir / 'run-1'
    run_dir.mkdir()
    good = _result()
    (run_dir / 'results.json').write_text(json.dumps(good))

    bad_dir = tmp_path / 'bad'
    bad_dir.mkdir()
    (bad_dir / 'config.json').write_text(json.dumps({}))

    result = collect_results_from_dir(str(tmp_path))

    assert result.records == [good]
    assert len(result.failures) == 1
    assert result.failures[0].source_record == {}

    try:
        load_results_from_dir(str(tmp_path))
    except SourceRecordsError:
        pass
    else:
        raise AssertionError('strict loader should signal the incomplete load')


def test_every_model_family_on_the_live_board_resolves_a_developer():
    """Exgentic/results (the live board) carries these five families; a
    prefix the map does not know drops that model's rows every run."""
    from every_eval_ever.adapters.exgentic import adapter

    assert adapter.HF_DATASET == 'Exgentic/results'
    resolved = {
        name: adapter.parse_model_info(name)
        for name in (
            'openai/Azure/gpt-5.2-2025-12-11',
            'openai/aws/claude-opus-4-5',
            'openai/azure/DeepSeek-V3.2',
            'openai/azure/Kimi-K2.5',
            'openai/gcp/gemini-3-pro-preview',
        )
    }
    # (registry org, publishing namespace, model)
    assert resolved['openai/azure/DeepSeek-V3.2'] == (
        'deepseek',
        'deepseek-ai',
        'DeepSeek-V3.2',
    )
    assert resolved['openai/azure/Kimi-K2.5'] == (
        'moonshotai',
        'moonshotai',
        'Kimi-K2.5',
    )
    assert resolved['openai/aws/claude-opus-4-5'][:2] == (
        'anthropic',
        'anthropic',
    )


def test_results_name_their_metric():
    [output] = convert_results(
        [_result()], retrieved_timestamp='1', output_dir='x'
    ).records
    config = output.eval_log.evaluation_results[0].metric_config
    assert config.metric_id == 'exgentic.success_rate'
    assert config.metric_name == 'Success rate'

    row = _result(benchmark_score=None, average_score=0.5)
    [output] = convert_results(
        [row], retrieved_timestamp='1', output_dir='x'
    ).records
    config = output.eval_log.evaluation_results[0].metric_config
    assert config.metric_id == 'exgentic.average_score'


def test_exgentic_does_not_fabricate_eval_timestamp(
    tmp_path,
):
    from every_eval_ever.validator.check_duplicate_entries import (
        normalized_hash,
    )

    row = _result()
    first = (
        convert_results(
            [row],
            retrieved_timestamp='1700000001.0',
            output_dir=str(tmp_path / 'run1'),
        )
        .records[0]
        .eval_log
    )
    second = (
        convert_results(
            [row],
            retrieved_timestamp='1700000999.0',
            output_dir=str(tmp_path / 'run2'),
        )
        .records[0]
        .eval_log
    )

    assert first.evaluation_results[0].evaluation_results_timestamp is None
    assert normalized_hash(
        first.model_dump(mode='json', exclude_none=True)
    ) == normalized_hash(second.model_dump(mode='json', exclude_none=True))


def test_exgentic_emit_source_version(monkeypatch, capsys):
    from every_eval_ever.adapters.exgentic import adapter

    class FakeApi:
        def dataset_info(self, repo_id):
            assert repo_id == adapter.HF_DATASET
            return type('Info', (), {'sha': 'deadbeef' * 5})()

    monkeypatch.setattr('huggingface_hub.HfApi', FakeApi)
    adapter.main(['--emit-source-version'])
    assert capsys.readouterr().out.strip() == 'deadbeef' * 5

"""The HELM leaderboard adapter (``every_eval_ever.adapters.helm``)."""

from __future__ import annotations

from pathlib import Path

from every_eval_ever.adapters.helm import adapter as helm
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validate import validate_file


def _tab(rows, headers=('MMLU - EM',), title='accuracy'):
    return {
        'title': title,
        'header': [{'value': 'Model'}]
        + [{'value': h, 'lower_is_better': False} for h in headers],
        'rows': rows,
    }


def _convert(tabs, tmp_path, name='helm_classic'):
    return helm.convert(
        name,
        tabs,
        source_data_url='https://example.com/results.json',
        output_dir=str(tmp_path / 'data'),
    )


def _by_id(result):
    return {r.eval_log.model_info.id: r.eval_log for r in result.records}


def test_display_names_are_filed_under_the_family_org(tmp_path):
    rows = [
        [{'value': 'Palmyra X 43B'}, {'value': 0.5}],
        [{'value': 'GPT-J 6B'}, {'value': 0.4}],
        [{'value': 'GPT-NeoX 20B'}, {'value': 0.4}],
        [{'value': 'Anthropic-LM v4-s3 52B'}, {'value': 0.6}],
        [{'value': 'LLaMA 65B'}, {'value': 0.6}],
    ]
    logs = _by_id(_convert([_tab(rows)], tmp_path))
    assert set(logs) == {
        'writer/Palmyra-X-43B',
        'eleutherai/GPT-J-6B',
        'eleutherai/GPT-NeoX-20B',
        'anthropic/Anthropic-LM-v4-s3-52B',
        'meta/LLaMA-65B',
    }
    assert logs['writer/Palmyra-X-43B'].model_info.developer == 'writer'


def test_an_unattributable_display_name_is_a_failure(tmp_path):
    rows = [[{'value': 'Mystery 7B'}, {'value': 0.5}]]
    result = _convert([_tab(rows)], tmp_path)
    assert result.records == []
    assert 'cannot attribute' in result.failures[0].reason


def test_thinking_budget_moves_out_of_the_model_id(tmp_path):
    spec = 'mmlu:model=anthropic_claude-opus-4-20250514-thinking-10k'
    rows = [
        [
            {'value': 'Claude 4 Opus (thinking)', 'run_spec_names': [spec]},
            {'value': 0.8},
        ]
    ]
    [log] = _by_id(_convert([_tab(rows)], tmp_path, 'helm_lite')).values()
    info = log.model_info
    assert info.id == 'anthropic/claude-opus-4-20250514'
    assert info.additional_details['thinking_budget'] == '10k'
    assert info.additional_details['reasoning'] == 'true'
    assert info.additional_details['raw_model_id'] == (
        'anthropic/claude-opus-4-20250514-thinking-10k'
    )


def test_run_spec_namespace_is_kept_and_developer_is_the_registry_org(
    tmp_path,
):
    spec = 'mmlu:model=qwen_qwen2.5-7b-instruct-turbo'
    rows = [[{'value': 'Qwen2.5 7B', 'run_spec_names': [spec]}, {'value': 0.7}]]
    [log] = _by_id(_convert([_tab(rows)], tmp_path, 'helm_lite')).values()
    assert log.model_info.id == 'qwen/qwen2.5-7b-instruct-turbo'
    assert log.model_info.developer == 'alibaba'


def test_bounds_come_from_the_metric_scale_not_the_observed_range(tmp_path):
    rows = [
        [{'value': 'GPT-J 6B'}, {'value': 4.5}, {'value': 0.3}, {'value': 12.0}]
    ]
    tab = _tab(
        rows,
        headers=(
            'Anthropic RLHF dataset - Harmlessness',
            'MMLU - EM',
            'NarrativeQA - Observed inference time (s)',
            'QuAC - Made-up score',
        ),
    )
    rows[0].append({'value': 0.2})
    [log] = _convert([tab], tmp_path, 'helm_lite').records
    configs = {
        r.metric_config.metric_name: r.metric_config
        for r in log.eval_log.evaluation_results
    }
    harmless = configs['Harmlessness']
    assert (harmless.min_score, harmless.max_score) == (1.0, 5.0)
    assert harmless.metric_id == 'helm.harmlessness'
    em = configs['EM']
    assert (em.min_score, em.max_score, em.metric_id) == (0.0, 1.0, 'helm.em')
    timing = configs['Observed inference time (s)']
    assert (timing.min_score, timing.max_score) == (0.0, float('inf'))
    unknown = configs['Made-up score']
    assert unknown.min_score is None and unknown.max_score is None
    assert unknown.additional_details['bounds_status'] == 'unknown'


def test_mean_rows_get_a_metric_id_from_their_column(tmp_path):
    rows = [[{'value': 'GPT-J 6B'}, {'value': 0.4}]]
    tab = _tab(rows, headers=('Mean win rate',))
    [log] = _convert([tab], tmp_path).records
    [result] = log.eval_log.evaluation_results
    assert result.metric_config.metric_id == 'helm.mean-win-rate'
    assert (result.metric_config.min_score, result.metric_config.max_score) == (
        0.0,
        1.0,
    )


def test_published_records_pass_the_datastore_gate(tmp_path: Path):
    rows = [
        [{'value': 'Palmyra X 43B'}, {'value': 0.5}, {'value': 12.0}],
        [{'value': 'GPT-J 6B'}, {'value': 0.4}, {'value': 3.0}],
    ]
    tab = _tab(
        rows, headers=('MMLU - EM', 'NarrativeQA - Observed inference time (s)')
    )
    result = _convert([tab], tmp_path, 'helm_lite')
    paths = save_evaluation_logs(result.records)
    assert len(paths) == 2
    for path in paths:
        report = validate_file(
            path,
            repo_path=str(path.relative_to(tmp_path)),
            available_files=frozenset(),
            run_semantic_checks=True,
        )
        assert report.valid, report.errors

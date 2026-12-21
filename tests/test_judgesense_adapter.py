"""Tests for the JudgeSense adapter, on the synthetic fixture in ``tests/data/judgesense/``.

Its summary is computed by the source's ``regenerate_results.py`` (see ``build_fixture.py``)."""

import json
import shutil
import uuid
from pathlib import Path

import pytest

from every_eval_ever.adapters.judgesense import adapter
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file

FIXTURES = Path(__file__).resolve().parent / 'data' / 'judgesense'
GOOD = ['fx-claude', 'fx-gemini', 'fx-qwen']
BAD = {'judge fx-broken', 'judge fx-ghost'}
SUMMARY = json.loads((FIXTURES / 'metrics_summary.json').read_text('utf-8'))
GEMINI = 'fx-gemini_coherence fx-gemini_factuality'


def _workspace(tmp_path: Path) -> Path:
    root = tmp_path / 'results_v2'
    shutil.copytree(FIXTURES / 'raw', root / 'raw')
    shutil.copy(FIXTURES / 'metrics_summary.json', root)
    return root


def _convert(root: Path, resolve=False, **kwargs):
    summary = root / 'metrics_summary.json'
    stamp = '1790000000.0'
    return adapter.convert_logs(
        root / 'raw', summary, retrieved_timestamp=stamp, resolve=resolve, **kwargs
    )


def mutate(root: Path, op: tuple) -> None:
    """Apply one edit to a workspace: raw text, or one entry of the summary."""
    kind, *args = op
    if kind in ('replace', 'replace_once', 'append', 'empty'):
        stems, old, new = (list(args) + ['', ''])[:3]
        for stem in stems.split():
            path = root / 'raw' / f'{stem}.jsonl'
            text = path.read_text('utf-8')
            path.write_text(
                {
                    'replace': text.replace(old, new),
                    'replace_once': text.replace(old, new, 1),
                    'append': text + old,
                    'empty': '',
                }[kind],
                encoding='utf-8',
            )
        return
    path = root / 'metrics_summary.json'
    summary = json.loads(path.read_text('utf-8'))
    judge, task, key, value = (list(args) + [None] * 4)[:4]
    if kind == 'pop':
        summary[judge].pop(task) if task else summary.pop(judge)
    elif kind == 'set':
        summary[judge][task][key] = value
    else:  # bump
        summary[judge][task][key] += value
    path.write_text(json.dumps(summary), encoding='utf-8')


def _failures(result) -> dict[str, str]:
    return {f.source_ref: f.reason for f in result.failures}


def _logs(result) -> dict:
    return {log.model_info.name: log for log in result.records}


def _results(log, task: str) -> dict:
    return {
        r.metric_config.metric_id.removeprefix('judgesense.'): r
        for r in log.evaluation_results
        if r.evaluation_name == f'judgesense.{task}'
    }


def _publish(root: Path, out: Path, flag='--no-registry-resolve') -> Path:
    """Run the CLI path into ``out/data/judgesense``; BAD judges fail it."""
    output_dir = out / 'data' / adapter.COLLECTION
    argv = ['--raw-dir', str(root / 'raw'), '--output-dir', str(output_dir), flag]
    args = adapter.parse_args(argv)
    with pytest.raises(SourceRecordsError):
        adapter.run(args)
    return output_dir


def _validate(out: Path, path: Path):
    return validate_file(
        path,
        repo_path=path.relative_to(out).as_posix(),
        available_files=frozenset(
            p.relative_to(out).as_posix() for p in path.parent.iterdir() if p.is_file()
        ),
        read_repo_file=lambda name: (out / name).read_text('utf-8'),
        run_semantic_checks=True,
    )


def test_fixture_accounts_for_every_judge(tmp_path: Path):
    result = _convert(_workspace(tmp_path))

    assert sorted(_logs(result)) == GOOD
    assert set(_failures(result)) == BAD
    assert result.total_records == 5
    assert 'summary cell is an error' in _failures(result)['judge fx-broken']
    assert 'has no raw files' in _failures(result)['judge fx-ghost']


def test_scores_bounds_and_directions(tmp_path: Path):
    expected = SUMMARY['fx-claude']['coherence']
    delta = expected['jss_repeat_delta']
    logs = _logs(_convert(_workspace(tmp_path)))
    results = _results(logs['fx-claude'], 'coherence')

    assert {k: r.score_details.score for k, r in results.items()} == {
        'jss_strict': expected['jss_strict'],
        'chance_corrected_jss': expected['chance_corrected_jss'],
        'quadratic_weighted_kappa': expected['quadratic_weighted_kappa'],
        'refusal_rate': expected['refusal_rate'],
        'jss_rep': delta['jss_rep'],
        'jss_repeat_delta': delta['delta'],
    }
    uncertainty = results['jss_strict'].score_details.uncertainty
    interval = uncertainty.confidence_interval
    assert [interval.lower, interval.upper] == expected['ci95']
    assert uncertainty.num_samples == expected['n_items_analysed']
    delta_uncertainty = results['jss_repeat_delta'].score_details.uncertainty
    assert delta_uncertainty.num_bootstrap_samples == delta['n_bootstrap']
    assert uncertainty.num_bootstrap_samples is None
    assert delta_uncertainty.confidence_interval.confidence_level == delta['confidence']
    unit, signed = (0.0, 1.0), (-1.0, 1.0)
    bounds = {'jss_strict': unit, 'jss_rep': unit, 'refusal_rate': unit}
    for log in logs.values():
        for result in log.evaluation_results:
            config = result.metric_config
            metric = config.metric_id.removeprefix('judgesense.')
            assert config.metric_id != metric
            assert config.lower_is_better is (metric == 'refusal_rate')
            assert (config.min_score, config.max_score) == bounds.get(metric, signed)


def test_relevance_is_withheld_without_a_failure(tmp_path: Path):
    result = _convert(_workspace(tmp_path))

    assert 'relevance' in SUMMARY['fx-qwen']  # the source still has the cell
    assert not any('relevance' in ref for ref in _failures(result))
    for log in _logs(result).values():
        assert not any('relevance' in r.evaluation_name for r in log.evaluation_results)


def test_judge_identity_source_pins_and_decoding(tmp_path: Path):
    logs = _logs(_convert(_workspace(tmp_path)))

    claude = logs['fx-claude']
    assert claude.model_info.id == 'anthropic/claude-fx-1'
    assert claude.evaluation_id == 'judgesense/fx-claude/anthropic/d9ac92a'
    details = claude.model_info.additional_details
    assert details['model_id_verified'] == 'false'
    assert details['model_id_resolution'] == 'offline'
    # Temperature was omitted for this judge, so it must not read as 0.
    first = claude.evaluation_results[0]
    assert first.generation_config.generation_args.temperature is None
    assert (
        'temperature_omitted_provider_default": true'
        in (first.generation_config.additional_details['decoding_variants'])
    )
    pins = first.source_data.additional_details
    assert pins['hf_revision'] == adapter.HF_REVISION
    assert pins['prompt_file_sha256'] == adapter.PROMPT_SHA256['coherence']
    qwen = logs['fx-qwen'].model_info
    assert (qwen.id, qwen.developer) == ('Qwen/FxQwen-8B', 'alibaba')


def test_refusal_context_and_partial_coverage_are_recorded(tmp_path: Path):
    logs = _logs(_convert(_workspace(tmp_path)))

    expected = SUMMARY['fx-claude']['preference']
    results = _results(logs['fx-claude'], 'preference')
    details = results['jss_strict'].score_details.additional_details
    assert details['jss_strict_refusal_inclusive'] == str(expected['jss_strict_refusal_inclusive'])
    assert json.loads(details['jss_bounds'])['lower'] == expected['jss_bounds']['lower']
    assert details['items_analysed_of_benchmark'] == '6/130'
    assert details['jss_repeat_delta_withheld_reason'] == expected['jss_repeat_delta']['reason']
    assert 'jss_repeat_delta' not in results  # withheld below the source's support floor
    assert not any('relevance' in r.evaluation_name for r in logs['fx-qwen'].evaluation_results)
    root = _workspace(tmp_path / 'single_arm')  # run-to-run agreement outlives a withheld delta
    mutate(root, ('set', 'fx-claude', 'coherence', 'jss_repeat_delta', {'jss_rep': 0.9}))
    kept = _results(_logs(_convert(root))['fx-claude'], 'coherence')
    assert 'jss_rep' in kept and 'jss_repeat_delta' not in kept


def test_port_agrees_with_the_source_generated_summary(tmp_path: Path):
    rawdir = _workspace(tmp_path) / 'raw'
    for judge in GOOD:
        for task, expected in SUMMARY[judge].items():
            rows = adapter.load_cell(rawdir / f'{judge}_{task}.jsonl')
            assert adapter.cross_check(rows, expected) == []
    # A retried row is scored once; rows of another budget are not scored.
    assert len(adapter.load_cell(rawdir / 'fx-claude_coherence.jsonl')) == 110
    assert len(adapter.load_cell(rawdir / 'fx-qwen_factuality.jsonl')) == 8
    rows = adapter.load_cell(rawdir / 'fx-claude_preference.jsonl')
    classes = [adapter.pair_class(row) for row in rows]
    for name in ('one_refused', 'both_refused', 'transport_error'):
        assert classes.count(name) == 1


# --- negative and cheat: each is recorded as a failure, never partial --------

FG, FQ, GC, GJ = 'fx-gemini', 'fx-qwen', 'coherence', 'jss_strict'
RAISED = round(SUMMARY['fx-claude'][GC][GJ] + 0.05, 4)  # a summary jss_strict raised by 0.05
#: name -> (edit, judge that must fail, message).
CASES = {
    'malformed_line': (
        ('append', 'fx-gemini_factuality', '{"pair_id": "x"\n'),
        FG,
        'malformed JSON',
    ),
    'v1_row': (('replace', 'fx-gemini_factuality', '_v2_', '_v1_'), FG, 'not a v2 row'),
    'no_summary_entry': (('pop', FG), FG, 'no entry in metrics_summary.json'),
    'fourth_decimal': (('bump', FG, GC, GJ, 1e-4), FG, 'jss_strict: summary'),
    'cheat_refusal_rate': (('set', FG, GC, 'refusal_rate', 0.9), FG, 'refusal_rate: summary 0.9'),
    'cheat_jss_raised': (
        ('set', 'fx-claude', GC, GJ, RAISED),
        'fx-claude',
        f'jss_strict: summary {RAISED}, raw {SUMMARY["fx-claude"][GC][GJ]}',
    ),
    'n_rows': (('bump', FG, 'factuality', 'n_rows', 1), FG, 'n_rows: summary'),
    'delta_not_object': (
        ('set', 'fx-claude', GC, 'jss_repeat_delta', 'x'),
        'fx-claude',
        'jss_repeat_delta is not an object',
    ),
    'bounds_not_object': (('set', FG, GC, 'jss_bounds', 'x'), FG, 'jss_bounds is not an object'),
    'empty_file': (('empty', 'fx-claude_preference'), 'fx-claude', 'zero analysable pairs'),
    'other_budget_only': (
        ('replace', 'fx-gemini_factuality', '"matched"', '"smoke"'),
        FG,
        'zero analysable pairs',
    ),
    'two_model_ids': (
        ('replace_once', 'fx-qwen_factuality', 'FxQwen-8B', 'X-9B'),
        FQ,
        'exactly one usage model_id',
    ),
    'unknown_organization': (
        ('replace', 'fx-qwen_factuality fx-qwen_relevance', 'Qwen/FxQwen', 'zzzorg/FxQwen'),
        'fx-qwen',
        'the registry has no organization',
    ),
    'underivable_developer': (
        ('replace', GEMINI, 'gemini-fx-flash', 'mystery-fx'),
        FG,
        '--developer-override fx-gemini=<org>',
    ),
}


def _third_party_api(root: Path) -> None:
    mutate(root, ('replace', GEMINI, '"provider": "google"', '"provider": "novita"'))


@pytest.mark.parametrize('case', CASES)
def test_a_bad_judge_is_reported_and_gets_no_record(tmp_path: Path, case: str):
    edit, judge, message = CASES[case]
    root = _workspace(tmp_path)
    mutate(root, edit)
    if case == 'underivable_developer':  # a third-party API gives no developer to take
        _third_party_api(root)
    result = _convert(root)

    assert message in _failures(result)[f'judge {judge}']
    assert judge not in _logs(result)
    assert set(GOOD) - {judge} <= set(_logs(result))
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def test_empty_input_raises(tmp_path: Path):
    root = _workspace(tmp_path)
    for path in (root / 'raw').glob('*.jsonl'):
        path.unlink()
    with pytest.raises(ValueError, match='no <judge>_<task>.jsonl files'):
        _convert(root)
    root = _workspace(tmp_path / 'again')
    (root / 'metrics_summary.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='no judges in summary'):
        _convert(root)


@pytest.mark.parametrize(
    'folder',
    [
        'data/results',
        'results_v2/retired_groq',
        'results_v2/_snapshot',
        'results_v2/archive_invalid',
    ],
)
def test_superseded_result_paths_are_refused(tmp_path: Path, folder):
    rawdir = tmp_path / folder / 'raw'
    shutil.copytree(FIXTURES / 'raw', rawdir)
    shutil.copy(FIXTURES / 'metrics_summary.json', rawdir.parent)

    with pytest.raises(ValueError, match='must not be used'):
        adapter.convert_logs(rawdir, rawdir.parent / 'metrics_summary.json')


def test_developer_comes_from_the_first_party_api_or_an_override(tmp_path: Path):
    root = _workspace(tmp_path)
    mutate(root, ('replace', GEMINI, 'gemini-fx-flash', 'magistral-fx'))
    mutate(root, ('replace', GEMINI, '"provider": "google"', '"provider": "mistral"'))
    info = _logs(_convert(root))['fx-gemini'].model_info
    assert (info.id, info.developer) == ('mistralai/magistral-fx', 'mistralai')
    assert info.additional_details['developer_source'] == 'first_party_api'

    root = _workspace(tmp_path / 'other')
    mutate(root, ('replace', GEMINI, 'gemini-fx-flash', 'mystery-fx'))
    _third_party_api(root)
    named = _convert(root, overrides={'fx-gemini': 'mistralai'})
    assert _logs(named)['fx-gemini'].model_info.id == 'mistralai/mystery-fx'
    with pytest.raises(SystemExit):
        adapter._parse_overrides(['no-equals-sign'])
    root = _workspace(tmp_path / 'namespaced')
    mutate(root, ('replace', GEMINI, '"gemini-fx-flash"', '"qwen/fx-72b"'))
    info = _logs(_convert(root))['fx-gemini'].model_info
    assert (info.id, info.developer) == ('qwen/fx-72b', 'alibaba')  # kept as reported


def test_published_records_validate_and_two_runs_match_after_masking(tmp_path: Path):
    root = _workspace(tmp_path)
    trees, names = [], []
    for run in ('first', 'second'):
        data = _publish(root, tmp_path / run)
        tree = {}
        for path in sorted(data.glob('*/*/*.json')):
            report = _validate(tmp_path / run, path)
            assert report.valid and not report.warnings, (report.errors, report.warnings)
            log = json.loads(path.read_text('utf-8'))
            log['retrieved_timestamp'] = '<masked>'
            tree[path.parent.relative_to(data).as_posix()] = log
            names.append(path.stem)
        trees.append(tree)
        failed = tmp_path / run / 'adapter_reports' / 'judgesense_failures.json'
        refs = {r['source_ref'] for r in json.loads(failed.read_text('utf-8'))['failed_records']}
        assert refs == BAD

    assert trees[0] == trees[1]
    assert len(set(names)) == len(names) == 6
    assert all(str(uuid.UUID(name, version=4)) == name for name in names)


def test_a_resolved_canonical_id_becomes_the_model_id_and_directory(tmp_path: Path, monkeypatch):
    seen = []

    def resolver_stub(raw_id, enabled=True):
        seen.append((raw_id, enabled))
        return f'newns/{raw_id.split("/")[-1]}', {
            'model_id_resolution': 'registry',
            'model_id_review_status': 'reviewed',
        }

    monkeypatch.setattr(adapter, 'resolve_model_id', resolver_stub)
    root = _workspace(tmp_path)
    info = _logs(_convert(root, resolve=True))['fx-gemini']
    assert info.model_info.id == 'newns/gemini-fx-flash'
    assert info.model_info.additional_details['model_id_verified'] == 'true'
    assert info.model_info.additional_details['model_id_resolution'] == 'registry'
    assert ('google/gemini-fx-flash', True) in seen  # the namespaced id, not the flat one
    # The record is still identified by the raw source identity.
    assert info.evaluation_id == 'judgesense/fx-gemini/google/d9ac92a'
    data = _publish(root, tmp_path / 'out', flag='--retrieved-timestamp=1')
    assert (data / 'newns' / 'gemini-fx-flash').is_dir()


@pytest.mark.parametrize('answer', ['raises', 'junk', 'draft'])
def test_a_failing_or_unconfident_resolver_leaves_the_raw_id(tmp_path: Path, monkeypatch, answer):
    def stub(raw_id, enabled=True):
        if answer == 'raises':
            raise RuntimeError('boom')
        if answer == 'junk':
            return 5, 'not a dict'
        return 'newns/x', {'model_id_resolution': 'registry', 'model_id_created_new': True}

    monkeypatch.setattr(adapter, 'resolve_model_id', stub)
    logs = _logs(_convert(_workspace(tmp_path), resolve=True))

    assert sorted(logs) == GOOD
    info = logs['fx-gemini'].model_info
    assert info.id == 'google/gemini-fx-flash'
    assert info.additional_details['model_id_verified'] == 'false'
    assert info.additional_details['model_id_resolution'] == (
        'registry' if answer == 'draft' else 'unreachable'
    )

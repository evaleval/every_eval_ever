"""Offline unit tests for the MTEB adapter.

Fixtures under ``tests/data/mteb/results`` are real score files from
``embeddings-benchmark/results``, trimmed to a few subsets, plus one synthetic
high-fan-out task. Nothing here touches the network.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import tarfile
from pathlib import Path

import pytest

from every_eval_ever.adapters import catalog
from every_eval_ever.adapters.mteb import adapter
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.helpers.eval_card_registry import Registry, Resolution
from every_eval_ever.validator.validation_core import validate_file

FIXTURES = Path(__file__).parent / 'data' / 'mteb' / 'results'
COMMIT = '0' * 40
SMALL_MODEL = 'fixture-org/small-model'
SMALL_MODEL_DIR = FIXTURES / 'fixture-org__small-model'


def convert(tmp_path: Path, **kwargs):
    return adapter.convert(
        FIXTURES,
        tmp_path,
        source_commit=COMMIT,
        registry=Registry(enabled=False),
        **kwargs,
    )


def copy_run(tmp_path: Path, model_dir: Path, name: str) -> Path:
    """Copy one fixture model directory into a fresh results root, renamed."""
    root = tmp_path / 'results'
    shutil.copytree(model_dir, root / name)
    return root


def convert_root(root: Path, tmp_path: Path, registry=None, **kwargs):
    return adapter.convert(
        root,
        tmp_path / 'out',
        source_commit=COMMIT,
        registry=registry or Registry(enabled=False),
        **kwargs,
    )


def logs_by_model(result) -> dict[str, EvaluationLog]:
    return {
        output.eval_log.model_info.name: output.eval_log
        for output in result.records
    }


def results_by_task(log: EvaluationLog) -> dict[str, list]:
    grouped: dict[str, list] = {}
    for result in log.evaluation_results:
        grouped.setdefault(result.source_data.dataset_name, []).append(result)
    return grouped


# -- shape -----------------------------------------------------------------


def test_converts_each_run_with_in_scope_tasks(tmp_path):
    result = convert(tmp_path)
    models = logs_by_model(result)
    assert set(models) == {SMALL_MODEL, 'fixture-org/closed-model'}


def test_every_record_validates_against_the_schema(tmp_path):
    for output in convert(tmp_path).records:
        EvaluationLog.model_validate(output.eval_log.model_dump())


def test_record_routes_to_the_collection_directory(tmp_path):
    output = next(
        o
        for o in convert(tmp_path).records
        if o.eval_log.model_info.name == SMALL_MODEL
    )
    assert Path(output.base_dir) == tmp_path
    assert output.developer == 'fixture-org'
    assert output.model_name == 'small-model'


def test_evaluation_id_is_stable_across_runs(tmp_path):
    first = logs_by_model(convert(tmp_path))[SMALL_MODEL]
    second = logs_by_model(convert(tmp_path / 'again'))[SMALL_MODEL]
    assert first.evaluation_id == second.evaluation_id
    assert first.evaluation_id == (
        'mteb/fixture-org/small-model/0123456789abcdef0123456789abcdef01234567'
    )


def test_retrieved_timestamp_is_not_the_evaluation_timestamp(tmp_path):
    log = logs_by_model(convert(tmp_path))[SMALL_MODEL]
    # The dump records how long each task took but never when it ran, so no
    # run timestamp is asserted.
    assert log.evaluation_timestamp is None
    assert float(log.retrieved_timestamp) > 0


# -- metrics ---------------------------------------------------------------


def test_retrieval_task_publishes_ndcg_at_10_with_registry_id(tmp_path):
    log = logs_by_model(convert(tmp_path))[SMALL_MODEL]
    result = results_by_task(log)['AILAStatutes'][0]
    assert result.metric_config.metric_name == 'ndcg_at_10'
    assert result.metric_config.metric_id == 'ndcg-at-10'
    assert result.metric_config.additional_details['metric_id_status'] == (
        'eval_card_registry'
    )
    assert (result.metric_config.min_score, result.metric_config.max_score) == (
        0.0,
        1.0,
    )
    assert result.metric_config.lower_is_better is False


def test_correlation_metric_allows_negative_bounds(tmp_path):
    log = logs_by_model(convert(tmp_path))[SMALL_MODEL]
    result = results_by_task(log)['STS17'][0]
    assert result.metric_config.metric_name == 'cosine_spearman'
    assert (result.metric_config.min_score, result.metric_config.max_score) == (
        -1.0,
        1.0,
    )
    assert (
        result.metric_config.additional_details['metric_id_status']
        == 'proposed'
    )


def test_legacy_reranking_spelling_is_published_under_its_own_name(tmp_path):
    """An older file spells the reranking metric ``map``, not ``map_at_1000``.

    The two never co-occur, so there is no run in which they can be checked
    against each other. The row is published as what its own file says, with
    the currently declared name recorded beside it.
    """
    log = logs_by_model(convert(tmp_path))[SMALL_MODEL]
    result = results_by_task(log)['AlloprofReranking'][0]
    assert result.metric_config.metric_name == 'map'
    assert result.metric_config.metric_id == 'map'
    assert result.metric_config.additional_details[
        'mteb_declared_main_score'
    ] == ('map_at_1000')


def test_score_matches_the_named_submetric_in_the_source(tmp_path):
    log = logs_by_model(convert(tmp_path))[SMALL_MODEL]
    payload = json.loads(
        (
            FIXTURES
            / 'fixture-org__small-model'
            / '0123456789abcdef0123456789abcdef01234567'
            / 'AILAStatutes.json'
        ).read_text(encoding='utf-8')
    )
    entry = payload['scores']['test'][0]
    result = results_by_task(log)['AILAStatutes'][0]
    assert (
        result.score_details.score == entry['main_score'] == entry['ndcg_at_10']
    )


def test_unmatched_declared_metric_fails_the_row_rather_than_guessing(tmp_path):
    """``max_over_subqueries_map_at_1000`` also spells as ``map`` in old files.

    Publishing it as plain MAP would merge a multi-subquery protocol's score
    into the ordinary metric, so the row is failed instead.
    """
    result = convert(tmp_path)
    reasons = [f.reason for f in result.failures]
    assert any('max_over_subqueries_map_at_1000' in r for r in reasons)
    assert all('MindSmallReranking' in f.source_ref for f in result.failures)


# -- model metadata --------------------------------------------------------


@pytest.mark.parametrize(
    ('model_meta', 'deployment', 'availability'),
    [
        (
            {'open_weights': True, 'framework': ['PyTorch']},
            'self_deployed',
            'open_weights',
        ),
        (
            {'open_weights': False, 'framework': ['API']},
            'externally_managed',
            'closed_weights',
        ),
        ({'open_weights': False}, 'externally_managed', 'closed_weights'),
        # An API-served model is externally managed even with open weights.
        (
            {'open_weights': True, 'framework': ['API']},
            'externally_managed',
            'open_weights',
        ),
        # Open weights with no framework stated: how it ran is not recorded.
        ({'open_weights': True}, 'unknown', 'open_weights'),
        ({'framework': ['PyTorch']}, 'unknown', 'unknown'),
        ({}, 'unknown', 'unknown'),
        (
            {'open_weights': True, 'framework': 'PyTorch'},
            'self_deployed',
            'open_weights',
        ),
    ],
)
def test_deployment_axes_come_from_model_meta(
    model_meta, deployment, availability
):
    assert adapter.deployment_type(model_meta) == deployment
    assert adapter.model_availability(model_meta) == availability


def test_deployment_axes_land_on_the_record(tmp_path):
    models = logs_by_model(convert(tmp_path))
    open_details = models[SMALL_MODEL].model_info.additional_details
    closed_details = models[
        'fixture-org/closed-model'
    ].model_info.additional_details
    assert open_details['deployment_type'] == 'self_deployed'
    assert open_details['model_availability'] == 'open_weights'
    assert closed_details['deployment_type'] == 'externally_managed'
    assert closed_details['model_availability'] == 'closed_weights'


def test_unstated_open_weights_is_published_as_unknown(tmp_path):
    """The key is emitted, not dropped, so the record says it was checked."""
    root = copy_run(tmp_path, SMALL_MODEL_DIR, 'fixture-org__unstated')
    meta_path = next(root.rglob('model_meta.json'))
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    del meta['open_weights']
    meta_path.write_text(json.dumps(meta), encoding='utf-8')

    details = logs_by_model(convert_root(root, tmp_path))[
        'fixture-org/unstated'
    ].model_info.additional_details
    assert details['model_availability'] == 'unknown'
    assert details['deployment_type'] == 'unknown'


def test_eval_library_records_the_mteb_version_that_wrote_the_files(tmp_path):
    log = logs_by_model(convert(tmp_path))[SMALL_MODEL]
    assert log.eval_library.name == 'mteb'
    assert log.eval_library.version != 'unknown'
    versions = log.source_metadata.additional_details['mteb_versions_in_run']
    assert log.eval_library.version in versions


def test_training_dataset_overlap_is_recorded(tmp_path):
    """The fixture model declares STS17 as a training dataset."""
    log = logs_by_model(convert(tmp_path))[SMALL_MODEL]
    by_task = results_by_task(log)
    sts = by_task['STS17'][0].metric_config.additional_details
    aila = by_task['AILAStatutes'][0].metric_config.additional_details
    assert sts['model_trained_on_this_dataset'] == 'true'
    assert aila['model_trained_on_this_dataset'] == 'false'


def test_source_data_names_the_dataset_repo_and_where_it_came_from(tmp_path):
    log = logs_by_model(convert(tmp_path))[SMALL_MODEL]
    source = results_by_task(log)['AILAStatutes'][0].source_data
    assert source.hf_repo == 'mteb/AILA_statutes'
    assert source.hf_split == 'test'
    assert source.additional_details['hf_repo_source'] == 'mteb_task_snapshot'


def test_each_result_carries_the_revision_its_own_file_states(tmp_path):
    log = logs_by_model(convert(tmp_path, max_subsets_per_task=0))[SMALL_MODEL]
    snapshot = adapter.load_task_metadata()['tasks']
    run = next(SMALL_MODEL_DIR.iterdir())
    differing = set()
    for task_name, results in results_by_task(log).items():
        stated = json.loads(
            (run / f'{task_name}.json').read_text(encoding='utf-8')
        )['dataset_revision']
        in_snapshot = snapshot[task_name]['dataset_revision']
        if stated != in_snapshot:
            differing.add(task_name)
        for result in results:
            details = result.source_data.additional_details
            assert details['dataset_revision_in_results_file'] == stated
            assert details['dataset_revision_in_task_snapshot'] == in_snapshot
            # Elsewhere this key means a revision of `hf_repo` that was read.
            assert 'dataset_revision' not in details
    # A real file that was not written against the snapshot's revision.
    assert 'AlloprofReranking' in differing


@pytest.mark.parametrize('stated', [None, '', 'None', 'absent'])
def test_unstated_dataset_revision_is_not_filled_from_the_snapshot(
    tmp_path, stated
):
    root = copy_run(tmp_path, SMALL_MODEL_DIR, 'fixture-org__unstated')
    path = next(root.rglob('AILAStatutes.json'))
    payload = json.loads(path.read_text(encoding='utf-8'))
    if stated == 'absent':
        del payload['dataset_revision']
    else:
        payload['dataset_revision'] = stated
    path.write_text(json.dumps(payload), encoding='utf-8')

    log = logs_by_model(convert_root(root, tmp_path))['fixture-org/unstated']
    details = results_by_task(log)['AILAStatutes'][
        0
    ].source_data.additional_details
    assert 'dataset_revision_in_results_file' not in details
    in_snapshot = adapter.load_task_metadata()['tasks']['AILAStatutes']
    assert (
        details['dataset_revision_in_task_snapshot']
        == in_snapshot['dataset_revision']
    )


# -- fan-out limit ---------------------------------------------------------


def test_high_fanout_task_is_excluded_by_default_with_its_count(tmp_path):
    result = convert(tmp_path)
    skips = [
        e for e in result.exclusions if 'SIB200ClusteringS2S' in e.source_ref
    ]
    assert len(skips) == 1
    assert '160' in skips[0].reason
    log = logs_by_model(result)[SMALL_MODEL]
    assert 'SIB200ClusteringS2S' not in results_by_task(log)


def test_fanout_limit_can_be_disabled(tmp_path):
    log = logs_by_model(convert(tmp_path, max_subsets_per_task=0))[SMALL_MODEL]
    assert len(results_by_task(log)['SIB200ClusteringS2S']) == 160


# -- accounting ------------------------------------------------------------


def test_run_without_model_meta_is_excluded(tmp_path):
    result = convert(tmp_path)
    assert any(
        'no-meta' in e.source_ref and 'model_meta.json' in e.reason
        for e in result.exclusions
    )


def test_run_with_no_in_scope_task_is_excluded(tmp_path):
    result = convert(tmp_path)
    assert any(
        'out-of-scope' in e.source_ref and 'scoped suites' in e.reason
        for e in result.exclusions
    )


def run_level(entries) -> set[str]:
    """Refs naming a whole run (``repo@revision``), not a task inside one."""
    return {
        e.source_ref for e in entries if '/' not in e.source_ref.split('@')[-1]
    }


def test_every_source_run_is_either_converted_or_accounted_for(tmp_path):
    result = convert(tmp_path)
    assert result.total_records == (
        len(result.records)
        + len(run_level(result.exclusions))
        + len(run_level(result.failures))
    )


# -- one bad run must not end the sweep -----------------------------------


def broken_root(tmp_path: Path, breakage: str) -> Path:
    """A results root with one healthy run and one run broken as named."""
    root = copy_run(tmp_path, SMALL_MODEL_DIR, 'fixture-org__healthy')
    run = root / 'fixture-org__broken' / ('b' * 40)
    shutil.copytree(next(SMALL_MODEL_DIR.iterdir()), run)
    if breakage == 'flat':
        flat = root / 'all-MiniLM-L6-v2' / ('a' * 40)
        flat.parent.mkdir()
        run.rename(flat)
        (root / 'fixture-org__broken').rmdir()
    elif breakage == 'model_meta_not_object':
        (run / 'model_meta.json').write_text('[1, 2]', encoding='utf-8')
    elif breakage == 'model_meta_unreadable':
        (run / 'model_meta.json').write_text('{not json', encoding='utf-8')
    elif breakage == 'task_not_object':
        (run / 'AILAStatutes.json').write_text('["x"]', encoding='utf-8')
    elif breakage == 'scores_not_mapping':
        (run / 'AILAStatutes.json').write_text(
            json.dumps({'mteb_version': '1.0', 'scores': ['x']}),
            encoding='utf-8',
        )
    return root


@pytest.mark.parametrize(
    ('breakage', 'ref', 'reason'),
    [
        ('flat', 'all-MiniLM-L6-v2@', 'no <org>__ namespace'),
        ('model_meta_not_object', 'fixture-org/broken@', 'not a JSON object'),
        (
            'model_meta_unreadable',
            'fixture-org/broken@',
            'unreadable model_meta.json',
        ),
    ],
)
def test_unconvertible_run_is_a_failure_and_the_sweep_continues(
    tmp_path, breakage, ref, reason
):
    result = convert_root(broken_root(tmp_path, breakage), tmp_path)

    assert [o.eval_log.model_info.name for o in result.records] == [
        'fixture-org/healthy'
    ]
    matching = [f for f in result.failures if f.source_ref.startswith(ref)]
    assert len(matching) == 1, result.failures
    assert reason in matching[0].reason


@pytest.mark.parametrize(
    ('breakage', 'reason'),
    [
        ('task_not_object', 'not a JSON object'),
        ('scores_not_mapping', "'scores' is not a mapping"),
    ],
)
def test_malformed_task_fails_that_task_and_keeps_the_rest_of_the_run(
    tmp_path, breakage, reason
):
    result = convert_root(broken_root(tmp_path, breakage), tmp_path)

    broken = logs_by_model(result)['fixture-org/broken']
    assert 'AILAStatutes' not in results_by_task(broken)
    assert 'STS17' in results_by_task(broken)
    [failure] = [f for f in result.failures if 'AILAStatutes' in f.source_ref]
    assert failure.source_ref == f'fixture-org/broken@{"b" * 40}/AILAStatutes'
    assert reason in failure.reason


def test_limit_caps_the_number_of_records(tmp_path):
    assert len(convert(tmp_path, limit=1).records) == 1


def test_models_filter_restricts_the_run(tmp_path):
    result = convert(tmp_path, models={SMALL_MODEL})
    assert [o.eval_log.model_info.name for o in result.records] == [SMALL_MODEL]


# -- helpers ---------------------------------------------------------------


@pytest.mark.parametrize(
    ('directory', 'expected'),
    [
        ('intfloat__multilingual-e5-small', 'intfloat/multilingual-e5-small'),
        ('all-MiniLM-L6-v2', 'all-MiniLM-L6-v2'),
    ],
)
def test_model_repo_from_dir(directory, expected):
    assert adapter.model_repo_from_dir(directory) == expected


def test_default_ref_is_a_branch_so_the_cron_follows_upstream():
    """A pinned default would freeze the scheduled run.

    The cron passes only ``--output-dir``, so it runs on this default. Pinning
    it to a sha makes every scheduled run re-convert one snapshot, and since
    ``--emit-source-version`` resolves the same ref, the freshness token would
    never change and the run would be skipped permanently after the first.
    """
    default = adapter.parse_args(['--output-dir', '.']).ref

    assert default == adapter.DEFAULT_REF
    assert not re.fullmatch(r'[0-9a-f]{7,40}', default), (
        f'--ref defaults to what looks like a pinned commit ({default!r}); '
        'the scheduled run would never pick up new data'
    )


def test_catalog_argv_does_not_override_the_ref():
    """Nothing in the scheduled argv re-pins the ref behind the default."""
    spec = next(s for s in catalog.ADAPTERS if s.key == 'mteb')

    assert '--ref' not in spec.argv('data')


def test_every_task_in_the_snapshot_has_a_publishable_metric():
    """A task whose main_score has no MetricSpec would fail every one of its rows.

    This is the check that catches a snapshot refresh introducing a metric the
    adapter has no bounds or id for.
    """
    metadata = adapter.load_task_metadata()
    unmapped = sorted(
        {
            task['main_score']
            for task in metadata['tasks'].values()
            if task['main_score'] not in adapter.METRICS
        }
    )
    assert unmapped == []


def test_legacy_spellings_name_metrics_the_adapter_can_publish():
    for declared, older in adapter.LEGACY_MAIN_SCORE_SPELLINGS.items():
        assert declared in adapter.METRICS, declared
        for name in older:
            assert name in adapter.METRICS, name


def test_every_metric_declares_bounds_containing_its_own_scale():
    for name, spec in adapter.METRICS.items():
        assert spec.min_score < spec.max_score, name
        assert spec.metric_id, name
        # A spec is either registry-backed or explicitly a proposal, never both
        # and never neither.
        assert bool(spec.registry_id) != bool(spec.proposed_id), name


def test_snapshot_tasks_carry_the_provenance_the_records_need():
    metadata = adapter.load_task_metadata()
    for name, task in metadata['tasks'].items():
        assert task['hf_repo'], name
        assert task['dataset_revision'], name
        assert task['main_score'], name


def test_suites_cover_every_task_in_the_snapshot():
    metadata = adapter.load_task_metadata()
    listed = {name for names in metadata['suites'].values() for name in names}
    assert listed == set(metadata['tasks'])


# -- developer from the registry -------------------------------------------


class RecordingRegistry:
    """Resolves the orgs it is given and records every slug it was asked about."""

    def __init__(self, canonical: dict[str, str]):
        self.canonical = canonical
        self.calls: list[str] = []

    def org(self, slug: str) -> Resolution:
        self.calls.append(slug)
        canonical_id = self.canonical.get(slug)
        return Resolution(
            raw_value=slug,
            entity_type='org',
            canonical_id=canonical_id,
            review_status='reviewed' if canonical_id else None,
            strategy='snapshot_exact' if canonical_id else 'no_canonical',
        )


def test_registry_canonical_org_becomes_the_developer(tmp_path):
    registry = RecordingRegistry({'fixture-org': 'fixture-lab'})
    result = adapter.convert(
        FIXTURES, tmp_path, source_commit=COMMIT, registry=registry
    )
    output = next(
        o for o in result.records if o.eval_log.model_info.name == SMALL_MODEL
    )
    info = output.eval_log.model_info
    assert info.developer == 'fixture-lab'
    assert info.additional_details['developer_registry_id'] == 'fixture-lab'
    # The datastore folder still follows the model id's own prefix.
    assert info.id == SMALL_MODEL
    assert output.developer == 'fixture-org'


def test_unresolved_org_keeps_the_namespace_as_developer(tmp_path):
    log = logs_by_model(convert(tmp_path))[SMALL_MODEL]
    assert log.model_info.developer == 'fixture-org'


def test_flat_model_name_is_not_passed_to_the_registry_as_an_org(tmp_path):
    registry = RecordingRegistry({})
    convert_root(broken_root(tmp_path, 'flat'), tmp_path, registry=registry)
    assert registry.calls == ['fixture-org']


# -- eval_library version --------------------------------------------------


def log_with_versions(*versions: str) -> EvaluationLog:
    revision = next(SMALL_MODEL_DIR.iterdir())
    task_files = []
    for name, version in zip(
        ['AILAStatutes', 'STS17', 'AlloprofReranking'], versions
    ):
        payload = json.loads(
            (revision / f'{name}.json').read_text(encoding='utf-8')
        )
        payload['mteb_version'] = version
        task_files.append((name, payload))
    metadata = adapter.load_task_metadata()
    log, _, _ = adapter.make_log(
        adapter.RunDirectory(SMALL_MODEL, revision.name, revision),
        {'open_weights': True, 'framework': ['PyTorch']},
        task_files,
        metadata,
        adapter.suites_index(metadata),
        '1',
        source_commit=COMMIT,
        developer='fixture-org',
    )
    return log


@pytest.mark.parametrize(
    ('versions', 'expected'),
    [
        (('1.9.0', '1.38.3', '1.38.3'), '1.38.3'),
        (('1.38.3', '1.9.0', '1.9.0'), '1.9.0'),
        # A tie goes to the newer version, compared numerically: as strings,
        # '1.9.0' sorts after '1.38.3'.
        (('1.9.0', '1.38.3'), '1.38.3'),
    ],
)
def test_eval_library_version_is_the_one_that_wrote_the_most_task_files(
    versions, expected
):
    assert log_with_versions(*versions).eval_library.version == expected


def test_versions_in_run_are_listed_in_numeric_order():
    log = log_with_versions('1.38.3', '1.9.0')
    listed = log.source_metadata.additional_details['mteb_versions_in_run']
    assert json.loads(listed) == ['1.9.0', '1.38.3']


# -- the merge gate --------------------------------------------------------


def test_published_records_pass_the_datastore_gate(tmp_path):
    """Semantic checks on, at a real ``data/<collection>/<dev>/<model>`` path.

    ``validate_file`` defaults ``run_semantic_checks=False``, so a green
    default-mode test can still hide gate errors.
    """
    result = adapter.convert(
        FIXTURES,
        tmp_path / 'data' / 'mteb',
        source_commit=COMMIT,
        registry=Registry(enabled=False),
    )
    paths = save_evaluation_logs(result.records)
    assert len(paths) == 2
    for path in paths:
        repo_path = path.relative_to(tmp_path).as_posix()
        assert len(Path(repo_path).parts) == 5, repo_path
        report = validate_file(
            path,
            repo_path=repo_path,
            available_files=frozenset(),
            run_semantic_checks=True,
        )
        assert report.valid, report.errors
        assert report.warnings == [], report.warnings


# -- small guards ----------------------------------------------------------


def test_scheduled_run_is_off_until_registry_ids_exist():
    spec = next(s for s in catalog.ADAPTERS if s.key == 'mteb')
    assert spec.runnable is False
    assert 'eval-card-registry' in spec.unrunnable_reason
    assert spec.cadence == 'weekly'


def test_default_output_dir_is_a_smoke_path_not_the_checkout():
    default = adapter.parse_args([]).output_dir
    assert default.parts[-2:] == ('data', 'mteb')
    assert 'mteb-smoke' in default.parts


def test_resolve_ref_sends_the_github_token_when_one_is_set(monkeypatch):
    seen: dict[str, str | None] = {}

    def fake_urlopen(request, timeout):
        seen['auth'] = request.get_header('Authorization')
        return io.BytesIO(b'{"sha": "abc123"}')

    monkeypatch.setattr(adapter.urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setenv('GITHUB_TOKEN', 'tok')
    assert adapter.resolve_ref('main') == 'abc123'
    assert seen['auth'] == 'Bearer tok'

    monkeypatch.delenv('GITHUB_TOKEN')
    adapter.resolve_ref('main')
    assert seen['auth'] is None


@pytest.mark.parametrize(
    'member',
    [
        '../escape.txt',
        # A sibling sharing the destination's name as a prefix: a string
        # prefix check passes it, a path containment check does not.
        '../dest-evil/escape.txt',
    ],
)
def test_safe_extract_rejects_a_member_outside_the_destination(
    tmp_path, member
):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode='w') as tar:
        info = tarfile.TarInfo(member)
        info.size = 1
        tar.addfile(info, io.BytesIO(b'x'))
    archive.seek(0)
    with tarfile.open(fileobj=archive) as tar:
        with pytest.raises(RuntimeError, match='escapes destination'):
            adapter._safe_extract(tar, tmp_path / 'dest')

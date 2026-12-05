"""Offline tests for the hf_native_eee mirror adapter.

The Hub is replaced by ``FixtureHub``, which serves two fixture repositories
from ``tests/fixtures/hf_native_eee/``: a Red Hat-style model repository with
0.2.2 aggregates named by benchmark, and a Drupal-style dataset already in the
datastore layout with an aggregate + samples pair. Registry resolutions come
from an in-test pinned map, so nothing touches the network.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from every_eval_ever.adapters.hf_native_eee import adapter
from every_eval_ever.helpers import SCHEMA_VERSION
from every_eval_ever.helpers.io import SourceRecordsError, require_uuid4

FIXTURES = Path(__file__).parent / 'fixtures' / 'hf_native_eee'
SHA = 'c' * 40
REDHAT = adapter.Source(
    repo_type='model',
    repo_id='RedHatAI/Kimi-K2.6-NVFP4',
    paths=('every_eval_ever/*.json',),
    collections=('redhat-ai',),
)
DRUPAL = adapter.Source(
    repo_type='dataset',
    repo_id='webchick/eval-results-poc',
    paths=('data/**',),
    collections=('drupal-automated-testing',),
    collection_from_path_under='data/',
)
DRUPAL_UUID = '251dbf34-3e6f-4d14-b5f0-b44ddfc688d6'
DRUPAL_DIR = 'data/drupal-automated-testing/anthropic/claude-haiku-4-5-20251001'
PINNED = {
    'model': {
        'anthropic/claude-haiku-4-5-20251001': {
            'canonical_id': 'anthropic/claude-haiku-4.5-20251001',
            'strategy': 'exact',
            'confidence': 1.0,
            'review_status': 'reviewed',
        },
        'RedHatAI/Kimi-K2.6-NVFP4': {
            'canonical_id': 'RedHatAI/Kimi-K2.6-NVFP4',
            'strategy': 'exact',
            'confidence': 1.0,
            'review_status': None,
        },
    },
    'org': {'RedHatAI': None},
    'benchmark': {
        'gpqa:diamond': {
            'canonical_id': 'gpqa-diamond',
            'strategy': 'fuzzy',
            'confidence': 0.7,
            'review_status': 'draft',
        },
    },
    'metric': {},
    'harness': {
        'lighteval': {
            'canonical_id': 'lighteval',
            'strategy': 'exact',
            'confidence': 1.0,
            'review_status': 'draft',
        },
    },
}


class FixtureHub:
    """Serves fixture directories as Hub repositories at one commit."""

    roots = {
        REDHAT.repo_id: FIXTURES / 'redhat',
        DRUPAL.repo_id: FIXTURES / 'drupal',
    }
    cards = {REDHAT.repo_id: {'base_model': 'moonshotai/Kimi-K2.6'}}

    def resolve(self, source: adapter.Source) -> adapter.RepoState:
        return adapter.RepoState(SHA, self.cards.get(source.repo_id, {}))

    def list_files(self, source: adapter.Source, sha: str) -> list[str]:
        root = self.roots[source.repo_id]
        return sorted(
            path.relative_to(root).as_posix()
            for path in root.rglob('*')
            if path.is_file()
        )

    def download(self, source: adapter.Source, path: str, sha: str) -> Path:
        assert sha == SHA
        return self.roots[source.repo_id] / path


def _resolver(pinned=PINNED) -> adapter.IdentityResolver:
    return adapter.IdentityResolver(pinned=pinned, registry=adapter.Registry())


@pytest.fixture
def mirrored(tmp_path):
    output_dir = tmp_path / 'data'
    result, staged = adapter.mirror(
        [REDHAT, DRUPAL], output_dir, FixtureHub(), _resolver()
    )
    return output_dir, result


def _fixture_json(*parts: str) -> dict:
    return json.loads(FIXTURES.joinpath(*parts).read_text(encoding='utf-8'))


def test_mirror_file_uuid_is_a_deterministic_uuid4():
    first = adapter.mirror_file_uuid(
        'model', REDHAT.repo_id, 'every_eval_ever/gpqa_diamond.json'
    )
    assert first == require_uuid4(first)
    assert first == adapter.mirror_file_uuid(
        'model', REDHAT.repo_id, 'every_eval_ever/gpqa_diamond.json'
    )
    assert first != adapter.mirror_file_uuid(
        'model',
        'RedHatAI/Kimi-K2.6-FP8-BLOCK',
        'every_eval_ever/gpqa_diamond.json',
    )
    assert (
        adapter.mirror_file_uuid('dataset', 'x/y', f'a/b/{DRUPAL_UUID}.json')
        == DRUPAL_UUID
    )


def test_plan_pairs_companions_and_reports_the_rest():
    files = FixtureHub().list_files(DRUPAL, SHA) + [
        'data/c/dev/model/0b1c5e4e-6f2d-4c39-9a51-7d0f3b8e2a62_samples.jsonl',
        'results.jsonl',
    ]
    results, orphans, others = adapter.plan_results(DRUPAL, files)
    assert results == [
        adapter.ResultFiles(
            aggregate=f'{DRUPAL_DIR}/{DRUPAL_UUID}.json',
            samples=f'{DRUPAL_DIR}/{DRUPAL_UUID}_samples.jsonl',
        )
    ]
    assert orphans == [files[-2]]
    assert others == ['data/README.md']  # results.jsonl is outside the glob


def test_glob_star_stays_in_one_directory():
    assert adapter.path_matches(
        'every_eval_ever/a.json', ['every_eval_ever/*.json']
    )
    assert not adapter.path_matches(
        'every_eval_ever/sub/a.json', ['every_eval_ever/*.json']
    )
    assert adapter.path_matches('data/x/y/z.json', ['data/**'])


def test_redhat_record_is_renamed_migrated_and_carries_provenance(mirrored):
    output_dir, result = mirrored
    file_uuid = adapter.mirror_file_uuid(
        'model', REDHAT.repo_id, 'every_eval_ever/gpqa_diamond.json'
    )
    path = (
        output_dir
        / 'redhat-ai'
        / 'RedHatAI'
        / 'Kimi-K2.6-NVFP4'
        / f'{file_uuid}.json'
    )
    assert path in result.records
    record = json.loads(path.read_text(encoding='utf-8'))
    original = _fixture_json('redhat', 'every_eval_ever', 'gpqa_diamond.json')

    assert record['schema_version'] == SCHEMA_VERSION
    assert original['schema_version'] == '0.2.2'
    # Publisher values survive; the migration only moves them.
    assert record['evaluation_id'] == original['evaluation_id']
    assert record['source_metadata']['evaluator_relationship'] == 'third_party'
    result_0, original_0 = (
        record['evaluation_results'][0],
        original['evaluation_results'][0],
    )
    assert (
        result_0['score_details']['score']
        == (original_0['score_details']['score'])
    )
    assert (
        result_0['score_details']['additional_details']
        == (original_0['score_details']['details'])
    )
    assert record['evaluation_timestamp'] == original['evaluation_timestamp']
    # A fuzzy registry match is not applied.
    assert result_0['evaluation_name'] == 'gpqa:diamond'
    assert (
        result_0['metric_config']['additional_details'][
            'benchmark_registry_strategy'
        ]
        == 'no_canonical'
    )

    details = record['model_info']['additional_details']
    assert details['deployment_type'] == 'unknown'
    assert details['model_availability'] == 'unknown'
    assert details['base_model'] == 'moonshotai/Kimi-K2.6'
    assert details['provider'] == 'hosted_vllm'
    assert record['model_info']['developer'] == 'RedHatAI'
    assert details['developer_registry_strategy'] == 'no_canonical'

    provenance = record['source_metadata']['additional_details']
    assert provenance == {
        'mirror_adapter': 'hf_native_eee',
        'mirror_hf_repo_type': 'model',
        'mirror_hf_repo_id': REDHAT.repo_id,
        'mirror_hf_revision': SHA,
        'mirror_hf_path': 'every_eval_ever/gpqa_diamond.json',
        'mirror_hf_url': f'https://huggingface.co/{REDHAT.repo_id}/blob/{SHA}/'
        'every_eval_ever/gpqa_diamond.json',
    }


def test_drupal_pair_keeps_its_uuid_and_follows_the_model_rename(mirrored):
    output_dir, result = mirrored
    folder = (
        output_dir
        / 'drupal-automated-testing'
        / 'anthropic'
        / 'claude-haiku-4.5-20251001'
    )
    aggregate_path = folder / f'{DRUPAL_UUID}.json'
    samples_path = folder / f'{DRUPAL_UUID}_samples.jsonl'
    assert aggregate_path in result.records
    record = json.loads(aggregate_path.read_text(encoding='utf-8'))
    model_info = record['model_info']
    assert model_info['id'] == 'anthropic/claude-haiku-4.5-20251001'
    assert model_info['name'] == 'anthropic/claude-haiku-4-5-20251001'
    assert model_info['additional_details']['publisher_model_id'] == (
        'anthropic/claude-haiku-4-5-20251001'
    )

    detail = record['detailed_evaluation_results']
    assert detail['file_path'] == (
        'data/drupal-automated-testing/anthropic/claude-haiku-4.5-20251001/'
        f'{DRUPAL_UUID}_samples.jsonl'
    )
    assert (
        detail['checksum']
        == hashlib.sha256(samples_path.read_bytes()).hexdigest()
    )
    rows = [json.loads(line) for line in samples_path.read_text().splitlines()]
    assert detail['total_rows'] == len(rows) == 2
    assert {row['model_id'] for row in rows} == {model_info['id']}
    assert {row['schema_version'] for row in rows} == {SCHEMA_VERSION}
    original_rows = [
        json.loads(line)
        for line in FIXTURES.joinpath(
            'drupal', DRUPAL_DIR, f'{DRUPAL_UUID}_samples.jsonl'
        )
        .read_text()
        .splitlines()
    ]
    assert [row['evaluation']['score'] for row in rows] == [
        row['evaluation']['score'] for row in original_rows
    ]
    assert (
        record['source_metadata']['additional_details'][
            'mirror_hf_samples_path'
        ]
        == f'{DRUPAL_DIR}/{DRUPAL_UUID}_samples.jsonl'
    )

    completed = subprocess.run(
        [
            sys.executable,
            '-m',
            'every_eval_ever',
            'validate',
            str(aggregate_path),
            str(samples_path),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_unmigratable_and_lossy_records_are_failures_not_drops(mirrored):
    output_dir, result = mirrored
    reasons = {
        failure.source_ref.rsplit(':', 1)[1]: failure.reason
        for failure in result.failures
    }
    assert set(reasons) == {
        'every_eval_ever/future_schema.json',
        'every_eval_ever/undeclared_ids.json',
    }
    assert 'migration failed' in reasons['every_eval_ever/future_schema.json']
    assert 'newer than' in reasons['every_eval_ever/future_schema.json']
    assert 'resolved_ids' in reasons['every_eval_ever/undeclared_ids.json']
    assert [exclusion.source_ref for exclusion in result.exclusions] == [
        f'{DRUPAL.key}@{SHA}:data/README.md'
    ]
    assert result.total_records == 4
    assert len(result.records) == 2
    assert len(list(output_dir.rglob('*.json'))) == 2
    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def test_run_writes_the_failure_report_and_exits_non_zero(tmp_path):
    sources_file = tmp_path / 'sources.json'
    sources_file.write_text(
        json.dumps(
            {
                'sources': [
                    {
                        'repo_type': 'model',
                        'repo_id': REDHAT.repo_id,
                        'paths': list(REDHAT.paths),
                        'collections': list(REDHAT.collections),
                    }
                ]
            }
        )
    )
    output_dir = tmp_path / 'stage' / 'data'
    args = adapter.parse_args(
        [
            '--output-dir',
            str(output_dir),
            '--sources-file',
            str(sources_file),
            '--no-registry-resolve',
        ]
    )
    with pytest.raises(SourceRecordsError):
        adapter.run(args, hub=FixtureHub())
    report = json.loads(
        (
            tmp_path
            / 'stage'
            / 'adapter_reports'
            / 'hf_native_eee_failures.json'
        ).read_text()
    )
    assert report['total_source_records'] == 3
    assert report['converted_records'] == 1
    assert report['failed_record_count'] == 2
    record = json.loads(next(output_dir.rglob('*.json')).read_text())
    assert (
        record['model_info']['additional_details']['model_registry_strategy']
        == 'registry_disabled'
    )


def test_identity_rename_keeps_publisher_spelling():
    record = _fixture_json('drupal', DRUPAL_DIR, f'{DRUPAL_UUID}.json')
    pinned = {
        **PINNED,
        'metric': {
            'pass_rate': {
                'canonical_id': 'success-rate',
                'strategy': 'normalized',
                'review_status': 'draft',
            }
        },
    }
    normalized, model_map, name_map = adapter.normalize_identity(
        record, _resolver(pinned)
    )
    assert model_map == {
        'anthropic/claude-haiku-4-5-20251001': (
            'anthropic/claude-haiku-4.5-20251001'
        )
    }
    assert name_map == {}
    metric_config = normalized['evaluation_results'][0]['metric_config']
    assert metric_config['metric_id'] == 'success-rate'
    assert metric_config['additional_details']['publisher_metric_id'] == (
        'pass_rate'
    )
    assert record['model_info']['id'] == 'anthropic/claude-haiku-4-5-20251001'


def test_shipped_sources_declare_a_static_collection_set():
    sources = adapter.load_sources()
    assert 'redhat-ai' in adapter.all_collections(sources)
    assert all(source.repo_type in adapter.REPO_TYPES for source in sources)
    assert {source.repo_id for source in sources if not source.enabled} == {
        'gkastanis/drupal-ai-best-practices-skill-evals'
    }


def test_source_version_names_every_commit():
    line = adapter.source_version([REDHAT, DRUPAL], FixtureHub())
    version = json.loads(line)
    assert version['sources'] == sorted(
        [f'{REDHAT.key}@{SHA}', f'{DRUPAL.key}@{SHA}']
    )
    assert '\n' not in line


def test_output_dir_is_required_for_a_mirror_run():
    with pytest.raises(SystemExit):
        adapter.parse_args([])
    assert adapter.parse_args(['--emit-source-version']).output_dir is None

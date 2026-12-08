"""Tests for datastore resolver, Operation B tools, reseed, hf_community_evals & epoch_ai."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import requests
from huggingface_hub.errors import GatedRepoError
from huggingface_hub.hf_api import RepoFile

from every_eval_ever import datastore
from every_eval_ever.adapters.epoch_ai import adapter as epoch_adapter
from every_eval_ever.adapters.epoch_ai import instance_level as epoch_il
from every_eval_ever.cron.provenance import CRON_PROVENANCE_KEYS
from every_eval_ever.tools import (
    hf_community_evals,
    move_legacy_companions,
    reseed_cron_ledger,
)
from every_eval_ever.tools.repair_normalization import core as repair_core

UUID_A = '5cd3f6ca-2fd0-4f88-8f19-9d53089641df'
UUID_B = '11111111-2222-4333-8444-555555555555'


def _sample_030_aggregate(
    *, with_companion: bool = False, with_cron_stamp: bool = False
) -> dict:
    source_meta: dict = {
        'source_type': 'evaluation_run',
        'source_organization_name': 'Epoch AI',
        'evaluator_relationship': 'third_party',
    }
    if with_cron_stamp:
        source_meta['additional_details'] = {
            'epoch_logs': 'https://logs.example/run.eval',
            'type_of_addition': 'cron',
            'cron_run_date': '2026-12-01',
            'cron_adapter': 'epoch_ai',
            'cron_run_url': 'https://github.com/evaleval/every_eval_ever/actions/runs/1',
        }
    else:
        source_meta['additional_details'] = {
            'epoch_logs': 'https://logs.example/run.eval',
        }
    payload: dict = {
        'schema_version': '0.3.0',
        'evaluation_id': 'epoch-ai/gpqa/model/run1',
        'retrieved_timestamp': '1740000000',
        'source_metadata': source_meta,
        'eval_library': {'name': 'inspect_ai', 'version': '0.3.0'},
        'model_info': {
            'name': 'Model A',
            'id': 'org/model-a',
            'developer': 'org',
            'additional_details': {
                'deployment_type': 'unknown',
                'model_availability': 'unknown',
            },
        },
        'evaluation_results': [
            {
                'evaluation_name': 'gpqa',
                'evaluation_result_id': 'gpqa',
                'source_data': {
                    'dataset_name': 'gpqa',
                    'source_type': 'hf_dataset',
                    'hf_repo': 'idavidrein/gpqa',
                },
                'metric_config': {
                    'metric_id': 'accuracy',
                    'lower_is_better': False,
                    'score_type': 'continuous',
                    'min_score': 0.0,
                    'max_score': 1.0,
                },
                'score_details': {
                    'score': 0.75,
                    'details': {'epoch_source_file': 'gpqa.csv'},
                },
            }
        ],
    }
    if with_companion:
        payload['detailed_evaluation_results'] = {
            'format': 'jsonl',
            'file_path': f'data/gpqa/org/model-a/{UUID_A}_samples.jsonl',
            'total_rows': 10,
        }
    return payload


# ── datastore.py ─────────────────────────────────────────────────────────────


def test_run_artifacts_from_index_row_resolves_repos():
    row = {
        'object_uuid': UUID_A,
        'run_uuid': UUID_B,
        'benchmark': 'gpqa',
        'object_path': f'flat/objects/5c/d3/{UUID_A}.json',
        'sha256': 'a' * 64,
        'legacy_path': f'data/gpqa/org/model/{UUID_A}.json',
        'eval_schema_version': '0.4.0',
        'instance_level_available': True,
        'instance_level_repo': 'evaleval/EEE_datastore_items',
        'instance_level_path': f'flat/objects/11/11/{UUID_B}_items.jsonl.zst',
        'instance_sha': 'b' * 64,
        'instance_level_size_bytes': 123,
        'instance_level_compression': 'zst',
        'instance_level_total_rows': 5,
        'traces_available': True,
        'traces_repo': 'evaleval/EEE_datastore_traces',
        'traces_path': f'flat/objects/11/11/{UUID_B}_traces.jsonl.zst',
        'traces_sha': 'c' * 64,
        'traces_size_bytes': 456,
        'traces_compression': 'zst',
        'traces_total_rows': 5,
    }
    art = datastore.RunArtifacts.from_index_row(row)
    assert art.run_uuid == UUID_B
    assert art.object_uuid == UUID_A
    assert art.items is not None
    assert art.items.repo_id == 'evaleval/EEE_datastore_items'
    assert art.traces is not None
    assert art.traces.repo_id == 'evaleval/EEE_datastore_traces'

    # Legacy row without instance_level_repo falls back to datastore_repo
    legacy = dict(row)
    legacy.pop('run_uuid')
    legacy.pop('instance_level_repo')
    legacy['traces_available'] = False
    art_legacy = datastore.RunArtifacts.from_index_row(
        legacy, datastore_repo='org/custom'
    )
    assert art_legacy.run_uuid == UUID_A
    assert art_legacy.items is not None
    assert art_legacy.items.repo_id == 'org/custom'
    assert art_legacy.traces is None


def test_datastore_gated_error_includes_gate_url(monkeypatch):
    def fake_download(*args, **kwargs):
        resp = requests.Response()
        resp.status_code = 403
        raise GatedRepoError('gated', response=resp)

    monkeypatch.setattr(datastore, 'hf_hub_download', fake_download)
    with pytest.raises(datastore.DatastoreAccessError) as exc:
        datastore._download_dataset_file(
            'evaleval/EEE_datastore_traces', 'flat/objects/11/11/x_traces.jsonl.zst'
        )
    assert 'https://huggingface.co/datasets/evaleval/EEE_datastore_traces' in str(
        exc.value
    )


# ── reseed_cron_ledger.py ────────────────────────────────────────────────────


def test_reseed_strips_cron_provenance_and_matches_unstamped():
    unstamped = _sample_030_aggregate(with_cron_stamp=False)
    stamped = _sample_030_aggregate(with_cron_stamp=True)
    assert set(CRON_PROVENANCE_KEYS) & set(
        stamped['source_metadata']['additional_details']
    )
    h_unstamped = reseed_cron_ledger.fingerprints_for_aggregate(
        unstamped, aggregate_only_in_cron=True
    )
    h_stamped = reseed_cron_ledger.fingerprints_for_aggregate(
        stamped, aggregate_only_in_cron=True
    )
    assert h_stamped == h_unstamped
    assert len(h_stamped) == 1


def test_reseed_aggregate_only_adapter_also_seeds_without_companion():
    with_comp = _sample_030_aggregate(with_companion=True)
    without_comp = _sample_030_aggregate(with_companion=False)
    hashes_with = reseed_cron_ledger.fingerprints_for_aggregate(
        with_comp, aggregate_only_in_cron=True
    )
    hashes_without = reseed_cron_ledger.fingerprints_for_aggregate(
        without_comp, aggregate_only_in_cron=True
    )
    assert hashes_without[0] in hashes_with
    assert len(hashes_with) == 2


# ── move_legacy_companions.py ────────────────────────────────────────────────


def test_secret_scan_boundaries_and_masking(tmp_path: Path):
    fake_secret = 'sk-proj-' + 'A1b2C3d4E5f6G7h8I9j0K1L2'
    sample = tmp_path / f'{UUID_A}_samples.jsonl'
    sample.write_text(
        '\n'.join(
            [
                json.dumps({'text': 'task-1234567890123456789012345 flask-0123456789abcdef012345'}),
                json.dumps({'text': 'example AKIAIOSFODNN7EXAMPLE is allowed'}),
                json.dumps({'text': f'leaked key: {fake_secret}'}),
            ]
        )
        + '\n',
        encoding='utf-8',
    )
    hits = move_legacy_companions.scan_file_for_secrets(
        sample, display_path='flat/objects/5c/d3/x_samples.jsonl'
    )
    assert len(hits) == 1
    assert hits[0].line_number == 3
    assert hits[0].rule == 'provider_sk_key'
    assert fake_secret not in repr(hits[0])

    # Allowlisting by short SHA-256 prefix suppresses the hit
    hits_allowed = move_legacy_companions.scan_file_for_secrets(
        sample,
        display_path='flat/objects/5c/d3/x_samples.jsonl',
        allowlist_hashes=frozenset({hits[0].match_sha256_prefix}),
    )
    assert hits_allowed == []


def test_plan_copy_batches_handles_oversized_single_file():
    rows = [
        move_legacy_companions.LegacyCompanionRow(
            object_uuid=UUID_A,
            legacy_path=f'data/b/d/m/{UUID_A}.json',
            instance_level_path=f'flat/objects/5c/d3/{UUID_A}_samples.jsonl',
            instance_sha='a' * 64,
            instance_level_size_bytes=3_000_000_000,
        ),
        move_legacy_companions.LegacyCompanionRow(
            object_uuid=UUID_B,
            legacy_path=f'data/b/d/m/{UUID_B}.json',
            instance_level_path=f'flat/objects/11/11/{UUID_B}_samples.jsonl',
            instance_sha='b' * 64,
            instance_level_size_bytes=100,
        ),
    ]
    batches = move_legacy_companions.plan_copy_batches(
        rows, max_files=300, max_bytes=2_000_000_000
    )
    assert len(batches) == 2
    assert len(batches[0]) == 1
    assert len(batches[1]) == 1


def test_verify_row_safe_to_delete_enforces_step3_and_lfs():
    sha = 'a' * 64
    row = move_legacy_companions.LegacyCompanionRow(
        object_uuid=UUID_A,
        legacy_path=f'data/b/d/m/{UUID_A}.json',
        instance_level_path=f'flat/objects/5c/d3/{UUID_A}_samples.jsonl',
        instance_sha=sha,
        instance_level_size_bytes=123,
        instance_level_repo='evaleval/EEE_datastore',
    )
    dst = RepoFile(
        path=row.instance_level_path,
        size=123,
        oid='1' * 40,
        lfs={'size': 123, 'oid': sha, 'pointerSize': 130},
    )
    src_non_lfs = RepoFile(path=row.instance_level_path, size=123, oid='2' * 40)

    # Refuses before Step 3 flips instance_level_repo
    with pytest.raises(RuntimeError, match='Step 3'):
        move_legacy_companions.verify_row_safe_to_delete(
            row,
            items_repo='evaleval/EEE_datastore_items',
            src_entry=src_non_lfs,
            dst_entry=dst,
        )

    # Passes once Step 3 flipped instance_level_repo, including non-LFS src
    flipped = move_legacy_companions.LegacyCompanionRow(
        **{**row.__dict__, 'instance_level_repo': 'evaleval/EEE_datastore_items'}
    )
    move_legacy_companions.verify_row_safe_to_delete(
        flipped,
        items_repo='evaleval/EEE_datastore_items',
        src_entry=src_non_lfs,
        dst_entry=dst,
    )
    # Passes when src already deleted on resume
    move_legacy_companions.verify_row_safe_to_delete(
        flipped,
        items_repo='evaleval/EEE_datastore_items',
        src_entry=None,
        dst_entry=dst,
    )
    # Refuses non-LFS dst
    dst_non_lfs = RepoFile(path=row.instance_level_path, size=123, oid='1' * 40)
    with pytest.raises(RuntimeError, match='not stored as LFS'):
        move_legacy_companions.verify_row_safe_to_delete(
            flipped,
            items_repo='evaleval/EEE_datastore_items',
            src_entry=src_non_lfs,
            dst_entry=dst_non_lfs,
        )


# ── hf_community_evals.py ────────────────────────────────────────────────────


def test_hf_community_evals_parses_legacy_030_with_companion():
    raw = _sample_030_aggregate(with_companion=True)
    blob = json.dumps(raw).encode('utf-8')
    row = {
        'size_bytes': len(blob),
        'sha256': hashlib.sha256(blob).hexdigest(),
    }
    log = hf_community_evals._parse_indexed_record_bytes(
        data=blob, row=row, line_ref='entries:1', source_ref='flat/objects/x.json'
    )
    assert log.evaluation_id == raw['evaluation_id']
    assert log.detailed_evaluation_results is None
    assert log.evaluation_results[0].score_details.additional_details == {
        'epoch_source_file': 'gpqa.csv'
    }


def test_hf_community_evals_rejects_unexpected_instance_level_repo_when_false():
    with pytest.raises(hf_community_evals.HFEvalsError, match='instance_level_repo'):
        hf_community_evals._validate_instance_level_reference(
            {
                'instance_level_available': False,
                'instance_level_repo': 'evaleval/EEE_datastore_items',
            },
            line_ref='entries:1',
        )


# ── epoch_ai published_companions ────────────────────────────────────────────


def test_epoch_published_companions_uses_by_collection_and_migrates_030(
    tmp_path: Path, monkeypatch
):
    raw_030 = _sample_030_aggregate(with_companion=True)
    agg_file = tmp_path / 'agg.json'
    agg_file.write_text(json.dumps(raw_030), encoding='utf-8')
    index_file = tmp_path / 'index.jsonl'
    index_file.write_text(
        json.dumps(
            {
                'object_uuid': UUID_A,
                'object_path': f'flat/objects/5c/d3/{UUID_A}.json',
                'instance_level_available': True,
            }
        )
        + '\n',
        encoding='utf-8',
    )

    class FakeApi:
        def file_exists(self, repo_id, filename, repo_type='dataset'):
            return filename == 'flat/indexes/by_collection/epoch-ai-benchmarking.jsonl'

        def list_repo_tree(self, *args, **kwargs):
            raise AssertionError('should not fall back to data/ tree listing')

    def fake_download(repo_id, filename, **kwargs):
        if filename.endswith('.jsonl'):
            return str(index_file)
        return str(agg_file)

    monkeypatch.setattr('huggingface_hub.HfApi', FakeApi)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', fake_download)

    published = epoch_il.published_companions('o/r', 'epoch-ai-benchmarking')
    assert raw_030['evaluation_id'] in published
    url, results = published[raw_030['evaluation_id']]
    assert url == 'https://logs.example/run.eval'
    assert results[0]['score_details']['additional_details'] == {
        'epoch_source_file': 'gpqa.csv'
    }


def test_epoch_skip_published_flag_accepts_bare_env_mode():
    args = epoch_adapter.parse_args(['--skip-published'])
    assert args.skip_published == 'env'
    args_explicit = epoch_adapter.parse_args(['--skip-published', 'org/fork'])
    assert args_explicit.skip_published == 'org/fork'


# ── repair_normalization guard ───────────────────────────────────────────────


def test_repair_normalization_guard_flags_flat_and_missing_sibling(tmp_path: Path):
    data_root = tmp_path / 'data'
    data_root.mkdir()
    agg_path = f'data/gpqa/org/m/{UUID_A}.json'

    rec_flat = _sample_030_aggregate(with_companion=True)
    rec_flat['schema_version'] = '0.4.0'
    rec_flat['detailed_evaluation_results']['file_path'] = (
        f'flat/objects/5c/d3/{UUID_A}_items.jsonl.zst'
    )
    with pytest.raises(repair_core.LeaveInPlace):
        repair_core._guard_supported_repair_record(rec_flat, agg_path, data_root)

    # Moved 0.3.0 record whose local sibling under data/ is gone
    rec_moved = _sample_030_aggregate(with_companion=True)
    with pytest.raises(repair_core.LeaveInPlace):
        repair_core._guard_supported_repair_record(rec_moved, agg_path, data_root)

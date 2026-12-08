"""Tests for v0.4.0 validator modes, 3-layer secret scanning, and cron guards."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from every_eval_ever import cli as eee_cli
from every_eval_ever import io as eee_io
from every_eval_ever.cron import runner
from every_eval_ever.helpers.io import flat_object_path
from every_eval_ever.validator import secret_scan, validate
from every_eval_ever.validator.validation_core import (
    CompanionMetadata,
    validate_file,
)
from scripts import local_validate
from tests.test_validation_scope import UUID, valid_aggregate, valid_sample

UUID2 = '660e8400-e29b-41d4-a716-446655440001'


def _valid_trace_row(run_uuid: str = UUID, sample_id: str = 's1') -> dict:
    agg = valid_aggregate()
    return {
        'schema_version': '0.4.0',
        'run_uuid': run_uuid,
        'evaluation_id': agg['evaluation_id'],
        'model_id': agg['model_info']['id'],
        'sample_id': sample_id,
        'trace': {
            'schema_version': 'ATIF-v1.8',
            'agent': {'name': 'demo-agent', 'version': '1.0'},
            'steps': [
                {'step_id': 1, 'source': 'user', 'message': 'hello'},
                {'step_id': 2, 'source': 'agent', 'message': 'world'},
            ],
        },
    }


def _write_v040_bundle(
    root: Path,
    *,
    run_uuid: str = UUID,
    item_rows: list[dict] | None = None,
    trace_rows: list[dict] | None = None,
    compression: str = 'zst',
) -> tuple[Path, Path | None, Path | None]:
    """Write a canonical v0.4.0 aggregate + optional flat/objects companions."""
    suffix = eee_io.compression_suffix(compression)
    agg = valid_aggregate()
    agg['run_uuid'] = run_uuid

    items_path: Path | None = None
    if item_rows is not None:
        items_rel = f'{flat_object_path(run_uuid, suffix=eee_io.ITEMS_SUFFIX)}{suffix}'
        items_path = root / items_rel
        items_path.parent.mkdir(parents=True, exist_ok=True)
        raw_items = ''.join(json.dumps(r) + '\n' for r in item_rows).encode(
            'utf-8'
        )
        stored_items = eee_io.compress_bytes(raw_items, compression)
        items_path.write_bytes(stored_items)
        agg['detailed_evaluation_results'] = {
            'format': 'jsonl',
            'file_path': items_rel,
            'item_score_type': 'binary',
            'hash_algorithm': 'sha256',
            'checksum': hashlib.sha256(stored_items).hexdigest(),
            'total_rows': len(item_rows),
        }

    traces_path: Path | None = None
    if trace_rows is not None:
        traces_rel = (
            f'{flat_object_path(run_uuid, suffix=eee_io.TRACES_SUFFIX)}{suffix}'
        )
        traces_path = root / traces_rel
        traces_path.parent.mkdir(parents=True, exist_ok=True)
        raw_traces = ''.join(json.dumps(r) + '\n' for r in trace_rows).encode(
            'utf-8'
        )
        stored_traces = eee_io.compress_bytes(raw_traces, compression)
        traces_path.write_bytes(stored_traces)
        agg['detailed_traces'] = {
            'format': 'jsonl',
            'file_path': traces_rel,
            'trace_format': 'ATIF',
            'hash_algorithm': 'sha256',
            'checksum': hashlib.sha256(stored_traces).hexdigest(),
            'total_rows': len(trace_rows),
        }

    agg_path = root / 'data' / 'bench' / 'dev' / 'model' / f'{run_uuid}.json'
    agg_path.parent.mkdir(parents=True, exist_ok=True)
    agg_path.write_text(json.dumps(agg, indent=2) + '\n', encoding='utf-8')
    return agg_path, items_path, traces_path


# ---------------------------------------------------------------------------
# Secret scanner rules, false-positive corpus, allowlist, redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('expected_rule', 'payload'),
    [
        (
            'openai_or_anthropic_key',
            'token=sk-' + 'AbCdEf1234567890GhIjKlMnOp',
        ),
        (
            'openai_or_anthropic_key',
            'sk-proj-' + 'ZxCvBn0987654321QwErTyUiOp',
        ),
        (
            'openai_or_anthropic_key',
            'sk-ant-' + 'PqRsTu5678901234AbCdEfGhIj',
        ),
        (
            'slack_token',
            'xoxb-' + '123456789012-1234567890123-AbCdEfGhIjKlMnOpQrStUvWx',
        ),
        (
            'aws_access_key',
            'aws_key=' + 'AKIA' + '7X9Q2M4P8L3K6N1R',
        ),
        (
            'aws_access_key',
            'temp=' + 'ASIA' + '8Y4W1N5R9P2M7K3Q',
        ),
        (
            'hf_token',
            'hf_' + 'AbCdEfGhIjKlMnOpQrStUvWxYz123456',
        ),
        (
            'github_token',
            'ghp_' + 'a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8',
        ),
        (
            'github_pat',
            'github_pat_' + '11ABCDEFG0123456789_xyzABC987654321',
        ),
        (
            'pem_private_key',
            '-----BEGIN ' + 'RSA PRIVATE KEY-----\nMIIE...',
        ),
        (
            'authorization_bearer',
            'Authorization: Bearer '
            + 'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc',
        ),
        (
            'authorization_bearer',
            'Authorization: Bearer '
            + '9f8e7d6c5b4a3Z2Y1X0W9V8U7T6S5R4Q3P2O',
        ),
    ],
)
def test_secret_scan_detects_high_precision_patterns(expected_rule, payload):
    hits = secret_scan.scan_string(payload)
    assert any(rule == expected_rule for rule, _ in hits), hits


@pytest.mark.parametrize(
    'benign',
    [
        'task-abcdefghijklmnopqrstuvwxyz123456',
        'flask-abcdefghijklmnopqrstuvwxyz123456',
        'disk-abcdefghijklmnopqrstuvwxyz123456',
        'AKIAIOSFODNN7EXAMPLE',
        'wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY',
        '<REDACTED>',
        '<API_KEY>',
        'sk-0000000000000000000000000000',
        'sk-your_api_key_placeholder_1234567890',
        'Authorization: Bearer shorttoken123',
        'Authorization: Bearer aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        'https://example.com/path/to/task-12345678901234567890',
    ],
)
def test_secret_scan_false_positive_corpus_passes_cleanly(benign):
    assert secret_scan.scan_string(benign) == []


def test_secret_scan_allowlist_suppresses_matching_hash_only():
    token = 'hf_' + 'AbCdEfGhIjKlMnOpQrStUvWxYz123456'
    other = 'hf_' + 'ZyXwVuTsRqPoNmLkJiHgFeDcBa654321'
    digest = hashlib.sha256(token.encode('utf-8')).hexdigest()[:12]

    assert secret_scan.scan_string(token, allowlist=frozenset({digest})) == []
    hits = secret_scan.scan_string(other, allowlist=frozenset({digest}))
    assert len(hits) == 1
    assert hits[0][0] == 'hf_token'


def test_secret_findings_are_masked_and_never_echo_raw_value(tmp_path, capsys):
    raw_secret = 'hf_' + 'AbCdEfGhIjKlMnOpQrStUvWxYz998877'
    sample = valid_sample()
    sample['run_uuid'] = UUID
    sample['output'] = {'raw': f'leaked {raw_secret} here'}
    trace = _valid_trace_row(UUID, sample_id=sample['sample_id'])
    trace['trace']['steps'][1]['message'] = f'agent saw {raw_secret}'
    agg_path, items_path, traces_path = _write_v040_bundle(
        tmp_path, item_rows=[sample], trace_rows=[trace]
    )
    assert items_path is not None and traces_path is not None

    # Also plant a secret inside aggregate notes
    agg_data = json.loads(agg_path.read_text(encoding='utf-8'))
    agg_data['source_metadata']['additional_details'] = {
        'note': f'agg {raw_secret}'
    }
    agg_path.write_text(json.dumps(agg_data, indent=2), encoding='utf-8')

    # Validate via CLI JSON, rich, GitHub, and local_validate: none may leak raw_secret
    buf = io.StringIO()
    exit_code = validate.main(
        ['--repo-root', str(tmp_path), '--mode', 'staging', '--format', 'json']
    )
    assert exit_code == 1

    reports = []
    for path in (agg_path, items_path, traces_path):
        rel = path.relative_to(tmp_path).as_posix()
        rep = validate_file(
            path,
            repo_path=rel,
            mode='companion' if path != agg_path else 'staging',
            run_semantic_checks=True,
        )
        assert not rep.valid
        secret_errors = [
            err for err in rep.errors if err.get('type') == 'secret_detected'
        ]
        assert secret_errors, (path, rep.errors)
        for err in secret_errors:
            assert 'input' not in err
            assert raw_secret not in json.dumps(err)
        reports.append(rep)

    json_out = validate.render_report_json(reports)
    assert raw_secret not in json_out

    console = Console(file=buf, force_terminal=False, width=120)
    for rep in reports:
        validate.render_report_rich(rep, console)
    assert raw_secret not in validate.render_report_github(reports)
    assert raw_secret not in buf.getvalue()

    # scripts/local_validate.py must also redact secret_detected errors
    capsys.readouterr()
    local_code = local_validate.main(
        [str(agg_path), str(items_path), str(traces_path)]
    )
    local_out = capsys.readouterr()
    assert local_code == 1
    assert raw_secret not in local_out.out
    assert raw_secret not in local_out.err


def test_secret_scan_is_not_truncated_past_max_errors(tmp_path):
    raw_secret = 'sk-proj-' + 'ZxCvBn0987654321QwErTyUiOp99'
    bad_rows = [{'schema_version': '0.4.0', 'run_uuid': UUID} for _ in range(5)]
    secret_row = valid_sample()
    secret_row['run_uuid'] = UUID
    secret_row['output'] = {'raw': raw_secret}
    bad_rows.append(secret_row)

    items_rel = f'{flat_object_path(UUID, suffix=eee_io.ITEMS_SUFFIX)}.zst'
    items_path = tmp_path / items_rel
    items_path.parent.mkdir(parents=True, exist_ok=True)
    items_path.write_bytes(
        eee_io.compress_bytes(
            ''.join(json.dumps(r) + '\n' for r in bad_rows).encode('utf-8'),
            'zst',
        )
    )

    report = validate_file(
        items_path,
        repo_path=items_rel,
        mode='companion',
        max_errors=2,
        run_semantic_checks=True,
    )
    assert not report.valid
    assert any(
        err.get('type') == 'secret_detected' and 'line 6' in str(err['loc'])
        for err in report.errors
    ), report.errors
    assert raw_secret not in json.dumps(report.errors)


# ---------------------------------------------------------------------------
# Validator modes, --repo-root discovery, checksum & version pairing
# ---------------------------------------------------------------------------


def test_repo_root_auto_discovers_data_and_flat_objects(tmp_path, capsys):
    sample = valid_sample()
    sample['run_uuid'] = UUID
    trace = _valid_trace_row(UUID, sample_id=sample['sample_id'])
    _write_v040_bundle(tmp_path, item_rows=[sample], trace_rows=[trace])

    code = validate.main(
        ['--repo-root', str(tmp_path), '--mode', 'staging', '--format', 'json']
    )
    out = capsys.readouterr().out
    assert code == 0, out
    payload = json.loads(out)
    assert len(payload) == 3
    assert all(entry['valid'] for entry in payload)

    # Also verify `every_eval_ever.cli` forwards --repo-root and --mode
    cli_code = eee_cli.main(
        [
            'validate',
            '--repo-root',
            str(tmp_path),
            '--mode',
            'staging',
            '--format',
            'json',
        ]
    )
    assert cli_code == 0


def test_companion_mode_validates_standalone_and_enforces_run_uuid(tmp_path):
    sample = valid_sample()
    sample['run_uuid'] = UUID
    items_rel = f'{flat_object_path(UUID, suffix=eee_io.ITEMS_SUFFIX)}.zst'
    items_path = tmp_path / items_rel
    items_path.parent.mkdir(parents=True, exist_ok=True)
    items_path.write_bytes(
        eee_io.compress_bytes(
            (json.dumps(sample) + '\n').encode('utf-8'), 'zst'
        )
    )

    ok_report = validate_file(
        items_path,
        repo_path=items_rel,
        mode='companion',
        run_semantic_checks=True,
    )
    assert ok_report.valid, ok_report.errors

    # Row with mismatched run_uuid fails in companion mode
    bad_sample = dict(sample)
    bad_sample['run_uuid'] = UUID2
    items_path.write_bytes(
        eee_io.compress_bytes(
            (json.dumps(bad_sample) + '\n').encode('utf-8'), 'zst'
        )
    )
    bad_report = validate_file(
        items_path,
        repo_path=items_rel,
        mode='companion',
        run_semantic_checks=True,
    )
    assert not bad_report.valid
    assert any('run_uuid' in str(err['msg']) for err in bad_report.errors)


def test_aggregate_only_mode_checks_remote_hub_metadata(tmp_path, monkeypatch):
    sample = valid_sample()
    sample['run_uuid'] = UUID
    agg_path, items_path, _ = _write_v040_bundle(tmp_path, item_rows=[sample])
    assert items_path is not None
    items_rel = items_path.relative_to(tmp_path).as_posix()
    actual_sha = hashlib.sha256(items_path.read_bytes()).hexdigest()
    items_size = items_path.stat().st_size
    # Remove local companion so validation relies solely on remote metadata
    items_path.unlink()

    agg_rel = agg_path.relative_to(tmp_path).as_posix()

    # 1. Valid remote metadata passes
    ok = validate_file(
        agg_path,
        repo_path=agg_rel,
        mode='aggregate-only',
        companion_metadata=lambda kind, path: CompanionMetadata(
            exists=(kind == 'items' and path == items_rel),
            size=items_size,
            lfs_sha256=actual_sha,
        ),
        run_semantic_checks=True,
    )
    assert ok.valid, ok.errors

    # 2. Missing remote companion fails
    missing = validate_file(
        agg_path,
        repo_path=agg_rel,
        mode='aggregate-only',
        companion_metadata=lambda kind, path: CompanionMetadata(exists=False),
        run_semantic_checks=True,
    )
    assert not missing.valid
    assert any('not found' in str(err['msg']) for err in missing.errors)

    # 3. Remote SHA-256 mismatch fails
    mismatch = validate_file(
        agg_path,
        repo_path=agg_rel,
        mode='aggregate-only',
        companion_metadata=lambda kind, path: CompanionMetadata(
            exists=True,
            size=items_size,
            lfs_sha256='f' * 64,
        ),
        run_semantic_checks=True,
    )
    assert not mismatch.valid
    assert any(
        'checksum' in f'{err["loc"]} {err["msg"]}'.lower()
        for err in mismatch.errors
    ), mismatch.errors

    # 4. CLI --mode aggregate-only calls HfApi.get_paths_info
    calls: list[tuple[str, list[str], str]] = []

    class FakeHfApi:
        def get_paths_info(self, *, repo_id, paths, repo_type):
            calls.append((repo_id, list(paths), repo_type))
            return [
                SimpleNamespace(
                    size=items_size, lfs=SimpleNamespace(sha256=actual_sha)
                )
            ]

    monkeypatch.setattr('huggingface_hub.HfApi', FakeHfApi)
    code = validate.main(
        [
            '--repo-root',
            str(tmp_path),
            '--mode',
            'aggregate-only',
            '--items-repo-id',
            'org/items-test',
            '--traces-repo-id',
            'org/traces-test',
            '--format',
            'json',
            str(agg_path),
        ]
    )
    assert code == 0
    assert calls == [('org/items-test', [items_rel], 'dataset')]


def test_staging_mode_rejects_stored_bytes_checksum_mismatch(tmp_path):
    sample = valid_sample()
    sample['run_uuid'] = UUID
    agg_path, items_path, _ = _write_v040_bundle(tmp_path, item_rows=[sample])
    assert items_path is not None

    # Corrupt declared checksum in aggregate
    agg_data = json.loads(agg_path.read_text(encoding='utf-8'))
    agg_data['detailed_evaluation_results']['checksum'] = '0' * 64
    agg_path.write_text(json.dumps(agg_data, indent=2), encoding='utf-8')

    code = validate.main(
        ['--repo-root', str(tmp_path), '--mode', 'staging', '--format', 'json']
    )
    assert code == 1


def test_mixed_version_pairing_is_rejected(tmp_path):
    # 0.4.0 aggregate pointing to a 0.3.0 row inside flat/objects/
    sample_030 = valid_sample()
    sample_030['schema_version'] = '0.3.0'
    sample_030.pop('run_uuid', None)
    sample_030['evaluation']['is_correct'] = True
    for item in sample_030.get('answer_attribution') or []:
        item['turn_idx'] = 0

    _write_v040_bundle(tmp_path, item_rows=[sample_030])
    code = validate.main(
        ['--repo-root', str(tmp_path), '--mode', 'staging', '--format', 'json']
    )
    assert code == 1


# ---------------------------------------------------------------------------
# Cron security & staging invariants
# ---------------------------------------------------------------------------


def test_env_secret_scan_catches_secret_across_chunk_boundary_in_zst(tmp_path):
    secret = 'SUPER_SECRET_CRON_TOKEN_9876543210'
    # Place secret straddling the 65536-byte streaming chunk boundary
    padding = 'a' * (65536 - 10)
    sample = valid_sample()
    sample['run_uuid'] = UUID
    sample['output'] = {'raw': padding + secret + 'tail'}
    agg_path, items_path, _ = _write_v040_bundle(tmp_path, item_rows=[sample])
    assert items_path is not None

    records = runner.discover_records(tmp_path, spec=None)
    assert len(records) == 1

    env = {'HF_TOKEN': secret}
    hits = runner.scan_staged_files_for_env_secrets(records, env)
    assert len(hits) == 1
    assert 'HF_TOKEN' in hits[0]
    assert secret not in hits[0]

    # Exact-match text scan on adapter stdout/stderr
    text_hits = runner.scan_text_for_env_secrets(
        f'failed auth with {secret}', env
    )
    assert text_hits == ['HF_TOKEN']


def test_validate_staging_blocks_secret_in_staged_traces_without_leaking(
    tmp_path,
):
    raw_secret = 'ghp_' + 'a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8'
    sample = valid_sample()
    sample['run_uuid'] = UUID
    trace = _valid_trace_row(UUID, sample_id=sample['sample_id'])
    trace['trace']['steps'][1]['message'] = f'token={raw_secret}'
    _write_v040_bundle(tmp_path, item_rows=[sample], trace_rows=[trace])

    summary = runner.validate_staging(tmp_path)
    assert not summary.publishable
    assert summary.invalid >= 1
    joined = '\n'.join(summary.problems) + '\n' + summary.stderr
    assert 'secret_detected' in joined or 'potential secret detected' in joined
    assert raw_secret not in joined


def test_discover_records_ignores_repo_meta_and_catches_orphan_flat_without_data(
    tmp_path,
):
    # Create repo metadata entries that thin submit (spec=None) must ignore
    (tmp_path / '.git').mkdir()
    (tmp_path / 'README.md').write_text('# repo\n', encoding='utf-8')
    (tmp_path / '.huggingface').mkdir()

    # Empty staging tree with only ignored metadata -> 0 records, no error
    assert runner.discover_records(tmp_path, spec=None) == []

    # Plant an orphan companion under flat/objects/ with NO data/ directory
    orphan_rel = f'{flat_object_path(UUID, suffix=eee_io.ITEMS_SUFFIX)}.zst'
    orphan_path = tmp_path / orphan_rel
    orphan_path.parent.mkdir(parents=True, exist_ok=True)
    orphan_path.write_bytes(eee_io.compress_bytes(b'{}\n', 'zst'))

    with pytest.raises(runner.StagingError, match='no matching aggregate'):
        runner.discover_records(tmp_path, spec=None)

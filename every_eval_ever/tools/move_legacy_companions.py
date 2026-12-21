"""Operation B tool: move legacy ``_samples.jsonl`` companions byte-for-byte.

Moves the existing legacy ``_samples.jsonl`` files from ``evaleval/EEE_datastore``
to the exact same ``flat/objects/<u[:2]>/<u[2:4]>/<uuid>_samples.jsonl`` paths in
``evaleval/EEE_datastore_items`` without rewriting their ``0.3.0`` aggregates:

- ``--scan-only``: streams each live ``row.instance_level_path`` from
  ``EEE_datastore`` into a temporary per-batch cache and runs a secret-pattern
  dry-run scan (masked output only: file, line, rule name, short SHA-256).
- ``--copy``: streams each ``row.instance_level_path`` into per-batch
  ``cache_dir=batch_tmp`` and commits unchanged bytes to ``EEE_datastore_items``
  in count- and byte-bounded batches (``<= DEFAULT_BATCH_SIZE`` files and
  ``<= 2 GB`` temp bytes per commit; single files >2 GB still flush in a 1-file
  commit), skipping paths already present and verified in ``EEE_datastore_items``.
- ``--delete``: verifies EVERY precondition before removing the old copies from
  ``EEE_datastore`` HEAD in bounded 300-op batches (keeping each record's
  ``(data/.../_samples.jsonl, flat/objects/.../_samples.jsonl)`` pair together):
  1. live ``EEE_datastore`` ``entries.jsonl`` already sets
     ``row.instance_level_repo == items_repo_id`` for every target row;
  2. ``dst`` exists in ``EEE_datastore_items`` with ``dst.lfs is not None``;
  3. ``(dst.size, dst.lfs.sha256)`` matches ``(src.size, src.lfs.sha256)`` when
     ``src`` (``row.instance_level_path``) is LFS, or ``src.size == row.instance_level_size_bytes``
     and ``(dst.size, dst.lfs.sha256) == (row.instance_level_size_bytes, row.instance_sha)``
     when ``src`` is a non-LFS blob;
  4. skips already-deleted ``src`` paths cleanly on resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
    hf_hub_download,
)
from huggingface_hub.hf_api import RepoFile

from every_eval_ever import io as eee_io
from every_eval_ever.cron import store
from every_eval_ever.cron.submit import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATASTORE_REPO,
)
from every_eval_ever.datastore import DEFAULT_ITEMS_REPO, LATEST_MANIFEST_PATH

DEFAULT_MAX_BATCH_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
TOKEN_ENVS = ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')

# High-precision secret-pattern dry-run rules with left token boundaries.
_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ('aws_access_key', re.compile(r'(?<![A-Za-z0-9_])(?:AKIA|ASIA)[0-9A-Z]{16}')),
    (
        'provider_sk_key',
        re.compile(r'(?<![A-Za-z0-9_-])sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}'),
    ),
    ('hf_token', re.compile(r'(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}')),
    (
        'github_token',
        re.compile(
            r'(?<![A-Za-z0-9_])(?:gh[po]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})'
        ),
    ),
    ('slack_token', re.compile(r'(?<![A-Za-z0-9_-])xox[baprs]-[A-Za-z0-9-]{10,}')),
    (
        'pem_private_key',
        re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----'),
    ),
    (
        'bearer_token',
        re.compile(
            r'Authorization:\s*Bearer\s+(?:eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|[A-Za-z0-9._~+/=-]{32,})'
        ),
    ),
)
_EXCLUDED_EXAMPLES = frozenset({'AKIAIOSFODNN7EXAMPLE'})


@dataclass(frozen=True)
class LegacyCompanionRow:
    """One ``entries.jsonl`` row whose legacy companion is being moved."""

    object_uuid: str
    legacy_path: str
    instance_level_path: str
    instance_sha: str
    instance_level_size_bytes: int
    instance_level_repo: str | None = None

    @property
    def legacy_data_samples_path(self) -> str:
        parent = PurePosixPath(self.legacy_path).parent
        stem = PurePosixPath(self.legacy_path).stem
        return str(parent / f'{stem}_samples.jsonl')


@dataclass(frozen=True)
class SecretHit:
    """Masked secret finding (never holds raw matched text)."""

    path: str
    line_number: int
    rule: str
    match_sha256_prefix: str


def scan_file_for_secrets(
    local_path: Path,
    *,
    display_path: str,
    allowlist_hashes: frozenset[str] = frozenset(),
) -> list[SecretHit]:
    """Stream-scan one JSONL file and return masked secret hits."""
    hits: list[SecretHit] = []
    for line_number, line in enumerate(eee_io.iter_eee_text_lines(local_path), 1):
        for rule_name, pattern in _SECRET_RULES:
            for match in pattern.finditer(line):
                token_text = match.group(0)
                if token_text in _EXCLUDED_EXAMPLES:
                    continue
                digest = hashlib.sha256(token_text.encode('utf-8')).hexdigest()
                if digest in allowlist_hashes or digest[:12] in allowlist_hashes:
                    continue
                hits.append(
                    SecretHit(
                        path=display_path,
                        line_number=line_number,
                        rule=rule_name,
                        match_sha256_prefix=digest[:12],
                    )
                )
    return hits


def read_legacy_companion_rows(
    datastore_repo: str,
    *,
    token: str | None = None,
    cache_dir: str | Path | None = None,
) -> list[LegacyCompanionRow]:
    """Read live ``entries.jsonl`` from ``datastore_repo`` and return companion rows."""
    manifest_local = Path(
        hf_hub_download(
            repo_id=datastore_repo,
            filename=LATEST_MANIFEST_PATH,
            repo_type='dataset',
            token=token,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
    )
    manifest = json.loads(manifest_local.read_text(encoding='utf-8'))
    entries_local = Path(
        hf_hub_download(
            repo_id=datastore_repo,
            filename=str(manifest['entries_path']),
            repo_type='dataset',
            token=token,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
    )
    rows: list[LegacyCompanionRow] = []
    with entries_local.open('r', encoding='utf-8') as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get('instance_level_available'):
                continue
            rows.append(
                LegacyCompanionRow(
                    object_uuid=str(row['object_uuid']),
                    legacy_path=str(row['legacy_path']),
                    instance_level_path=str(row['instance_level_path']),
                    instance_sha=str(row['instance_sha']),
                    instance_level_size_bytes=int(
                        row['instance_level_size_bytes']
                    ),
                    instance_level_repo=row.get('instance_level_repo'),
                )
            )
    return rows


def _tree_by_path(
    api: HfApi, repo_id: str, *, path_in_repo: str | None = None
) -> dict[str, RepoFile]:
    kwargs: dict[str, Any] = {'recursive': True, 'repo_type': 'dataset'}
    if path_in_repo is not None:
        kwargs['path_in_repo'] = path_in_repo
    return {
        entry.path: entry
        for entry in api.list_repo_tree(repo_id, **kwargs)
        if isinstance(entry, RepoFile)
    }


def plan_copy_batches(
    rows: Sequence[LegacyCompanionRow],
    *,
    max_files: int = DEFAULT_BATCH_SIZE,
    max_bytes: int = DEFAULT_MAX_BATCH_BYTES,
) -> list[list[LegacyCompanionRow]]:
    """Group companion rows into count- and byte-bounded batches.

    Follows ``flat_rebuild.batch_units`` semantics: if a single file exceeds
    ``max_bytes``, it still flushes cleanly as a 1-file batch.
    """
    batches: list[list[LegacyCompanionRow]] = []
    current: list[LegacyCompanionRow] = []
    current_bytes = 0
    for row in rows:
        size = row.instance_level_size_bytes
        if current and (
            len(current) >= max_files or current_bytes + size > max_bytes
        ):
            batches.append(current)
            current = []
            current_bytes = 0
        current.append(row)
        current_bytes += size
    if current:
        batches.append(current)
    return batches


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _commit_with_retry(
    api: HfApi,
    *,
    repo_id: str,
    operations: Sequence[CommitOperationAdd | CommitOperationDelete],
    commit_message: str,
) -> None:
    for attempt in range(store.COMMIT_ATTEMPTS):
        try:
            api.create_commit(
                repo_id=repo_id,
                repo_type='dataset',
                operations=list(operations),
                commit_message=commit_message,
            )
            return
        except Exception as exc:
            if (
                not store.is_commit_conflict(exc)
                or attempt + 1 >= store.COMMIT_ATTEMPTS
            ):
                raise
            store.wait_before_retry(attempt)


def run_scan_only(
    rows: Sequence[LegacyCompanionRow],
    *,
    datastore_repo: str,
    token: str | None = None,
    allowlist_hashes: frozenset[str] = frozenset(),
    max_bytes: int = DEFAULT_MAX_BATCH_BYTES,
) -> list[SecretHit]:
    """Dry-run secret scan across all legacy companion rows."""
    all_hits: list[SecretHit] = []
    for batch in plan_copy_batches(rows, max_bytes=max_bytes):
        with tempfile.TemporaryDirectory(prefix='eee-legacy-scan-') as batch_tmp:
            for row in batch:
                local = Path(
                    hf_hub_download(
                        repo_id=datastore_repo,
                        filename=row.instance_level_path,
                        repo_type='dataset',
                        token=token,
                        cache_dir=batch_tmp,
                    )
                )
                all_hits.extend(
                    scan_file_for_secrets(
                        local,
                        display_path=row.instance_level_path,
                        allowlist_hashes=allowlist_hashes,
                    )
                )
    return all_hits


def run_copy(
    api: HfApi,
    rows: Sequence[LegacyCompanionRow],
    *,
    datastore_repo: str,
    items_repo: str,
    token: str | None = None,
    max_files: int = DEFAULT_BATCH_SIZE,
    max_bytes: int = DEFAULT_MAX_BATCH_BYTES,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Copy missing legacy companions byte-for-byte from ``row.instance_level_path``.

    Returns ``(already_present_count, copied_count)``.
    """
    dst_tree = _tree_by_path(api, items_repo, path_in_repo='flat/objects')
    pending: list[LegacyCompanionRow] = []
    already_present = 0
    for row in rows:
        existing = dst_tree.get(row.instance_level_path)
        if existing is not None:
            if existing.lfs is None:
                raise RuntimeError(
                    f'{items_repo}/{row.instance_level_path} exists as non-LFS '
                    'blob; check .gitattributes before continuing'
                )
            if (
                existing.size != row.instance_level_size_bytes
                or existing.lfs.sha256 != row.instance_sha
            ):
                raise RuntimeError(
                    f'{items_repo}/{row.instance_level_path} exists with '
                    f'mismatched (size, sha256): got ({existing.size}, '
                    f'{existing.lfs.sha256}), expected '
                    f'({row.instance_level_size_bytes}, {row.instance_sha})'
                )
            already_present += 1
            continue
        pending.append(row)

    if dry_run or not pending:
        return already_present, 0

    batches = plan_copy_batches(
        pending, max_files=max_files, max_bytes=max_bytes
    )
    copied = 0
    for idx, batch in enumerate(batches, 1):
        with tempfile.TemporaryDirectory(prefix='eee-legacy-copy-') as batch_tmp:
            ops: list[CommitOperationAdd] = []
            for row in batch:
                local = Path(
                    hf_hub_download(
                        repo_id=datastore_repo,
                        filename=row.instance_level_path,
                        repo_type='dataset',
                        token=token,
                        cache_dir=batch_tmp,
                    )
                )
                actual_bytes = local.stat().st_size
                actual_sha = _sha256_file(local)
                if (
                    actual_bytes != row.instance_level_size_bytes
                    or actual_sha != row.instance_sha
                ):
                    raise RuntimeError(
                        f'{datastore_repo}/{row.instance_level_path} hash/size '
                        f'mismatch vs entries.jsonl: got ({actual_bytes}, '
                        f'{actual_sha}), expected '
                        f'({row.instance_level_size_bytes}, {row.instance_sha})'
                    )
                ops.append(
                    CommitOperationAdd(
                        path_in_repo=row.instance_level_path,
                        path_or_fileobj=str(local),
                    )
                )
            _commit_with_retry(
                api,
                repo_id=items_repo,
                operations=ops,
                commit_message=(
                    f'op-b: copy legacy companions batch {idx}/{len(batches)} '
                    f'({len(ops)} files)'
                ),
            )
            copied += len(ops)
    return already_present, copied


def verify_row_safe_to_delete(
    row: LegacyCompanionRow,
    *,
    items_repo: str,
    src_entry: RepoFile | None,
    dst_entry: RepoFile | None,
) -> None:
    """Verify every Step 5 precondition before deleting a legacy companion."""
    if row.instance_level_repo != items_repo:
        raise RuntimeError(
            f'refusing to delete {row.instance_level_path}: live entries.jsonl '
            f'still has instance_level_repo={row.instance_level_repo!r}, '
            f'expected {items_repo!r} (run Operation B Step 3 first)'
        )
    if dst_entry is None:
        raise RuntimeError(
            f'refusing to delete {row.instance_level_path}: missing from {items_repo}'
        )
    if dst_entry.lfs is None:
        raise RuntimeError(
            f'refusing to delete {row.instance_level_path}: target in '
            f'{items_repo} is not stored as LFS'
        )
    if src_entry is None:
        return  # already deleted on an earlier resumable run
    if src_entry.lfs is not None:
        if (src_entry.size, src_entry.lfs.sha256) != (
            dst_entry.size,
            dst_entry.lfs.sha256,
        ):
            raise RuntimeError(
                f'refusing to delete {row.instance_level_path}: LFS mismatch '
                f'src=({src_entry.size}, {src_entry.lfs.sha256}) vs '
                f'dst=({dst_entry.size}, {dst_entry.lfs.sha256})'
            )
    else:
        if src_entry.size != row.instance_level_size_bytes or (
            dst_entry.size,
            dst_entry.lfs.sha256,
        ) != (row.instance_level_size_bytes, row.instance_sha):
            raise RuntimeError(
                f'refusing to delete {row.instance_level_path}: non-LFS source '
                f'size={src_entry.size} / dst=({dst_entry.size}, '
                f'{dst_entry.lfs.sha256}) does not match entries.jsonl '
                f'({row.instance_level_size_bytes}, {row.instance_sha})'
            )


def run_delete(
    api: HfApi,
    rows: Sequence[LegacyCompanionRow],
    *,
    datastore_repo: str,
    items_repo: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dry_run: bool = False,
) -> int:
    """Verify preconditions and delete old legacy companions in bounded batches."""
    src_flat_tree = _tree_by_path(api, datastore_repo, path_in_repo='flat/objects')
    src_data_tree = _tree_by_path(api, datastore_repo, path_in_repo='data')
    dst_tree = _tree_by_path(api, items_repo, path_in_repo='flat/objects')

    delete_pairs: list[list[str]] = []
    for row in rows:
        src_flat = src_flat_tree.get(row.instance_level_path)
        dst_entry = dst_tree.get(row.instance_level_path)
        verify_row_safe_to_delete(
            row, items_repo=items_repo, src_entry=src_flat, dst_entry=dst_entry
        )
        pair_paths: list[str] = []
        if src_flat is not None:
            pair_paths.append(row.instance_level_path)
        if row.legacy_data_samples_path in src_data_tree:
            pair_paths.append(row.legacy_data_samples_path)
        if pair_paths:
            delete_pairs.append(pair_paths)

    if dry_run or not delete_pairs:
        return sum(len(pair) for pair in delete_pairs)

    batches: list[list[str]] = []
    current: list[str] = []
    for pair in delete_pairs:
        if current and len(current) + len(pair) > batch_size:
            batches.append(current)
            current = []
        current.extend(pair)
    if current:
        batches.append(current)

    deleted = 0
    for idx, batch in enumerate(batches, 1):
        ops = [CommitOperationDelete(path_in_repo=path) for path in batch]
        _commit_with_retry(
            api,
            repo_id=datastore_repo,
            operations=ops,
            commit_message=(
                f'op-b: remove moved legacy samples batch {idx}/{len(batches)} '
                f'({len(ops)} files)'
            ),
        )
        deleted += len(ops)
    return deleted


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m every_eval_ever.tools.move_legacy_companions',
        description=(
            'Operation B helper: secret-scan, copy byte-for-byte, and delete '
            'moved legacy _samples.jsonl companions in bounded batches.'
        ),
    )
    parser.add_argument(
        '--datastore-repo',
        default=os.environ.get('EEE_DATASTORE_REPO_ID') or DEFAULT_DATASTORE_REPO,
    )
    parser.add_argument(
        '--items-repo',
        default=os.environ.get('EEE_ITEMS_REPO_ID') or DEFAULT_ITEMS_REPO,
    )
    parser.add_argument(
        '--batch-size', type=int, default=DEFAULT_BATCH_SIZE
    )
    parser.add_argument(
        '--max-batch-bytes', type=int, default=DEFAULT_MAX_BATCH_BYTES
    )
    parser.add_argument(
        '--allowlist',
        type=Path,
        default=None,
        help='Optional newline-delimited file of reviewed SHA-256 match hashes.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Verify preconditions and print planned counts without committing.',
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--scan-only', action='store_true')
    action.add_argument('--copy', action='store_true')
    action.add_argument('--delete', action='store_true')
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    token = next(
        (os.environ[name] for name in TOKEN_ENVS if os.environ.get(name)),
        None,
    )
    api = HfApi(token=token)
    with tempfile.TemporaryDirectory(prefix='eee-legacy-index-') as index_tmp:
        rows = read_legacy_companion_rows(
            args.datastore_repo, token=token, cache_dir=index_tmp
        )

    allowlist: frozenset[str] = frozenset()
    if args.allowlist is not None:
        allowlist = frozenset(
            line.strip()
            for line in args.allowlist.read_text(encoding='utf-8').splitlines()
            if line.strip() and not line.strip().startswith('#')
        )

    if args.scan_only:
        hits = run_scan_only(
            rows,
            datastore_repo=args.datastore_repo,
            token=token,
            allowlist_hashes=allowlist,
            max_bytes=args.max_batch_bytes,
        )
        for hit in hits:
            print(
                f'{hit.path}:{hit.line_number}: {hit.rule} '
                f'(sha256:{hit.match_sha256_prefix})'
            )
        print(f'Scanned {len(rows)} files: {len(hits)} secret hit(s).')
        return 1 if hits else 0

    if args.copy:
        present, copied = run_copy(
            api,
            rows,
            datastore_repo=args.datastore_repo,
            items_repo=args.items_repo,
            token=token,
            max_files=args.batch_size,
            max_bytes=args.max_batch_bytes,
            dry_run=args.dry_run,
        )
        print(
            f'Legacy copy ({args.datastore_repo} -> {args.items_repo}): '
            f'{present} already present, {copied} copied.'
        )
        return 0

    deleted = run_delete(
        api,
        rows,
        datastore_repo=args.datastore_repo,
        items_repo=args.items_repo,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )
    verb = 'would delete' if args.dry_run else 'deleted'
    print(f'Legacy delete ({args.datastore_repo}): {verb} {deleted} files.')
    return 0


if __name__ == '__main__':
    sys.exit(main())

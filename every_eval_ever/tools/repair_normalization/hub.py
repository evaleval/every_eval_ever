"""Fetch collections from, and commit a repair plan to, the datastore on the Hub."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, List

from every_eval_ever.cron import store
from every_eval_ever.tools.repair_normalization.core import RecordAction

#: Operations per commit. A record's add and delete always share a commit, so
#: a commit lands whole records or none.
DEFAULT_OPS_PER_COMMIT = 600


def download(
    api: Any, repo_id: str, collections: Iterable[str], local_dir: Path
) -> Path:
    """Mirror ``data/<collection>/`` for each collection into *local_dir*; return its data root."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        repo_type='dataset',
        allow_patterns=[f'data/{collection}/**' for collection in collections],
        local_dir=str(local_dir),
        max_workers=16,
    )
    return local_dir / 'data'


def _operations(action: RecordAction, staging: Path) -> List[Any]:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    ops: List[Any] = []
    if action.action == 'rewrite' and action.new_path:
        ops.append(
            CommitOperationAdd(
                path_in_repo=action.new_path,
                path_or_fileobj=str(staging / action.new_path),
            )
        )
        for new in action.sidecars.values():
            ops.append(
                CommitOperationAdd(
                    path_in_repo=new, path_or_fileobj=str(staging / new)
                )
            )
    if action.action in ('rewrite', 'delete'):
        ops.append(CommitOperationDelete(path_in_repo=action.old_path))
        for old in _sidecars_of(action):
            ops.append(CommitOperationDelete(path_in_repo=old))
    return ops


def _sidecars_of(action: RecordAction) -> List[str]:
    return list(action.sidecars) or list(action.delete_sidecars)


def _present(api: Any, repo_id: str, path: str) -> bool:
    return bool(
        api.file_exists(repo_id=repo_id, filename=path, repo_type='dataset')
    )


def commit(
    api: Any,
    repo_id: str,
    actions: List[RecordAction],
    staging: Path,
    ops_per_commit: int = DEFAULT_OPS_PER_COMMIT,
    message: str = 'repair: normalize adapter records',
) -> int:
    """Commit every rewrite and delete in batches; return the number of commits made.

    A batch that errors is retried on a commit conflict. Before a retry, a batch
    whose first old path is already gone is taken as landed (its delete and its
    add share the commit), so a retry never publishes a record twice.
    """
    batches: List[List[RecordAction]] = [[]]
    size = 0
    for action in actions:
        ops = len(_operations(action, staging))
        if not ops:
            continue
        if size + ops > ops_per_commit and batches[-1]:
            batches.append([])
            size = 0
        batches[-1].append(action)
        size += ops
    batches = [batch for batch in batches if batch]

    for index, batch in enumerate(batches, 1):
        operations = [
            op for action in batch for op in _operations(action, staging)
        ]
        collections = sorted({action.collection for action in batch})
        title = f'{message} ({", ".join(collections)}; batch {index}/{len(batches)})'
        for attempt in range(1, store.COMMIT_ATTEMPTS + 1):
            try:
                api.create_commit(
                    repo_id=repo_id,
                    repo_type='dataset',
                    operations=operations,
                    commit_message=title,
                    commit_description=(
                        f'{len(batch)} record(s) rewritten or removed by '
                        '`every_eval_ever.tools.repair_normalization`.'
                    ),
                )
                break
            except Exception as exc:
                if not _present(api, repo_id, batch[0].old_path):
                    break
                if attempt < store.COMMIT_ATTEMPTS and store.is_commit_conflict(
                    exc
                ):
                    store.wait_before_retry(attempt)
                    continue
                raise
    return len(batches)

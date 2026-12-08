"""Commit one adapter's records straight to the datastore.

Cron output used to go up as one pull request per adapter, reused across
runs, waiting on a human merge. The review that matters happens before
publication: nothing reaches this module that the packaged validator has not
passed, records are de-duplicated against the per-adapter ledger, and every
record names its run in `source_metadata.additional_details`. The pull
request added only a click to that, so passing runs now commit directly to
the datastore's default branch, one commit series per adapter run.

The pull-request machinery that remains, finding a pull request by author
and marker and asking what became of it, exists to settle what the retired
flow left behind: pending fingerprints waiting on a pull request a reviewer
may yet merge or close, and in-flight batches that were headed for one. It
can go once no adapter's state names a pull request.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from huggingface_hub import CommitOperationAdd

# Imported as a module, not by name: the retry helpers are replaced in tests
# and both commit paths have to see the replacement.
from every_eval_ever import io as eee_io
from every_eval_ever.cron import store
from every_eval_ever.datastore import (
    DEFAULT_DATASTORE_REPO,
    DEFAULT_ITEMS_REPO,
    DEFAULT_TRACES_REPO,
)
from every_eval_ever.io import ITEMS_SUFFIX, SAMPLES_SUFFIX, TRACES_SUFFIX

#: Machine-readable line the retired flow wrote into a pull request body to
#: identify its adapter. Still how a leftover pull request is recognised.
MARKER_PREFIX = 'eee-cron-adapter:'
#: A single commit of thousands of files can 504 with the commit still
#: landing server-side, so batches are kept small.
DEFAULT_BATCH_SIZE = 300
#: Maximum number of paths sent in one ``get_paths_info`` Hub request.
PATHS_INFO_CHUNK_SIZE = 500
#: How a record's companion files are named after its aggregate. Aggregate
#: and companions are one record and are committed together.
COMPANION_SUFFIXES = (ITEMS_SUFFIX, SAMPLES_SUFFIX, TRACES_SUFFIX)


class SubmissionError(RuntimeError):
    """Raised when a submission cannot proceed safely."""


class AmbiguousPullRequestError(SubmissionError):
    """Raised when more than one open pull request claims one adapter."""


class PartialSubmissionError(SubmissionError):
    """Raised when some batches landed and a later one did not.

    Carries what actually reached the datastore(s). A caller that discards
    this and retries from scratch republishes the landed records under fresh
    UUID paths, which is the duplicate this exists to prevent.

    ``unresolved_paths`` / ``unresolved_targets`` names the one batch that is
    neither: its commit errored and the datastore could not be read to
    arbitrate, so the records may or may not have landed. A caller must keep
    them in flight rather than treat them as absent, because re-uploading them
    blind is the same duplicate by another route.
    """

    def __init__(
        self,
        message: str,
        *,
        committed_paths: Sequence[str],
        unresolved_paths: Sequence[str] = (),
        committed_targets: Sequence[tuple[str, str]] = (),
        unresolved_targets: Sequence[tuple[str, str]] = (),
        collisions: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.committed_paths = tuple(committed_paths)
        self.unresolved_paths = tuple(unresolved_paths)
        self.committed_targets = tuple(committed_targets)
        self.unresolved_targets = tuple(unresolved_targets)
        self.collisions = tuple(collisions)


def marker(adapter: str) -> str:
    return f'{MARKER_PREFIX} {adapter}'


def _opening_comment(details: Any) -> Any | None:
    """Return the comment a pull request was opened with, if it is readable."""
    for event in getattr(details, 'events', None) or ():
        content = getattr(event, 'content', None)
        if isinstance(content, str) and content:
            return event
    return None


def _first_comment(details: Any) -> str:
    """Return the body a pull request was opened with, if it is readable."""
    comment = _opening_comment(details)
    content = getattr(comment, 'content', None) if comment else None
    return content if isinstance(content, str) else ''


@dataclass(frozen=True)
class PullRequest:
    """A datastore pull request the retired flow published into."""

    number: int
    url: str
    revision: str
    title: str


@dataclass(frozen=True)
class RecordUpload:
    """One logical record's staged commit operations across repos."""

    aggregate: CommitOperationAdd
    items: CommitOperationAdd | None = None
    traces: CommitOperationAdd | None = None


@dataclass(frozen=True)
class Submission:
    """What one publish attempt actually put in the datastore(s)."""

    committed_paths: tuple[str, ...]
    committed_targets: tuple[tuple[str, str], ...] = ()


def _discussion_number(discussion: Any) -> int | None:
    value = getattr(discussion, 'num', None)
    if value is None:
        url = getattr(discussion, 'url', '') or ''
        if '/discussions/' in url:
            value = url.rsplit('/discussions/', 1)[-1].strip('/')
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _discussion_url(repo_id: str, discussion: Any, number: int) -> str:
    url = getattr(discussion, 'url', None)
    if isinstance(url, str) and url:
        return url
    return f'https://huggingface.co/datasets/{repo_id}/discussions/{number}'


def _discussion_revision(discussion: Any, number: int) -> str:
    revision = getattr(discussion, 'git_reference', None)
    if isinstance(revision, str) and revision:
        return revision
    return f'refs/pr/{number}'


def _is_open_pull_request(discussion: Any) -> bool:
    return (
        getattr(discussion, 'is_pull_request', False)
        and getattr(discussion, 'status', None) == 'open'
    )


def _operation_size_and_sha256(operation: CommitOperationAdd) -> tuple[int, str]:
    payload = operation.path_or_fileobj
    if isinstance(payload, (bytes, bytearray)):
        raw = bytes(payload)
        return len(raw), hashlib.sha256(raw).hexdigest()
    path = Path(payload)
    size = path.stat().st_size
    with path.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    return size, digest


def _remote_lfs_sha256(info: Any) -> str | None:
    if info is None:
        return None
    lfs = getattr(info, 'lfs', None)
    if lfs is None:
        return None
    if isinstance(lfs, dict):
        sha = lfs.get('sha256')
    else:
        sha = getattr(lfs, 'sha256', None)
    return str(sha).lower() if isinstance(sha, str) and sha else None


class DatastoreSubmitter:
    """Commit an adapter's records to the datastore's default branch(es)."""

    def __init__(
        self,
        api: Any,
        *,
        repo_id: str = DEFAULT_DATASTORE_REPO,
        items_repo_id: str | None = None,
        traces_repo_id: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if not repo_id:
            raise SubmissionError('a datastore repository id is required')
        self.api = api
        self.repo_id = repo_id
        self.items_repo_id = items_repo_id
        self.traces_repo_id = traces_repo_id
        self.batch_size = batch_size
        self._identity: dict[str, Any] | None = None

    @property
    def is_multi_repo(self) -> bool:
        return bool(
            (self.items_repo_id and self.items_repo_id != self.repo_id)
            or (self.traces_repo_id and self.traces_repo_id != self.repo_id)
        )

    @property
    def repo_url(self) -> str:
        return f'https://huggingface.co/datasets/{self.repo_id}'

    def repo_url_for(self, repo_id: str) -> str:
        return f'https://huggingface.co/datasets/{repo_id}'

    def target_repo_for(self, path_in_repo: str) -> str:
        logical = eee_io.strip_compression_suffix_text(path_in_repo)
        if logical.endswith(TRACES_SUFFIX) and self.traces_repo_id:
            return self.traces_repo_id
        if (
            logical.endswith(ITEMS_SUFFIX) or logical.endswith(SAMPLES_SUFFIX)
        ) and self.items_repo_id:
            return self.items_repo_id
        return self.repo_id

    def _configured_repos(self) -> list[str]:
        repos: list[str] = []
        for candidate in (self.repo_id, self.items_repo_id, self.traces_repo_id):
            if candidate and candidate not in repos:
                repos.append(candidate)
        return repos

    def _resolve_identity(self) -> dict[str, Any]:
        """Return who this token is, asked once and cached."""
        if self._identity is not None:
            return self._identity
        try:
            identity = self.api.whoami()
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise SubmissionError(
                'could not resolve the account this token publishes as: '
                f'{type(exc).__name__}: {exc}'
            ) from exc
        if not isinstance(identity, dict) or not identity.get('name'):
            raise SubmissionError(
                'the Hub reported no username for this token; refusing to '
                'settle pull requests without knowing who opened them'
            )
        self._identity = identity
        return identity

    @property
    def author(self) -> str:
        """Return the account this run publishes as.

        Nothing this cron did not open counts when settling leftover pull
        requests. A token without a resolvable identity is an error rather
        than an empty filter, because an empty filter is how every open pull
        request on a public datastore becomes adoptable.
        """
        return self._resolve_identity()['name']

    def ensure_writable(self) -> None:
        """Check what can be checked before an adapter spends an hour.

        Both failures this catches are already caught, at the publish step, an
        adapter run later. Catching them here costs a few requests and turns
        "scraped a leaderboard for forty-five minutes, then could not commit"
        into a job that fails in seconds and says which setting is wrong.

        A role the Hub does not report is not treated as read-only. Only a
        commit proves a fine-grained token's scopes, so an uninterpretable
        role passes here and fails later if it has to.
        """
        identity = self._resolve_identity()
        auth = identity.get('auth')
        token = auth.get('accessToken') if isinstance(auth, dict) else None
        role = token.get('role') if isinstance(token, dict) else None
        if role == 'read':
            raise SubmissionError(
                f'the token authenticates as {identity["name"]} but is '
                f'read-only. Committing to {self.repo_id} and writing the '
                'raw store both need write access.'
            )
        for repo_id in self._configured_repos():
            try:
                self.api.repo_info(repo_id=repo_id, repo_type='dataset')
            except Exception as exc:  # noqa: BLE001 - re-raised with context
                raise SubmissionError(
                    f'could not reach the datastore {repo_id}: '
                    f'{type(exc).__name__}: {exc}. Check '
                    'EEE_DATASTORE_REPO_ID / EEE_ITEMS_REPO_ID / '
                    'EEE_TRACES_REPO_ID and that this token may read it.'
                ) from exc

    # -- publishing -------------------------------------------------------

    def _commit_repo_batch(
        self,
        *,
        repo_id: str,
        batch: Sequence[CommitOperationAdd],
        description: str,
        message: str,
        committed_targets: Sequence[tuple[str, str]],
    ) -> list[tuple[str, str]]:
        """Commit one batch to ``repo_id`` with conflict retry and arbitration."""
        for attempt in range(1, store.COMMIT_ATTEMPTS + 1):
            try:
                self.api.create_commit(
                    repo_id=repo_id,
                    repo_type='dataset',
                    operations=list(batch),
                    commit_message=message,
                    commit_description=description,
                )
            except Exception as exc:  # noqa: BLE001 - re-raised w/ context
                landed = self._landed_anyway(batch, repo_id=repo_id)
                if landed:
                    return [(repo_id, path) for path in landed]
                if (
                    landed is not None
                    and attempt < store.COMMIT_ATTEMPTS
                    and store.is_commit_conflict(exc)
                ):
                    store.wait_before_retry(attempt)
                    continue
                unresolved_targets: list[tuple[str, str]] = []
                if landed is None:
                    unresolved_targets = [
                        (repo_id, operation.path_in_repo) for operation in batch
                    ]
                    hint = (
                        ' Whether the failing batch landed could not be '
                        'checked either; if the error was a timeout whose '
                        'commit went through, a retry would duplicate its '
                        f'records, so inspect {self.repo_url_for(repo_id)} '
                        'before re-running.'
                    )
                else:
                    hint = ''
                raise PartialSubmissionError(
                    f'could not commit records to {repo_id}: '
                    f'{type(exc).__name__}: {exc}.{hint}',
                    committed_paths=[path for _, path in committed_targets],
                    unresolved_paths=[path for _, path in unresolved_targets],
                    committed_targets=committed_targets,
                    unresolved_targets=unresolved_targets,
                ) from exc
            return [(repo_id, operation.path_in_repo) for operation in batch]
        return []  # pragma: no cover

    def publish(
        self,
        *,
        operations: Sequence[CommitOperationAdd],
        description: str,
        message: str,
    ) -> Submission:
        """Commit records to the datastore, in bounded batches.

        Batches are whole records (see :func:`_batches`), so every commit
        either publishes a record completely or not at all. Each commit
        carries ``description``, so the provenance a reviewer used to read
        in a pull request body is on the commits themselves.

        A commit that errored after the Hub accepted it is adopted rather
        than repeated: the datastore's path lookup arbitrates, and a batch
        proven present counts as committed and the upload carries on. A batch
        proven absent, rejected because another adapter job held the Hub's
        commit lock, is retried after a backoff.

        A failure after something landed raises
        :class:`PartialSubmissionError` carrying what did, so the caller can
        record it and retry the remainder instead of publishing it twice.
        """
        batches = _batches(operations, self.batch_size)
        committed_targets: list[tuple[str, str]] = []
        total = len(batches)
        for index, batch in enumerate(batches, start=1):
            suffix = f' ({index}/{total})' if total > 1 else ''
            landed = self._commit_repo_batch(
                repo_id=self.repo_id,
                batch=batch,
                description=description,
                message=f'{message}{suffix}',
                committed_targets=committed_targets,
            )
            committed_targets.extend(landed)
        return Submission(
            committed_paths=tuple(path for _, path in committed_targets),
            committed_targets=tuple(committed_targets),
        )

    def publish_records(
        self,
        *,
        records: Sequence[RecordUpload],
        description: str,
        message: str,
    ) -> Submission:
        """Commit records leaves-first (traces -> items -> aggregates) in waves.

        Each wave holds at most ``self.batch_size`` records. Before committing
        companion files to a companion repository, existing remote paths are
        checked via chunked ``get_paths_info``: identical ``(size, lfs.sha256)``
        bytes are treated as an idempotent retry and skipped, while a byte
        mismatch excludes that record's companions and aggregate from the
        commit (never overwriting immutable companion objects) and surfaces
        the collision via :class:`PartialSubmissionError` after committing
        all non-colliding records.
        """
        if not records:
            return Submission(committed_paths=(), committed_targets=())

        traces_repo = self.traces_repo_id or self.repo_id
        items_repo = self.items_repo_id or self.repo_id
        waves = [
            records[idx : idx + self.batch_size]
            for idx in range(0, len(records), self.batch_size)
        ]
        committed_targets: list[tuple[str, str]] = []
        collisions: list[str] = []
        total_waves = len(waves)

        for wave_idx, wave in enumerate(waves, start=1):
            suffix = f' ({wave_idx}/{total_waves})' if total_waves > 1 else ''
            traces_paths = [
                rec.traces.path_in_repo for rec in wave if rec.traces is not None
            ]
            items_paths = [
                rec.items.path_in_repo for rec in wave if rec.items is not None
            ]

            remote_traces: dict[str, Any] = {}
            if traces_paths:
                checked = self.paths_info(traces_paths, repo_id=traces_repo)
                if checked is None:
                    raise PartialSubmissionError(
                        f'could not inspect {traces_repo} before committing '
                        'traces companions',
                        committed_paths=[path for _, path in committed_targets],
                        committed_targets=committed_targets,
                    )
                remote_traces = checked

            remote_items: dict[str, Any] = {}
            if items_paths:
                checked = self.paths_info(items_paths, repo_id=items_repo)
                if checked is None:
                    raise PartialSubmissionError(
                        f'could not inspect {items_repo} before committing '
                        'items companions',
                        committed_paths=[path for _, path in committed_targets],
                        committed_targets=committed_targets,
                    )
                remote_items = checked

            wave_traces_ops: list[CommitOperationAdd] = []
            wave_items_ops: list[CommitOperationAdd] = []
            wave_agg_ops: list[CommitOperationAdd] = []
            wave_already_present: list[tuple[str, str]] = []

            for rec in wave:
                record_collided = False
                already_present_for_rec: list[tuple[str, str]] = []
                traces_to_upload: CommitOperationAdd | None = None
                items_to_upload: CommitOperationAdd | None = None

                if rec.traces is not None:
                    t_path = rec.traces.path_in_repo
                    if t_path in remote_traces:
                        local_size, local_sha = _operation_size_and_sha256(
                            rec.traces
                        )
                        info = remote_traces[t_path]
                        remote_size = getattr(info, 'size', None)
                        remote_sha = _remote_lfs_sha256(info)
                        if (
                            remote_sha is not None
                            and remote_size == local_size
                            and remote_sha == local_sha
                        ):
                            already_present_for_rec.append(
                                (traces_repo, t_path)
                            )
                        else:
                            collisions.append(
                                f'write-once collision on {traces_repo}:{t_path} '
                                f'for {rec.aggregate.path_in_repo} '
                                f'(local size={local_size} sha256={local_sha}; '
                                f'remote size={remote_size} sha256={remote_sha})'
                            )
                            record_collided = True
                    else:
                        traces_to_upload = rec.traces

                if not record_collided and rec.items is not None:
                    i_path = rec.items.path_in_repo
                    if i_path in remote_items:
                        local_size, local_sha = _operation_size_and_sha256(
                            rec.items
                        )
                        info = remote_items[i_path]
                        remote_size = getattr(info, 'size', None)
                        remote_sha = _remote_lfs_sha256(info)
                        if (
                            remote_sha is not None
                            and remote_size == local_size
                            and remote_sha == local_sha
                        ):
                            already_present_for_rec.append((items_repo, i_path))
                        else:
                            collisions.append(
                                f'write-once collision on {items_repo}:{i_path} '
                                f'for {rec.aggregate.path_in_repo} '
                                f'(local size={local_size} sha256={local_sha}; '
                                f'remote size={remote_size} sha256={remote_sha})'
                            )
                            record_collided = True
                    else:
                        items_to_upload = rec.items

                if record_collided:
                    continue
                wave_already_present.extend(already_present_for_rec)
                if traces_to_upload is not None:
                    wave_traces_ops.append(traces_to_upload)
                if items_to_upload is not None:
                    wave_items_ops.append(items_to_upload)
                wave_agg_ops.append(rec.aggregate)

            committed_targets.extend(wave_already_present)
            if wave_traces_ops:
                landed_traces = self._commit_repo_batch(
                    repo_id=traces_repo,
                    batch=wave_traces_ops,
                    description=description,
                    message=f'{message} [traces]{suffix}',
                    committed_targets=committed_targets,
                )
                committed_targets.extend(landed_traces)
            if wave_items_ops:
                landed_items = self._commit_repo_batch(
                    repo_id=items_repo,
                    batch=wave_items_ops,
                    description=description,
                    message=f'{message} [items]{suffix}',
                    committed_targets=committed_targets,
                )
                committed_targets.extend(landed_items)
            if wave_agg_ops:
                landed_aggs = self._commit_repo_batch(
                    repo_id=self.repo_id,
                    batch=wave_agg_ops,
                    description=description,
                    message=f'{message}{suffix}',
                    committed_targets=committed_targets,
                )
                committed_targets.extend(landed_aggs)

        if collisions:
            raise PartialSubmissionError(
                f'{len(collisions)} record(s) skipped due to write-once '
                'companion path collisions:\n' + '\n'.join(collisions),
                committed_paths=[path for _, path in committed_targets],
                committed_targets=committed_targets,
                collisions=collisions,
            )

        return Submission(
            committed_paths=tuple(path for _, path in committed_targets),
            committed_targets=tuple(committed_targets),
        )

    def _landed_anyway(
        self,
        batch: Sequence[CommitOperationAdd],
        *,
        repo_id: str | None = None,
    ) -> list[str] | None:
        """Return the failed batch's paths if its commit landed regardless.

        A ``create_commit`` can time out after the Hub has accepted the
        commit (see :data:`DEFAULT_BATCH_SIZE`), so the error alone does not
        say the batch is absent. The datastore is the arbiter: a Hub commit
        is atomic, so either every path in the batch is there or none is.
        ``None`` means the datastore could not be read, which the caller
        reports rather than resolves.
        """
        paths = [operation.path_in_repo for operation in batch]
        present = self.paths_present(paths, repo_id=repo_id)
        if present is None:
            return None
        return paths if len(present) == len(paths) else []

    def paths_info(
        self,
        paths: Sequence[str],
        *,
        revision: str | None = None,
        repo_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return Hub path metadata for each existing path in ``paths``, or ``None``.

        Uses chunked ``get_paths_info`` (<=500 paths per call) so checking a
        batch against a 150k+ file datastore never lists the full tree. Falls
        back to ``list_repo_files`` only for minimal test stubs that do not
        implement ``get_paths_info``.
        """
        target_repo = repo_id or self.repo_id
        unique_paths = list(dict.fromkeys(paths))
        if not unique_paths:
            return {}
        get_paths_info = getattr(self.api, 'get_paths_info', None)
        try:
            if callable(get_paths_info):
                found: dict[str, Any] = {}
                for start in range(0, len(unique_paths), PATHS_INFO_CHUNK_SIZE):
                    chunk = unique_paths[start : start + PATHS_INFO_CHUNK_SIZE]
                    entries = get_paths_info(
                        repo_id=target_repo,
                        paths=chunk,
                        repo_type='dataset',
                        revision=revision,
                    )
                    for entry in entries:
                        entry_path = getattr(entry, 'path', None)
                        if isinstance(entry_path, str):
                            found[entry_path] = entry
                return found
            files = set(
                self.api.list_repo_files(
                    repo_id=target_repo,
                    repo_type='dataset',
                    revision=revision,
                )
            )
            return {path: None for path in unique_paths if path in files}
        except Exception:  # noqa: BLE001 - the caller decides what it means
            return None

    def paths_present(
        self,
        paths: Sequence[str],
        *,
        revision: str | None = None,
        repo_id: str | None = None,
    ) -> set[str] | None:
        """Return which of ``paths`` exist at ``revision``, or ``None``.

        ``revision`` defaults to the datastore's default branch, where runs
        publish; settling a leftover pull request passes its ref instead.
        ``None`` means the question could not be asked, which callers report
        rather than resolve: an empty answer and an unanswerable one mean
        opposite things about whether records were published.
        """
        info = self.paths_info(paths, revision=revision, repo_id=repo_id)
        if info is None:
            return None
        return set(info.keys())

    # -- settling what the retired pull-request flow left behind ----------

    def _open_pull_requests(self) -> list[Any]:
        """Return the open pull requests this account opened, and no others."""
        author = self.author
        try:
            discussions = list(
                self.api.get_repo_discussions(
                    repo_id=self.repo_id,
                    repo_type='dataset',
                    discussion_type='pull_request',
                    discussion_status='open',
                    author=author,
                )
            )
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise SubmissionError(
                f'could not list open pull requests on {self.repo_id}: '
                f'{type(exc).__name__}: {exc}'
            ) from exc
        # The server-side filter is the cheap part. This is the check that has
        # to hold, so a Hub that ignores the parameter cannot widen the set.
        return [
            discussion
            for discussion in discussions
            if getattr(discussion, 'author', None) == author
        ]

    def carries_marker(self, number: int, adapter: str) -> bool:
        """Return whether a pull request body claims this adapter.

        Which adapter a pull request belongs to is the ``eee-cron-adapter``
        line the retired flow wrote into the body, not the title. A title is
        display metadata: anyone can edit it to something that looks like
        ours, and a reviewer renaming ours does not hand it to somebody
        else. A body that cannot be read is an error rather than a "no",
        because silently treating it as unowned would mis-settle whatever is
        still waiting on that pull request.

        Callers reach this only for pull requests :attr:`author` opened, so
        the marker answers "which adapter", not "is this ours".
        """
        try:
            details = self.api.get_discussion_details(
                repo_id=self.repo_id,
                repo_type='dataset',
                discussion_num=number,
            )
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise SubmissionError(
                f'could not read pull request {number} on {self.repo_id}: '
                f'{type(exc).__name__}: {exc}'
            ) from exc
        return marker(adapter) in _first_comment(details)

    def pull_request_status(self, number: int) -> str:
        """Return ``open``, ``merged`` or ``closed`` for a pull request.

        Merged and closed are different verdicts for the ledger. Merged means
        the records a pull request carried are in the datastore, so their
        fingerprints may be kept forever. Closed without merging means a
        reviewer rejected them, so the same fingerprints must be forgotten:
        kept, they would filter the unchanged records out of every later run
        and the resubmission could never happen.

        An unanswerable status is an error rather than a guess, because both
        wrong guesses lose data: "merged" buries rejected records for good,
        and "closed" republishes accepted ones.
        """
        try:
            details = self.api.get_discussion_details(
                repo_id=self.repo_id,
                repo_type='dataset',
                discussion_num=number,
            )
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise SubmissionError(
                f'could not read pull request {number} on {self.repo_id} to '
                f'settle its records: {type(exc).__name__}: {exc}'
            ) from exc
        if not getattr(details, 'is_pull_request', False):
            raise SubmissionError(
                f'discussion {number} on {self.repo_id} is not a pull '
                'request, but the ledger says records were committed to it; '
                'refusing to guess what happened to them'
            )
        status = getattr(details, 'status', None)
        if status == 'draft':
            return 'open'
        if status not in ('open', 'merged', 'closed'):
            raise SubmissionError(
                f'pull request {number} on {self.repo_id} reports '
                f'unrecognised status {status!r}'
            )
        return status

    def resolve_known(self, adapter: str, number: int) -> PullRequest | None:
        """Return the remembered pull request if it still answers for itself.

        That means: opened by this account, still open, still a pull
        request, and still carrying this adapter's marker in its body. A
        merged, closed, or repurposed discussion returns ``None``, as does a
        remembered number that now points at somebody else's pull request.
        """
        for discussion in self._open_pull_requests():
            if _discussion_number(discussion) != number:
                continue
            if not _is_open_pull_request(discussion):
                return None
            if not self.carries_marker(number, adapter):
                return None
            return PullRequest(
                number=number,
                url=_discussion_url(self.repo_id, discussion, number),
                revision=_discussion_revision(discussion, number),
                title=getattr(discussion, 'title', '') or '',
            )
        return None

    def find_by_marker(self, adapter: str) -> PullRequest | None:
        """Find an adapter's leftover pull request when no number is known.

        Every open pull request this account opened is checked for the
        marker, including ones whose title no longer looks like ours,
        because a title edit must not strand a pull request records are
        waiting on. Two matches is an error rather than a choice: picking
        one would settle records against a pull request nobody sent them to.
        """
        matches = []
        for discussion in self._open_pull_requests():
            if not _is_open_pull_request(discussion):
                continue
            number = _discussion_number(discussion)
            if number is None:
                continue
            if not self.carries_marker(number, adapter):
                continue
            title = getattr(discussion, 'title', '') or ''
            matches.append(
                PullRequest(
                    number=number,
                    url=_discussion_url(self.repo_id, discussion, number),
                    revision=_discussion_revision(discussion, number),
                    title=title,
                )
            )
        if not matches:
            return None
        if len(matches) > 1:
            raise AmbiguousPullRequestError(
                f'{len(matches)} open pull requests on {self.repo_id} claim '
                f'adapter {adapter!r}: '
                f'{", ".join(str(match.number) for match in matches)}. '
                'Close the duplicates, or set the intended number in '
                f'state/{adapter}.json, and re-run.'
            )
        return matches[0]


def _record_key(path_in_repo: str) -> str:
    """Return the aggregate a staged datastore path belongs to."""
    logical = eee_io.strip_compression_suffix_text(path_in_repo)
    for suffix in COMPANION_SUFFIXES:
        if logical.endswith(suffix):
            return logical[: -len(suffix)] + '.json'
    return logical


def _batches(
    operations: Sequence[CommitOperationAdd], size: int
) -> list[list[CommitOperationAdd]]:
    """Split operations into commits, never splitting one record across two.

    A record is its aggregate plus, sometimes, a samples and a traces
    companion named after it, and a Hub commit is atomic. Keeping all of its
    files in one commit is therefore what makes "this record landed" a
    question with an answer.

    Chunking the flat file list could put an aggregate in one commit and a
    companion in the next. When the second failed, the first was already in the
    datastore, the record could not be recorded as published because half
    of it had not arrived, and the retry sent the whole record again under a
    fresh UUID. The abandoned half stayed behind declaring a companion file
    that does not exist, which a human then has to clear out.

    A record larger than ``size`` gets a commit to itself rather than being
    split, since splitting is the thing this exists to prevent.
    """
    grouped: dict[str, list[CommitOperationAdd]] = {}
    for operation in operations:
        grouped.setdefault(_record_key(operation.path_in_repo), []).append(
            operation
        )

    batches: list[list[CommitOperationAdd]] = []
    current: list[CommitOperationAdd] = []
    for group in grouped.values():
        if current and len(current) + len(group) > size:
            batches.append(current)
            current = []
        current.extend(group)
    if current:
        batches.append(current)
    return batches


def upload_operations(upload_dir: Any) -> list[CommitOperationAdd]:
    """Return one commit operation per file in a prepared upload tree."""
    from pathlib import Path

    upload_dir = Path(upload_dir)
    operations = []
    for path in sorted(upload_dir.rglob('*')):
        if path.is_file():
            operations.append(
                CommitOperationAdd(
                    path_in_repo=path.relative_to(upload_dir).as_posix(),
                    path_or_fileobj=str(path),
                )
            )
    return operations


def commit_description(
    adapter: str,
    *,
    coverage_line: str,
    run_date: str,
    status: str,
    run_url: str | None = None,
    raw_reference: str | None = None,
    notes: Sequence[str] = (),
) -> str:
    """Compose the description every datastore commit of one run carries."""
    lines = [
        f'Automated ingestion for the `{adapter}` adapter.',
        '',
        f'- **Run date**: {run_date}',
        f'- **Status**: {status}',
        f'- **Coverage**: {coverage_line}',
    ]
    if raw_reference:
        lines.append(f'- **Raw source snapshot**: `{raw_reference}`')
    if run_url:
        lines.append(f'- **Workflow run**: {run_url}')
    lines += [
        '',
        'Every record carries `type_of_addition: cron` with the run date, '
        'adapter and workflow run in `source_metadata.additional_details`, '
        'so this batch can be found and corrected later.',
        '',
        'Adapter code lives in '
        '[`every_eval_ever`](https://github.com/evaleval/every_eval_ever) '
        'under `every_eval_ever/adapters/`; this commit carries data only.',
    ]
    if notes:
        lines += ['', '### Notes', *[f'- {note}' for note in notes]]
    return '\n'.join(lines)


__all__ = [
    'DEFAULT_BATCH_SIZE',
    'DEFAULT_DATASTORE_REPO',
    'DEFAULT_ITEMS_REPO',
    'DEFAULT_TRACES_REPO',
    'ITEMS_SUFFIX',
    'MARKER_PREFIX',
    'PATHS_INFO_CHUNK_SIZE',
    'AmbiguousPullRequestError',
    'DatastoreSubmitter',
    'PartialSubmissionError',
    'PullRequest',
    'RecordUpload',
    'Submission',
    'SubmissionError',
    'COMPANION_SUFFIXES',
    'SAMPLES_SUFFIX',
    'TRACES_SUFFIX',
    'commit_description',
    'marker',
    'upload_operations',
]

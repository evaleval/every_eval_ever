"""Offline additive cron ledger re-seed for the 0.3.0 -> 0.4.0 cutover.

Existing ``state/<adapter>.fingerprints`` files in ``evaleval/EEE_raw`` store
SHA-256 hashes computed over unstamped 0.2.2/0.3.0 aggregate payloads. When
adapters start emitting 0.4.0 records, those hashes would miss and republish
the entire historical corpus unless seeded first.

For each target adapter's collections in ``evaleval/EEE_datastore``:

1. download only aggregate JSONs via ``snapshot_download(allow_patterns=...)``
   (never downloading multi-GB companion JSONL files);
2. strip ``CRON_PROVENANCE_KEYS`` from ``source_metadata.additional_details``
   (popping the dict if empty) and normalize any pre-0.2.2 top-level
   ``source_data`` defensively;
3. apply ``migrate_v040.migrate_aggregate`` in memory (skipping unmigratable
   records with a warning rather than aborting);
4. compute the 0.4.0 ``record_fingerprint`` (and for aggregate-only scheduled
   adapters, also compute a hash with ``detailed_evaluation_results`` removed
   so manually-submitted companion records aren't duplicated as aggregate-only);
5. union the new hashes into ``RawStore.read_state`` and commit via
   ``store.state_operations(state)`` + ``RawStore.commit`` (keeping
   ``fingerprint_count`` accurate and enforcing ``_require_private``).

Usage (dry-run unless ``--apply`` is passed)::

    uv run python -m every_eval_ever.tools.reseed_cron_ledger --dry-run
    uv run python -m every_eval_ever.tools.reseed_cron_ledger --apply
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download

from every_eval_ever.adapters import catalog
from every_eval_ever.cron import runner, store
from every_eval_ever.cron.provenance import CRON_PROVENANCE_KEYS
from every_eval_ever.cron.submit import DEFAULT_DATASTORE_REPO
from every_eval_ever.tools.migrate_v040 import MigrationError, migrate_aggregate

TOKEN_ENVS = ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')


def _strip_cron_provenance(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy without cron provenance stamps in source_metadata."""
    cleaned = copy.deepcopy(payload)
    source_meta = cleaned.get('source_metadata')
    if isinstance(source_meta, dict):
        details = source_meta.get('additional_details')
        if isinstance(details, dict):
            remaining = {
                k: v
                for k, v in details.items()
                if k not in CRON_PROVENANCE_KEYS
            }
            if remaining:
                source_meta['additional_details'] = remaining
            else:
                source_meta.pop('additional_details', None)
    return cleaned


def _relocate_top_level_source_data(payload: dict[str, Any]) -> dict[str, Any]:
    """Defensively relocate pre-0.2.2 top-level source_data onto each result."""
    if 'source_data' not in payload:
        return payload
    migrated = copy.deepcopy(payload)
    top_source_data = migrated.pop('source_data')
    results = migrated.get('evaluation_results')
    if isinstance(results, list):
        for result in results:
            if isinstance(result, dict) and 'source_data' not in result:
                result['source_data'] = copy.deepcopy(top_source_data)
    return migrated


def _adapter_emits_companions_in_cron(spec: catalog.AdapterSpec) -> bool:
    return any(
        flag in spec.extra_args
        for flag in ('--instance-level', '--include-instances', '--include_samples')
    )


def fingerprints_for_aggregate(
    payload: dict[str, Any],
    *,
    aggregate_only_in_cron: bool,
) -> list[str]:
    """Return 0.4.0 fingerprint(s) to seed for one published aggregate."""
    normalized = _relocate_top_level_source_data(_strip_cron_provenance(payload))
    try:
        migrated = migrate_aggregate(normalized)
    except MigrationError:
        return []

    hashes = [runner.record_fingerprint(migrated)]
    if aggregate_only_in_cron and 'detailed_evaluation_results' in migrated:
        without_companion = dict(migrated)
        without_companion.pop('detailed_evaluation_results', None)
        without_companion.pop('detailed_traces', None)
        hashes.append(runner.record_fingerprint(without_companion))
    return list(dict.fromkeys(hashes))


def target_adapters(
    raw_store: store.RawStore,
    *,
    only: Sequence[str] | None = None,
) -> list[catalog.AdapterSpec]:
    """Return runnable adapters plus any paused adapters with existing EEE_raw state."""
    if only:
        return [catalog.by_key(key) for key in only]

    selected: list[catalog.AdapterSpec] = []
    seen: set[str] = set()
    for spec in catalog.runnable_adapters():
        selected.append(spec)
        seen.add(spec.key)
    for spec in catalog.ADAPTERS:
        if spec.key in seen:
            continue
        state = raw_store.read_state(spec.key)
        if state.fingerprints or state.last_run is not None:
            selected.append(spec)
            seen.add(spec.key)
    return selected


def reseed_adapter(
    spec: catalog.AdapterSpec,
    *,
    datastore_repo: str,
    raw_store: store.RawStore,
    apply: bool,
    token: str | None = None,
    local_data_root: Path | None = None,
) -> tuple[int, int]:
    """Compute and optionally commit new 0.4.0 fingerprints for one adapter.

    Returns ``(records_scanned, new_fingerprints_added)``.
    """
    state = raw_store.read_state(spec.key)
    aggregate_only = not _adapter_emits_companions_in_cron(spec)
    scanned = 0
    discovered: set[str] = set()

    def _scan_dir(root: Path) -> None:
        nonlocal scanned
        for collection in spec.collections:
            col_dir = root / 'data' / collection
            if not col_dir.is_dir():
                continue
            for path in sorted(col_dir.rglob('*.json')):
                if not path.is_file():
                    continue
                scanned += 1
                try:
                    payload = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(payload, dict):
                    continue
                discovered.update(
                    fingerprints_for_aggregate(
                        payload, aggregate_only_in_cron=aggregate_only
                    )
                )

    if local_data_root is not None:
        _scan_dir(local_data_root)
    else:
        patterns = [f'data/{col}/**/*.json' for col in spec.collections]
        with tempfile.TemporaryDirectory(prefix=f'eee-reseed-{spec.key}-') as tmp:
            downloaded = Path(
                snapshot_download(
                    repo_id=datastore_repo,
                    repo_type='dataset',
                    allow_patterns=patterns,
                    local_dir=tmp,
                    token=token,
                )
            )
            _scan_dir(downloaded)

    added = discovered - state.fingerprints
    if apply and added:
        state.fingerprints.update(added)
        ops = store.state_operations(state)
        raw_store.commit(
            ops,
            f'reseed({spec.key}): add {len(added)} v0.4.0 fingerprints',
        )
    return scanned, len(added)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m every_eval_ever.tools.reseed_cron_ledger',
        description=(
            'Offline additive v0.4.0 cron ledger re-seed from EEE_datastore '
            'into evaleval/EEE_raw.'
        ),
    )
    parser.add_argument(
        '--datastore-repo',
        default=os.environ.get('EEE_DATASTORE_REPO_ID') or DEFAULT_DATASTORE_REPO,
        help=f'Source datastore repo (default: {DEFAULT_DATASTORE_REPO}).',
    )
    parser.add_argument(
        '--raw-repo',
        default=os.environ.get('EEE_RAW_REPO_ID') or store.DEFAULT_RAW_REPO,
        help=f'Target private raw/state repo (default: {store.DEFAULT_RAW_REPO}).',
    )
    parser.add_argument(
        '--adapter',
        action='append',
        default=None,
        help='Limit re-seeding to specific adapter key(s). May be repeated.',
    )
    parser.add_argument(
        '--local-datastore',
        type=Path,
        default=None,
        help='Read aggregates from a local datastore checkout instead of Hub.',
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        '--dry-run',
        action='store_true',
        default=True,
        help='Report counts without writing to EEE_raw (default).',
    )
    mode.add_argument(
        '--apply',
        action='store_true',
        help='Commit new fingerprints into EEE_raw.',
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    token = next(
        (os.environ[name] for name in TOKEN_ENVS if os.environ.get(name)),
        None,
    )
    api = HfApi(token=token)
    raw_store = store.RawStore(api, args.raw_repo)
    if args.apply:
        raw_store.ensure_private()

    specs = target_adapters(raw_store, only=args.adapter)
    total_scanned = 0
    total_added = 0
    for spec in specs:
        scanned, added = reseed_adapter(
            spec,
            datastore_repo=args.datastore_repo,
            raw_store=raw_store,
            apply=args.apply,
            token=token,
            local_data_root=args.local_datastore,
        )
        total_scanned += scanned
        total_added += added
        verb = 'seeded' if args.apply else 'would seed'
        print(f'{spec.key}: scanned {scanned} aggregates, {verb} {added} new fingerprints')

    print(
        f'Total: scanned {total_scanned} aggregates, '
        f'{"seeded" if args.apply else "would seed"} {total_added} fingerprints '
        f'across {len(specs)} adapters.'
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())

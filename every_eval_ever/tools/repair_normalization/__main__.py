"""One-time repair of datastore records published by adapters before their normalization fixes.

Dry run (the default) downloads the named collections, plans and validates
every change, and writes a report. ``--write`` also commits it.

    uv run python -m every_eval_ever.tools.repair_normalization --collection hle
    uv run python -m every_eval_ever.tools.repair_normalization --all --write
    uv run python -m every_eval_ever.tools.repair_normalization \\
        --local-data /path/to/EEE_datastore/data --collection bfcl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from every_eval_ever.tools.repair_normalization import core


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument(
        '--collection',
        action='append',
        dest='collections',
        choices=sorted(core.COLLECTION_REPAIRS),
        help='repeatable',
    )
    which.add_argument(
        '--all', action='store_true', help='every collection with a fixer'
    )
    parser.add_argument(
        '--repo-id',
        default=None,
        help='datastore (default: $EEE_DATASTORE_REPO_ID or evaleval/EEE_datastore)',
    )
    parser.add_argument(
        '--local-data',
        type=Path,
        default=None,
        help='an existing mirror of data/; nothing is downloaded',
    )
    parser.add_argument('--workdir', type=Path, default=None)
    parser.add_argument(
        '--write', action='store_true', help='commit the plan to the datastore'
    )
    parser.add_argument(
        '--report',
        type=Path,
        default=None,
        help='where to write the JSON report (default: <workdir>/report.json)',
    )
    return parser


def _markdown(
    counts: dict,
    failed: List[core.RecordAction],
    flagged: List[core.RecordAction],
) -> str:
    lines = [
        '| collection | unchanged | rewrite | delete | flagged | failed |',
        '|---|---|---|---|---|---|',
    ]
    for collection, per in sorted(counts.items()):
        lines.append(
            f'| {collection} | {per.get("unchanged", 0)} | {per.get("rewrite", 0)} | '
            f'{per.get("delete", 0)} | {per.get("flagged", 0)} | {per.get("failed", 0)} |'
        )
    if failed:
        lines += ['', f'{len(failed)} record(s) left in place:', '']
        lines += [f'- `{a.old_path}`: {a.reason}' for a in failed[:50]]
    if flagged:
        lines += [
            '',
            f'{len(flagged)} record(s) kept and flagged for review:',
            '',
        ]
        lines += [f'- `{a.old_path}`: {a.reason}' for a in flagged[:50]]
    return '\n'.join(lines) + '\n'


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    collections = (
        sorted(core.COLLECTION_REPAIRS) if args.all else args.collections
    )
    from every_eval_ever.cron.submit import DEFAULT_DATASTORE_REPO

    repo_id = (
        args.repo_id
        or os.environ.get('EEE_DATASTORE_REPO_ID')
        or DEFAULT_DATASTORE_REPO
    )
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix='eee-repair-'))
    workdir.mkdir(parents=True, exist_ok=True)

    api = None
    if args.write or args.local_data is None:
        from huggingface_hub import HfApi

        api = HfApi()
    if args.local_data is not None:
        data_root = args.local_data
    else:
        from every_eval_ever.tools.repair_normalization import hub

        data_root = hub.download(api, repo_id, collections, workdir / 'mirror')

    staging = workdir / 'staging'
    actions = core.plan(data_root, collections, staging)
    counts = core.summarize(actions)
    failed = [a for a in actions if a.action == 'failed']

    report = args.report or workdir / 'report.json'
    report.write_text(
        json.dumps(
            {
                'repo_id': repo_id,
                'write': args.write,
                'counts': counts,
                'actions': [
                    a.summary() for a in actions if a.action != 'unchanged'
                ],
            },
            indent=2,
        )
        + '\n',
        encoding='utf-8',
    )
    flagged = [a for a in actions if a.action == 'flagged']
    summary = _markdown(counts, failed, flagged)
    print(summary)
    print(f'report: {report}')
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(
            os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8'
        ) as handle:
            handle.write('## Normalization repair\n\n' + summary)

    if args.write:
        from every_eval_ever.tools.repair_normalization import hub

        commits = hub.commit(api, repo_id, actions, staging)
        print(f'committed {commits} batch(es) to {repo_id}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())

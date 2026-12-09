#!/usr/bin/env python3
"""Regenerate the vendored model-id snapshot from the eval-card-registry.

The adapter takes ``model_info.id`` for models the HF leaderboard does not list
from a committed snapshot (``registry_snapshot.json``), so it needs no registry
install at runtime. Run this with the registry repo checked out and seeded
locally (``uv run eval-entity-registry seed --local`` there), and run it with the
registry's ``eval_entity_resolver`` package added:

    uv run --with ../eval-entity-registry/packages/eval-entity-resolver \\
        python -m every_eval_ever.adapters.cwe_bench.refresh_registry_snapshot \\
        --registry ../eval-entity-registry --input-json results.json

Each display name is resolved with the registry's own resolver, and the match
is kept only when the registry matched it exactly or after normalization and
the canonical is ``reviewed``. Anything else stays unresolved, and the adapter
publishes that model under its slugged display name, marked unverified.
Nothing is created in the registry.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
from pathlib import Path

from every_eval_ever.adapters.cwe_bench.adapter import (
    REGISTRY_SNAPSHOT,
    SPACE,
    SPACE_REVISION,
    fetch_results,
)

ACCEPTED_STRATEGIES = ('exact', 'normalized')


def _git_revision(repo: Path) -> str:
    sha = subprocess.run(
        ['git', '-C', str(repo), 'rev-parse', 'HEAD'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ['git', '-C', str(repo), 'status', '--porcelain', '--', 'seed'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return f'{sha}-dirty' if dirty else sha


def resolve_models(resolver, names: list[str]) -> dict[str, dict]:
    resolved = {}
    for name in sorted(names):
        entry = {'canonical_id': None, 'strategy': 'no_match'}
        result = resolver.resolve(raw_value=name, entity_type='model')
        canonical = result.canonical_id
        if (
            canonical
            and '/' in canonical
            and result.strategy in ACCEPTED_STRATEGIES
            and result.review_status == 'reviewed'
        ):
            org = resolver.resolve(
                raw_value=canonical.split('/')[0], entity_type='org'
            )
            entry.update(
                canonical_id=canonical,
                strategy=result.strategy,
                confidence=result.confidence,
                review_status=result.review_status,
                matched_value=name,
                org_id=org.canonical_id,
                open_weights=result.open_weights,
            )
        resolved[name] = entry
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument(
        '--input-json',
        type=Path,
        help='a saved results.json at the pinned revision (default: fetch it)',
    )
    args = parser.parse_args(argv)

    from eval_entity_resolver import Resolver, ResolverConfig

    resolver = Resolver.from_parquet(
        str(args.registry / 'fixtures'), config=ResolverConfig(threshold=0.85)
    )
    payload = (
        json.loads(args.input_json.read_text(encoding='utf-8'))
        if args.input_json
        else fetch_results()
    )
    names = sorted({str(row['model']).strip() for row in payload['models']})
    resolved = resolve_models(resolver, names)
    snapshot = {
        '_meta': {
            'source': (
                'eval-card-registry seed, resolved with eval_entity_resolver '
                'on a local `seed --local` build'
            ),
            'note': (
                'Vendored snapshot of the registry ids for the display names '
                'on the CWE-bench v2 leaderboard. Regenerate with '
                'refresh_registry_snapshot.py. Do not edit by hand.'
            ),
            'registry_revision': _git_revision(args.registry),
            'retrieved_date': datetime.date.today().isoformat(),
            'space': f'{SPACE}@{SPACE_REVISION}',
            'count': len(resolved),
            'unresolved': sorted(
                name
                for name, entry in resolved.items()
                if not entry['canonical_id']
            ),
        },
        'models': resolved,
    }
    REGISTRY_SNAPSHOT.write_text(
        json.dumps(snapshot, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    print(f'wrote {REGISTRY_SNAPSHOT} ({len(resolved)} models)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

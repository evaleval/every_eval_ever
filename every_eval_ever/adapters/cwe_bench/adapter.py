"""Convert the CWE-bench v2 leaderboard (Collinear AI) into EEE records.

CWE-bench measures defensive security work by coding agents: each of 100 tasks is
a real open-source repository with one weakness (91 CWE types, 8 languages); the
agent must close every exploit input without breaking any legitimate case, and a
deterministic verifier scores each trial 1 or 0. Every model is run through an
agent harness (Claude Code, Codex, OpenCode, ...) with 4 rollouts per task, so a
score belongs to a model *and* its harness.

Source: the leaderboard Space's ``results.json`` (Apache-2.0), read at a pinned
revision. Per model it gives pass@1 (mean reward over the 400 trials, percent),
pass@4 (share of tasks solved by at least one of the 4 rollouts, percent), the
average cost per rollout in USD, the harness, and ``dist``: how many of the 100
tasks were solved by 0, 1, 2, 3 and 4 rollouts. ``dist`` reproduces both pass
rates exactly, which this adapter checks before writing anything.

Model identity: the Space publishes display names only. A model keeps its display
name in ``model_info.name`` and gets its ``model_info.id`` in this order:

1. the HF repo id, where the dataset's HF leaderboard (``.eval_results/cwe-bench.yaml``
   files merged into model repos) lists the same model on the same harness and the same
   pass@1 to within the Space's rounding;
2. the eval-card-registry canonical id for the display name, read from the vendored
   ``registry_snapshot.json`` (exact or normalized match on a reviewed canonical);
3. ``unattributed/<slug of the display name>``, marked unverified. No id is invented
   or created in the registry; the slug only keeps the datastore path free of spaces
   and parentheses.

Usage:
    uv run python -m every_eval_ever.adapters.cwe_bench.adapter
    uv run python -m every_eval_ever.adapters.cwe_bench.adapter \\
        --input-json results.json --hf-entries-json hf_entries.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import requests

from every_eval_ever.eval_types import (
    AgenticEvalConfig,
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    GenerationArgs,
    GenerationConfig,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataHf,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordFailure,
    require_finite_number,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.helpers.io import (
    datastore_path_components,
    default_failure_report_path,
    sanitize_filename,
)

COLLECTION = 'cwe-bench'
SPACE = 'collinear-ai/cwe-bench-leaderboard'
DATASET = 'collinear-ai/cwe-bench'
# Pinned so the converted numbers can be reproduced; bump deliberately.
SPACE_REVISION = '0a422297ef748f245e8f4d2f199ad8f44184fcb7'
REGISTRY_SNAPSHOT = Path(__file__).with_name('registry_snapshot.json')
UNATTRIBUTED = 'unattributed'
RESULTS_URL = f'https://huggingface.co/spaces/{SPACE}/resolve/{SPACE_REVISION}/results.json'
LEADERBOARD_URL = f'https://huggingface.co/spaces/{SPACE}'
PAPER_URL = 'https://arxiv.org/abs/2610.17020'
TASKS = 100
ROLLOUTS = 4
# The Space rounds pass@1 to 0.25 points; the HF leaderboard to 0.1.
MATCH_TOLERANCE = 0.06
DIST_TOLERANCE = 0.0501


def fetch_results() -> dict[str, Any]:
    response = requests.get(RESULTS_URL, timeout=60)
    response.raise_for_status()
    return response.json()


def fetch_hf_entries() -> list[dict[str, Any]]:
    """The dataset's HF leaderboard: model repo id, pass@1 and the harness note."""
    from huggingface_hub import HfApi

    return [
        {'model_id': e.model_id, 'value': e.value, 'notes': e.notes or ''}
        for e in HfApi().get_dataset_leaderboard(DATASET)
    ]


def _hf_match(
    row: dict[str, Any], hf_entries: list[dict[str, Any]]
) -> str | None:
    """The HF repo id for a Space row, or None. Requires one unambiguous match."""
    harness = str(row['harness']).lower()
    hits = [
        e['model_id']
        for e in hf_entries
        if abs(float(e['value']) - float(row['pass1'])) <= MATCH_TOLERANCE
        and harness in e['notes'].lower()
    ]
    return hits[0] if len(hits) == 1 else None


def load_registry_snapshot() -> dict[str, Any]:
    """The pinned eval-card-registry resolutions for the Space's display names."""
    return json.loads(REGISTRY_SNAPSHOT.read_text(encoding='utf-8'))


def model_slug(name: str) -> str:
    """A path-safe, lowercase form of a display name: ``Qwen 3.8 Max (0902)`` -> ``qwen-3.8-max-0902``."""
    slug = re.sub(r'[^a-z0-9.]+', '-', name.strip().lower())
    slug = re.sub(r'-{2,}', '-', slug).strip('-.')
    return sanitize_filename(slug)


def _model_identity(
    name: str,
    row: dict[str, Any],
    hf_entries: list[dict[str, Any]],
    snapshot: dict[str, Any],
    *,
    resolve: bool,
) -> tuple[str, str, str, dict[str, str]]:
    """Return ``(model id, developer, model_availability, provenance details)``.

    The registry snapshot never creates anything: a display name it cannot place
    keeps its source spelling under ``unattributed`` and is marked unverified.
    """
    hf_id = _hf_match(row, hf_entries)
    if hf_id:
        return (
            hf_id,
            hf_id.split('/')[0],
            'open_weights',
            {
                'model_id_basis': 'HF leaderboard entry (same harness and pass@1)',
                'model_id_source': 'hf_leaderboard',
            },
        )
    pinned = (snapshot.get('models') or {}).get(name) if resolve else None
    if pinned and pinned.get('canonical_id'):
        open_weights = pinned.get('open_weights')
        canonical = pinned['canonical_id']
        return (
            canonical,
            pinned.get('org_id') or canonical.split('/')[0],
            'unknown'
            if open_weights is None
            else 'open_weights'
            if open_weights
            else 'closed_weights',
            {
                'model_id_basis': 'eval-card-registry canonical for the display name',
                'model_id_source': 'eval-card-registry',
                'model_registry_strategy': f'snapshot_{pinned["strategy"]}',
                'model_registry_review_status': str(
                    pinned.get('review_status')
                ),
                'model_registry_matched_value': str(
                    pinned.get('matched_value')
                ),
                'model_registry_revision': snapshot['_meta'][
                    'registry_revision'
                ],
            },
        )
    return (
        f'{UNATTRIBUTED}/{model_slug(name)}',
        UNATTRIBUTED,
        'unknown',
        {
            'model_id_basis': 'slug of the leaderboard display name (no repo, API or registry id published)',
            'model_id_source': 'source display name',
            'model_id_verified': 'false',
            'model_registry_strategy': 'no_canonical'
            if resolve
            else 'registry_disabled',
        },
    )


def _check_dist(row: dict[str, Any]) -> list[int]:
    dist = row.get('dist')
    if not isinstance(dist, list) or len(dist) != ROLLOUTS + 1:
        raise ValueError(
            f'dist must list {ROLLOUTS + 1} task counts, got {dist!r}'
        )
    dist = [int(x) for x in dist]
    if sum(dist) != TASKS:
        raise ValueError(f'dist sums to {sum(dist)}, not {TASKS}')
    pass1 = 100 * sum(k * n for k, n in enumerate(dist)) / (TASKS * ROLLOUTS)
    pass4 = 100 * (TASKS - dist[0]) / TASKS
    # The Space publishes some pass@1 values rounded to one decimal (61.25 -> 61.2), so
    # allow half a rounding step; anything further apart means the row is inconsistent.
    # The published value is what gets recorded.
    if (
        abs(pass1 - float(row['pass1'])) > DIST_TOLERANCE
        or abs(pass4 - float(row['pass4'])) > DIST_TOLERANCE
    ):
        raise ValueError(
            f'dist gives pass@1 {pass1} / pass@4 {pass4}, source says '
            f'{row["pass1"]} / {row["pass4"]}'
        )
    return dist


def _pass_result(
    eval_name: str,
    source: SourceDataHf,
    k: int,
    score: float,
    harness: str,
    details: dict[str, str] | None,
) -> EvaluationResult:
    if not 0 <= score <= 100:
        raise ValueError(f'pass@{k} outside 0-100: {score}')
    description = (
        f'Mean verifier reward over {TASKS} tasks x {ROLLOUTS} rollouts'
        if k == 1
        else f'Share of the {TASKS} tasks solved by at least one of {ROLLOUTS} rollouts'
    )
    return EvaluationResult(
        evaluation_name=eval_name,
        source_data=source,
        metric_config=MetricConfig(
            evaluation_description=description,
            metric_id='pass_at_k',
            metric_name=f'Pass@{k}',
            metric_kind='pass_rate',
            metric_unit='percent',
            metric_parameters={'k': k},
            lower_is_better=False,
            score_type='continuous',
            min_score=0.0,
            max_score=100.0,
        ),
        score_details=ScoreDetails(score=score, details=details),
        generation_config=GenerationConfig(
            generation_args=GenerationArgs(
                agentic_eval_config=AgenticEvalConfig(
                    additional_details={
                        'agent_harness': harness,
                        'rollouts_per_task': str(ROLLOUTS),
                    }
                ),
            ),
        ),
    )


def convert_rows(
    payload: dict[str, Any],
    hf_entries: list[dict[str, Any]],
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
    snapshot: dict[str, Any] | None = None,
) -> SourceConversionResult:
    """Convert each model row independently and report every rejected row."""
    snapshot = snapshot if snapshot is not None else load_registry_snapshot()
    rows = payload.get('models') or []
    if (
        int(payload.get('tasks', TASKS)) != TASKS
        or int(payload.get('rollouts_per_task', ROLLOUTS)) != ROLLOUTS
    ):
        raise ValueError(
            'results.json describes a different task set or rollout count'
        )
    updated = str(payload.get('updated') or 'unknown')
    registry = Registry(enabled=resolve)
    benchmark = registry.benchmark(COLLECTION)
    eval_name = benchmark.canonical_id or COLLECTION
    source = SourceDataHf(
        dataset_name='CWE-bench v2 (public 100)',
        source_type='hf_dataset',
        hf_repo=DATASET,
    )
    outputs, failures, seen = [], [], set()
    for index, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict):
                raise ValueError('row is not a mapping')
            name = str(row.get('model') or '').strip()
            harness = str(row.get('harness') or '').strip()
            if not name or not harness:
                raise ValueError('row has no model name or harness')
            if (name, harness) in seen:
                raise ValueError(
                    f'duplicate model and harness {name!r} / {harness!r}'
                )
            seen.add((name, harness))
            pass1 = require_finite_number(row.get('pass1'), 'pass1')
            pass4 = require_finite_number(row.get('pass4'), 'pass4')
            dist = _check_dist(row)
            model_id, developer, availability, identity_details = (
                _model_identity(
                    name, row, hf_entries, snapshot, resolve=resolve
                )
            )
            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )
            dist_details = {
                f'tasks_solved_by_{k}_of_{ROLLOUTS}': str(n)
                for k, n in enumerate(dist)
            }
            results = [
                _pass_result(
                    eval_name, source, 1, pass1, harness, dist_details
                ),
                _pass_result(eval_name, source, 4, pass4, harness, None),
            ]
            cost = row.get('cost')
            if cost is not None:
                cost = require_finite_number(cost, 'cost')
                if cost < 0:
                    raise ValueError(f'negative cost {cost}')
                results.append(
                    EvaluationResult(
                        evaluation_name=eval_name,
                        source_data=source,
                        metric_config=MetricConfig(
                            evaluation_description='Average cost of one rollout in US dollars, as published',
                            metric_id=f'{COLLECTION}.cost_per_rollout',
                            metric_name='Cost per rollout',
                            metric_kind='cost',
                            metric_unit='usd',
                            lower_is_better=True,
                            score_type='continuous',
                            min_score=0.0,
                            max_score='Infinity',
                        ),
                        score_details=ScoreDetails(score=cost),
                    )
                )
            # Source identity only: neither the pinned Space revision nor the
            # resolved model id, so a revision bump or a registry change
            # keeps the same pair on the same evaluation_id.
            identity = hashlib.sha256(f'{name}|{harness}'.encode()).hexdigest()[
                :16
            ]
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=f'{COLLECTION}/{identity}',
                retrieved_timestamp=retrieved,
                source_metadata=SourceMetadata(
                    source_name='CWE-bench v2 leaderboard',
                    source_type='documentation',
                    source_organization_name='Collinear AI',
                    source_organization_url='https://collinear.ai',
                    evaluator_relationship='third_party',
                    additional_details={
                        'leaderboard_url': LEADERBOARD_URL,
                        'results_url': RESULTS_URL,
                        'leaderboard_updated': updated,
                        'paper_url': PAPER_URL,
                        'benchmark_registry_strategy': benchmark.strategy,
                    },
                ),
                eval_library=EvalLibrary(name='harbor', version='unknown'),
                model_info=ModelInfo(
                    name=name,
                    id=model_id,
                    developer=developer,
                    additional_details={
                        'deployment_type': 'unknown',
                        'model_availability': availability,
                        'agent_harness': harness,
                        'rollouts': str(row.get('rollouts', TASKS * ROLLOUTS)),
                        **identity_details,
                    },
                ),
                evaluation_results=results,
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=log,
                    base_dir=output_dir,
                    developer=dev_dir,
                    model_name=model_dir,
                )
            )
        except Exception as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'row {index}',
                    reason=str(exc),
                    source_record=row,
                )
            )
    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=len(rows),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument(
        '--input-json', type=Path, help='a saved results.json (offline replay)'
    )
    parser.add_argument(
        '--hf-entries-json',
        type=Path,
        help='saved HF leaderboard entries: [{model_id, value, notes}]',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument('--no-registry-resolve', action='store_true')
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    payload = (
        json.loads(args.input_json.read_text(encoding='utf-8'))
        if args.input_json
        else fetch_results()
    )
    hf_entries = (
        json.loads(args.hf_entries_json.read_text(encoding='utf-8'))
        if args.hf_entries_json
        else fetch_hf_entries()
    )
    output_dir = args.output_dir or Path('data') / COLLECTION
    result = convert_rows(
        payload,
        hf_entries,
        output_dir,
        str(time.time()),
        resolve=not args.no_registry_resolve,
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} rows, {len(paths)} records, '
        f'{len(result.failures)} failures'
    )
    if result.failures:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(output_dir),
        )
        print(f'failure report: {report}')
        result.raise_if_incomplete()
    return paths


if __name__ == '__main__':
    run(parse_args())

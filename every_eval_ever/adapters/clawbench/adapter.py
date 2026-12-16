"""Convert the ClawBench leaderboard to the EvalEval schema.

Data source:
- ClawBench: https://claw-bench.com, https://github.com/TIGER-AI-Lab/ClawBench
- JSON behind the website leaderboard: ``https://claw-bench.com/api/leaderboard.json``

ClawBench asks a browser agent (a model driven by an agent harness such as
Hermes or OpenClaw) to finish everyday tasks on live websites: booking,
ordering, posting, filing. A request interceptor blocks the task's final
HTTP request, so nothing is submitted for real.

The leaderboard publishes two corpora, scored differently:

- **V2** (130 tasks), scored in two stages (``eval/scoring.md``): the share of
  tasks whose final request was intercepted, and the share whose intercepted
  request an LLM judge accepted, under a lenient and a strict rubric;
- **V1** (153 tasks), scored by the paper's original rubric (an agentic
  evaluator comparing each run against human reference trajectories), one
  pass rate.

Each leaderboard row (corpus, harness, model) becomes one ``EvaluationLog``:
three results for a V2 row, one for a V1 row. Every result keeps its count and
``N``, and a row whose published rate disagrees with its own counts is
reported as a failure rather than converted.

Usage:
    uv run python -m every_eval_ever.adapters.clawbench.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    GenerationArgs,
    GenerationConfig,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataUrl,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    fetch_json,
    get_developer,
    require_finite_number,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod

SITE_URL = 'https://claw-bench.com'
API_URL = f'{SITE_URL}/api/leaderboard.json'
LEADERBOARD_URL = f'{SITE_URL}/leaderboard'
REPO_URL = 'https://github.com/TIGER-AI-Lab/ClawBench'
SCORING_URL = f'{REPO_URL}/blob/main/eval/scoring.md'
DATASET_URL = 'https://huggingface.co/datasets/TIGER-Lab/ClawBench'
PAPER_URL = 'https://arxiv.org/abs/2604.08523'

#: One collection for this source (fields.md §collection).
COLLECTION = 'clawbench'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'

#: Corpus sizes stated in eval/scoring.md. A row with another ``n`` is
#: converted with its own ``n``, which is what its rates are computed over.
CORPUS_SIZES = {'v1': 153, 'v2': 130}

#: The leaderboard rounds rates to 4 decimal places.
RATE_TOLERANCE = 6e-5

#: Whether an organization published weights for the model lines on this
#: leaderboard, keyed by the developer namespace ``get_developer`` returns.
#: The source states neither deployment axis; only organizations whose
#: frontier lines are API-only are listed, anything else is ``unknown``.
MODEL_AVAILABILITY_BY_DEVELOPER = {
    'anthropic': 'closed_weights',
    'google': 'closed_weights',
    'openai': 'closed_weights',
    'xai': 'closed_weights',
}

#: V2 results: (suffix, count key, rate key, description).
V2_RESULTS = (
    (
        'interception_rate',
        'intercepted',
        'int_rate',
        "Share of tasks whose final outgoing request matched the task's "
        'eval_schema and was intercepted (stage 1)',
    ),
    (
        'reward',
        'matched',
        'reward',
        'Share of tasks intercepted and accepted by the LLM judge under the '
        'lenient rubric (stages 1 and 2)',
    ),
    (
        'reward_strict',
        'matched_strict',
        'reward_strict',
        'Share of tasks intercepted and accepted by the LLM judge under the '
        'strict rubric (stages 1 and 2)',
    ),
)
#: V1 publishes one pass rate under the paper's rubric.
V1_RESULTS = (
    (
        'pass_rate',
        'matched',
        'reward',
        "Share of tasks passed under the ClawBench paper's original rubric "
        '(an agentic evaluator comparing each run against human reference '
        'trajectories)',
    ),
)


def slugify(value: str) -> str:
    """Lowercase a display name into an id component, keeping dots."""
    return sanitize_filename(value.strip().lower().replace(' ', '-'))


def _details(values: dict[str, Any]) -> dict[str, str]:
    """Stringify a detail map; EEE string-maps reject non-strings."""
    return {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in values.items()
        if value is not None
    }


def fetch_payload(url: str = API_URL) -> dict[str, Any]:
    """Fetch the leaderboard payload (raw-captured by ``fetch_json``)."""
    payload = fetch_json(url, headers={'Accept': 'application/json'})
    if not isinstance(payload, dict):
        raise ValueError(
            f'leaderboard endpoint returned {type(payload).__name__}, '
            'expected an object'
        )
    return payload


def load_payload(path: Path) -> dict[str, Any]:
    """Load a saved payload for offline replay."""
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError('--input-json must contain a leaderboard object')
    return payload


def save_payload(payload: dict[str, Any], path: Path | None) -> None:
    """Persist the exact fetched source outside the validated data tree."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8'
    )


def is_subpath(path: Path, parent: Path) -> bool:
    """Return whether a raw artifact would be placed inside output data."""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def leaderboard_rows(payload: dict[str, Any]) -> list[Any]:
    """The rows of both corpora, in leaderboard order.

    ``rows_v1`` and ``rows_v2`` hold every row; the per-harness lists
    (``rows_v2_hermes``, ...) are views of the same rows and are not read.
    """
    rows: list[Any] = []
    for key in ('rows_v1', 'rows_v2'):
        corpus_rows = payload.get(key)
        if not isinstance(corpus_rows, list):
            raise ValueError(f'leaderboard payload has no {key} array')
        rows.extend(corpus_rows)
    return rows


def source_version(payload: dict[str, Any]) -> str:
    """A token that changes exactly when the published rows change.

    The payload names the day it was generated but carries no revision, so
    the token also digests the rows themselves.
    """
    rows = leaderboard_rows(payload)
    digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    generated = payload.get('generated_at') or 'unknown'
    return f'{generated}:{len(rows)}:{digest[:16]}'


def _count(value: Any, field_name: str) -> int:
    """Read a non-negative whole count without truncating fractional values."""
    number = require_finite_number(value, field_name)
    if number < 0 or not number.is_integer():
        raise ValueError(
            f'{field_name} must be a non-negative integer, got {value!r}'
        )
    return int(number)


def _checked_rate(
    row: dict[str, Any], rate_key: str, count: int, n: int
) -> float:
    """The published rate, after checking it against its own count and N."""
    if count > n:
        raise ValueError(f'{rate_key}: count {count} exceeds n {n}')
    rate = require_finite_number(row.get(rate_key), rate_key)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f'{rate_key} must be between 0 and 1, got {rate!r}')
    if not math.isclose(rate, count / n, abs_tol=RATE_TOLERANCE):
        raise ValueError(
            f'{rate_key} is {rate!r} but its count gives '
            f'{count}/{n} = {count / n:.4f}'
        )
    return rate


def _metric_config(metric_id: str, description: str) -> MetricConfig:
    """A rate over ClawBench's own task set, on the source's 0-1 scale.

    Namespaced per corpus: V1 and V2 use different task sets and different
    rubrics, so neither joins a global pass-rate id or the other corpus.
    """
    return MetricConfig(
        evaluation_description=description,
        metric_id=metric_id,
        metric_name=metric_id.split('.', 1)[1].replace('_', ' '),
        metric_kind='pass_rate',
        metric_unit='proportion',
        lower_is_better=False,
        score_type=ScoreType.continuous,
        min_score=0.0,
        max_score=1.0,
    )


def convert_row(
    row: dict[str, Any],
    payload: dict[str, Any],
    retrieved_timestamp: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one leaderboard row into a log plus its datastore path parts."""
    model_name = require_identity(row.get('model'), 'model')
    harness = require_identity(row.get('harness'), 'harness')
    corpus = require_identity(row.get('corpus'), 'corpus')
    if corpus not in CORPUS_SIZES:
        raise ValueError(f'unknown corpus {corpus!r}')
    n = _count(row.get('n'), 'n')
    if n == 0:
        raise ValueError('n must be positive')
    generated = require_identity(payload.get('generated_at'), 'generated_at')

    # The source names models by their API ids. The developer is the family
    # namespace, canonicalized through the registry; the model id is not.
    family = get_developer(model_name.lower())
    developer = registry.org(family)
    developer_slug = slugify(developer.canonical_id or family)
    model_slug = slugify(model_name.rsplit('/', 1)[-1])

    # Keyed on the corpus, harness and model, plus the leaderboard's
    # generation date, never on `now`.
    evaluation_id = '/'.join(
        (
            f'{COLLECTION}-{corpus}',
            f'{slugify(harness)}__{slugify(model_name).replace("/", "__")}',
            generated,
        )
    )
    source_data = SourceDataUrl(
        dataset_name=f'{COLLECTION}-{corpus}',
        source_type='url',
        url=[DATASET_URL, REPO_URL],
        additional_details=_details(
            {'corpus': corpus, 'tasks': n, 'scoring': SCORING_URL}
        ),
    )
    generation_config = GenerationConfig(
        generation_args=GenerationArgs(),
        additional_details=_details({'agent_harness': harness}),
    )

    specs = V2_RESULTS if corpus == 'v2' else V1_RESULTS
    results = []
    for suffix, count_key, rate_key, description in specs:
        count = _count(row.get(count_key), count_key)
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{evaluation_id}#{suffix}',
                evaluation_name=f'{COLLECTION}-{corpus}.{suffix}',
                source_data=source_data,
                evaluation_timestamp=generated,
                metric_config=_metric_config(
                    f'{COLLECTION}-{corpus}.{suffix}', description
                ),
                score_details=ScoreDetails(
                    score=_checked_rate(row, rate_key, count, n),
                    details=_details(
                        {
                            'count': count,
                            'n': n,
                            'cost_per_task_usd': row.get('cost_per_task_usd'),
                            'wall_hours': row.get('wall_h'),
                        }
                    ),
                ),
                generation_config=generation_config,
            )
        )

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        retrieved_timestamp=retrieved_timestamp,
        evaluation_timestamp=generated,
        source_metadata=SourceMetadata(
            source_name='ClawBench leaderboard',
            source_type='documentation',
            source_organization_name='ClawBench (TIGER-Lab)',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': LEADERBOARD_URL,
                    'api_url': API_URL,
                    'generated_at': generated,
                    'scoring': SCORING_URL,
                    'paper': PAPER_URL,
                    'sort_key': payload.get('sort_key'),
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='clawbench',
            version='unknown',
            additional_details=_details(
                registry.harness('clawbench').provenance('harness')
            ),
        ),
        model_info=ModelInfo(
            name=model_name,
            id=f'{developer_slug}/{model_slug}',
            developer=developer.canonical_id or family,
            additional_details=_details(
                {
                    'deployment_type': 'externally_managed',
                    'model_availability': MODEL_AVAILABILITY_BY_DEVELOPER.get(
                        family, 'unknown'
                    ),
                    'model_id_verified': 'false',
                    'model_id_source': 'leaderboard_labels',
                    'agent_name': harness,
                    **developer.provenance('developer'),
                }
            ),
        ),
        evaluation_results=results,
    )
    return log, developer_slug, model_slug


def convert_payload(
    payload: dict[str, Any],
    output_dir: Path,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every published row; account for the rest."""
    timestamp = retrieved_timestamp or str(time.time())
    registry = registry if registry is not None else registry_mod.Registry()
    rows = leaderboard_rows(payload)

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    for index, row in enumerate(rows, start=1):
        source_ref = f'leaderboard row {index}'
        if not isinstance(row, dict):
            failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason='leaderboard row is not an object',
                )
            )
            continue
        if row.get('partial'):
            # A run the leaderboard itself marks as incomplete is reported,
            # but it does not fail the refresh.
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=source_ref,
                    reason='row is marked partial',
                    source_record=row,
                )
            )
            continue
        try:
            log, developer_slug, model_slug = convert_row(
                row, payload, timestamp, registry
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=EvaluationLog.model_validate(log.model_dump()),
                    base_dir=output_dir,
                    developer=developer_slug,
                    model_name=model_slug,
                )
            )
        except Exception as error:
            failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason=str(error),
                    source_record=row,
                )
            )
    if not outputs and not failures and not exclusions:
        failures.append(
            SourceRecordFailure(
                source_ref='ClawBench leaderboard',
                reason='converted 0 source records',
            )
        )
    return SourceConversionResult(
        source_name='ClawBench leaderboard',
        total_records=len(rows),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the ClawBench leaderboard.',
    )
    parser.add_argument(
        '--url',
        default=API_URL,
        help=f'Leaderboard JSON (default: {API_URL}).',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved leaderboard payload instead of fetching.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the fetched leaderboard payload outside --output-dir.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(OUTPUT_DIR),
        help=f'Collection directory (default: {OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--failure-report',
        type=Path,
        help=(
            'Write rejected source rows and reasons here. Defaults beside '
            '--output-dir when any row fails.'
        ),
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Skip eval-card-registry lookups and keep the source spellings.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry for values the snapshot lacks.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help=(
            'Print a token for the current leaderboard state and exit, so the '
            'scheduler can skip a run whose source has not changed.'
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input_json is not None:
        payload = load_payload(args.input_json)
    else:
        payload = fetch_payload(args.url)
    if args.emit_source_version:
        print(source_version(payload))
        return 0
    if args.save_raw_json is not None and is_subpath(
        args.save_raw_json, args.output_dir
    ):
        raise SystemExit(
            '--save-raw-json must point outside --output-dir so the '
            'validator cannot mistake source JSON for evaluation data'
        )
    if args.input_json is None:
        save_payload(payload, args.save_raw_json)

    registry = registry_mod.Registry(
        enabled=not args.no_registry_resolve,
        live=args.registry_live,
    )
    result = convert_payload(payload, args.output_dir, registry=registry)
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f'Generated {len(paths)} files in {args.output_dir}/')
    for exclusion in result.exclusions:
        print(f'Excluded {exclusion.source_ref}: {exclusion.reason}')
    if result.failures or result.exclusions:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Failure report: {report_path}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

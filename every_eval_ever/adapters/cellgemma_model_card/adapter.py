"""Convert the CellGemma model card's benchmark table into an EEE aggregate log.

Source: the "Benchmark Results" table of https://huggingface.co/google/cellgemma-e4b
(model card, pinned to revision ``CARD_REVISION``). Google DeepMind reports
Pearson delta for CellGemma on 32 held-out splits of 10 public perturbation
datasets, each next to a mean-shift baseline. This is a first-party,
documentation-only source: the card publishes no per-cell predictions.

Usage:
    uv run python -m every_eval_ever.adapters.cellgemma_model_card.adapter \\
        --output-dir /tmp/eee-cellgemma/data/cellgemma-model-card
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import requests

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    GenerationArgs,
    GenerationConfig,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataPrivate,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordFailure,
    raw_capture,
    require_finite_number,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.io import (
    datastore_path_components,
    default_failure_report_path,
)

COLLECTION = 'cellgemma-model-card'
MODEL_ID = 'google/cellgemma-e4b'
CARD_REVISION = '6212145e0131d3744171739ea5232afc6aaa7c76'
CARD_URL = f'https://huggingface.co/{MODEL_ID}'
CARD_RAW_URL = f'{CARD_URL}/raw/{CARD_REVISION}/README.md'
# Date of the pinned card revision, 2026-12-01T13:21:17Z (the public release);
# the card gives no evaluation date, so this is the proxy.
RELEASE_EPOCH = '1796131277'
EXPECTED_ROWS = 32
USER_AGENT = 'every-eval-ever-cellgemma-model-card-adapter'

# "| Tahoe | Unseen Pert./Cell | 0.76 ± 0.01 | 0.56 ± 0.02 |"
ROW_RE = re.compile(
    r'^\|\s*(?P<dataset>[^|]+?)\s*\|\s*(?P<split>[^|]+?)\s*\|'
    r'\s*(?P<score>-?\d+(?:\.\d+)?)\s*±\s*(?P<pm>\d+(?:\.\d+)?)\s*\|'
    r'\s*(?P<base>-?\d+(?:\.\d+)?)\s*±\s*(?P<base_pm>\d+(?:\.\d+)?)\s*\|\s*$'
)


def _slug(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', value.lower()).strip('_')


def fetch_card(input_file: Path | None) -> str:
    """Return the pinned model card text, from disk or the Hub."""
    if input_file is not None:
        return input_file.read_text(encoding='utf-8-sig')
    resp = requests.get(
        CARD_RAW_URL, headers={'User-Agent': USER_AGENT}, timeout=60
    )
    resp.raise_for_status()
    raw_capture.record(
        url=CARD_RAW_URL, content=resp.content, content_type='text/markdown'
    )
    return resp.content.decode('utf-8-sig')


def parse_table(card: str) -> list[dict[str, str]]:
    """Parse the rows of the "Benchmark Results" table."""
    start = card.index('## Benchmark Results')
    end = card.index('\n## ', start + 1)
    rows = []
    for line in card[start:end].splitlines():
        match = ROW_RE.match(line.strip())
        if match:
            rows.append(match.groupdict())
    return rows


def _result(row: dict[str, str]) -> EvaluationResult:
    name = f'cellgemma_report.{_slug(row["dataset"])}.{_slug(row["split"])}'
    return EvaluationResult(
        evaluation_result_id=name,
        evaluation_name=name,
        source_data=SourceDataPrivate(
            dataset_name=row['dataset'],
            source_type='other',
            additional_details={
                'split': row['split'],
                'described_in': f'{CARD_URL}#model-data',
                'card_revision': CARD_REVISION,
            },
        ),
        evaluation_timestamp=RELEASE_EPOCH,
        metric_config=MetricConfig(
            evaluation_description=(
                'Pearson correlation between predicted and observed '
                'expression change from control (Pearson delta), as reported '
                'in the CellGemma model card.'
            ),
            metric_id='pearson-delta',
            metric_name='Pearson delta',
            metric_kind='correlation',
            metric_unit='coefficient',
            lower_is_better=False,
            score_type='continuous',
            min_score=-1.0,
            max_score=1.0,
        ),
        score_details=ScoreDetails(
            score=require_finite_number(float(row['score']), name),
            # The card prints "x ± y" without saying whether y is a standard
            # deviation, a standard error or an interval half-width, so it is
            # kept as text rather than mapped to a typed uncertainty field.
            details={
                'reported_plus_minus': row['pm'],
                'mean_shift_baseline': row['base'],
                'mean_shift_baseline_plus_minus': row['base_pm'],
            },
        ),
        generation_config=GenerationConfig(
            generation_args=GenerationArgs(temperature=0.7, max_tokens=8192),
            additional_details={
                'do_sample': 'true',
                'stage_2': 'dataset-specific ExpressionDecoder',
            },
        ),
    )


def convert(
    card: str, output_dir: Path, retrieved: str
) -> SourceConversionResult:
    """Convert the card's table into one EvaluationLog for CellGemma."""
    rows = parse_table(card)
    failures: list[SourceRecordFailure] = []
    results: list[EvaluationResult] = []
    for row in rows:
        try:
            results.append(_result(row))
        except ValueError as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'{row["dataset"]} / {row["split"]}',
                    reason=str(exc),
                    source_record=row,
                )
            )
    if len(rows) != EXPECTED_ROWS:
        failures.append(
            SourceRecordFailure(
                source_ref='Benchmark Results table',
                reason=f'parsed {len(rows)} rows, expected {EXPECTED_ROWS}',
                source_record={'rows': len(rows)},
            )
        )
    _, dev_dir, model_dir = datastore_path_components(
        COLLECTION, MODEL_ID, 'google'
    )
    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=f'{COLLECTION}/{MODEL_ID}/{CARD_REVISION[:12]}',
        evaluation_timestamp=RELEASE_EPOCH,
        retrieved_timestamp=retrieved,
        source_metadata=SourceMetadata(
            source_name='CellGemma model card',
            source_type='documentation',
            source_organization_name='Google DeepMind',
            source_organization_url=CARD_URL,
            evaluator_relationship='first_party',
            additional_details={
                'card_url': CARD_URL,
                'card_revision': CARD_REVISION,
                'section': 'Benchmark Results',
            },
        ),
        eval_library=EvalLibrary(name='unknown', version='unknown'),
        model_info=ModelInfo(
            name='CellGemma E4B',
            id=MODEL_ID,
            developer='google',
            additional_details={
                'deployment_type': 'self_deployed',
                'model_availability': 'open_weights',
                'base_model': 'google/gemma-4-E4B-it',
                'model_registry_strategy': 'live_exact',
                'model_registry_resolved_on': '2026-12-20',
            },
        ),
        evaluation_results=results,
    )
    records = (
        [
            EvaluationLogOutput(
                eval_log=log,
                base_dir=output_dir,
                developer=dev_dir,
                model_name=model_dir,
            )
        ]
        if results
        else []
    )
    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=1,
        records=records,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the CellGemma model-card adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('/tmp/eee-cellgemma/data') / COLLECTION,
        help='Directory to write data/cellgemma-model-card/<dev>/<model>/.',
    )
    parser.add_argument(
        '--input-file',
        type=Path,
        help='Read a saved copy of the model card instead of the Hub.',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the pinned model card revision and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Load the pinned model card, convert, and publish the EEE log."""
    if args.emit_source_version:
        print(f'{COLLECTION}:{CARD_REVISION}')
        return []
    result = convert(
        fetch_card(args.input_file), args.output_dir, str(time.time())
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: '
        f'{sum(len(r.eval_log.evaluation_results) for r in result.records)} '
        f'results in {len(paths)} records, {len(result.failures)} failures'
    )
    if result.failures:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'failure report: {report}')
        result.raise_if_incomplete()
    return paths


if __name__ == '__main__':
    run(parse_args())

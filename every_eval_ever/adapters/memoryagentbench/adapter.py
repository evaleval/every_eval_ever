"""Convert the FactConsolidation long-context scores in arXiv v4 Table 3."""

from __future__ import annotations

import argparse
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataHf,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    FetchError,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    SourceRecordsError,
    default_failure_report_path,
    require_finite_number,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.fetch import fetch_text

COLLECTION = 'memoryagentbench'
ARXIV_ID = '2507.05257v4'
PAPER_HTML_URL = f'https://arxiv.org/html/{ARXIV_ID}'
TABLE_ANCHOR = 'S4.T3'
TABLE_URL = f'{PAPER_HTML_URL}#{TABLE_ANCHOR}'
TABLE_ID = f'{TABLE_ANCHOR}.2.1'
AGENT_GROUP = 'Long-Context Agents'
NEXT_AGENT_GROUP = 'Simple RAG Agents'
REFERENCE_ROW = 'GPT-4o-mini'
REFERENCE_MODEL = 'GPT-4o-mini (128K)'
HF_DATASET = 'ai-hyz/MemoryAgentBench'
HARNESS_URL = 'https://github.com/HUST-AI-HYZ/MemoryAgentBench'
CONFIG_COMMIT = '455306dcabc3842526eb83cd4e225e5d486c5c5d'
CONFIG_URL = (
    f'{HARNESS_URL}/blob/{CONFIG_COMMIT}/configs/agent_conf/Long_Context_Agents'
)
BENCHMARK_REGISTRY_PR = (
    'https://github.com/evaleval/eval-entity-registry/pull/141'
)
REGISTRY_REVISION = '32f85c7f3972728ec20ce38b54ca70360076afdb'

# The keys are the actual table labels, including their configuration.
MODELS = {
    'GPT-4o (128K)': 'openai/gpt-4o',
    'GPT-4o-mini (128K)': 'openai/gpt-4o-mini',
    'Claude-3.7-Sonnet (200K)': 'anthropic/claude-3-7-sonnet-20250219',
    'GPT-5-mini (400K)': 'openai/gpt-5-mini',
    'GPT-4.1-mini (1M)': 'openai/gpt-4.1-mini',
    'Gemini-2.0-Flash (1M)': 'google/gemini-2.0-flash',
}
TASKS = {
    'FC-SH': 'memoryagentbench-factcon-sh',
    'FC-MH': 'memoryagentbench-factcon-mh',
}


class _TableParser(HTMLParser):
    """Read rows from the pinned LaTeXML table, including blank cells."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self.table_count = 0
        self.in_table = False
        self.row: list[str] | None = None
        self.cell: list[str] | None = None

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag == 'table' and dict(attrs).get('id') == TABLE_ID:
            self.table_count += 1
            self.in_table = True
        elif self.in_table and tag == 'tr':
            self.row = []
        elif self.row is not None and tag in ('td', 'th'):
            self.cell = []

    def handle_endtag(self, tag: str) -> None:
        if (
            self.cell is not None
            and self.row is not None
            and tag in ('td', 'th')
        ):
            self.row.append(' '.join(''.join(self.cell).split()))
            self.cell = None
        elif self.row is not None and tag == 'tr':
            self.rows.append(self.row)
            self.row = None
        elif self.in_table and tag == 'table':
            self.in_table = False

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell.append(data)


def parse_paper_html(html: str) -> list[list[str]]:
    """Extract the rows of arXiv v4 Table 3 from its pinned HTML table ID."""
    parser = _TableParser()
    parser.feed(html)
    parser.close()
    if parser.table_count != 1 or not parser.rows:
        raise ValueError('Expected one nonempty MemoryAgentBench v4 Table 3')
    return parser.rows


def _result(column: str, reported_score: str) -> EvaluationResult:
    benchmark = TASKS[column]
    score = require_finite_number(reported_score, column)
    if not 0 <= score <= 100:
        raise ValueError(
            f'{column} score {reported_score!r} is outside [0, 100]'
        )
    return EvaluationResult(
        evaluation_name=benchmark,
        evaluation_result_id=benchmark,
        source_data=SourceDataHf(
            dataset_name=COLLECTION,
            source_type='hf_dataset',
            hf_repo=HF_DATASET,
            hf_split='Conflict_Resolution',
        ),
        metric_config=MetricConfig(
            metric_id='accuracy',
            metric_name='Accuracy',
            metric_parameters={'scorer': 'Substring Exact Match (SubEM)'},
            metric_kind='accuracy',
            metric_unit='proportion',
            lower_is_better=False,
            score_type='continuous',
            min_score=0.0,
            max_score=1.0,
            additional_details={
                'canonical_rescale_factor': '0.01',
                'canonical_rescale_reason': 'Table 3 reports percent accuracy and the registry expects a proportion.',
            },
        ),
        score_details=ScoreDetails(
            score=score / 100,
            details={
                'source_column': column,
                'reported_score': reported_score,
                'reported_unit': 'percent',
            },
        ),
    )


def _make_record(
    label: str,
    results: list[EvaluationResult],
    output_dir: Path,
    retrieved_timestamp: str,
) -> EvaluationLogOutput:
    model_id = MODELS[label]
    developer, model_name = model_id.split('/')
    context_window = label.rsplit(' (', 1)[1].removesuffix(')')
    details = {
        'source_model_label': label,
        'source_context_window': context_window,
        'deployment_type': 'externally_managed',
        'model_availability': 'closed_weights',
        'model_identity_basis': 'reproduction_config_api_alias',
    }
    if model_name == 'gpt-5-mini':
        details['model_identity_basis'] = 'paper_model_label'
    else:
        details['reproduction_config_url'] = (
            f'{CONFIG_URL}/Long_context_agent_{model_name}.yaml'
        )
    if model_name == 'claude-3-7-sonnet-20250219':
        details['model_identity_basis'] = 'reproduction_config_snapshot'

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=f'{COLLECTION}/{label}/{ARXIV_ID}-table-3',
        retrieved_timestamp=retrieved_timestamp,
        source_metadata=SourceMetadata(
            source_name='MemoryAgentBench',
            source_type='documentation',
            source_organization_name='University of California, San Diego',
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details={
                'paper_url': TABLE_URL,
                'arxiv_id': ARXIV_ID,
                'paper_table': '3',
                'agent_group': AGENT_GROUP,
                'benchmark_registry_pr': BENCHMARK_REGISTRY_PR,
                'model_metric_registry_revision': REGISTRY_REVISION,
            },
        ),
        eval_library=EvalLibrary(
            name=COLLECTION,
            version='unknown',
            additional_details={'code_url': HARNESS_URL},
        ),
        model_info=ModelInfo(
            name=label,
            id=model_id,
            developer=developer,
            additional_details=details,
        ),
        evaluation_results=results,
    )
    return EvaluationLogOutput(log, output_dir, developer, model_name)


def convert_html(
    html: str, output_dir: Path, *, retrieved_timestamp: str
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert only the expected long-context rows and report source problems."""
    try:
        rows = parse_paper_html(html)
        (header,) = [row for row in rows if row and row[0] == 'Agent Type']
        if any(header.count(column) != 1 for column in TASKS):
            raise ValueError('Expected unique FC-SH and FC-MH header cells')
        columns = {column: header.index(column) for column in TASKS}
        (start,) = [i for i, row in enumerate(rows) if row == [AGENT_GROUP]]
        (end,) = [i for i, row in enumerate(rows) if row == [NEXT_AGENT_GROUP]]
        if not rows.index(header) < start < end:
            raise ValueError('Unexpected ordering of header and agent groups')
    except ValueError as exc:
        return SourceConversionResult(
            COLLECTION,
            0,
            [],
            [SourceRecordFailure(TABLE_URL, f'Invalid Table 3 layout: {exc}')],
        )

    scoped_rows = rows[start + 1 : end]
    outputs = []
    failures = []
    exclusions = []
    expected = MODELS.keys() | {REFERENCE_ROW}
    seen = set()
    reference = None
    model_scores = None
    for row_index, row in enumerate(scoped_rows, start=start + 2):
        label = row[0] if row else ''
        source_ref = f'{TABLE_URL} row {row_index}'
        try:
            if label not in expected:
                raise ValueError(f'Unmapped long-context model {label!r}')
            if label in seen:
                raise ValueError(f'Duplicate long-context model {label!r}')
            seen.add(label)
            if len(row) != len(header):
                raise ValueError(f'Expected {len(header)} cells for {label!r}')
            results = [
                _result(column, row[index]) for column, index in columns.items()
            ]
            if label == REFERENCE_ROW:
                reference = (source_ref, row, results)
                continue
            if label == REFERENCE_MODEL:
                model_scores = [r.score_details.score for r in results]
            outputs.append(
                _make_record(label, results, output_dir, retrieved_timestamp)
            )
        except ValueError as exc:
            failures.append(SourceRecordFailure(source_ref, str(exc), row))

    if reference is not None:
        source_ref, row, results = reference
        if [r.score_details.score for r in results] != model_scores:
            failures.append(
                SourceRecordFailure(
                    source_ref,
                    f'Cannot verify {REFERENCE_ROW} scores against {REFERENCE_MODEL}',
                    row,
                )
            )
        else:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref,
                    f'Unqualified {REFERENCE_ROW} reference row repeats both {REFERENCE_MODEL} scores',
                    row,
                )
            )

    for label in sorted(expected - seen):
        failures.append(
            SourceRecordFailure(
                TABLE_URL, f'Missing long-context model {label!r}'
            )
        )

    return SourceConversionResult(
        COLLECTION, len(scoped_rows), outputs, failures, exclusions
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('/tmp/eee-memoryagentbench/data') / COLLECTION,
        help='Collection directory for the generated aggregate records.',
    )
    parser.add_argument(
        '--input-html',
        type=Path,
        help='Replay a saved copy of the arXiv v4 HTML without network access.',
    )
    parser.add_argument(
        '--failure-report',
        type=Path,
        help='Write the conversion accounting report outside the data tree.',
    )
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    data_root = next((p for p in output.parents if p.name == 'data'), output)
    report = (
        args.failure_report or default_failure_report_path(args.output_dir)
    ).resolve()
    if report.is_relative_to(data_root):
        parser.error('--failure-report must be outside the data tree')
    if args.input_html and report == args.input_html.resolve():
        parser.error('--failure-report cannot overwrite --input-html')
    return args


def run(args: argparse.Namespace) -> list[Path]:
    """Read the paper, convert Table 3 and atomically publish a complete batch."""
    html = (
        args.input_html.read_text(encoding='utf-8')
        if args.input_html
        else fetch_text(PAPER_HTML_URL)
    )
    result = convert_html(
        html, args.output_dir, retrieved_timestamp=str(time.time())
    )
    if result.failures or result.exclusions:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Source accounting: {report}')
    result.raise_if_incomplete()
    paths = save_evaluation_logs(result.records)
    print(f'Wrote {len(paths)} {COLLECTION} logs to {args.output_dir}')
    return paths


def main() -> None:
    try:
        run(parse_args())
    except (FetchError, OSError, SourceRecordsError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()

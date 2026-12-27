"""Convert the MLE-bench leaderboard to the EvalEval schema.

Data source:
- MLE-bench: https://github.com/openai/mle-bench (MIT)
- The leaderboard tables in its README.md, read at a pinned commit.

MLE-bench gives an ML-engineering agent 75 Kaggle competitions, split by
difficulty into Low (22, also called Lite), Medium (38) and High (15). A run
scores a medal on a competition when its submission would have placed in a
medal position. The leaderboard reports, for every agent and model, the
percentage of competitions with any medal on each split and on all 75, as the
mean and standard error of the mean over at least three seeds.

Each table row becomes one ``EvaluationLog`` with four results (Low, Medium,
High, All), each with its standard error. Rows of the README's second table,
which the maintainers mark as not directly comparable, are converted too and
labelled with that table and its note. A row whose models cannot be named as
one model (an ensemble, an undisclosed model, several models) is reported as
a failure rather than attributed to one of them.

Usage:
    uv run python -m every_eval_ever.adapters.mle_bench.adapter
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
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
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordFailure,
    default_failure_report_path,
    fetch_json,
    get_developer,
    raw_capture,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod

REPO = 'openai/mle-bench'
REPO_URL = f'https://github.com/{REPO}'
COMMITS_API = f'https://api.github.com/repos/{REPO}/commits'
RAW_BASE = f'https://raw.githubusercontent.com/{REPO}'
PAPER_URL = 'https://arxiv.org/abs/2410.07095'

#: One collection for this source (fields.md §collection).
COLLECTION = 'mle-bench'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'

#: Leaderboard column -> (result suffix, competitions in the split).
SPLITS = {
    'Low == Lite (%)': ('low', 22),
    'Medium (%)': ('medium', 38),
    'High (%)': ('high', 15),
    'All (%)': ('all', 75),
}
#: The two tables, by the heading that precedes each.
TABLES = {
    '## Leaderboard': 'main',
    '### Additional Leaderboard Submissions': 'additional',
}

#: Whether an organization published weights for the model lines on this
#: leaderboard, keyed by the developer namespace ``get_developer`` returns.
#: The source states neither deployment axis; only families whose frontier
#: lines are API-only are listed, anything else is ``unknown``.
MODEL_AVAILABILITY_BY_DEVELOPER = {
    'anthropic': 'closed_weights',
    'google': 'closed_weights',
    'openai': 'closed_weights',
    'xai': 'closed_weights',
}

_LINK = re.compile(r'\[([^\]]*)\]\(([^)]*)\)')
_FOOTNOTE = re.compile(r'\[\^(\w+)\]')
_SCORE = re.compile(r'^\s*([0-9.]+)\s*±\s*([0-9.]+)\s*$')


def slugify(value: str) -> str:
    """Lowercase a display name into an id component, keeping dots."""
    return sanitize_filename(value.strip().lower().replace(' ', '-'))


def _details(values: dict[str, Any]) -> dict[str, str]:
    """Stringify a detail map; EEE string-maps reject non-strings."""
    return {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in values.items()
        if value not in (None, '', [])
    }


def _clean(cell: str) -> tuple[str, list[str], list[str]]:
    """Cell text without markdown, plus the footnote ids and link urls it had."""
    footnotes = _FOOTNOTE.findall(cell)
    links = [url for _, url in _LINK.findall(cell)]
    text = _FOOTNOTE.sub('', cell)
    text = _LINK.sub(r'\1', text)
    text = re.sub(r'<br\s*/?>', ' ', text)
    return ' '.join(text.split()), footnotes, links


def parse_footnotes(readme: str) -> dict[str, str]:
    """The README's footnote definitions, joined across continuation lines."""
    notes: dict[str, str] = {}
    current = None
    for line in readme.splitlines():
        match = re.match(r'^\[\^(\w+)\]:\s*(.*)$', line)
        if match:
            current = match.group(1)
            notes[current] = match.group(2).strip()
        elif current and line.startswith('    '):
            notes[current] += ' ' + line.strip()
        else:
            current = None
    return notes


def parse_tables(readme: str) -> list[dict[str, Any]]:
    """Every leaderboard row, as {table, cells{column: raw cell}}."""
    rows: list[dict[str, Any]] = []
    table = None
    header: list[str] | None = None
    for line in readme.splitlines():
        stripped = line.strip()
        if stripped in TABLES:
            table, header = TABLES[stripped], None
            continue
        if stripped.startswith('#'):
            table, header = None, None
            continue
        if table is None or not stripped.startswith('|'):
            continue
        cells = [c.strip() for c in stripped.strip('|').split('|')]
        if header is None:
            header = cells
            continue
        if set(''.join(cells)) <= set('-: '):
            continue
        if len(cells) != len(header):
            rows.append({'table': table, 'cells': None, 'raw': stripped})
            continue
        rows.append(
            {'table': table, 'cells': dict(zip(header, cells)), 'raw': stripped}
        )
    return rows


def resolve_commit(ref: str) -> str:
    """Resolve a branch, tag or sha to the commit that last changed the README."""
    payload = fetch_json(
        f'{COMMITS_API}?sha={ref}&path=README.md&per_page=1',
        headers={'Accept': 'application/vnd.github+json'},
    )
    if not isinstance(payload, list) or not payload:
        raise ValueError(f'no commit touches README.md at ref {ref!r}')
    return require_identity(payload[0].get('sha'), 'commit sha')


def fetch_readme(commit: str) -> str:
    url = f'{RAW_BASE}/{commit}/README.md'
    with urllib.request.urlopen(url, timeout=60) as response:
        body = response.read()
    raw_capture.record(url=url, content=body, content_type='text/markdown')
    return body.decode('utf-8')


def source_version(readme: str) -> str:
    """A token that changes exactly when the leaderboard rows change."""
    import hashlib

    rows = [row['raw'] for row in parse_tables(readme)]
    digest = hashlib.sha256('\n'.join(rows).encode('utf-8')).hexdigest()
    return f'{len(rows)}:{digest[:16]}'


def _score(cell: str, column: str) -> tuple[float, float, list[str]]:
    text, footnotes, _ = _clean(cell)
    match = _SCORE.match(text)
    if not match:
        raise ValueError(f'{column}: cannot read {cell!r} as "mean ± SEM"')
    mean, sem = float(match.group(1)), float(match.group(2))
    if not 0.0 <= mean <= 100.0 or sem < 0.0:
        raise ValueError(
            f'{column}: {mean} ± {sem} is not a percentage and SEM'
        )
    return mean, sem, footnotes


def _model_name(cell: str) -> tuple[str, str | None]:
    """The one model a row ran and any setting in brackets after it.

    Raises ValueError when the row names several models or none.
    """
    text, _, _ = _clean(cell)
    lowered = text.lower()
    if not text or lowered in {'undisclosed', 'unknown'}:
        raise ValueError(f'the row does not name its model ({text!r})')
    if lowered.startswith('ensemble') or any(
        sep in text for sep in (' + ', ',', ' and ')
    ):
        raise ValueError(
            f'the row ran several models ({text!r}); none is attributed'
        )
    setting = None
    bracket = re.match(r'^(.*?)\s*\((.*)\)\s*$', text)
    if bracket:
        text, setting = bracket.group(1).strip(), bracket.group(2).strip()
    if '/' in text:
        raise ValueError(f'cannot read {text!r} as one model name')
    return text, setting


def _metric_config() -> MetricConfig:
    return MetricConfig(
        evaluation_description=(
            'Percentage of competitions where the run would have won any '
            'medal, mean over at least three seeds'
        ),
        metric_id='mle-bench.any_medal_percentage',
        metric_name='any medal percentage',
        metric_kind='pass_rate',
        metric_unit='percent',
        lower_is_better=False,
        score_type=ScoreType.continuous,
        min_score=0.0,
        max_score=100.0,
    )


def convert_row(
    row: dict[str, Any],
    footnotes: dict[str, str],
    commit: str,
    retrieved_timestamp: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    cells = row['cells']
    if cells is None:
        raise ValueError('row does not have the table header columns')
    agent, _, agent_links = _clean(cells.get('Agent', ''))
    agent = require_identity(agent, 'agent')
    model_name, model_setting = _model_name(cells.get('LLM(s) used', ''))
    _, model_notes, _ = _clean(cells.get('LLM(s) used', ''))
    date = require_identity(_clean(cells.get('Date', ''))[0], 'date')
    hours = _clean(cells.get('Running Time (hours)', ''))[0]
    note_text, _, note_links = _clean(cells.get('Notes', ''))

    family = get_developer(model_name.lower())
    developer = registry.org(family)
    developer_slug = slugify(developer.canonical_id or family)
    model_slug = slugify(model_name)
    evaluation_id = '/'.join(
        (
            COLLECTION,
            '__'.join(
                part
                for part in (
                    slugify(agent),
                    model_slug,
                    slugify(model_setting or ''),
                )
                if part
            ),
            f'{date}@{commit[:12]}',
        )
    )
    source_data = SourceDataUrl(
        dataset_name=COLLECTION,
        source_type='url',
        url=[REPO_URL],
        additional_details=_details(
            {'paper': PAPER_URL, 'readme_commit': commit}
        ),
    )
    generation_config = GenerationConfig(
        generation_args=GenerationArgs(),
        additional_details=_details(
            {
                'agent_name': agent,
                'agent_url': agent_links[0] if agent_links else None,
                'model_setting': model_setting,
                'running_time_hours': hours,
            }
        ),
    )
    results = []
    for column, (suffix, competitions) in SPLITS.items():
        mean, sem, notes = _score(cells.get(column, ''), column)
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{evaluation_id}#{suffix}',
                evaluation_name=f'{COLLECTION}.{suffix}',
                source_data=source_data,
                evaluation_timestamp=date,
                metric_config=_metric_config(),
                score_details=ScoreDetails(
                    score=mean,
                    uncertainty=Uncertainty(
                        standard_error=StandardError(
                            value=sem,
                            method='standard error of the mean over seeds',
                        ),
                    ),
                    details=_details(
                        {
                            'split': suffix,
                            'competitions': competitions,
                            'notes': [footnotes.get(n, n) for n in notes],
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
        evaluation_timestamp=date,
        source_metadata=SourceMetadata(
            source_name='MLE-bench leaderboard',
            source_type='documentation',
            source_organization_name='OpenAI (MLE-bench)',
            source_organization_url=REPO_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': f'{REPO_URL}/blob/{commit}/README.md#leaderboard',
                    'readme_commit': commit,
                    'table': row['table'],
                    'table_note': note_text,
                    'table_note_url': note_links[0] if note_links else None,
                    'source_code_available': _clean(
                        cells.get('Source Code Available', '')
                    )[0],
                    'grading_reports_available': _clean(
                        cells.get('Grading Reports Available', '')
                    )[0],
                    'model_notes': [footnotes.get(n, n) for n in model_notes],
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='mle-bench',
            version='unknown',
            additional_details=_details(
                registry.harness('mle-bench').provenance('harness')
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
                    'agent_name': agent,
                    **developer.provenance('developer'),
                }
            ),
        ),
        evaluation_results=results,
    )
    return log, developer_slug, model_slug


def convert_readme(
    readme: str,
    output_dir: Path,
    commit: str,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every leaderboard row; account for the rest."""
    timestamp = retrieved_timestamp or str(time.time())
    registry = registry if registry is not None else registry_mod.Registry()
    footnotes = parse_footnotes(readme)
    rows = parse_tables(readme)
    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    for index, row in enumerate(rows, start=1):
        source_ref = f'{row["table"]} table row {index}'
        try:
            log, developer_slug, model_slug = convert_row(
                row, footnotes, commit, timestamp, registry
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
                    source_record={'table': row['table'], 'row': row['raw']},
                )
            )
    if not rows:
        failures.append(
            SourceRecordFailure(
                source_ref='MLE-bench README',
                reason='no leaderboard rows found',
            )
        )
    return SourceConversionResult(
        source_name='MLE-bench leaderboard',
        total_records=len(rows),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the MLE-bench leaderboard.'
    )
    parser.add_argument(
        '--ref',
        default='main',
        help=(
            'Branch, tag or commit of openai/mle-bench to read (default: '
            'main), resolved to the commit that last changed README.md.'
        ),
    )
    parser.add_argument(
        '--input-md',
        type=Path,
        help='Replay a saved README.md instead of fetching.',
    )
    parser.add_argument(
        '--commit',
        help='The commit the --input-md file was read at; required with it.',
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
        help='Write rejected rows and reasons here (default: beside --output-dir).',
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
        help='Print a token for the current leaderboard and exit.',
    )
    args = parser.parse_args(argv)
    if args.input_md is not None and not args.commit:
        parser.error('--input-md needs --commit')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input_md is not None:
        commit = args.commit
        readme = args.input_md.read_text(encoding='utf-8')
    else:
        commit = resolve_commit(args.ref)
        readme = fetch_readme(commit)
    if args.emit_source_version:
        print(source_version(readme))
        return 0
    registry = registry_mod.Registry(
        enabled=not args.no_registry_resolve, live=args.registry_live
    )
    result = convert_readme(readme, args.output_dir, commit, registry=registry)
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f'Generated {len(paths)} files in {args.output_dir}/')
    if result.failures:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Failure report: {report_path}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

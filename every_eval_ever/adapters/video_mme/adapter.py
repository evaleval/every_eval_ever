"""Convert the official Video-MME leaderboard to the Every Eval Ever schema.

Data source:
- Leaderboard: https://video-mme.github.io/home_page.html
- Raw HTML: https://raw.githubusercontent.com/Video-MME/video-mme.github.io/main/home_page.html
- Paper: https://arxiv.org/abs/2405.21075 (CVPR 2025)
- Dataset: https://huggingface.co/datasets/lmms-lab/Video-MME (test split)

One ``EvaluationLog`` per model entry in the ``id="results"`` leaderboard table
of ``home_page.html``. Each row reports up to 8 multiple-choice QA accuracies on
the source's exact 0-100 percent scale across overall (n=2700), short (n=900),
medium (n=900), and long (n=900) videos, both without subtitles (``w/o subs``)
and with subtitles (``w subs``).

Non-model reference rows (e.g. ``Human``, ``Random``) are recorded in
``SourceConversionResult.exclusions``.

Usage:
    uv run python -m every_eval_ever.adapters.video_mme.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataHf,
    SourceMetadata,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    require_finite_number,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod
from every_eval_ever.helpers.fetch import fetch_text

COLLECTION = 'video-mme'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
SITE_URL = 'https://video-mme.github.io/home_page.html'
DATA_URL = (
    'https://raw.githubusercontent.com/'
    'Video-MME/video-mme.github.io/main/home_page.html'
)
PAPER_URL = 'https://arxiv.org/abs/2405.21075'
HF_REPO = 'lmms-lab/Video-MME'

OVERALL_SAMPLE_COUNT = 2700
DURATION_SAMPLE_COUNT = 900

EXPECTED_HEADER_ROW_0: tuple[str, ...] = (
    '#',
    'Model',
    'LLM Params',
    'Frames',
    'Date',
    'Overall (%)',
    'Short Video (%)',
    'Medium Video (%)',
    'Long Video (%)',
)
EXPECTED_HEADER_ROW_1: tuple[str, ...] = (
    'w/o subs',
    'w subs',
    'w/o subs',
    'w subs',
    'w/o subs',
    'w subs',
    'w/o subs',
    'w subs',
)

#: Positional score columns (cell indices 5..12):
#: (col_idx, slice_slug, agg_level, subtitle_mode, description, num_samples)
SCORE_COLUMNS: tuple[tuple[int, str, str, str, str, int], ...] = (
    (
        5,
        'overall.wo_subs',
        'overall',
        'without_subtitles',
        'Video-MME overall multiple-choice accuracy without subtitles',
        OVERALL_SAMPLE_COUNT,
    ),
    (
        6,
        'overall.w_subs',
        'overall',
        'with_subtitles',
        'Video-MME overall multiple-choice accuracy with subtitles',
        OVERALL_SAMPLE_COUNT,
    ),
    (
        7,
        'short.wo_subs',
        'duration:short',
        'without_subtitles',
        'Video-MME short-video (<2 min) accuracy without subtitles',
        DURATION_SAMPLE_COUNT,
    ),
    (
        8,
        'short.w_subs',
        'duration:short',
        'with_subtitles',
        'Video-MME short-video (<2 min) accuracy with subtitles',
        DURATION_SAMPLE_COUNT,
    ),
    (
        9,
        'medium.wo_subs',
        'duration:medium',
        'without_subtitles',
        'Video-MME medium-video (4-15 min) accuracy without subtitles',
        DURATION_SAMPLE_COUNT,
    ),
    (
        10,
        'medium.w_subs',
        'duration:medium',
        'with_subtitles',
        'Video-MME medium-video (4-15 min) accuracy with subtitles',
        DURATION_SAMPLE_COUNT,
    ),
    (
        11,
        'long.wo_subs',
        'duration:long',
        'without_subtitles',
        'Video-MME long-video (30-60 min) accuracy without subtitles',
        DURATION_SAMPLE_COUNT,
    ),
    (
        12,
        'long.w_subs',
        'duration:long',
        'with_subtitles',
        'Video-MME long-video (30-60 min) accuracy with subtitles',
        DURATION_SAMPLE_COUNT,
    ),
)

_MISSING_TOKENS = frozenset({'', '-', '–', '—', 'n/a', 'na', 'none'})
_CLOSED_PARAM_TOKENS = frozenset({'-', '–', '—'})
_NON_MODEL_LABELS = frozenset({'human', 'human performance', 'random'})
_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_FOOTNOTE_RE = re.compile(r'(\d+\*)\s+([^\n<]+)')


def slugify(value: str) -> str:
    """Lowercase a display label into a portable identifier slug."""
    cleaned = re.sub(r'[^a-z0-9._-]+', '-', value.strip().lower()).strip('-')
    return sanitize_filename(cleaned or 'unknown')


def _norm_ws(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def _details(values: dict[str, Any]) -> dict[str, str]:
    return {
        k: v if isinstance(v, str) else json.dumps(v)
        for k, v in values.items()
        if v is not None
    }


def _percent(value: Any, field: str) -> float:
    score = require_finite_number(value, field)
    if not 0.0 <= score <= 100.0:
        raise ValueError(f'{field} must be between 0 and 100, got {value!r}')
    return score


def _is_subpath(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class ParsedCell:
    """Structured content captured from one ``<td>`` or ``<th>`` element."""

    tag: str
    text: str
    main_text: str
    sub_text: str
    sup_texts: tuple[str, ...]
    href: str | None


class _ResultsTableParser(HTMLParser):
    """Extract rows from ``<table id="results">`` and footnote lines after it."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found_table = False
        self._in_table = False
        self._table_depth = 0
        self._in_row = False
        self._cell_tag: str | None = None
        self._in_p = False
        self._in_sup = False
        self._cell_href: str | None = None
        self._all_parts: list[str] = []
        self._main_parts: list[str] = []
        self._p_parts: list[str] = []
        self._sup_parts: list[str] = []
        self._cur_sup_buf: list[str] = []
        self._current_row: list[ParsedCell] = []
        self.rows: list[list[ParsedCell]] = []
        self._after_table = False
        self._after_parts: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attr_map = dict(attrs)
        if tag == 'table':
            if not self._in_table and attr_map.get('id') == 'results':
                self.found_table = True
                self._in_table = True
                self._table_depth = 1
                return
            if self._in_table:
                self._table_depth += 1
                return
        if not self._in_table:
            if self._after_table and tag in {'br', 'p', 'div'}:
                self._after_parts.append('\n')
            return

        if tag == 'tr' and self._table_depth == 1:
            self._in_row = True
            self._current_row = []
        elif self._in_row and tag in {'td', 'th'} and self._cell_tag is None:
            self._cell_tag = tag
            self._in_p = False
            self._in_sup = False
            self._cell_href = None
            self._all_parts = []
            self._main_parts = []
            self._p_parts = []
            self._sup_parts = []
            self._cur_sup_buf = []
        elif self._cell_tag is not None:
            if tag == 'a' and self._cell_href is None and attr_map.get('href'):
                self._cell_href = attr_map['href'].strip()
            elif tag == 'p':
                self._in_p = True
            elif tag == 'sup':
                self._in_sup = True
                self._cur_sup_buf = []
            elif tag == 'br':
                self._all_parts.append(' ')
                if self._in_p:
                    self._p_parts.append(' ')
                elif not self._in_sup:
                    self._main_parts.append(' ')

    def handle_endtag(self, tag: str) -> None:
        if tag == 'table' and self._in_table:
            self._table_depth -= 1
            if self._table_depth == 0:
                self._in_table = False
                self._after_table = True
            return
        if not self._in_table:
            if self._after_table and tag in {'p', 'section'}:
                self._after_parts.append('\n')
            return

        if self._cell_tag is not None:
            if tag == 'p':
                self._in_p = False
            elif tag == 'sup':
                self._in_sup = False
                sup_val = _norm_ws(''.join(self._cur_sup_buf))
                if sup_val:
                    self._sup_parts.append(sup_val)
                self._cur_sup_buf = []
            elif tag == self._cell_tag:
                self._current_row.append(
                    ParsedCell(
                        tag=self._cell_tag,
                        text=_norm_ws(''.join(self._all_parts)),
                        main_text=_norm_ws(''.join(self._main_parts)),
                        sub_text=_norm_ws(''.join(self._p_parts)),
                        sup_texts=tuple(self._sup_parts),
                        href=self._cell_href,
                    )
                )
                self._cell_tag = None
        if tag == 'tr' and self._in_row:
            self._in_row = False
            if self._current_row:
                self.rows.append(self._current_row)

    def handle_data(self, data: str) -> None:
        if self._in_table and self._cell_tag is not None:
            self._all_parts.append(data)
            if self._in_p:
                self._p_parts.append(data)
            elif self._in_sup:
                self._cur_sup_buf.append(data)
            else:
                self._main_parts.append(data)
        elif self._after_table and len(self._after_parts) < 200:
            self._after_parts.append(data)

    def extract_footnotes(self) -> dict[str, str]:
        after_text = ''.join(self._after_parts)
        notes: dict[str, str] = {}
        for match in _FOOTNOTE_RE.finditer(after_text):
            key = match.group(1).strip()
            body = _norm_ws(match.group(2))
            if key and body and key not in notes:
                notes[key] = body
        return notes


def parse_leaderboard_html(html: str) -> dict[str, Any]:
    """Parse ``home_page.html`` into verified header, rows, and footnotes."""
    parser = _ResultsTableParser()
    parser.feed(html)
    parser.close()

    if not parser.found_table:
        raise ValueError(
            'Video-MME HTML is missing <table id="results"> leaderboard table'
        )
    if len(parser.rows) < 3:
        raise ValueError(
            f'Video-MME results table has too few rows ({len(parser.rows)})'
        )

    header0 = tuple(c.text for c in parser.rows[0])
    header1 = tuple(c.text for c in parser.rows[1])
    if header0 != EXPECTED_HEADER_ROW_0 or header1 != EXPECTED_HEADER_ROW_1:
        raise ValueError(
            'Unexpected Video-MME leaderboard header: '
            f'row0={header0!r}, row1={header1!r}'
        )

    footnotes = parser.extract_footnotes()
    entries: list[dict[str, Any]] = []
    for row_idx, cells in enumerate(parser.rows[2:], start=1):
        if len(cells) != 13:
            entries.append(
                {
                    'row_index': row_idx,
                    'malformed_column_count': len(cells),
                    'raw_cells': [c.text for c in cells],
                }
            )
            continue

        model_cell = cells[1]
        model_name = model_cell.main_text or model_cell.text
        organization = model_cell.sub_text
        frames_cell = cells[3]
        frames_clean = frames_cell.main_text or frames_cell.text
        footnote_keys = list(frames_cell.sup_texts)

        scores_raw: dict[str, str] = {}
        for col_idx, slice_slug, *_ in SCORE_COLUMNS:
            scores_raw[slice_slug] = cells[col_idx].text

        entries.append(
            {
                'row_index': row_idx,
                'rank': cells[0].text,
                'model': model_name,
                'organization': organization,
                'model_url': model_cell.href,
                'llm_params': cells[2].text,
                'frames': frames_clean,
                'frames_footnotes': footnote_keys,
                'date': cells[4].text,
                'scores_raw': scores_raw,
            }
        )

    return {'rows': entries, 'footnotes': footnotes}


def fetch_html() -> str:
    """Fetch the live Video-MME ``home_page.html`` from GitHub."""
    return fetch_text(
        DATA_URL,
        headers={'User-Agent': 'every-eval-ever/video-mme-adapter'},
    )


def load_html(path: Path) -> str:
    """Read a saved ``home_page.html`` snapshot from disk."""
    return path.read_text(encoding='utf-8')


def source_version(parsed: dict[str, Any]) -> str:
    """Return an order-independent freshness token for parsed leaderboard rows."""
    canonical_rows = sorted(
        (
            {
                'model': row.get('model'),
                'organization': row.get('organization'),
                'llm_params': row.get('llm_params'),
                'frames': row.get('frames'),
                'date': row.get('date'),
                'scores_raw': row.get('scores_raw'),
            }
            for row in parsed.get('rows') or []
            if isinstance(row, dict)
        ),
        key=lambda r: (
            str(r.get('model') or ''),
            str(r.get('organization') or ''),
            str(r.get('date') or ''),
        ),
    )
    blob = json.dumps(canonical_rows, sort_keys=True).encode('utf-8')
    return f'{len(canonical_rows)}:{hashlib.sha256(blob).hexdigest()[:16]}'


def _is_non_model_row(model_name: str) -> bool:
    return model_name.strip().lower() in _NON_MODEL_LABELS


def _parse_date(raw_date: str) -> str | None:
    cleaned = raw_date.strip()
    if cleaned.lower() in _MISSING_TOKENS:
        return None
    if not _DATE_RE.fullmatch(cleaned):
        raise ValueError(f'date must be YYYY-MM-DD, got {raw_date!r}')
    return cleaned


def convert_row(
    *,
    row: dict[str, Any],
    footnotes: dict[str, str],
    retrieved_ts: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one parsed Video-MME leaderboard row into an EvaluationLog."""
    if 'malformed_column_count' in row:
        raise ValueError(
            f'expected 13 columns, got {row["malformed_column_count"]}'
        )

    model_name = require_identity(row.get('model'), 'model')
    raw_org = require_identity(row.get('organization'), 'organization')
    eval_date = _parse_date(str(row.get('date') or ''))

    # Single-organization rows resolve through the vendored org registry;
    # multi-organization collaborations (e.g. "THU & ByteDance") stay as
    # portable slugs so we never falsely attribute a joint model to one party.
    if '&' in raw_org:
        dev_res = None
        dev_canonical = None
        dev_slug = slugify(raw_org)
        dev_display = raw_org
    else:
        dev_res = registry.org(raw_org)
        dev_canonical = dev_res.canonical_id
        dev_slug = slugify(dev_canonical or raw_org)
        dev_display = dev_canonical or raw_org

    model_slug = slugify(model_name)
    eval_id = f'{COLLECTION}/{dev_slug}/{model_slug}'

    llm_params = str(row.get('llm_params') or '').strip()
    is_closed = llm_params in _CLOSED_PARAM_TOKENS
    deployment_type = 'externally_managed' if is_closed else 'unknown'
    model_availability = 'closed_weights' if is_closed else 'unknown'

    frames_raw = str(row.get('frames') or '').strip() or None
    fn_keys = [k for k in (row.get('frames_footnotes') or []) if k]
    fn_notes = [f'{k} {footnotes[k]}' for k in fn_keys if k in footnotes]

    source_data = SourceDataHf(
        dataset_name=HF_REPO,
        source_type='hf_dataset',
        hf_repo=HF_REPO,
        hf_split='test',
        additional_details=_details(
            {
                'num_videos': 900,
                'num_questions': OVERALL_SAMPLE_COUNT,
            }
        ),
    )

    scores_raw = row.get('scores_raw')
    if not isinstance(scores_raw, dict):
        raise ValueError('row is missing scores_raw mapping')

    results: list[EvaluationResult] = []
    for (
        _,
        slice_slug,
        agg_level,
        subtitle_mode,
        desc,
        num_samples,
    ) in SCORE_COLUMNS:
        raw_val = str(scores_raw.get(slice_slug, '')).strip()
        if raw_val.lower() in _MISSING_TOKENS:
            continue
        score = _percent(raw_val, slice_slug)
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#{slice_slug}',
                evaluation_name=f'{COLLECTION}.{slice_slug}',
                source_data=source_data,
                evaluation_timestamp=eval_date,
                metric_config=MetricConfig(
                    evaluation_description=desc,
                    metric_id='accuracy',
                    metric_name='accuracy',
                    metric_kind='accuracy',
                    metric_unit='percent',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=0.0,
                    max_score=100.0,
                ),
                score_details=ScoreDetails(
                    score=score,
                    details=_details(
                        {
                            'aggregation_level': agg_level,
                            'subtitle_mode': subtitle_mode,
                            'frames_sampling': frames_raw,
                            'frames_footnote': (
                                '; '.join(fn_notes) if fn_notes else None
                            ),
                        }
                    ),
                    uncertainty=Uncertainty(num_samples=num_samples),
                ),
            )
        )

    if not results:
        raise ValueError('row has no reported numeric scores')

    dev_prov = dev_res.provenance('developer') if dev_res is not None else {}
    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=eval_id,
        retrieved_timestamp=retrieved_ts,
        evaluation_timestamp=eval_date,
        source_metadata=SourceMetadata(
            source_name='Video-MME Official Leaderboard',
            source_type='documentation',
            source_organization_name='Video-MME Team',
            source_organization_url='https://video-mme.github.io/',
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': SITE_URL,
                    'source_data_url': DATA_URL,
                    'paper_url': PAPER_URL,
                    'hf_dataset': HF_REPO,
                    'model_reference_url': row.get('model_url'),
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='video-mme',
            version='unknown',
        ),
        model_info=ModelInfo(
            name=model_name,
            id=f'{dev_slug}/{model_slug}',
            developer=dev_display,
            additional_details=_details(
                {
                    'deployment_type': deployment_type,
                    'model_availability': model_availability,
                    'model_id_verified': 'false',
                    'model_id_source': 'leaderboard_labels',
                    'source_organization': raw_org,
                    'llm_params': None if is_closed else (llm_params or None),
                    'frames_sampling': frames_raw,
                    'frames_footnote': (
                        '; '.join(fn_notes) if fn_notes else None
                    ),
                    **dev_prov,
                }
            ),
        ),
        evaluation_results=results,
    )
    return log, dev_slug, model_slug


def convert_html(
    html: str,
    output_dir: Path,
    *,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Parse and convert every model row in the Video-MME leaderboard HTML."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()
    parsed = parse_leaderboard_html(html)
    rows = parsed['rows']
    footnotes = parsed['footnotes']

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    seen_eval_ids: set[str] = set()

    for row in rows:
        ref = str(row.get('model') or f'row[{row.get("row_index")}]')
        model_label = str(row.get('model') or '')
        if model_label and _is_non_model_row(model_label):
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=ref,
                    reason='non-model reference baseline row',
                    source_record=row,
                )
            )
            continue
        try:
            log, dev_slug, model_slug = convert_row(
                row=row,
                footnotes=footnotes,
                retrieved_ts=ts,
                registry=reg,
            )
            if log.evaluation_id in seen_eval_ids:
                raise ValueError(
                    f'duplicate evaluation_id in leaderboard: {log.evaluation_id}'
                )
            seen_eval_ids.add(log.evaluation_id)
            outputs.append(
                EvaluationLogOutput(
                    eval_log=EvaluationLog.model_validate(log.model_dump()),
                    base_dir=output_dir,
                    developer=dev_slug,
                    model_name=model_slug,
                )
            )
        except Exception as err:
            failures.append(
                SourceRecordFailure(
                    source_ref=ref,
                    reason=str(err),
                    source_record=row,
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref=SITE_URL,
                reason='converted 0 model records from Video-MME table',
            )
        )

    return SourceConversionResult(
        source_name='Video-MME Official Leaderboard',
        total_records=len(rows),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the official Video-MME leaderboard.'
    )
    parser.add_argument(
        '--input-html',
        type=Path,
        help='Replay a saved home_page.html snapshot offline.',
    )
    parser.add_argument(
        '--save-raw-html',
        type=Path,
        help='Save the fetched raw HTML snapshot outside --output-dir.',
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
        help='Write rejected or excluded rows here.',
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Skip eval-card-registry lookups and keep source organization names.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry for values the snapshot lacks.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a deterministic freshness token for the table and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    html = (
        load_html(args.input_html)
        if args.input_html is not None
        else fetch_html()
    )
    if args.emit_source_version:
        print(source_version(parse_leaderboard_html(html)))
        return 0
    if args.save_raw_html is not None and _is_subpath(
        args.save_raw_html, args.output_dir
    ):
        raise SystemExit(
            '--save-raw-html must point outside --output-dir so the '
            'validator cannot mistake source HTML for evaluation data'
        )
    if args.save_raw_html is not None:
        args.save_raw_html.parent.mkdir(parents=True, exist_ok=True)
        args.save_raw_html.write_text(html, encoding='utf-8')

    reg = registry_mod.Registry(
        enabled=not args.no_registry_resolve, live=args.registry_live
    )
    result = convert_html(html, args.output_dir, registry=reg)
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f'Generated {len(paths)} files in {args.output_dir}/')
    if result.failures or result.exclusions:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Provenance report: {report_path}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Convert the LongBench v2 official leaderboard to the Every Eval Ever schema.

Data source:
- Official leaderboard: https://longbench2.github.io/
- Leaderboard HTML: https://raw.githubusercontent.com/longbench2/longbench2.github.io/main/index.html
- Paper (ACL 2025): https://arxiv.org/abs/2412.15204
- Dataset: https://huggingface.co/datasets/THUDM/LongBench-v2

Parses the official ``<table id="results">`` HTML table using Python stdlib
``html.parser`` (zero extra dependencies) and records raw HTML bytes through
``every_eval_ever.helpers.fetch.fetch_text``. Emits one ``EvaluationLog`` per
model row across the 6 published slices (``overall``, ``easy``, ``hard``,
``short``, ``medium``, ``long``) and up to 2 prompting protocols (``direct``
without CoT and ``cot`` with CoT). Non-model baselines (``Human``, ``Random``)
are reported cleanly as ``SourceRecordExclusion`` entries.

Usage:
    uv run python -m every_eval_ever.adapters.longbench_v2.adapter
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
from urllib.parse import parse_qs, urlparse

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
from every_eval_ever.helpers.io import datastore_path_components

COLLECTION = 'longbench-v2'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
SITE_URL = 'https://longbench2.github.io/'
LEADERBOARD_HTML_URL = (
    'https://raw.githubusercontent.com/longbench2/longbench2.github.io/'
    'main/index.html'
)
PAPER_URL = 'https://arxiv.org/abs/2412.15204'
HF_DATASET_REPO = 'THUDM/LongBench-v2'
TOTAL_QUESTIONS = 503

CLOSED_API_DEVELOPERS = frozenset({'anthropic', 'google', 'openai'})

#: Explicit developer aliases for leaderboard labels not already aliased in
#: the vendored eval-card-registry snapshot.
ORG_ALIASES: dict[str, str] = {
    'alibaba': 'alibaba',
    'cas': 'cas',
    'cohere': 'cohere',
    'deepseek': 'deepseek',
    'google': 'google',
    'meta': 'meta',
    'minimax': 'minimax',
    'mistral ai': 'mistralai',
    'moonshot ai': 'moonshotai',
    'nvidia': 'nvidia',
    'openai': 'openai',
    'anthropic': 'anthropic',
    'z.ai & tsinghua': 'zai',
}

#: Ordered score columns after (#, Model, Params, Context, Date).
SCORE_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ('overall', 'direct', 'overall'),
    ('overall', 'cot', 'overall'),
    ('easy', 'direct', 'difficulty:easy'),
    ('easy', 'cot', 'difficulty:easy'),
    ('hard', 'direct', 'difficulty:hard'),
    ('hard', 'cot', 'difficulty:hard'),
    ('short', 'direct', 'length:short'),
    ('short', 'cot', 'length:short'),
    ('medium', 'direct', 'length:medium'),
    ('medium', 'cot', 'length:medium'),
    ('long', 'direct', 'length:long'),
    ('long', 'cot', 'length:long'),
)

_NON_MODEL_NAMES = frozenset({'human', 'random'})
_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_HF_REPO_RE = re.compile(
    r'^https?://huggingface\.co/([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)(?:/.*)?$'
)


@dataclass(frozen=True)
class LeaderboardRow:
    """One parsed row from LongBench v2's ``<table id="results">``."""

    row_index: int
    model_name: str
    organization: str
    link: str
    is_reasoning_model: bool
    params: str
    context_window: str
    release_date: str
    scores: dict[tuple[str, str], float]


def slugify(value: str) -> str:
    """Lowercase a display label into a portable identifier slug."""
    cleaned = re.sub(r'[^a-z0-9._-]+', '-', value.strip().lower()).strip('-')
    return sanitize_filename(cleaned or 'unknown')


def _details(values: dict[str, Any]) -> dict[str, str]:
    return {
        k: v if isinstance(v, str) else json.dumps(v)
        for k, v in values.items()
        if v is not None
    }


def _is_subpath(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _percent(value: str, field: str) -> float | None:
    text = value.strip()
    if not text or text in {'-', 'N/A', 'n/a', '—', '–'}:
        return None
    num = require_finite_number(float(text), field)
    if not 0.0 <= num <= 100.0:
        raise ValueError(f'{field} must be between 0 and 100, got {value!r}')
    return num


class _ResultsTableParser(HTMLParser):
    """Extract raw ``<tr>`` cell metadata from ``<table id="results">``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_table = False
        self._table_depth = 0
        self._in_tbody = False
        self._in_tr = False
        self._in_td = False
        self._in_a = False
        self._in_p = False
        self._td_idx = -1
        self._cur_cells: list[dict[str, Any]] = []
        self._cur_cell: dict[str, Any] = {}
        self.rows: list[list[dict[str, Any]]] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attr_map = dict(attrs)
        if tag == 'table':
            if self._in_table:
                self._table_depth += 1
            elif attr_map.get('id') == 'results':
                self._in_table = True
                self._table_depth = 1
            return
        if not self._in_table:
            return
        if tag == 'tbody':
            self._in_tbody = True
        elif tag == 'tr' and self._in_tbody:
            self._in_tr = True
            self._cur_cells = []
            self._td_idx = -1
        elif tag == 'td' and self._in_tr:
            self._in_td = True
            self._td_idx += 1
            self._cur_cell = {
                'text': [],
                'a_text': [],
                'p_text': [],
                'href': '',
            }
        elif tag == 'a' and self._in_td:
            self._in_a = True
            if attr_map.get('href') and not self._cur_cell['href']:
                self._cur_cell['href'] = attr_map['href'].strip()
        elif tag == 'p' and self._in_td:
            self._in_p = True

    def handle_endtag(self, tag: str) -> None:
        if not self._in_table:
            return
        if tag == 'table':
            self._table_depth -= 1
            if self._table_depth == 0:
                self._in_table = False
                self._in_tbody = False
        elif tag == 'tbody':
            self._in_tbody = False
        elif tag == 'tr' and self._in_tr:
            self._in_tr = False
            if self._cur_cells:
                self.rows.append(self._cur_cells)
        elif tag == 'td' and self._in_td:
            self._in_td = False
            self._in_a = False
            self._in_p = False
            self._cur_cells.append(self._cur_cell)
        elif tag == 'a' and self._in_a:
            self._in_a = False
        elif tag == 'p' and self._in_p:
            self._in_p = False

    def handle_data(self, data: str) -> None:
        if not self._in_td:
            return
        self._cur_cell['text'].append(data)
        if self._in_p:
            self._cur_cell['p_text'].append(data)
        elif self._in_a:
            self._cur_cell['a_text'].append(data)


def parse_leaderboard_html(html: str) -> list[LeaderboardRow]:
    """Parse ``<table id="results">`` rows from LongBench v2's ``index.html``."""
    parser = _ResultsTableParser()
    parser.feed(html)
    if not parser.rows:
        raise ValueError(
            'LongBench v2 HTML did not contain a <table id="results"> tbody'
        )

    parsed: list[LeaderboardRow] = []
    expected_cols = 5 + len(SCORE_COLUMNS)
    for idx, cells in enumerate(parser.rows):
        if len(cells) != expected_cols:
            raise ValueError(
                f'Row {idx}: expected {expected_cols} columns, got {len(cells)}'
            )
        model_cell = cells[1]
        raw_a = ''.join(model_cell['a_text'])
        raw_full = ''.join(model_cell['text'])
        is_reasoning = '🧠' in raw_a or '🧠' in raw_full
        raw_org = ' '.join(''.join(model_cell['p_text']).split())
        model_src = raw_a if raw_a.strip() else raw_full
        model_name = ' '.join(model_src.replace('🧠', '').split())
        if raw_org and not raw_a.strip() and model_name.endswith(raw_org):
            model_name = model_name[: -len(raw_org)].strip()

        params = ' '.join(''.join(cells[2]['text']).split())
        context_window = ' '.join(''.join(cells[3]['text']).split())
        release_date = ' '.join(''.join(cells[4]['text']).split())

        scores: dict[tuple[str, str], float] = {}
        for col_offset, (slice_name, protocol, _level) in enumerate(
            SCORE_COLUMNS
        ):
            raw_val = ''.join(cells[5 + col_offset]['text'])
            val = _percent(raw_val, f'{model_name}.{slice_name}.{protocol}')
            if val is not None:
                scores[(slice_name, protocol)] = val

        parsed.append(
            LeaderboardRow(
                row_index=idx,
                model_name=model_name,
                organization=raw_org,
                link=model_cell['href'],
                is_reasoning_model=is_reasoning,
                params=params,
                context_window=context_window,
                release_date=release_date,
                scores=scores,
            )
        )
    return parsed


def fetch_html(url: str = LEADERBOARD_HTML_URL) -> str:
    """Fetch the live LongBench v2 leaderboard HTML via shared fetch helper."""
    return fetch_text(
        url,
        headers={'User-Agent': 'every-eval-ever/longbench-v2-adapter'},
    )


def source_version(rows: list[LeaderboardRow]) -> str:
    """Return a deterministic freshness token over parsed leaderboard rows."""
    canonical = [
        {
            'model_name': r.model_name,
            'organization': r.organization,
            'link': r.link,
            'is_reasoning_model': r.is_reasoning_model,
            'params': r.params,
            'context_window': r.context_window,
            'release_date': r.release_date,
            'scores': {f'{s}.{p}': v for (s, p), v in sorted(r.scores.items())},
        }
        for r in rows
    ]
    blob = json.dumps(canonical, sort_keys=True).encode('utf-8')
    return f'{len(rows)}:{hashlib.sha256(blob).hexdigest()[:16]}'


def _resolve_model_identity(
    row: LeaderboardRow,
    *,
    duplicate_names: set[str],
    registry: registry_mod.Registry,
) -> tuple[str, str, str, str, str, str, dict[str, str]]:
    """Resolve ``(model_id, developer, deployment, availability, id_src, verified, prov)``."""
    link = row.link.strip()

    # 1. Direct Hugging Face model link -> exact open-weights HF repository ID.
    hf_match = _HF_REPO_RE.match(link)
    if hf_match:
        hf_org, hf_repo = hf_match.group(1), hf_match.group(2)
        org_res = registry.org(row.organization or hf_org)
        developer = org_res.canonical_id or row.organization or hf_org
        return (
            f'{hf_org}/{hf_repo}',
            developer,
            'unknown',
            'open_weights',
            'leaderboard_hf_link',
            'true',
            org_res.provenance('developer'),
        )

    # 2. Google AI Studio direct model link -> exact API model slug.
    parsed_url = urlparse(link)
    if parsed_url.netloc == 'aistudio.google.com':
        api_models = parse_qs(parsed_url.query).get('model')
        if api_models and api_models[0].strip():
            api_slug = sanitize_filename(api_models[0].strip())
            org_res = registry.org(row.organization or 'google')
            dev_canon = org_res.canonical_id or 'google'
            return (
                f'{dev_canon}/{api_slug}',
                dev_canon,
                'externally_managed',
                'closed_weights',
                'leaderboard_api_link',
                'false',
                org_res.provenance('developer'),
            )

    # 3. Closed API or general linked model -> resolve org via registry + aliases.
    raw_org = require_identity(row.organization, 'organization')
    org_key = ORG_ALIASES.get(raw_org.lower(), raw_org)
    org_res = registry.org(org_key)
    dev_slug = slugify(org_res.canonical_id or org_key)

    base_slug = slugify(row.model_name)
    if row.model_name.lower() in duplicate_names and _DATE_RE.fullmatch(
        row.release_date
    ):
        model_slug = f'{base_slug}-{row.release_date}'
    else:
        model_slug = base_slug

    is_closed = (
        dev_slug in CLOSED_API_DEVELOPERS
        or 'bigmodel.cn' in parsed_url.netloc.lower()
    )
    return (
        f'{dev_slug}/{model_slug}',
        org_res.canonical_id or dev_slug,
        'externally_managed' if is_closed else 'unknown',
        'closed_weights' if is_closed else 'unknown',
        'leaderboard_labels',
        'false',
        org_res.provenance('developer'),
    )


def convert_row(
    row: LeaderboardRow,
    *,
    duplicate_names: set[str],
    retrieved_ts: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one parsed LongBench v2 model row into an ``EvaluationLog``."""
    model_name = require_identity(row.model_name, 'model_name')
    if not row.scores:
        raise ValueError(
            f'Row {row.row_index} ({model_name}) has 0 numeric scores'
        )

    (
        model_id,
        developer,
        deployment_type,
        model_availability,
        id_source,
        id_verified,
        dev_prov,
    ) = _resolve_model_identity(
        row, duplicate_names=duplicate_names, registry=registry
    )

    date_part = (
        row.release_date
        if _DATE_RE.fullmatch(row.release_date)
        else f'row-{row.row_index}'
    )
    eval_id = f'{COLLECTION}/{slugify(model_id.replace("/", "-"))}/{date_part}'

    source_data = SourceDataHf(
        dataset_name='LongBench-v2',
        source_type='hf_dataset',
        hf_repo=HF_DATASET_REPO,
        samples_number=TOTAL_QUESTIONS,
        additional_details=_details(
            {
                'leaderboard_url': SITE_URL,
                'paper_url': PAPER_URL,
            }
        ),
    )

    eval_ts = row.release_date if _DATE_RE.fullmatch(row.release_date) else None

    results: list[EvaluationResult] = []
    for slice_name, protocol, agg_level in SCORE_COLUMNS:
        score = row.scores.get((slice_name, protocol))
        if score is None:
            continue
        is_cot = protocol == 'cot'
        proto_label = (
            'with Chain-of-Thought (w/ CoT)'
            if is_cot
            else 'without CoT (direct)'
        )
        gen_cfg = GenerationConfig(
            generation_args=GenerationArgs(
                reasoning=True if (is_cot or row.is_reasoning_model) else False
            ),
            additional_details=_details(
                {
                    'cot_prompting': 'true' if is_cot else 'false',
                    'reasoning_model_badge': (
                        'true' if row.is_reasoning_model else 'false'
                    ),
                    'context_window': (
                        row.context_window
                        if row.context_window not in {'', '-', 'N/A'}
                        else None
                    ),
                }
            ),
        )
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#{slice_name}.{protocol}.accuracy',
                evaluation_name=f'{COLLECTION}.{slice_name}.{protocol}.accuracy',
                source_data=source_data,
                evaluation_timestamp=eval_ts,
                metric_config=MetricConfig(
                    evaluation_description=(
                        f'LongBench v2 multiple-choice accuracy (%) on the '
                        f'{slice_name} slice evaluated {proto_label}.'
                    ),
                    metric_id='longbench_v2.accuracy',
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
                            'protocol': protocol,
                            'slice': slice_name,
                        }
                    ),
                    uncertainty=(
                        Uncertainty(num_samples=TOTAL_QUESTIONS)
                        if slice_name == 'overall'
                        else None
                    ),
                ),
                generation_config=gen_cfg,
            )
        )

    model_info = ModelInfo(
        name=model_name,
        id=model_id,
        developer=developer,
        additional_details=_details(
            {
                'deployment_type': deployment_type,
                'model_availability': model_availability,
                'model_id_verified': id_verified,
                'model_id_source': id_source,
                'parameters_reported': (
                    row.params if row.params not in {'', '-', 'N/A'} else None
                ),
                'context_window_reported': (
                    row.context_window
                    if row.context_window not in {'', '-', 'N/A'}
                    else None
                ),
                'model_release_date': eval_ts,
                'model_url': row.link or None,
                **dev_prov,
            }
        ),
    )

    _, dev_dir, model_dir = datastore_path_components(
        COLLECTION, model_info.id, model_info.developer
    )

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=eval_id,
        retrieved_timestamp=retrieved_ts,
        evaluation_timestamp=eval_ts,
        source_metadata=SourceMetadata(
            source_name='LongBench v2 official leaderboard',
            source_type='documentation',
            source_organization_name='THUDM (Tsinghua University)',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.first_party,
            additional_details=_details(
                {
                    'leaderboard_url': SITE_URL,
                    'leaderboard_html_url': LEADERBOARD_HTML_URL,
                    'paper_url': PAPER_URL,
                    'hf_dataset': HF_DATASET_REPO,
                    'total_questions': TOTAL_QUESTIONS,
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='longbench-v2',
            version='unknown',
            additional_details=_details(
                registry.harness('longbench-v2').provenance('harness')
            ),
        ),
        model_info=model_info,
        evaluation_results=results,
    )
    return log, dev_dir, model_dir


def convert_rows(
    rows: list[LeaderboardRow],
    output_dir: Path,
    *,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert all parsed LongBench v2 rows into EEE records."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()

    name_counts: dict[str, int] = {}
    for row in rows:
        key = row.model_name.lower()
        name_counts[key] = name_counts.get(key, 0) + 1
    duplicate_names = {k for k, count in name_counts.items() if count > 1}

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []

    for row in rows:
        if row.model_name.lower() in _NON_MODEL_NAMES or (
            not row.organization and row.params.upper() == 'N/A'
        ):
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=f'row[{row.row_index}]:{row.model_name}',
                    reason=(
                        'non-model reference baseline (Human/Random) without '
                        'a model identifier'
                    ),
                )
            )
            continue
        try:
            log, dev_dir, model_dir = convert_row(
                row,
                duplicate_names=duplicate_names,
                retrieved_ts=ts,
                registry=reg,
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=EvaluationLog.model_validate(log.model_dump()),
                    base_dir=output_dir,
                    developer=dev_dir,
                    model_name=model_dir,
                )
            )
        except Exception as err:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'row[{row.row_index}]:{row.model_name}',
                    reason=str(err),
                    source_record={
                        'model_name': row.model_name,
                        'organization': row.organization,
                        'release_date': row.release_date,
                        'link': row.link,
                    },
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='LongBench v2 leaderboard',
                reason='converted 0 model records',
            )
        )
    return SourceConversionResult(
        source_name='LongBench v2 official leaderboard',
        total_records=len(rows),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the LongBench v2 official leaderboard.'
    )
    parser.add_argument(
        '--input-html',
        type=Path,
        help='Replay a saved LongBench v2 index.html file offline.',
    )
    parser.add_argument(
        '--save-raw-html',
        type=Path,
        help='Save the fetched HTML outside --output-dir.',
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
        help='Skip eval-card-registry lookups and keep source developer labels.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry for values the snapshot lacks.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a freshness token for the current leaderboard and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    html = (
        args.input_html.read_text(encoding='utf-8')
        if args.input_html is not None
        else fetch_html()
    )
    rows = parse_leaderboard_html(html)
    if args.emit_source_version:
        print(source_version(rows))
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
    result = convert_rows(rows, args.output_dir, registry=reg)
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

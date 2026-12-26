"""Convert API-Bank (arXiv:2304.08244v2) benchmark results into EEE logs.

Parses Table 3 (Main results of different LLMs on the API-Bank evaluation
system) directly from the pinned arXiv HTML paper
(`https://arxiv.org/html/2304.08244v2`), emitting Correctness (%) and ROUGE-L
across the three evaluation levels (`call`, `retrieve_call`,
`plan_retrieve_call`) and the `total` aggregate for all 6 evaluated models.

Usage:
    uv run python -m every_eval_ever.adapters.api_bank.adapter \\
        --output-dir /tmp/eee-api-bank/data/api-bank
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import requests

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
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
    raw_capture,
    require_finite_number,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.helpers.io import (
    datastore_path_components,
    default_failure_report_path,
)

COLLECTION = 'api-bank'
ARXIV_ID = '2304.08244v2'
PAPER_HTML_URL = f'https://arxiv.org/html/{ARXIV_ID}'
PAPER_ABS_URL = f'https://arxiv.org/abs/{ARXIV_ID}'
GITHUB_REPO_URL = (
    'https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/api-bank'
)
HF_DATASET_REPO = 'liminghao1630/API-Bank'
# arXiv:2304.08244v2 updated timestamp: 2023-10-25T06:54:12Z
PAPER_UPDATED_EPOCH = '1698216852'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-api-bank-adapter'


@dataclass(frozen=True)
class ModelSpec:
    """Source model metadata grounded in API-Bank Section 7.1."""

    candidate_id: str
    developer: str
    inference_platform: str | None
    deployment_type: str
    model_availability: str
    evaluator_relationship: str
    checkpoint_note: str


MODEL_SPECS: dict[str, ModelSpec] = {
    'alpaca-7b': ModelSpec(
        candidate_id='tatsu-lab/alpaca-7b',
        developer='stanford',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        evaluator_relationship='third_party',
        checkpoint_note='Alpaca-7B (Taori et al., 2023)',
    ),
    'chatglm-6b': ModelSpec(
        candidate_id='THUDM/chatglm-6b',
        developer='zhipu',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        evaluator_relationship='third_party',
        checkpoint_note='ChatGLM-6B (Du et al., 2022)',
    ),
    'gpt-3-davinci': ModelSpec(
        candidate_id='openai/davinci-001',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='third_party',
        checkpoint_note='GPT-3 Davinci (Brown et al., 2020; OpenAI base davinci engine)',
    ),
    'gpt-3.5-turbo': ModelSpec(
        candidate_id='openai/gpt-3.5-turbo-0613',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='third_party',
        checkpoint_note='gpt-3.5-turbo-0613 checkpoint per Section 7.1',
    ),
    'gpt-4': ModelSpec(
        candidate_id='openai/gpt-4-0613',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='third_party',
        checkpoint_note='gpt-4-0613 checkpoint per Section 7.1',
    ),
    'lynx-7b': ModelSpec(
        candidate_id='liminghao1630/Lynx-7b',
        developer='alibaba',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        evaluator_relationship='first_party',
        checkpoint_note='Lynx-7B fine-tuned on API-Bank training set by authors',
    ),
}

# Evaluation levels and dialogue counts from Table 2 & Table 3.
LEVELS: tuple[tuple[str, str, int, str], ...] = (
    ('call', 'Level 1: Call', 214, 'subtask'),
    ('retrieve_call', 'Level 2: Retrieve+Call', 50, 'subtask'),
    ('plan_retrieve_call', 'Level 3: Plan+Retrieve+Call', 50, 'subtask'),
    ('total', 'Total (Levels 1-3)', 314, 'overall'),
)


def _norm_model_key(raw: str) -> str:
    return re.sub(r'\s+', '-', raw.strip().lower())


def _slugify(value: str) -> str:
    return re.sub(r'[^a-z0-9._-]+', '-', value.strip().lower()).strip('-')


class _ArxivTableParser(HTMLParser):
    """Extract LaTeXML figures/tables while stripping MathML annotations and phantoms."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict[str, Any]] = []
        self._in_figure = False
        self._in_caption = False
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._skip_depth = 0
        self._caption_parts: list[str] = []
        self._rows: list[list[str]] = []
        self._current_row: list[str] = []
        self._cell_parts: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get('class') or '').split()

        if self._skip_depth > 0:
            self._skip_depth += 1
            return
        if tag in ('annotation', 'mphantom') or 'ltx_phantom' in cls:
            self._skip_depth = 1
            return

        if tag == 'figure' and 'ltx_table' in cls:
            self._in_figure = True
            self._caption_parts = []
            self._rows = []
        elif self._in_figure and tag == 'figcaption':
            self._in_caption = True
        elif self._in_figure and tag == 'table':
            self._in_table = True
        elif self._in_table and tag == 'tr':
            self._in_row = True
            self._current_row = []
        elif self._in_row and tag in ('th', 'td'):
            self._in_cell = True
            self._cell_parts = []

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth > 0:
            self._skip_depth -= 1
            return

        if tag == 'figure' and self._in_figure:
            caption = ' '.join(''.join(self._caption_parts).split())
            if self._rows:
                self.tables.append({'caption': caption, 'rows': self._rows})
            self._in_figure = False
            self._in_caption = False
            self._in_table = False
            self._in_row = False
            self._in_cell = False
        elif tag == 'figcaption' and self._in_caption:
            self._in_caption = False
        elif tag == 'table' and self._in_table:
            self._in_table = False
        elif tag == 'tr' and self._in_row:
            if any(c for c in self._current_row):
                self._rows.append(self._current_row)
            self._in_row = False
        elif tag in ('th', 'td') and self._in_cell:
            self._current_row.append(' '.join(''.join(self._cell_parts).split()))
            self._in_cell = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_caption:
            self._caption_parts.append(data)
        elif self._in_cell:
            self._cell_parts.append(data)


def _parse_percent(cell: str) -> float:
    return float(cell.strip().rstrip('%').strip())


def parse_paper_html(html: str) -> list[dict[str, Any]]:
    """Parse API-Bank Table 3 rows from arXiv HTML."""
    parser = _ArxivTableParser()
    parser.feed(html)

    table3_rows: list[list[str]] | None = None
    for tbl in parser.tables:
        if 'Main results of different LLMs on the API-Bank' in tbl['caption']:
            table3_rows = tbl['rows']
            break

    if not table3_rows:
        raise ValueError(
            'Could not find API-Bank Table 3 (Main results) in HTML'
        )

    parsed_rows: list[dict[str, Any]] = []
    current_ability = 'unknown'

    for row in table3_rows:
        lower0 = row[0].strip().lower()
        if lower0 in ('ability', 'correctness', ''):
            continue
        if len(row) == 10:
            current_ability = row[0].strip()
            raw_model = row[1].strip()
            score_cells = row[2:]
        elif len(row) == 9:
            raw_model = row[0].strip()
            score_cells = row[1:]
        else:
            continue

        scores: dict[str, dict[str, float]] = {}
        parse_error: str | None = None
        try:
            for idx, (slug, _label, _n, _agg) in enumerate(LEVELS):
                corr = _parse_percent(score_cells[idx * 2])
                rouge = float(score_cells[idx * 2 + 1].strip())
                scores[slug] = {'correctness': corr, 'rouge_l': rouge}
        except ValueError as exc:
            parse_error = f'non-numeric score cell in API-Bank Table 3: {exc}'

        parsed_rows.append(
            {
                'raw_name': raw_model,
                'key': _norm_model_key(raw_model),
                'ability': current_ability,
                'scores': scores,
                'parse_error': parse_error,
            }
        )

    if not parsed_rows:
        raise ValueError('No model rows parsed from API-Bank Table 3')
    return parsed_rows


def _batch_resolve_models(
    queries: list[str],
    *,
    enabled: bool,
) -> dict[str, tuple[str | None, dict[str, str]]]:
    unique = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
    if not enabled:
        return {
            q: (None, {'model_registry_strategy': 'registry_disabled'})
            for q in unique
        }
    results: dict[str, tuple[str | None, dict[str, str]]] = {}
    payload = [
        {'raw_value': q, 'entity_type': 'model', 'mode': 'exact'}
        for q in unique
    ]
    try:
        resp = requests.post(
            REGISTRY_BATCH_RESOLVE_URL,
            json=payload,
            headers={'User-Agent': USER_AGENT},
            timeout=30,
        )
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list) or len(items) != len(unique):
            raise ValueError('unexpected batch resolve response shape')
        for query, data in zip(unique, items):
            if (
                isinstance(data, dict)
                and data.get('canonical_id')
                and not data.get('created_new')
            ):
                results[query] = (
                    str(data['canonical_id']),
                    {
                        'model_registry_strategy': str(
                            data.get('strategy') or 'live_exact'
                        ),
                        'model_registry_review_status': str(
                            data.get('review_status') or 'unknown'
                        ),
                        'model_registry_query': query,
                    },
                )
            else:
                results[query] = (
                    None,
                    {'model_registry_strategy': 'no_canonical'},
                )
    except (requests.RequestException, ValueError, TypeError):
        for query in unique:
            results[query] = (
                None,
                {'model_registry_strategy': 'registry_unavailable'},
            )
    return results


def fetch_paper_html(url: str = PAPER_HTML_URL) -> str:
    """Fetch the pinned API-Bank arXiv HTML paper and record raw capture."""
    resp = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=60)
    resp.raise_for_status()
    raw_capture.record(
        f'api_bank_{ARXIV_ID}.html',
        resp.content,
        url=url,
        content_type=resp.headers.get('Content-Type') or 'text/html',
    )
    return resp.text


def convert_html(
    html: str,
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert API-Bank Table 3 HTML into EEE aggregate EvaluationLogs."""
    rows = parse_paper_html(html)
    registry = Registry(enabled=resolve)

    candidate_queries = [
        MODEL_SPECS[r['key']].candidate_id
        for r in rows
        if r['key'] in MODEL_SPECS
    ]
    resolved_map = _batch_resolve_models(candidate_queries, enabled=resolve)

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []

    for row in rows:
        raw_name = str(row['raw_name'])
        key = str(row['key'])
        if row.get('parse_error'):
            failures.append(
                SourceRecordFailure(
                    source_ref=raw_name,
                    reason=str(row['parse_error']),
                    source_record={'raw_name': raw_name, 'key': key},
                )
            )
            continue
        spec = MODEL_SPECS.get(key)
        if spec is None:
            failures.append(
                SourceRecordFailure(
                    source_ref=raw_name,
                    reason=f'unmapped model label {raw_name!r} in API-Bank Table 3',
                    source_record={'raw_name': raw_name, 'key': key},
                )
            )
            continue

        canonical_id, reg_prov = resolved_map.get(
            spec.candidate_id,
            (None, {'model_registry_strategy': 'registry_disabled'}),
        )
        model_id = canonical_id or spec.candidate_id
        org_res = registry.org(spec.developer)
        developer = org_res.canonical_id or spec.developer

        _, dev_dir, model_dir = datastore_path_components(
            COLLECTION, model_id, developer
        )

        model_details: dict[str, str] = {
            'deployment_type': spec.deployment_type,
            'model_availability': spec.model_availability,
            'source_model_label': raw_name,
            'checkpoint_note': spec.checkpoint_note,
            **reg_prov,
        }
        if canonical_id is None:
            model_details['model_registry_verified'] = 'false'

        model_info = ModelInfo(
            name=raw_name,
            id=model_id,
            developer=developer,
            inference_platform=spec.inference_platform,
            additional_details=model_details,
        )

        gen_config = GenerationConfig(
            additional_details={
                'evaluation_regime': str(row['ability']),
                'paper_version': ARXIV_ID,
            }
        )

        eval_results: list[EvaluationResult] = []
        for slug, level_label, n_dialogues, agg_level in LEVELS:
            level_scores = row['scores'][slug]
            source_data = SourceDataHf(
                dataset_name='API-Bank',
                source_type='hf_dataset',
                hf_repo=HF_DATASET_REPO,
                hf_split='test',
                additional_details={
                    'level': level_label,
                    'num_dialogues': str(n_dialogues),
                    'github_repo': GITHUB_REPO_URL,
                    'paper_url': PAPER_ABS_URL,
                },
            )

            corr_val = require_finite_number(
                level_scores['correctness'], f'{raw_name}:{slug}:correctness'
            )
            rouge_val = require_finite_number(
                level_scores['rouge_l'], f'{raw_name}:{slug}:rouge_l'
            )

            # Dialogue counts (214/50/50/314) differ from per-call and per-response
            # denominators used by Correctness and ROUGE-L, so omit uncertainty.num_samples
            # rather than conflating dialogues with metric denominators.
            eval_results.append(
                EvaluationResult(
                    evaluation_name=f'api-bank.{slug}',
                    source_data=source_data,
                    evaluation_timestamp=PAPER_UPDATED_EPOCH,
                    metric_config=MetricConfig(
                        evaluation_description=(
                            f'API call correctness (%) on API-Bank {level_label} '
                            '(Table 3).'
                        ),
                        metric_id='accuracy',
                        metric_name='Correctness',
                        metric_kind='accuracy',
                        metric_unit='percent',
                        lower_is_better=False,
                        score_type='continuous',
                        min_score=0.0,
                        max_score=100.0,
                        additional_details={
                            'aggregation_level': agg_level,
                            'paper_table': 'Table 3',
                            'scale': 'percent_0_100',
                        },
                    ),
                    score_details=ScoreDetails(
                        score=corr_val,
                        details={
                            'aggregation_level': agg_level,
                            'paper_table': 'Table 3',
                        },
                    ),
                    generation_config=gen_config,
                )
            )
            eval_results.append(
                EvaluationResult(
                    evaluation_name=f'api-bank.{slug}',
                    source_data=source_data,
                    evaluation_timestamp=PAPER_UPDATED_EPOCH,
                    metric_config=MetricConfig(
                        evaluation_description=(
                            f'ROUGE-L response quality on API-Bank {level_label} '
                            '(Table 3).'
                        ),
                        metric_id='rouge-l',
                        metric_name='ROUGE-L',
                        metric_kind='rouge',
                        metric_unit='proportion',
                        lower_is_better=False,
                        score_type='continuous',
                        min_score=0.0,
                        max_score=1.0,
                        additional_details={
                            'aggregation_level': agg_level,
                            'paper_table': 'Table 3',
                            'scale': 'proportion_0_1',
                        },
                    ),
                    score_details=ScoreDetails(
                        score=rouge_val,
                        details={
                            'aggregation_level': agg_level,
                            'paper_table': 'Table 3',
                        },
                    ),
                    generation_config=gen_config,
                )
            )

        eval_id = f'{COLLECTION}/{_slugify(key)}/arXiv:{ARXIV_ID}'
        log = EvaluationLog(
            schema_version=SCHEMA_VERSION,
            evaluation_id=eval_id,
            evaluation_timestamp=PAPER_UPDATED_EPOCH,
            retrieved_timestamp=retrieved,
            source_metadata=SourceMetadata(
                source_name=f'API-Bank Paper ({ARXIV_ID})',
                source_type='documentation',
                source_organization_name='Alibaba DAMO Academy',
                source_organization_url=GITHUB_REPO_URL,
                evaluator_relationship=spec.evaluator_relationship,
                additional_details={
                    'paper_url': PAPER_ABS_URL,
                    'paper_html_url': PAPER_HTML_URL,
                    'paper_version': ARXIV_ID,
                    'tables_parsed': 'Table 3 (Main results)',
                },
            ),
            eval_library=EvalLibrary(name='api-bank', version='unknown'),
            model_info=model_info,
            evaluation_results=eval_results,
        )
        outputs.append(
            EvaluationLogOutput(
                eval_log=log,
                base_dir=output_dir,
                developer=dev_dir,
                model_name=model_dir,
            )
        )

    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=len(rows),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the API-Bank adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('/tmp/eee-api-bank/data') / COLLECTION,
        help='Directory to write data/api-bank/<dev>/<model>/{uuid}.json logs.',
    )
    parser.add_argument(
        '--input-html',
        type=Path,
        help='Read a saved arXiv HTML file offline instead of fetching over HTTP.',
    )
    parser.add_argument(
        '--save-html',
        type=Path,
        help='Save the fetched arXiv HTML outside --output-dir for offline replay.',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Skip live eval-card-registry model resolution.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the pinned paper version identifier and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) API-Bank paper HTML, convert, and publish EEE logs."""
    if args.emit_source_version:
        print(f'{COLLECTION}:{ARXIV_ID}')
        return []

    output_dir = args.output_dir
    if args.save_html and args.save_html.resolve().is_relative_to(
        output_dir.resolve()
    ):
        raise SystemExit(
            '--save-html must point outside --output-dir so the validator '
            'cannot mistake raw HTML for evaluation data'
        )

    if args.input_html:
        html = args.input_html.read_text(encoding='utf-8')
    else:
        html = fetch_paper_html()
        if args.save_html:
            args.save_html.parent.mkdir(parents=True, exist_ok=True)
            args.save_html.write_text(html, encoding='utf-8')

    result = convert_html(
        html,
        output_dir,
        str(time.time()),
        resolve=not args.no_registry_resolve,
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} models, '
        f'{len(paths)} records, {len(result.failures)} failures'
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

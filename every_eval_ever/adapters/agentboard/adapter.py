"""Convert AgentBoard (arXiv:2401.13178v2) benchmark results into EEE logs.

Parses Table 3 (Progress Rate and Success Rate across 19 models and 9
environments + overall average) and Table 4 (Grounding Accuracy across 17
models and 9 environments + overall average) directly from the pinned
arXiv HTML paper (`https://arxiv.org/html/2401.13178v2`). Model checkpoints
and sample counts follow Table 12 and Table 14 of the same paper.

Usage:
    uv run python -m every_eval_ever.adapters.agentboard.adapter \\
        --output-dir /tmp/eee-agentboard/data/agentboard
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
    GenerationArgs,
    GenerationConfig,
    InferenceEngine,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataHf,
    SourceMetadata,
    Uncertainty,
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

COLLECTION = 'agentboard'
ARXIV_ID = '2401.13178v2'
PAPER_HTML_URL = f'https://arxiv.org/html/{ARXIV_ID}'
PAPER_ABS_URL = f'https://arxiv.org/abs/{ARXIV_ID}'
GITHUB_REPO_URL = 'https://github.com/hkust-nlp/AgentBoard'
HF_DATASET_REPO = 'hkust-nlp/agentboard'
# arXiv:2401.13178v2 updated timestamp: 2024-12-23T20:12:48Z
PAPER_UPDATED_EPOCH = '1734984768'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-agentboard-adapter'


@dataclass(frozen=True)
class ModelSpec:
    """Source model metadata grounded in AgentBoard Table 12 and Appendix I.1."""

    candidate_id: str
    developer: str
    inference_platform: str | None
    deployment_type: str
    model_availability: str
    table12_ref: str | None = None
    footnote: str | None = None


# Canonical candidate IDs and deployment axes grounded in Table 12 of arXiv:2401.13178v2.
# Lookup keys are normalized via `_norm_model_key`.
# `table12_ref` preserves verbatim Table 12 text (None for xLAM-70b and AgentLM-70b, which
# appear in Table 3 only and are omitted from Table 12).
MODEL_SPECS: dict[str, ModelSpec] = {
    'gpt-4': ModelSpec(
        candidate_id='openai/gpt-4',
        developer='openai',
        inference_platform='azure',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        table12_ref='Azure api: gpt-4 (version: 2023-05-15)',
    ),
    'claude2': ModelSpec(
        candidate_id='anthropic/claude-2',
        developer='anthropic',
        inference_platform='anthropic',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        table12_ref='Anthropic api: claude-2 (version: 2023-06-01)',
    ),
    'gemini1.5-flash': ModelSpec(
        candidate_id='google/gemini-1.5-flash',
        developer='google',
        inference_platform='google',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        table12_ref='Google api: gemini-1.5-flash',
        footnote=(
            'Paper Table 3 footnote: Gemini1.5-Flash performance may be lower '
            'due to stringent security content screening.'
        ),
    ),
    'claude3-haiku': ModelSpec(
        candidate_id='anthropic/claude-3-haiku-20240307',
        developer='anthropic',
        inference_platform='anthropic',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        table12_ref='Anthropic api: claude-30-haku (version: 2024-03-07) [verbatim paper typo for claude-3-haiku]',
    ),
    'llama3-70b': ModelSpec(
        candidate_id='meta-llama/Meta-Llama-3-70B-Instruct',
        developer='meta',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref='meta-llama/Meta-Llama-3-70B-Instruct',
    ),
    'gpt-3.5-turbo': ModelSpec(
        candidate_id='openai/gpt-3.5-turbo',
        developer='openai',
        inference_platform='azure',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        table12_ref='Azure api: gpt-35-turbo',
    ),
    'xlam-70b': ModelSpec(
        candidate_id='Salesforce/xLAM-70b',
        developer='salesforce',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref=None,
    ),
    'deepseek-67b': ModelSpec(
        candidate_id='deepseek-ai/deepseek-llm-67b-chat',
        developer='deepseek',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref='deepseek-ai/deepseek-llm-67b-chat',
    ),
    'text-davinci-003': ModelSpec(
        candidate_id='openai/text-davinci-003',
        developer='openai',
        inference_platform='azure',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        table12_ref='Azure api: text-davinci-003',
    ),
    'gpt-3.5-turbo-16k': ModelSpec(
        candidate_id='openai/gpt-3.5-turbo-16k',
        developer='openai',
        inference_platform='azure',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        table12_ref='Azure api: gpt-35-turbo-16k',
    ),
    'agentlm-70b': ModelSpec(
        candidate_id='THUDM/agentlm-70b',
        developer='zhipu',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref=None,
    ),
    'lemur-70b': ModelSpec(
        candidate_id='OpenLemur/lemur-70b-chat-v1',
        developer='openlemur',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref='OpenLemur/lemur-70b-chat-v1',
    ),
    'codellama-34b': ModelSpec(
        candidate_id='codellama/CodeLlama-34b-Instruct-hf',
        developer='meta',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref='codellama/CodeLlama-34b-Instruct-hf',
    ),
    'llama3-8b': ModelSpec(
        candidate_id='meta-llama/Meta-Llama-3-8B-Instruct',
        developer='meta',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref='meta-llama/Meta-Llama-3-8B-Instruct',
    ),
    'codellama-13b': ModelSpec(
        candidate_id='codellama/CodeLlama-13b-Instruct-hf',
        developer='meta',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref='codellama/CodeLlama-13b-Instruct-hf',
    ),
    'llama2-70b': ModelSpec(
        candidate_id='meta-llama/Llama-2-70b-chat-hf',
        developer='meta',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref='meta-llama/Llama-2-70b-chat-hf',
    ),
    'mistral-7b': ModelSpec(
        candidate_id='mistralai/Mistral-7B-v0.1',
        developer='mistral',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref='mistralai/Mistral-7B-v0.1',
    ),
    'vicuna-13b-16k': ModelSpec(
        candidate_id='lmsys/vicuna-13b-v1.5-16k',
        developer='lmsys',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref='lmsys/vicuna-13b-v1.5-16k',
    ),
    'llama2-13b': ModelSpec(
        candidate_id='meta-llama/Llama-2-13b-chat-hf',
        developer='meta',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
        table12_ref='meta-llama/CodeLlama13b-chat-hf [verbatim paper typo for Llama-2-13b-chat-hf]',
    ),
}

# Column order and environment sample counts from Table 3, Table 4, and Table 14.
TASKS: tuple[tuple[str, str, str, int, str], ...] = (
    ('ALF', 'alfworld', 'Embodied AI', 134, 'subtask'),
    ('SW', 'scienceworld', 'Embodied AI', 90, 'subtask'),
    ('BA', 'babyai', 'Embodied AI', 112, 'subtask'),
    ('JC', 'jericho', 'Game', 20, 'subtask'),
    ('PL', 'pddl', 'Game', 60, 'subtask'),
    ('WS', 'webshop', 'Web', 251, 'subtask'),
    ('WA', 'webarena', 'Web', 245, 'subtask'),
    ('TQ', 'tool_query', 'Tool', 60, 'subtask'),
    ('TO', 'tool_operation', 'Tool', 40, 'subtask'),
    ('Avg', 'overall', 'Overall', 1012, 'overall'),
)

# Align case variants returned by draft registry entries to one consistent prefix.
PREFIX_CASING: dict[str, str] = {
    'anthropic': 'anthropic',
    'openai': 'openai',
    'google': 'google',
    'meta-llama': 'meta-llama',
    'mistralai': 'mistralai',
    'deepseek-ai': 'deepseek-ai',
    'zai-org': 'zai-org',
}


def _norm_model_key(raw: str) -> str:
    cleaned = re.sub(r'[‡†*]+', '', raw).strip().lower()
    return re.sub(r'\s+', '-', cleaned)


def _slugify(value: str) -> str:
    return re.sub(r'[^a-z0-9._-]+', '-', value.strip().lower()).strip('-')


class _ArxivTableParser(HTMLParser):
    """Extract tables and captions from LaTeXML/arXiv HTML while dropping phantom/annotation nodes."""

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

        # Drop MathML <annotation> (duplicate raw LaTeX) and LaTeX \phantom spacing digits.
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


def _parse_slash_pair(cell: str) -> tuple[float, float]:
    """Parse an 'A / B' progress-rate / success-rate cell."""
    parts = [p.strip() for p in cell.split('/')]
    if len(parts) != 2:
        raise ValueError(f'expected A/B pair, got {cell!r}')
    return float(parts[0]), float(parts[1])


def parse_paper_html(html: str) -> dict[str, dict[str, Any]]:
    """Parse AgentBoard Table 3 (PR/SR) and Table 4 (Grounding) from arXiv HTML."""
    parser = _ArxivTableParser()
    parser.feed(html)

    table3_rows: list[list[str]] | None = None
    table4_rows: list[list[str]] | None = None
    for tbl in parser.tables:
        cap = tbl['caption']
        if 'Performance of different LLMs sorted by success rate' in cap:
            table3_rows = tbl['rows']
        elif 'Grounding accuracy' in cap and 'categories of tasks' in cap:
            table4_rows = tbl['rows']

    if not table3_rows:
        raise ValueError(
            'Could not find AgentBoard Table 3 (progress/success rate) in HTML'
        )
    if not table4_rows:
        raise ValueError(
            'Could not find AgentBoard Table 4 (grounding accuracy) in HTML'
        )

    models: dict[str, dict[str, Any]] = {}

    for row in table3_rows:
        if len(row) != 11 or row[0].strip().lower() in ('model', 'alf', ''):
            continue
        raw_name = row[0].strip()
        key = _norm_model_key(raw_name)
        tasks_data: dict[str, dict[str, float]] = {}
        for idx, (_code, slug, _cat, _n, _lvl) in enumerate(TASKS):
            pr, sr = _parse_slash_pair(row[idx + 1])
            tasks_data[slug] = {'progress_rate': pr, 'success_rate': sr}
        models[key] = {'raw_name': raw_name, 'tasks': tasks_data}

    for row in table4_rows:
        if len(row) != 11 or row[0].strip().lower() in ('model', 'alf', ''):
            continue
        raw_name = row[0].strip()
        key = _norm_model_key(raw_name)
        entry = models.setdefault(key, {'raw_name': raw_name, 'tasks': {}})
        for idx, (_code, slug, _cat, _n, _lvl) in enumerate(TASKS):
            ga = float(row[idx + 1].strip())
            entry['tasks'].setdefault(slug, {})['grounding_accuracy'] = ga

    if not models:
        raise ValueError('No model rows parsed from AgentBoard HTML tables')
    return models


def _batch_resolve_models(
    queries: list[str],
    *,
    enabled: bool,
    chunk_size: int = 20,
) -> dict[str, tuple[str | None, dict[str, str]]]:
    unique = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
    if not enabled:
        return {
            q: (None, {'model_registry_strategy': 'registry_disabled'})
            for q in unique
        }
    results: dict[str, tuple[str | None, dict[str, str]]] = {}
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT
    for start in range(0, len(unique), chunk_size):
        chunk = unique[start : start + chunk_size]
        payload = [
            {'raw_value': q, 'entity_type': 'model', 'mode': 'exact'}
            for q in chunk
        ]
        try:
            resp = session.post(
                REGISTRY_BATCH_RESOLVE_URL, json=payload, timeout=30
            )
            resp.raise_for_status()
            items = resp.json()
            if not isinstance(items, list) or len(items) != len(chunk):
                raise ValueError('unexpected batch resolve response shape')
            for query, data in zip(chunk, items):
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
            for query in chunk:
                results[query] = (
                    None,
                    {'model_registry_strategy': 'registry_unavailable'},
                )
    return results


def fetch_paper_html(url: str = PAPER_HTML_URL) -> str:
    """Fetch the pinned AgentBoard arXiv HTML paper and record raw capture."""
    resp = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=60)
    resp.raise_for_status()
    raw_capture.record(
        f'agentboard_{ARXIV_ID}.html',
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
    """Convert AgentBoard arXiv HTML tables into EEE aggregate EvaluationLogs."""
    parsed = parse_paper_html(html)
    registry = Registry(enabled=resolve)

    candidate_queries = [
        MODEL_SPECS[k].candidate_id for k in parsed if k in MODEL_SPECS
    ]
    resolved_map = _batch_resolve_models(candidate_queries, enabled=resolve)

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []

    for key, entry in parsed.items():
        raw_name = str(entry['raw_name'])
        spec = MODEL_SPECS.get(key)
        if spec is None:
            failures.append(
                SourceRecordFailure(
                    source_ref=raw_name,
                    reason=f'unmapped model label {raw_name!r} (not in Table 12 metadata)',
                    source_record={'raw_name': raw_name, 'key': key},
                )
            )
            continue

        canonical_id, reg_prov = resolved_map.get(
            spec.candidate_id,
            (None, {'model_registry_strategy': 'registry_disabled'}),
        )
        raw_model_id = canonical_id or spec.candidate_id
        prefix_rewritten = False
        if '/' in raw_model_id:
            pref, leaf = raw_model_id.split('/', 1)
            aligned_pref = PREFIX_CASING.get(pref.lower(), pref)
            prefix_rewritten = aligned_pref != pref
            model_id = f'{aligned_pref}/{leaf}'
        else:
            model_id = raw_model_id

        org_res = registry.org(spec.developer)
        developer = org_res.canonical_id or spec.developer

        _, dev_dir, model_dir = datastore_path_components(
            COLLECTION, model_id, developer
        )

        display_name = re.sub(r'[‡†*]+', '', raw_name).strip()
        model_details: dict[str, str] = {
            'deployment_type': spec.deployment_type,
            'model_availability': spec.model_availability,
            'source_model_label': raw_name,
            **reg_prov,
        }
        if spec.table12_ref is not None:
            model_details['table12_model_ref'] = spec.table12_ref
        if canonical_id is None:
            model_details['model_registry_verified'] = 'false'
        elif prefix_rewritten:
            model_details['model_registry_canonical_id'] = canonical_id

        # Appendix I.1: open-weight models are served via vLLM.
        inference_engine = (
            InferenceEngine(name='vLLM')
            if spec.deployment_type == 'self_deployed'
            else None
        )

        model_info = ModelInfo(
            name=display_name,
            id=model_id,
            developer=developer,
            inference_platform=spec.inference_platform,
            inference_engine=inference_engine,
            additional_details=model_details,
        )

        # Section 4.1 (one-shot in-context example) & Appendix I.1 (greedy decoding, temperature=0).
        gen_details: dict[str, str] = {
            'agent_framework': 'Act (1-shot in-context per AgentBoard Section 4.1)',
            'decoding_strategy': 'greedy',
            'paper_version': ARXIV_ID,
        }
        if spec.footnote:
            gen_details['paper_footnote'] = spec.footnote
        gen_config = GenerationConfig(
            generation_args=GenerationArgs(temperature=0.0),
            additional_details=gen_details,
        )

        has_grounding = False
        eval_results: list[EvaluationResult] = []
        for code, slug, category, n_envs, agg_level in TASKS:
            task_scores = entry['tasks'].get(slug) or {}
            source_details: dict[str, str] = {
                'environment': slug,
                'environment_code': code,
                'task_category': category,
                'github_repo': GITHUB_REPO_URL,
                'paper_url': PAPER_ABS_URL,
            }
            if agg_level == 'overall':
                source_details['num_environments'] = '9'
                source_details['total_tasks'] = str(n_envs)
            source_data = SourceDataHf(
                dataset_name='AgentBoard',
                source_type='hf_dataset',
                hf_repo=HF_DATASET_REPO,
                hf_split='test',
                additional_details=source_details,
            )

            metric_defs = (
                (
                    'progress_rate',
                    'agentboard.progress_rate',
                    'Progress Rate',
                    'score',
                    'percent',
                    'Fine-grained subgoal/match progress rate (%) from AgentBoard Table 3.',
                    'Table 3',
                ),
                (
                    'success_rate',
                    'task-success-rate',
                    'Success Rate',
                    'pass_rate',
                    'percent',
                    'Binary task completion success rate (%) from AgentBoard Table 3.',
                    'Table 3',
                ),
                (
                    'grounding_accuracy',
                    'agentboard.grounding_accuracy',
                    'Grounding Accuracy',
                    'accuracy',
                    'percent',
                    'Valid executable action grounding accuracy (%) from AgentBoard Table 4.',
                    'Table 4',
                ),
            )

            for (
                field_key,
                metric_id,
                metric_name,
                metric_kind,
                metric_unit,
                desc,
                table_ref,
            ) in metric_defs:
                if field_key not in task_scores:
                    continue
                if field_key == 'grounding_accuracy':
                    has_grounding = True
                val = require_finite_number(
                    task_scores[field_key],
                    f'{raw_name}:{slug}:{field_key}',
                )
                metric_details: dict[str, str] = {
                    'aggregation_level': agg_level,
                    'task_category': category,
                    'paper_table': table_ref,
                    'scale': 'percent_0_100',
                }
                score_extra: dict[str, str] = {
                    'aggregation_level': agg_level,
                    'paper_table': table_ref,
                }
                if agg_level == 'overall':
                    metric_details['aggregation_method'] = (
                        'macro_over_9_environments'
                    )
                    score_extra['aggregation_method'] = (
                        'macro_over_9_environments'
                    )
                    score_extra['num_environments'] = '9'
                    score_extra['total_tasks'] = str(n_envs)
                    # Do not attach num_samples=1012 to an unweighted macro average over 9 environments.
                    uncertainty = None
                else:
                    uncertainty = Uncertainty(num_samples=n_envs)

                eval_results.append(
                    EvaluationResult(
                        evaluation_name=f'agentboard.{slug}',
                        source_data=source_data,
                        evaluation_timestamp=PAPER_UPDATED_EPOCH,
                        metric_config=MetricConfig(
                            evaluation_description=desc,
                            metric_id=metric_id,
                            metric_name=metric_name,
                            metric_kind=metric_kind,
                            metric_unit=metric_unit,
                            lower_is_better=False,
                            score_type='continuous',
                            min_score=0.0,
                            max_score=100.0,
                            additional_details=metric_details,
                        ),
                        score_details=ScoreDetails(
                            score=val,
                            uncertainty=uncertainty,
                            details=score_extra,
                        ),
                        generation_config=gen_config,
                    )
                )

        if not eval_results:
            failures.append(
                SourceRecordFailure(
                    source_ref=raw_name,
                    reason='no numeric evaluation results extracted',
                    source_record={'raw_name': raw_name},
                )
            )
            continue

        # Record identity rides the raw paper label + immutable arXiv version, never resolved id.
        eval_id = f'{COLLECTION}/{_slugify(key)}/arXiv:{ARXIV_ID}'
        tables_parsed = (
            'Table 3 (Progress/Success Rate), Table 4 (Grounding Accuracy)'
            if has_grounding
            else 'Table 3 (Progress/Success Rate)'
        )

        log = EvaluationLog(
            schema_version=SCHEMA_VERSION,
            evaluation_id=eval_id,
            evaluation_timestamp=PAPER_UPDATED_EPOCH,
            retrieved_timestamp=retrieved,
            source_metadata=SourceMetadata(
                source_name=f'AgentBoard Paper ({ARXIV_ID})',
                source_type='documentation',
                source_organization_name='HKUST NLP',
                source_organization_url=GITHUB_REPO_URL,
                evaluator_relationship='third_party',
                additional_details={
                    'paper_url': PAPER_ABS_URL,
                    'paper_html_url': PAPER_HTML_URL,
                    'paper_version': ARXIV_ID,
                    'tables_parsed': tables_parsed,
                },
            ),
            eval_library=EvalLibrary(name='agentboard', version='unknown'),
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
        total_records=len(parsed),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the AgentBoard adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('/tmp/eee-agentboard/data') / COLLECTION,
        help='Directory to write data/agentboard/<dev>/<model>/{uuid}.json logs.',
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
    """Fetch (or load) AgentBoard paper HTML, convert, and publish EEE logs."""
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
    if result.failures:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(output_dir),
        )
        print(f'failure report: {report}')
        result.raise_if_incomplete()
    total_results = sum(
        len(out.eval_log.evaluation_results) for out in result.records
    )
    if len(result.records) != 19 or total_results != 550:
        raise ValueError(
            f'AgentBoard count check failed: expected 19 models / 550 results '
            f'for {ARXIV_ID}, got {len(result.records)} models / {total_results} results'
        )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} models, '
        f'{len(paths)} records, {len(result.failures)} failures'
    )
    return paths


if __name__ == '__main__':
    run(parse_args())

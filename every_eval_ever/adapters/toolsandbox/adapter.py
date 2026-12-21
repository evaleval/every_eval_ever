"""Convert ToolSandbox (arXiv:2408.04682v2) benchmark results into EEE logs.

Parses Table 5 (Average Milestone Similarity Score across 13 models, overall +
7 scenario categories + 8 tool augmentations), Table 11 (Average Turn Count
across the same 13 models and 16 slices), and Table 9 (ReAct prompting
comparison for 4 models) directly from the pinned arXiv HTML paper
(`https://arxiv.org/html/2408.04682v2`).

Usage:
    uv run python -m every_eval_ever.adapters.toolsandbox.adapter \\
        --output-dir /tmp/eee-toolsandbox/data/toolsandbox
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
    SourceDataUrl,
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

COLLECTION = 'toolsandbox'
ARXIV_ID = '2408.04682v2'
PAPER_HTML_URL = f'https://arxiv.org/html/{ARXIV_ID}'
PAPER_ABS_URL = f'https://arxiv.org/abs/{ARXIV_ID}'
GITHUB_REPO_URL = 'https://github.com/apple/ToolSandbox'
# arXiv:2408.04682v2 updated timestamp: 2025-04-16T22:20:21Z
PAPER_UPDATED_EPOCH = '1744842021'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-toolsandbox-adapter'


@dataclass(frozen=True)
class ModelSpec:
    """Source model metadata grounded in ToolSandbox Tables 5, 10, and 11."""

    candidate_id: str
    developer: str
    inference_platform: str | None
    deployment_type: str
    model_availability: str


MODEL_SPECS: dict[str, ModelSpec] = {
    'gpt-4o-2024-05-13': ModelSpec(
        candidate_id='openai/gpt-4o-2024-05-13',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
    ),
    'claude-3-opus-20240229': ModelSpec(
        candidate_id='anthropic/claude-3-opus-20240229',
        developer='anthropic',
        inference_platform='anthropic',
        deployment_type='externally_managed',
        model_availability='closed_weights',
    ),
    'gpt-3.5-turbo-0125': ModelSpec(
        candidate_id='openai/gpt-3.5-turbo-0125',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
    ),
    'gpt-4-0125-preview': ModelSpec(
        candidate_id='openai/gpt-4-0125-preview',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
    ),
    'claude-3-sonnet-20240229': ModelSpec(
        candidate_id='anthropic/claude-3-sonnet-20240229',
        developer='anthropic',
        inference_platform='anthropic',
        deployment_type='externally_managed',
        model_availability='closed_weights',
    ),
    'gemini-1.5-pro-001': ModelSpec(
        candidate_id='google/gemini-1.5-pro-001',
        developer='google',
        inference_platform='google',
        deployment_type='externally_managed',
        model_availability='closed_weights',
    ),
    'claude-3-haiku-20240307': ModelSpec(
        candidate_id='anthropic/claude-3-haiku-20240307',
        developer='anthropic',
        inference_platform='anthropic',
        deployment_type='externally_managed',
        model_availability='closed_weights',
    ),
    'gemini-1.0-pro': ModelSpec(
        candidate_id='google/gemini-1.0-pro',
        developer='google',
        inference_platform='google',
        deployment_type='externally_managed',
        model_availability='closed_weights',
    ),
    'hermes-2-pro-mistral-7b': ModelSpec(
        candidate_id='NousResearch/Hermes-2-Pro-Mistral-7B',
        developer='nousresearch',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
    ),
    'mistral-7b-instruct-v0.3': ModelSpec(
        candidate_id='mistralai/Mistral-7B-Instruct-v0.3',
        developer='mistral',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
    ),
    'c4ai-command-r-v01': ModelSpec(
        candidate_id='CohereLabs/c4ai-command-r-v01',
        developer='cohere',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
    ),
    'gorilla-openfunctions-v2': ModelSpec(
        candidate_id='gorilla-llm/gorilla-openfunctions-v2',
        developer='gorilla-llm',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
    ),
    'c4ai-command-r+': ModelSpec(
        candidate_id='CohereLabs/c4ai-command-r-plus',
        developer='cohere',
        inference_platform=None,
        deployment_type='self_deployed',
        model_availability='open_weights',
    ),
}

# Column order from Tables 5 & 11, with exact scenario counts from Tables 4 & 6.
# Tool augmentation slices have no per-column scenario counts stated in the paper.
SLICES: tuple[tuple[str, str, str, int | None, str], ...] = (
    ('Avg', 'overall', 'Overall', 1032, 'overall'),
    ('STC', 'single_tool_call', 'Scenario Category', 152, 'subtask'),
    ('MTC', 'multiple_tool_call', 'Scenario Category', 656, 'subtask'),
    ('SUT', 'single_user_turn', 'Scenario Category', 584, 'subtask'),
    ('MUT', 'multiple_user_turn', 'Scenario Category', 224, 'subtask'),
    ('SD', 'state_dependency', 'Scenario Category', 192, 'subtask'),
    ('C', 'canonicalization', 'Scenario Category', 472, 'subtask'),
    ('II', 'insufficient_information', 'Scenario Category', 224, 'subtask'),
    ('0 DT', 'distractor_tools_0', 'Tool Augmentation', None, 'subtask'),
    ('3 DT', 'distractor_tools_3', 'Tool Augmentation', None, 'subtask'),
    ('10 DT', 'distractor_tools_10', 'Tool Augmentation', None, 'subtask'),
    ('AT', 'all_tools', 'Tool Augmentation', None, 'subtask'),
    ('TNS', 'tool_name_scrambling', 'Tool Augmentation', None, 'subtask'),
    (
        'TDS',
        'tool_description_scrambling',
        'Tool Augmentation',
        None,
        'subtask',
    ),
    (
        'ADS',
        'argument_description_scrambling',
        'Tool Augmentation',
        None,
        'subtask',
    ),
    ('ATS', 'argument_type_scrambling', 'Tool Augmentation', None, 'subtask'),
)

PREFIX_CASING: dict[str, str] = {
    'anthropic': 'anthropic',
    'openai': 'openai',
    'google': 'google',
    'mistralai': 'mistralai',
    'coherelabs': 'CohereLabs',
    'nousresearch': 'NousResearch',
}


def _norm_model_key(raw: str) -> str:
    return re.sub(r'\s+', '-', raw.strip().lower())


def _slugify(value: str) -> str:
    return re.sub(r'[^a-z0-9._+-]+', '-', value.strip().lower()).strip('-')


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


def parse_paper_html(html: str) -> dict[str, Any]:
    """Parse ToolSandbox Tables 5, 9, and 11 from arXiv HTML."""
    parser = _ArxivTableParser()
    parser.feed(html)

    table5_rows: list[list[str]] | None = None
    table9_rows: list[list[str]] | None = None
    table11_rows: list[list[str]] | None = None

    for tbl in parser.tables:
        cap = tbl['caption']
        if 'Comparing the average similarity score broken down' in cap:
            table5_rows = tbl['rows']
        elif 'comparison between default prompting and ReAct prompting' in cap:
            table9_rows = tbl['rows']
        elif 'Comparing the average turn count broken down' in cap:
            table11_rows = tbl['rows']

    if not table5_rows:
        raise ValueError(
            'Could not find ToolSandbox Table 5 (average similarity) in HTML'
        )
    if not table11_rows:
        raise ValueError(
            'Could not find ToolSandbox Table 11 (average turn count) in HTML'
        )
    if not table9_rows:
        raise ValueError(
            'Could not find ToolSandbox Table 9 (ReAct prompting) in HTML'
        )

    default_models: dict[str, dict[str, Any]] = {}
    for row in table5_rows:
        if len(row) != 17 or row[0].strip().lower() in ('', 'model'):
            continue
        raw_name = row[0].strip()
        key = _norm_model_key(raw_name)
        sim_scores = {
            slug: float(row[idx + 1].strip())
            for idx, (_code, slug, _grp, _n, _lvl) in enumerate(SLICES)
        }
        default_models[key] = {
            'raw_name': raw_name,
            'similarity': sim_scores,
            'turn_count': {},
        }

    for row in table11_rows:
        if len(row) != 17 or row[0].strip().lower() in ('', 'model'):
            continue
        raw_name = row[0].strip()
        key = _norm_model_key(raw_name)
        entry = default_models.setdefault(
            key, {'raw_name': raw_name, 'similarity': {}, 'turn_count': {}}
        )
        entry['turn_count'] = {
            slug: float(row[idx + 1].strip())
            for idx, (_code, slug, _grp, _n, _lvl) in enumerate(SLICES)
        }

    react_models: dict[str, dict[str, Any]] = {}
    for row in table9_rows:
        if len(row) != 3 or row[0].strip().lower() in ('', 'model'):
            continue
        raw_name = row[0].strip()
        key = _norm_model_key(raw_name)
        react_models[key] = {
            'raw_name': raw_name,
            'baseline_score': float(row[1].strip()),
            'react_score': float(row[2].strip()),
        }

    if not default_models:
        raise ValueError('No model rows parsed from ToolSandbox HTML tables')

    return {'default': default_models, 'react': react_models}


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
    """Fetch the pinned ToolSandbox arXiv HTML paper and record raw capture."""
    resp = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=60)
    resp.raise_for_status()
    raw_capture.record(
        f'toolsandbox_{ARXIV_ID}.html',
        resp.content,
        url=url,
        content_type=resp.headers.get('Content-Type') or 'text/html',
    )
    return resp.text


def _resolve_model_info(
    raw_name: str,
    spec: ModelSpec,
    resolved_map: dict[str, tuple[str | None, dict[str, str]]],
    registry: Registry,
) -> tuple[ModelInfo, str, str]:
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

    model_details: dict[str, str] = {
        'deployment_type': spec.deployment_type,
        'model_availability': spec.model_availability,
        'source_model_label': raw_name,
        **reg_prov,
    }
    if canonical_id is None:
        model_details['model_registry_verified'] = 'false'
    elif prefix_rewritten:
        model_details['model_registry_canonical_id'] = canonical_id

    model_info = ModelInfo(
        name=raw_name,
        id=model_id,
        developer=developer,
        inference_platform=spec.inference_platform,
        additional_details=model_details,
    )
    return model_info, dev_dir, model_dir


def convert_html(
    html: str,
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert ToolSandbox arXiv HTML tables into EEE aggregate EvaluationLogs."""
    parsed = parse_paper_html(html)
    default_models: dict[str, dict[str, Any]] = parsed['default']
    react_models: dict[str, dict[str, Any]] = parsed['react']
    registry = Registry(enabled=resolve)

    all_keys = set(default_models) | set(react_models)
    candidate_queries = [
        MODEL_SPECS[k].candidate_id for k in all_keys if k in MODEL_SPECS
    ]
    resolved_map = _batch_resolve_models(candidate_queries, enabled=resolve)

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    total_source_rows = len(default_models) + len(react_models)

    for key, entry in default_models.items():
        raw_name = str(entry['raw_name'])
        spec = MODEL_SPECS.get(key)
        if spec is None:
            failures.append(
                SourceRecordFailure(
                    source_ref=raw_name,
                    reason=f'unmapped model label {raw_name!r} in ToolSandbox Tables 5/11',
                    source_record={'raw_name': raw_name, 'key': key},
                )
            )
            continue

        model_info, dev_dir, model_dir = _resolve_model_info(
            raw_name, spec, resolved_map, registry
        )
        gen_config = GenerationConfig(
            additional_details={
                'prompting_strategy': 'default',
                'paper_version': ARXIV_ID,
            }
        )

        eval_results: list[EvaluationResult] = []
        for code, slug, group_name, n_scenarios, agg_level in SLICES:
            source_data = SourceDataUrl(
                dataset_name='ToolSandbox',
                source_type='url',
                url=[GITHUB_REPO_URL, PAPER_ABS_URL],
                additional_details={
                    'slice': slug,
                    'slice_code': code,
                    'slice_group': group_name,
                },
            )
            uncertainty = (
                Uncertainty(num_samples=n_scenarios)
                if n_scenarios is not None
                else None
            )

            if slug in entry['similarity']:
                sim_val = require_finite_number(
                    entry['similarity'][slug], f'{raw_name}:{slug}:similarity'
                )
                eval_results.append(
                    EvaluationResult(
                        evaluation_name=f'toolsandbox.{slug}',
                        source_data=source_data,
                        evaluation_results_timestamp=PAPER_UPDATED_EPOCH,
                        metric_config=MetricConfig(
                            evaluation_description=(
                                'Average Milestone Similarity Score (0-100) from '
                                'ToolSandbox Table 5.'
                            ),
                            metric_id='toolsandbox.average_similarity',
                            metric_name='Average Milestone Similarity Score',
                            metric_kind='score',
                            metric_unit='percent',
                            lower_is_better=False,
                            score_type='continuous',
                            min_score=0.0,
                            max_score=100.0,
                            additional_details={
                                'aggregation_level': agg_level,
                                'slice_group': group_name,
                                'paper_table': 'Table 5',
                                'scale': 'percent_0_100',
                            },
                        ),
                        score_details=ScoreDetails(
                            score=sim_val,
                            uncertainty=uncertainty,
                            additional_details={
                                'aggregation_level': agg_level,
                                'paper_table': 'Table 5',
                            },
                        ),
                        generation_config=gen_config,
                    )
                )

            if slug in entry['turn_count']:
                turns_val = require_finite_number(
                    entry['turn_count'][slug], f'{raw_name}:{slug}:turn_count'
                )
                eval_results.append(
                    EvaluationResult(
                        evaluation_name=f'toolsandbox.{slug}',
                        source_data=source_data,
                        evaluation_results_timestamp=PAPER_UPDATED_EPOCH,
                        metric_config=MetricConfig(
                            evaluation_description=(
                                'Average conversational turn count per trajectory '
                                'from ToolSandbox Table 11 (lower is more efficient).'
                            ),
                            metric_id='toolsandbox.average_turn_count',
                            metric_name='Average Turn Count',
                            metric_kind='count',
                            metric_unit='turns',
                            lower_is_better=True,
                            score_type='continuous',
                            min_score=0.0,
                            max_score=float('inf'),
                            additional_details={
                                'aggregation_level': agg_level,
                                'slice_group': group_name,
                                'paper_table': 'Table 11',
                            },
                        ),
                        score_details=ScoreDetails(
                            score=turns_val,
                            uncertainty=uncertainty,
                            additional_details={
                                'aggregation_level': agg_level,
                                'paper_table': 'Table 11',
                            },
                        ),
                        generation_config=gen_config,
                    )
                )

        eval_id = f'{COLLECTION}/{_slugify(key)}/arXiv:{ARXIV_ID}/default'
        log = EvaluationLog(
            schema_version=SCHEMA_VERSION,
            evaluation_id=eval_id,
            evaluation_timestamp=PAPER_UPDATED_EPOCH,
            retrieved_timestamp=retrieved,
            source_metadata=SourceMetadata(
                source_name=f'ToolSandbox Paper ({ARXIV_ID})',
                source_type='documentation',
                source_organization_name='Apple',
                source_organization_url=GITHUB_REPO_URL,
                evaluator_relationship='third_party',
                additional_details={
                    'paper_url': PAPER_ABS_URL,
                    'paper_html_url': PAPER_HTML_URL,
                    'paper_version': ARXIV_ID,
                    'prompting_strategy': 'default',
                    'tables_parsed': 'Table 5 (Average Similarity), Table 11 (Average Turn Count)',
                },
            ),
            eval_library=EvalLibrary(name='toolsandbox', version='unknown'),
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

    for key, entry in react_models.items():
        raw_name = str(entry['raw_name'])
        spec = MODEL_SPECS.get(key)
        if spec is None:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'{raw_name} (ReAct)',
                    reason=f'unmapped model label {raw_name!r} in ToolSandbox Table 9',
                    source_record={'raw_name': raw_name, 'key': key},
                )
            )
            continue

        model_info, dev_dir, model_dir = _resolve_model_info(
            raw_name, spec, resolved_map, registry
        )
        react_val = require_finite_number(
            entry['react_score'], f'{raw_name}:react:similarity'
        )
        source_data = SourceDataUrl(
            dataset_name='ToolSandbox',
            source_type='url',
            url=[GITHUB_REPO_URL, PAPER_ABS_URL],
            additional_details={
                'slice': 'overall',
                'slice_code': 'Avg',
                'slice_group': 'Overall',
            },
        )
        gen_config = GenerationConfig(
            additional_details={
                'prompting_strategy': 'react',
                'paper_version': ARXIV_ID,
            }
        )
        eval_id = f'{COLLECTION}/{_slugify(key)}/arXiv:{ARXIV_ID}/react'
        log = EvaluationLog(
            schema_version=SCHEMA_VERSION,
            evaluation_id=eval_id,
            evaluation_timestamp=PAPER_UPDATED_EPOCH,
            retrieved_timestamp=retrieved,
            source_metadata=SourceMetadata(
                source_name=f'ToolSandbox Paper ({ARXIV_ID})',
                source_type='documentation',
                source_organization_name='Apple',
                source_organization_url=GITHUB_REPO_URL,
                evaluator_relationship='third_party',
                additional_details={
                    'paper_url': PAPER_ABS_URL,
                    'paper_html_url': PAPER_HTML_URL,
                    'paper_version': ARXIV_ID,
                    'prompting_strategy': 'react',
                    'tables_parsed': 'Table 9 (ReAct prompting comparison)',
                },
            ),
            eval_library=EvalLibrary(name='toolsandbox', version='unknown'),
            model_info=model_info,
            evaluation_results=[
                EvaluationResult(
                    evaluation_name='toolsandbox.overall',
                    source_data=source_data,
                    evaluation_results_timestamp=PAPER_UPDATED_EPOCH,
                    metric_config=MetricConfig(
                        evaluation_description=(
                            'Average Milestone Similarity Score (0-100) with ReAct '
                            'prompting from ToolSandbox Table 9.'
                        ),
                        metric_id='toolsandbox.average_similarity',
                        metric_name='Average Milestone Similarity Score',
                        metric_kind='score',
                        metric_unit='percent',
                        lower_is_better=False,
                        score_type='continuous',
                        min_score=0.0,
                        max_score=100.0,
                        additional_details={
                            'aggregation_level': 'overall',
                            'prompting_strategy': 'react',
                            'paper_table': 'Table 9',
                            'scale': 'percent_0_100',
                        },
                    ),
                    score_details=ScoreDetails(
                        score=react_val,
                        uncertainty=Uncertainty(num_samples=1032),
                        additional_details={
                            'aggregation_level': 'overall',
                            'prompting_strategy': 'react',
                            'paper_table': 'Table 9',
                        },
                    ),
                    generation_config=gen_config,
                )
            ],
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
        total_records=total_source_rows,
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the ToolSandbox adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('/tmp/eee-toolsandbox/data') / COLLECTION,
        help='Directory to write data/toolsandbox/<dev>/<model>/{uuid}.json logs.',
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
    """Fetch (or load) ToolSandbox paper HTML, convert, and publish EEE logs."""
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
        f'{result.source_name}: {result.total_records} model-runs, '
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

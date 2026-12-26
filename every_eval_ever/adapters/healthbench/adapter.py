"""Convert HealthBench (arXiv:2505.08775v1) benchmark results into EEE logs.

Parses three official evaluation tables directly from OpenAI's pinned
HealthBench arXiv HTML paper (`https://arxiv.org/html/2505.08775v1`):
- Table 6: Meta-evaluation Macro F1 by grader model (5 models).
- Table 7: HealthBench Overall 16-run mean/min/max/std across 5,000
  conversations (5 models).
- Table 8: HealthBench Consensus overall + 34 physician-consensus criteria
  (9 models).

For rubric-graded evaluations (Tables 7 and 8), extracts the verbatim
`GRADER_TEMPLATE` from the pinned `openai/simple-evals` commit so every
`metric_config.llm_scoring` carries the exact judge prompt and GPT-4.1
grader `ModelInfo`.

Usage:
    uv run python -m every_eval_ever.adapters.healthbench.adapter \\
        --output-dir /tmp/eee-healthbench/data/healthbench
"""

from __future__ import annotations

import argparse
import ast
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
    JudgeConfig,
    LlmScoring,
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

COLLECTION = 'healthbench'
ARXIV_ID = '2505.08775v1'
PAPER_HTML_URL = f'https://arxiv.org/html/{ARXIV_ID}'
PAPER_ABS_URL = f'https://arxiv.org/abs/{ARXIV_ID}'
SIMPLE_EVALS_REPO = 'openai/simple-evals'
SIMPLE_EVALS_COMMIT = '652c89d0ca9df547706735883097e9537d40dc47'
SIMPLE_EVALS_GITHUB_URL = f'https://github.com/{SIMPLE_EVALS_REPO}'
GRADER_PY_URL = (
    f'https://raw.githubusercontent.com/{SIMPLE_EVALS_REPO}/'
    f'{SIMPLE_EVALS_COMMIT}/healthbench_eval.py'
)
HF_DATASET_REPO = 'openai/healthbench'
HF_DATASET_COMMIT = '40ee1968852fc57f625934251ac22be47077a8fb'
DATA_FILE_EVAL = '2025-05-07-06-14-12_oss_eval.jsonl'
DATA_FILE_CONSENSUS = 'consensus_2025-05-09-20-00-46.jsonl'
DATA_FILE_META_EVAL = '2025-05-07-06-14-12_oss_meta_eval.jsonl'
# arXiv:2505.08775v1 published/updated timestamp: 2025-05-13T17:53:59Z
PAPER_UPDATED_EPOCH = '1747158839'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-healthbench-adapter'

GRADER_MODEL_INFO = ModelInfo(
    name='GPT-4.1',
    id='openai/gpt-4.1-2025-04-14',
    developer='openai',
    inference_platform='openai',
    additional_details={
        'deployment_type': 'externally_managed',
        'model_availability': 'closed_weights',
        'role': 'healthbench_rubric_grader',
    },
)


@dataclass(frozen=True)
class ModelSpec:
    """Source model metadata grounded in HealthBench Section 6 and Appendix."""

    candidate_id: str
    developer: str
    inference_platform: str | None
    deployment_type: str
    model_availability: str
    evaluator_relationship: str
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning: bool | None = None
    gen_notes: str | None = None


MODEL_SPECS: dict[str, ModelSpec] = {
    'gpt-4.1': ModelSpec(
        candidate_id='openai/gpt-4.1-2025-04-14',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='first_party',
        temperature=1.0,
    ),
    'gpt-4.1-mini': ModelSpec(
        candidate_id='openai/gpt-4.1-mini-2025-04-14',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='first_party',
        temperature=1.0,
    ),
    'gpt-4.1-nano': ModelSpec(
        candidate_id='openai/gpt-4.1-nano-2025-04-14',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='first_party',
        temperature=1.0,
    ),
    'o3': ModelSpec(
        candidate_id='openai/o3',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='first_party',
        temperature=1.0,
        reasoning=True,
    ),
    'o1': ModelSpec(
        candidate_id='openai/o1',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='first_party',
        temperature=1.0,
        reasoning=True,
    ),
    'o4-mini': ModelSpec(
        candidate_id='openai/o4-mini',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='first_party',
        temperature=1.0,
        reasoning=True,
    ),
    'gpt-4o-(aug-2024)': ModelSpec(
        candidate_id='openai/gpt-4o-2024-08-06',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='first_party',
        temperature=1.0,
    ),
    'gpt-3.5-turbo': ModelSpec(
        candidate_id='openai/gpt-3.5-turbo',
        developer='openai',
        inference_platform='openai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='first_party',
        temperature=1.0,
    ),
    'grok-3': ModelSpec(
        candidate_id='xai/grok-3',
        developer='xai',
        inference_platform='xai',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='third_party',
        temperature=0.1,
        max_tokens=9000,
    ),
    'gemini-2.5-pro-(mar-2025)': ModelSpec(
        candidate_id='google/gemini-2.5-pro-exp-03-25',
        developer='google',
        inference_platform='google',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='third_party',
        max_tokens=16384,
        reasoning=True,
        gen_notes='thinking_budget_tokens=24576, max_tokens=16k via Gemini API',
    ),
    'claude-3.7-sonnet-(extended-thinking)': ModelSpec(
        candidate_id='anthropic/claude-3-7-sonnet-20250219',
        developer='anthropic',
        inference_platform='anthropic',
        deployment_type='externally_managed',
        model_availability='closed_weights',
        evaluator_relationship='third_party',
        temperature=1.0,
        max_tokens=4096,
        reasoning=True,
        gen_notes='extended_thinking_budget_tokens=16384',
    ),
    'llama-4-maverick': ModelSpec(
        candidate_id='meta-llama/Llama-4-Maverick-17B-128E-Instruct',
        developer='meta',
        inference_platform='unknown',
        deployment_type='unknown',
        model_availability='open_weights',
        evaluator_relationship='third_party',
    ),
}

PREFIX_CASING: dict[str, str] = {
    'anthropic': 'anthropic',
    'openai': 'openai',
    'google': 'google',
    'meta-llama': 'meta-llama',
    'xai': 'xai',
}


def _norm_model_key(raw: str) -> str:
    return re.sub(r'\s+', '-', raw.strip().lower())


def _slugify(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', value.strip().lower()).strip('_')


def extract_grader_template(grader_py_source: str) -> str:
    """Extract the verbatim GRADER_TEMPLATE string from healthbench_eval.py."""
    tree = ast.parse(grader_py_source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == 'GRADER_TEMPLATE':
                    # Handles both plain string literals and `"""...""".strip()`.
                    val = node.value
                    if (
                        isinstance(val, ast.Call)
                        and isinstance(val.func, ast.Attribute)
                        and val.func.attr == 'strip'
                        and isinstance(val.func.value, ast.Constant)
                        and isinstance(val.func.value.value, str)
                    ):
                        return val.func.value.value.strip()
                    if isinstance(val, ast.Constant) and isinstance(
                        val.value, str
                    ):
                        return val.value.strip()
    raise ValueError('Could not find GRADER_TEMPLATE in healthbench_eval.py')


class _ArxivFigureTableParser(HTMLParser):
    """Extract tables inside <figure> blocks along with their captions."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict[str, Any]] = []
        self._figure_depth = 0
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

        if tag == 'figure':
            if self._figure_depth == 0:
                self._caption_parts = []
                self._rows = []
            self._figure_depth += 1
        elif self._figure_depth > 0 and tag == 'figcaption':
            self._in_caption = True
        elif self._figure_depth > 0 and tag == 'table' and not self._in_table:
            self._in_table = True
            self._rows = []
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

        if tag == 'figure' and self._figure_depth > 0:
            self._figure_depth -= 1
            if self._figure_depth == 0:
                caption = ' '.join(''.join(self._caption_parts).split())
                if self._rows:
                    self.tables.append({'caption': caption, 'rows': self._rows})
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


def parse_paper_html(html: str) -> dict[str, dict[str, Any]]:
    """Parse HealthBench Tables 6, 7, and 8 from arXiv HTML."""
    parser = _ArxivFigureTableParser()
    parser.feed(html)

    table6_rows: list[list[str]] | None = None
    table7_rows: list[list[str]] | None = None
    table8_rows: list[list[str]] | None = None

    for tbl in parser.tables:
        cap = tbl['caption']
        if 'Meta-evaluation' in cap and 'by grader model' in cap:
            table6_rows = tbl['rows']
        elif 'Variability of HealthBench overall scores' in cap:
            table7_rows = tbl['rows']
        elif 'HealthBench Consensus results broken down' in cap:
            table8_rows = tbl['rows']

    if not table6_rows:
        raise ValueError(
            'Could not find HealthBench Table 6 (meta-eval MF1) in HTML'
        )
    if not table7_rows:
        raise ValueError(
            'Could not find HealthBench Table 7 (overall 16-run scores) in HTML'
        )
    if not table8_rows:
        raise ValueError(
            'Could not find HealthBench Table 8 (consensus criteria) in HTML'
        )

    models: dict[str, dict[str, Any]] = {}

    def _ensure(raw_name: str) -> dict[str, Any]:
        key = _norm_model_key(raw_name)
        return models.setdefault(
            key,
            {
                'raw_name': raw_name.strip(),
                'overall': None,
                'consensus_overall': None,
                'consensus_criteria': [],
                'meta_eval_mf1': None,
            },
        )

    # Table 6: Meta-evaluation MF1 by grader model
    for row in table6_rows:
        if len(row) != 2 or row[0].strip().lower() == 'model':
            continue
        entry = _ensure(row[0])
        entry['meta_eval_mf1'] = float(row[1].strip())

    # Table 7: Variability of HealthBench overall scores across 16 runs
    for row in table7_rows:
        if len(row) != 5 or row[0].strip().lower() == 'model':
            continue
        entry = _ensure(row[0])
        entry['overall'] = {
            'mean': float(row[1].strip()),
            'min': float(row[2].strip()),
            'max': float(row[3].strip()),
            'std': float(row[4].strip()),
        }

    # Table 8: HealthBench Consensus (header + Overall score + 34 criteria)
    header = table8_rows[0]
    if len(header) < 4 or header[0].strip().lower() != 'theme':
        raise ValueError(f'Unexpected Table 8 header: {header!r}')
    model_headers = [m.strip() for m in header[3:]]

    current_theme = ''
    current_category = ''
    for row in table8_rows[1:]:
        if len(row) != len(header):
            continue
        theme = row[0].strip()
        category = row[1].strip()
        criterion = row[2].strip()
        if theme.lower() == 'overall score':
            for model_name, cell in zip(model_headers, row[3:]):
                entry = _ensure(model_name)
                entry['consensus_overall'] = float(cell.strip())
            continue

        if theme:
            current_theme = theme
        if category:
            current_category = category
        for model_name, cell in zip(model_headers, row[3:]):
            entry = _ensure(model_name)
            entry['consensus_criteria'].append(
                {
                    'theme': current_theme,
                    'category': current_category,
                    'criterion': criterion,
                    'score': float(cell.strip()),
                }
            )

    if not models:
        raise ValueError('No model rows parsed from HealthBench HTML tables')
    return models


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
    """Fetch pinned HealthBench arXiv HTML and record raw capture."""
    html_resp = requests.get(
        url, headers={'User-Agent': USER_AGENT}, timeout=60
    )
    html_resp.raise_for_status()
    raw_capture.record(
        f'healthbench_{ARXIV_ID}.html',
        html_resp.content,
        url=url,
        content_type=html_resp.headers.get('Content-Type') or 'text/html',
    )
    return html_resp.text


def fetch_grader_py(url: str = GRADER_PY_URL) -> str:
    """Fetch pinned simple-evals healthbench_eval.py and record raw capture."""
    grader_resp = requests.get(
        url, headers={'User-Agent': USER_AGENT}, timeout=60
    )
    grader_resp.raise_for_status()
    raw_capture.record(
        f'healthbench_eval_{SIMPLE_EVALS_COMMIT}.py',
        grader_resp.content,
        url=url,
        content_type='text/x-python',
    )
    return grader_resp.text


def convert_sources(
    html: str,
    grader_py_source: str,
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert HealthBench arXiv HTML + grader prompt into EEE aggregate logs."""
    parsed = parse_paper_html(html)
    grader_template = extract_grader_template(grader_py_source)
    registry = Registry(enabled=resolve)

    llm_scoring_overall = LlmScoring(
        judges=[JudgeConfig(model_info=GRADER_MODEL_INFO)],
        input_prompt=grader_template,
        additional_details={
            'grader_script_url': GRADER_PY_URL,
            'simple_evals_commit': SIMPLE_EVALS_COMMIT,
            'aggregation_rule': (
                'Point-weighted rubric satisfaction per conversation, averaged '
                'across 5,000 conversations and clipped to [0, 1].'
            ),
        },
    )
    llm_scoring_consensus = LlmScoring(
        judges=[JudgeConfig(model_info=GRADER_MODEL_INFO)],
        input_prompt=grader_template,
        additional_details={
            'grader_script_url': GRADER_PY_URL,
            'simple_evals_commit': SIMPLE_EVALS_COMMIT,
            'aggregation_rule': (
                'Positive-point physician-validated consensus criteria only '
                '(no negative points); satisfaction rate across HealthBench Consensus.'
            ),
        },
    )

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
                    reason=f'unmapped model label {raw_name!r} in HealthBench paper',
                    source_record={'raw_name': raw_name, 'key': key},
                )
            )
            continue

        canonical_id, reg_prov = resolved_map.get(
            spec.candidate_id,
            (None, {'model_registry_strategy': 'registry_disabled'}),
        )
        raw_model_id = canonical_id or spec.candidate_id
        if '/' in raw_model_id:
            pref, leaf = raw_model_id.split('/', 1)
            pref = PREFIX_CASING.get(pref.lower(), pref)
            model_id = f'{pref}/{leaf}'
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

        model_info = ModelInfo(
            name=raw_name,
            id=model_id,
            developer=developer,
            inference_platform=spec.inference_platform,
            additional_details=model_details,
        )

        gen_args_kwargs: dict[str, Any] = {}
        if spec.temperature is not None:
            gen_args_kwargs['temperature'] = spec.temperature
        if spec.max_tokens is not None:
            gen_args_kwargs['max_tokens'] = spec.max_tokens
        if spec.reasoning is not None:
            gen_args_kwargs['reasoning'] = spec.reasoning
        gen_details: dict[str, str] = {'paper_version': ARXIV_ID}
        if spec.gen_notes:
            gen_details['sampling_notes'] = spec.gen_notes
        gen_config = GenerationConfig(
            generation_args=GenerationArgs(**gen_args_kwargs)
            if gen_args_kwargs
            else None,
            additional_details=gen_details,
        )

        base_source_details = {
            'github_repo': SIMPLE_EVALS_GITHUB_URL,
            'simple_evals_commit': SIMPLE_EVALS_COMMIT,
            'hf_commit': HF_DATASET_COMMIT,
            'paper_url': PAPER_ABS_URL,
        }

        # Table 6 (meta-eval) runs the evaluated model as a rubric grader rather
        # than response generator, so do not attach Section 6.1 response temperature.
        meta_eval_gen_config = GenerationConfig(
            generation_args=(
                GenerationArgs(reasoning=spec.reasoning)
                if spec.reasoning is not None
                else None
            ),
            additional_details={
                'paper_version': ARXIV_ID,
                'role': 'rubric_grader_meta_eval',
            },
        )

        eval_results: list[EvaluationResult] = []

        # Table 7: HealthBench Overall (16-run mean across 5,000 conversations)
        if entry['overall'] is not None:
            ov = entry['overall']
            mean_val = require_finite_number(
                ov['mean'], f'{raw_name}:overall:mean'
            )
            eval_results.append(
                EvaluationResult(
                    evaluation_name='healthbench.overall',
                    source_data=SourceDataHf(
                        dataset_name='HealthBench',
                        source_type='hf_dataset',
                        hf_repo=HF_DATASET_REPO,
                        additional_details={
                            **base_source_details,
                            'data_file': DATA_FILE_EVAL,
                            'subset': 'full_5000',
                        },
                    ),
                    evaluation_timestamp=PAPER_UPDATED_EPOCH,
                    metric_config=MetricConfig(
                        evaluation_description=(
                            'HealthBench overall rubric score clipped to [0, 1], '
                            'averaged across 16 independent evaluation runs (Table 7).'
                        ),
                        metric_id='healthbench-score',
                        metric_name='HealthBench Score',
                        metric_kind='score',
                        metric_unit='proportion',
                        lower_is_better=False,
                        score_type='continuous',
                        min_score=0.0,
                        max_score=1.0,
                        llm_scoring=llm_scoring_overall,
                        additional_details={
                            'aggregation_level': 'overall',
                            'paper_table': 'Table 7',
                        },
                    ),
                    score_details=ScoreDetails(
                        score=mean_val,
                        uncertainty=Uncertainty(num_samples=5000),
                        details={
                            'aggregation_level': 'overall',
                            'paper_table': 'Table 7',
                            'num_runs': '16',
                            'across_runs_min': str(ov['min']),
                            'across_runs_max': str(ov['max']),
                            'across_runs_std': str(ov['std']),
                        },
                    ),
                    generation_config=gen_config,
                )
            )

        # Table 8: HealthBench Consensus overall (3,671 examples per Section 3)
        if entry['consensus_overall'] is not None:
            co_val = require_finite_number(
                entry['consensus_overall'], f'{raw_name}:consensus:overall'
            )
            eval_results.append(
                EvaluationResult(
                    evaluation_name='healthbench.consensus.overall',
                    source_data=SourceDataHf(
                        dataset_name='HealthBench Consensus',
                        source_type='hf_dataset',
                        hf_repo=HF_DATASET_REPO,
                        additional_details={
                            **base_source_details,
                            'data_file': DATA_FILE_CONSENSUS,
                            'subset': 'consensus',
                        },
                    ),
                    evaluation_timestamp=PAPER_UPDATED_EPOCH,
                    metric_config=MetricConfig(
                        evaluation_description=(
                            'HealthBench Consensus overall score across 37 '
                            'category x criterion rows covering 34 unique '
                            'physician-validated consensus criteria (Table 8).'
                        ),
                        metric_id='healthbench.consensus_score',
                        metric_name='HealthBench Consensus Score',
                        metric_kind='score',
                        metric_unit='proportion',
                        lower_is_better=False,
                        score_type='continuous',
                        min_score=0.0,
                        max_score=1.0,
                        llm_scoring=llm_scoring_consensus,
                        additional_details={
                            'aggregation_level': 'overall',
                            'paper_table': 'Table 8',
                        },
                    ),
                    score_details=ScoreDetails(
                        score=co_val,
                        uncertainty=Uncertainty(num_samples=3671),
                        details={
                            'aggregation_level': 'overall',
                            'paper_table': 'Table 8',
                        },
                    ),
                    generation_config=gen_config,
                )
            )

        # Table 8: HealthBench Consensus 37 per-(category, criterion) rows
        for crit in entry['consensus_criteria']:
            c_val = require_finite_number(
                crit['score'],
                f"{raw_name}:consensus:{crit['theme']}:{crit['category']}:{crit['criterion']}",
            )
            eval_name = (
                f"healthbench.consensus.{_slugify(crit['theme'])}"
                f".{_slugify(crit['category'])}.{_slugify(crit['criterion'])}"
            )
            eval_results.append(
                EvaluationResult(
                    evaluation_name=eval_name,
                    source_data=SourceDataHf(
                        dataset_name='HealthBench Consensus',
                        source_type='hf_dataset',
                        hf_repo=HF_DATASET_REPO,
                        additional_details={
                            **base_source_details,
                            'data_file': DATA_FILE_CONSENSUS,
                            'theme': crit['theme'],
                            'consensus_category': crit['category'],
                            'consensus_criterion': crit['criterion'],
                        },
                    ),
                    evaluation_timestamp=PAPER_UPDATED_EPOCH,
                    metric_config=MetricConfig(
                        evaluation_description=(
                            f"HealthBench Consensus criterion score for "
                            f"{crit['theme']} / {crit['category']} / {crit['criterion']} (Table 8)."
                        ),
                        metric_id='healthbench.consensus_score',
                        metric_name='HealthBench Consensus Score',
                        metric_kind='score',
                        metric_unit='proportion',
                        lower_is_better=False,
                        score_type='continuous',
                        min_score=0.0,
                        max_score=1.0,
                        llm_scoring=llm_scoring_consensus,
                        additional_details={
                            'aggregation_level': 'subtask',
                            'theme': crit['theme'],
                            'consensus_category': crit['category'],
                            'consensus_criterion': crit['criterion'],
                            'paper_table': 'Table 8',
                        },
                    ),
                    score_details=ScoreDetails(
                        score=c_val,
                        details={
                            'aggregation_level': 'subtask',
                            'paper_table': 'Table 8',
                        },
                    ),
                    generation_config=gen_config,
                )
            )

        # Table 6: Meta-evaluation MF1 (evaluated model acts as grader against physicians)
        if entry['meta_eval_mf1'] is not None:
            mf1_val = require_finite_number(
                entry['meta_eval_mf1'], f'{raw_name}:meta_eval:mf1'
            )
            eval_results.append(
                EvaluationResult(
                    evaluation_name='healthbench.meta_eval',
                    source_data=SourceDataHf(
                        dataset_name='HealthBench Meta-Eval',
                        source_type='hf_dataset',
                        hf_repo=HF_DATASET_REPO,
                        additional_details={
                            **base_source_details,
                            'data_file': DATA_FILE_META_EVAL,
                            'subset': 'meta_eval_grader_agreement',
                        },
                    ),
                    evaluation_timestamp=PAPER_UPDATED_EPOCH,
                    metric_config=MetricConfig(
                        evaluation_description=(
                            'Meta-evaluation Macro F1 agreement between the '
                            'evaluated model acting as rubric grader and '
                            'physician consensus labels (Table 6).'
                        ),
                        metric_id='macro-f1',
                        metric_name='Macro F1',
                        metric_kind='f1',
                        metric_unit='proportion',
                        lower_is_better=False,
                        score_type='continuous',
                        min_score=0.0,
                        max_score=1.0,
                        additional_details={
                            'aggregation_level': 'overall',
                            'paper_table': 'Table 6',
                        },
                    ),
                    score_details=ScoreDetails(
                        score=mf1_val,
                        details={
                            'aggregation_level': 'overall',
                            'paper_table': 'Table 6',
                        },
                    ),
                    generation_config=meta_eval_gen_config,
                )
            )

        eval_id = f'{COLLECTION}/openai-paper/{_slugify(key)}/arXiv:{ARXIV_ID}'
        tables_list: list[str] = []
        if entry['meta_eval_mf1'] is not None:
            tables_list.append('Table 6 (Meta-Eval MF1)')
        if entry['overall'] is not None:
            tables_list.append('Table 7 (Overall 16-run mean)')
        if entry['consensus_overall'] is not None or entry['consensus_criteria']:
            tables_list.append(
                'Table 8 (Consensus overall + 37 category x criterion rows)'
            )
        log = EvaluationLog(
            schema_version=SCHEMA_VERSION,
            evaluation_id=eval_id,
            evaluation_timestamp=PAPER_UPDATED_EPOCH,
            retrieved_timestamp=retrieved,
            source_metadata=SourceMetadata(
                source_name=f'HealthBench Paper ({ARXIV_ID})',
                source_type='documentation',
                source_organization_name='OpenAI',
                source_organization_url=SIMPLE_EVALS_GITHUB_URL,
                evaluator_relationship=spec.evaluator_relationship,
                additional_details={
                    'paper_url': PAPER_ABS_URL,
                    'paper_html_url': PAPER_HTML_URL,
                    'paper_version': ARXIV_ID,
                    'simple_evals_commit': SIMPLE_EVALS_COMMIT,
                    'tables_parsed': ', '.join(tables_list),
                },
            ),
            eval_library=EvalLibrary(name='simple-evals', version='unknown'),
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
    """Parse CLI arguments for the HealthBench adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('/tmp/eee-healthbench/data') / COLLECTION,
        help='Directory to write data/healthbench/<dev>/<model>/{uuid}.json logs.',
    )
    parser.add_argument(
        '--input-html',
        type=Path,
        help='Read a saved arXiv HTML file offline instead of fetching over HTTP.',
    )
    parser.add_argument(
        '--grader-py',
        type=Path,
        help='Read a saved healthbench_eval.py offline instead of fetching over HTTP.',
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
        help='Print the pinned paper + simple-evals version identifier and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) HealthBench paper HTML & grader prompt, convert, and publish."""
    if args.emit_source_version:
        print(f'{COLLECTION}:{ARXIV_ID}:{SIMPLE_EVALS_COMMIT[:12]}')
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

    if args.grader_py:
        grader_py = args.grader_py.read_text(encoding='utf-8')
    else:
        grader_py = fetch_grader_py()

    result = convert_sources(
        html,
        grader_py,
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

    t6_count = sum(
        1
        for out in result.records
        if any('meta_eval' in r.evaluation_name for r in out.eval_log.evaluation_results)
    )
    t7_count = sum(
        1
        for out in result.records
        if any(r.evaluation_name == 'healthbench.overall' for r in out.eval_log.evaluation_results)
    )
    t8_records = [
        out
        for out in result.records
        if any(
            r.evaluation_name == 'healthbench.consensus.overall'
            for r in out.eval_log.evaluation_results
        )
    ]
    t8_criteria_counts = {
        sum(
            1
            for r in out.eval_log.evaluation_results
            if r.evaluation_name.startswith('healthbench.consensus.')
            and r.evaluation_name != 'healthbench.consensus.overall'
        )
        for out in t8_records
    }
    if (
        len(result.records) != 12
        or t6_count != 5
        or t7_count != 5
        or len(t8_records) != 9
        or t8_criteria_counts != {37}
    ):
        raise ValueError(
            f'HealthBench count check failed for {ARXIV_ID}: '
            f'models={len(result.records)} (expected 12), '
            f'table6={t6_count} (expected 5), table7={t7_count} (expected 5), '
            f'table8={len(t8_records)} (expected 9), '
            f'consensus_criteria={sorted(t8_criteria_counts)} (expected [37])'
        )

    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} models, '
        f'{len(paths)} records, {len(result.failures)} failures'
    )
    return paths


if __name__ == '__main__':
    run(parse_args())

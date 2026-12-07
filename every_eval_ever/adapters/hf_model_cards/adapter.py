"""Convert pinned Hugging Face model-card README evaluation tables into EEE logs.

Each supported model card is pinned to an immutable Hugging Face commit SHA with
explicit, reviewed table, column, and metric-bound declarations so no score scale
or model identity is guessed. First-party publisher models receive
``evaluator_relationship="first_party"`` while comparator baselines in the same
table receive ``evaluator_relationship="third_party"``.

Usage:
    uv run python -m every_eval_ever.adapters.hf_model_cards.adapter \
        --output-dir /tmp/eee-hf-model-cards/data/hf-model-cards
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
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
    SourceDataUrl,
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
from every_eval_ever.helpers.eval_card_registry import (
    Registry,
    hf_namespace_of,
)
from every_eval_ever.helpers.io import (
    datastore_path_components,
    default_failure_report_path,
)

COLLECTION = 'hf-model-cards'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-hf-model-cards-adapter'

# Metric spec tuple: (metric_id, metric_name, metric_kind, unit, min, max, lower_is_better)
MetricSpec = tuple[str, str, str, str | None, float, float, bool]

_PCT_ACC: MetricSpec = ('accuracy', 'Accuracy', 'accuracy', 'percent', 0.0, 100.0, False)
_PCT_EM: MetricSpec = ('exact-match', 'Exact Match', 'accuracy', 'percent', 0.0, 100.0, False)
_PCT_F1: MetricSpec = ('f1', 'F1', 'f1', 'percent', 0.0, 100.0, False)
_PCT_PASS1: MetricSpec = ('pass-at-1', 'Pass@1', 'pass_rate', 'percent', 0.0, 100.0, False)
_PCT_RESOLVED: MetricSpec = ('resolved-rate', 'Resolved Rate', 'pass_rate', 'percent', 0.0, 100.0, False)
_PCT_SCORE: MetricSpec = ('hf_card.score_pct', 'Score', 'score', 'percent', 0.0, 100.0, False)
_ELO: MetricSpec = ('elo', 'Elo Rating', 'rating', None, -math.inf, math.inf, False)
_CF_RATING: MetricSpec = ('codeforces.rating', 'Codeforces Rating', 'rating', None, -math.inf, math.inf, False)
_USD_NET_WORTH: MetricSpec = (
    'vending_bench_2.net_worth_usd',
    'Net Worth (USD)',
    'score',
    'usd',
    0.0,
    math.inf,
    False,
)

# Column spec: (display_name, canonical_query, org_slug, variant, availability)
ColumnSpec = tuple[str, str, str, str | None, str]

MODEL_CARDS: dict[str, dict[str, Any]] = {
    'deepseek-v4-pro': {
        'hf_repo': 'deepseek-ai/DeepSeek-V4-Pro',
        'commit': 'b5968e9190ef611bbf34a7229255be88a0e937c1',
        'organization': 'DeepSeek',
        'publisher_org': 'deepseek',
        'tables': [
            {
                'heading': '### Base Model',
                'has_shots_col': True,
                'skip_rows': {'Architecture', '# Activated Params', '# Total Params'},
                'columns': {
                    'DeepSeek-V3.2-Base': ('DeepSeek-V3.2-Base', 'deepseek-ai/DeepSeek-V3.2-Base', 'deepseek', None, 'open_weights'),
                    'DeepSeek-V4-Flash-Base': ('DeepSeek-V4-Flash-Base', 'deepseek-ai/DeepSeek-V4-Flash-Base', 'deepseek', None, 'open_weights'),
                    'DeepSeek-V4-Pro-Base': ('DeepSeek-V4-Pro-Base', 'deepseek-ai/DeepSeek-V4-Pro-Base', 'deepseek', None, 'open_weights'),
                },
            },
            {
                'heading': '#### DeepSeek-V4-Pro-Max vs Frontier Models',
                'has_shots_col': False,
                'skip_rows': set(),
                'columns': {
                    'Opus-4.6 Max': ('Claude Opus 4.6', 'anthropic/claude-opus-4-6', 'anthropic', 'max', 'closed_weights'),
                    'GPT-5.4 xHigh': ('GPT-5.4', 'openai/gpt-5.4', 'openai', 'xhigh', 'closed_weights'),
                    'Gemini-3.1-Pro High': ('Gemini 3.1 Pro', 'google/gemini-3.1-pro', 'google', 'high', 'closed_weights'),
                    'K2.6 Thinking': ('Kimi K2.6', 'moonshotai/Kimi-K2.6', 'moonshotai', 'thinking', 'open_weights'),
                    'GLM-5.1 Thinking': ('GLM-5.1', 'zai-org/GLM-5.1', 'zai', 'thinking', 'open_weights'),
                    'DS-V4-Pro Max': ('DeepSeek-V4-Pro', 'deepseek-ai/DeepSeek-V4-Pro', 'deepseek', 'max', 'open_weights'),
                },
            },
            {
                'heading': '#### Comparison across Modes',
                'has_shots_col': False,
                'skip_rows': set(),
                'columns': {
                    'V4-Flash Non-Think': ('DeepSeek-V4-Flash', 'deepseek-ai/DeepSeek-V4-Flash', 'deepseek', 'non-think', 'open_weights'),
                    'V4-Flash High': ('DeepSeek-V4-Flash', 'deepseek-ai/DeepSeek-V4-Flash', 'deepseek', 'high', 'open_weights'),
                    'V4-Flash Max': ('DeepSeek-V4-Flash', 'deepseek-ai/DeepSeek-V4-Flash', 'deepseek', 'max', 'open_weights'),
                    'V4-Pro Non-Think': ('DeepSeek-V4-Pro', 'deepseek-ai/DeepSeek-V4-Pro', 'deepseek', 'non-think', 'open_weights'),
                    'V4-Pro High': ('DeepSeek-V4-Pro', 'deepseek-ai/DeepSeek-V4-Pro', 'deepseek', 'high', 'open_weights'),
                    # V4-Pro Max is identical to DS-V4-Pro Max in the Frontier table above.
                },
            },
        ],
    },
    'glm-5.1': {
        'hf_repo': 'zai-org/GLM-5.1',
        'commit': '26e1bd6e011feb778d25ae34b09b07074139d92d',
        'organization': 'Z.ai (Zhipu AI)',
        'publisher_org': 'zai',
        'tables': [
            {
                'heading': '## Benchmark',
                'has_shots_col': False,
                'skip_rows': set(),
                'columns': {
                    'GLM-5.1': ('GLM-5.1', 'zai-org/GLM-5.1', 'zai', None, 'open_weights'),
                    'GLM-5': ('GLM-5', 'zai-org/GLM-5', 'zai', None, 'open_weights'),
                    'Qwen3.6-Plus': ('Qwen3.6-Plus', 'Qwen/Qwen3.6-Plus', 'alibaba', None, 'closed_weights'),
                    'Minimax M2.7': ('MiniMax M2.7', 'minimax/minimax-m2.7', 'minimax', None, 'open_weights'),
                    'DeepSeek-V3.2': ('DeepSeek-V3.2', 'deepseek-ai/DeepSeek-V3.2', 'deepseek', None, 'open_weights'),
                    'Kimi K2.5': ('Kimi K2.5', 'moonshotai/Kimi-K2.5', 'moonshotai', None, 'open_weights'),
                    'Claude Opus 4.6': ('Claude Opus 4.6', 'anthropic/claude-opus-4-6', 'anthropic', None, 'closed_weights'),
                    'Gemini 3.1 Pro': ('Gemini 3.1 Pro', 'google/gemini-3.1-pro', 'google', None, 'closed_weights'),
                    'GPT-5.4': ('GPT-5.4', 'openai/gpt-5.4', 'openai', None, 'closed_weights'),
                },
            },
        ],
    },
}

# Explicit benchmark row normalization -> (evaluation_name, MetricSpec).
BENCHMARK_SPECS: dict[str, tuple[str, MetricSpec]] = {
    'agieval (em)': ('agieval', _PCT_EM),
    'mmlu (em)': ('mmlu', _PCT_EM),
    'mmlu-redux (em)': ('mmlu-redux', _PCT_EM),
    'mmlu-pro (em)': ('mmlu-pro', _PCT_EM),
    'mmmlu (em)': ('mmmlu', _PCT_EM),
    'c-eval (em)': ('c-eval', _PCT_EM),
    'cmmlu (em)': ('cmmlu', _PCT_EM),
    'multiloko (em)': ('multiloko', _PCT_EM),
    'simple-qa verified (em)': ('simpleqa-verified', _PCT_EM),
    'simpleqa-verified (pass@1)': ('simpleqa-verified', _PCT_PASS1),
    'chinese-simpleqa (pass@1)': ('chinese-simpleqa', _PCT_PASS1),
    'supergpqa (em)': ('supergpqa', _PCT_EM),
    'facts parametric (em)': ('facts-parametric', _PCT_EM),
    'triviaqa (em)': ('triviaqa', _PCT_EM),
    'bbh (em)': ('bbh', _PCT_EM),
    'drop (f1)': ('drop', _PCT_F1),
    'hellaswag (em)': ('hellaswag', _PCT_EM),
    'winogrande (em)': ('winogrande', _PCT_EM),
    'cluewsc (em)': ('cluewsc', _PCT_EM),
    'bigcodebench (pass@1)': ('bigcodebench', _PCT_PASS1),
    'humaneval (pass@1)': ('humaneval', _PCT_PASS1),
    'gsm8k (em)': ('gsm8k', _PCT_EM),
    'math (em)': ('math', _PCT_EM),
    'mgsm (em)': ('mgsm', _PCT_EM),
    'cmath (em)': ('cmath', _PCT_EM),
    'longbench-v2 (em)': ('longbench-v2', _PCT_EM),
    'gpqa diamond (pass@1)': ('gpqa-diamond', _PCT_PASS1),
    'gpqa-diamond': ('gpqa-diamond', _PCT_ACC),
    'hle (pass@1)': ('hle', _PCT_PASS1),
    'hle': ('hle', _PCT_ACC),
    'hle w/ tools (pass@1)': ('hle-with-tools', _PCT_PASS1),
    'hle (w/ tools)': ('hle-with-tools', _PCT_ACC),
    'livecodebench (pass@1)': ('livecodebench', _PCT_PASS1),
    'codeforces (rating)': ('codeforces', _CF_RATING),
    'aime 2026': ('aime-2026', _PCT_ACC),
    'hmmt nov. 2025': ('matharena.hmmt_nov_2025', _PCT_ACC),
    'hmmt 2026 feb (pass@1)': ('matharena.hmmt_feb_2026', _PCT_PASS1),
    'hmmt feb. 2026': ('matharena.hmmt_feb_2026', _PCT_ACC),
    'imoanswerbench (pass@1)': ('imo-answerbench', _PCT_PASS1),
    'imoanswerbench': ('imo-answerbench', _PCT_ACC),
    'apex (pass@1)': ('matharena.apex_2025', _PCT_PASS1),
    'apex shortlist (pass@1)': ('matharena.shortlist_2025', _PCT_PASS1),
    'mrcr 1m (mmr)': ('mrcr-1m', _PCT_SCORE),
    'corpusqa 1m (acc)': ('corpusqa-1m', _PCT_ACC),
    'terminal bench 2.0 (acc)': ('terminal-bench-2.0', _PCT_ACC),
    'terminal-bench 2.0 (terminus-2)': ('terminal-bench-2.0.terminus-2', _PCT_ACC),
    'terminal-bench 2.0 (best self-reported)': ('terminal-bench-2.0.best-self-reported', _PCT_ACC),
    'swe verified (resolved)': ('swe-bench-verified', _PCT_RESOLVED),
    'swe pro (resolved)': ('swe-bench-pro', _PCT_RESOLVED),
    'swe-bench pro': ('swe-bench-pro', _PCT_RESOLVED),
    'swe multilingual (resolved)': ('swe-bench-multilingual', _PCT_RESOLVED),
    'nl2repo': ('nl2repo', _PCT_SCORE),
    'cybergym': ('cybergym', _PCT_SCORE),
    'browsecomp (pass@1)': ('browsecomp', _PCT_PASS1),
    'browsecomp': ('browsecomp', _PCT_ACC),
    'browsecomp (w/ context manage)': ('browsecomp.context-managed', _PCT_ACC),
    'τ³-bench': ('tau3-bench', _PCT_SCORE),
    'gdpval-aa (elo)': ('gdpval-aa', _ELO),
    'mcpatlas public (pass@1)': ('mcp-atlas-public', _PCT_PASS1),
    'mcpatlas (pass@1)': ('mcp-atlas-public', _PCT_PASS1),
    'mcp-atlas (public set)': ('mcp-atlas-public', _PCT_SCORE),
    'toolathlon (pass@1)': ('toolathlon', _PCT_PASS1),
    'tool-decathlon': ('tool-decathlon', _PCT_SCORE),
    'vending bench 2': ('vending-bench-2', _USD_NET_WORTH),
}

# Verified Hugging Face dataset repos for known benchmarks in BENCHMARK_SPECS.
BENCHMARK_HF_REPOS: dict[str, str] = {
    'mmlu': 'cais/mmlu',
    'mmlu-redux': 'edinburgh-dawg/mmlu-redux-2.0',
    'mmlu-pro': 'TIGER-Lab/MMLU-Pro',
    'mmmlu': 'openai/MMMLU',
    'c-eval': 'ceval/ceval-exam',
    'cmmlu': 'lmlmcat/cmmlu',
    'supergpqa': 'm-a-p/SuperGPQA',
    'triviaqa': 'mandarjoshi/trivia_qa',
    'bbh': 'lukaemon/bbh',
    'drop': 'ucinlp/drop',
    'hellaswag': 'Rowan/hellaswag',
    'winogrande': 'allenai/winogrande',
    'bigcodebench': 'bigcode/bigcodebench',
    'humaneval': 'openai/openai_humaneval',
    'gsm8k': 'openai/gsm8k',
    'math': 'hendrycks/competition_math',
    'mgsm': 'juletxara/mgsm',
    'longbench-v2': 'zai-org/LongBench-v2',
    'gpqa-diamond': 'Idavidrein/gpqa',
    'hle': 'cais/hle',
    'hle-with-tools': 'cais/hle',
    'livecodebench': 'livecodebench/code_generation_lite',
    'aime-2026': 'MathArena/aime_2026',
    'matharena.hmmt_nov_2025': 'MathArena/hmmt_nov_2025',
    'matharena.hmmt_feb_2026': 'MathArena/hmmt_feb_2026',
    'matharena.apex_2025': 'MathArena/apex_2025',
    'matharena.shortlist_2025': 'MathArena/apex-shortlist',
    'swe-bench-verified': 'princeton-nlp/SWE-bench_Verified',
    'swe-bench-pro': 'ScaleAI/SWE-bench_Pro',
    'swe-bench-multilingual': 'SWE-bench/SWE-bench_Multilingual',
}

_NON_SLUG_RE = re.compile(r'[^a-z0-9._-]+')
_NUM_CELL_RE = re.compile(
    r'^\$?(?P<num>-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)(?P<star>\*)?(?:\s*\((?P<note>[^)]+)\))?$'
)


def _slugify(value: str) -> str:
    return _NON_SLUG_RE.sub('-', value.strip().lower()).strip('-') or 'unknown'


def _raw_readme_url(repo: str, commit: str) -> str:
    return f'https://huggingface.co/{repo}/raw/{commit}/README.md'


def _blob_readme_url(repo: str, commit: str) -> str:
    return f'https://huggingface.co/{repo}/blob/{commit}/README.md'


def fetch_snapshot(*, cards: list[str] | None = None) -> dict[str, Any]:
    """Fetch pinned README.md bytes for the selected Hugging Face model cards."""
    selected = cards or list(MODEL_CARDS)
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT
    readmes: dict[str, str] = {}
    for card_key in selected:
        spec = MODEL_CARDS[card_key]
        url = _raw_readme_url(spec['hf_repo'], spec['commit'])
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        raw_capture.record(
            url=url,
            content=resp.content,
            content_type='text/markdown',
            label=f'{COLLECTION}_{card_key}_{spec["commit"][:12]}',
        )
        readmes[card_key] = resp.text
    return {'readmes': readmes}


def extract_markdown_table(readme: str, heading: str) -> tuple[list[str], list[list[str]]]:
    """Extract the first Markdown pipe table appearing after ``heading``."""
    lines = readme.splitlines()
    start_idx = -1
    for i, line in enumerate(lines):
        if line.strip() == heading.strip():
            start_idx = i + 1
            break
    if start_idx == -1:
        raise ValueError(f'heading {heading!r} not found in README')

    table_lines: list[str] = []
    in_table = False
    for line in lines[start_idx:]:
        stripped = line.strip()
        if stripped.startswith('|') and stripped.endswith('|'):
            table_lines.append(stripped)
            in_table = True
        elif in_table:
            break
    if len(table_lines) < 3:
        raise ValueError(f'no Markdown table found after heading {heading!r}')

    def _split_row(raw: str) -> list[str]:
        return [cell.strip() for cell in raw.strip('|').split('|')]

    headers = _split_row(table_lines[0])
    rows = [_split_row(line) for line in table_lines[2:]]
    return headers, rows


def _parse_cell_value(raw_cell: str) -> tuple[float | None, dict[str, str]]:
    """Parse a Markdown score cell (stripping bold markers, `$`, commas, footnotes)."""
    cleaned = raw_cell.replace('**', '').strip()
    if not cleaned or cleaned in ('-', '—', 'N/A', 'n/a'):
        return None, {}
    match = _NUM_CELL_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(f'unparseable numeric cell {raw_cell!r}')
    val = require_finite_number(float(match.group('num').replace(',', '')), 'score')
    extra: dict[str, str] = {}
    if match.group('star'):
        extra['has_source_footnote'] = 'true'
    if match.group('note'):
        extra['cell_annotation'] = match.group('note').strip()
    return val, extra


def _batch_resolve_models_exact(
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
    try:
        resp = requests.post(
            REGISTRY_BATCH_RESOLVE_URL,
            json=[
                {'raw_value': q, 'entity_type': 'model', 'mode': 'exact'}
                for q in unique
            ],
            headers={'User-Agent': USER_AGENT},
            timeout=20,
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
                        'model_registry_confidence': str(
                            data.get('confidence') or 'unknown'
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


def convert_snapshot(
    snapshot: dict[str, Any],
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert pinned HF model-card READMEs into EEE EvaluationLogs."""
    registry = Registry(enabled=resolve)
    readmes: dict[str, str] = dict(snapshot.get('readmes') or {})

    all_queries: list[str] = []
    for card_key in readmes:
        spec = MODEL_CARDS[card_key]
        for table_spec in spec['tables']:
            for display, canon_q, _, _, _ in table_spec['columns'].values():
                all_queries.extend([canon_q, display])

    resolved_map = _batch_resolve_models_exact(all_queries, enabled=resolve)
    canonical_prefix_casing: dict[str, str] = {}
    for cid, _ in resolved_map.values():
        if cid and '/' in cid:
            pref = cid.split('/', 1)[0]
            key = pref.lower()
            existing = canonical_prefix_casing.get(key)
            if existing is None or (existing == key and pref != key):
                canonical_prefix_casing[key] = pref

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    total_cells = 0

    for card_key in sorted(readmes):
        card_spec = MODEL_CARDS[card_key]
        repo = card_spec['hf_repo']
        commit = card_spec['commit']
        readme_text = readmes[card_key]
        blob_url = _blob_readme_url(repo, commit)
        raw_url = _raw_readme_url(repo, commit)

        for table_spec in card_spec['tables']:
            heading = table_spec['heading']
            headers, rows = extract_markdown_table(readme_text, heading)
            has_shots = bool(table_spec['has_shots_col'])
            skip_rows = set(table_spec['skip_rows'])
            col_map: dict[str, ColumnSpec] = table_spec['columns']
            header_idx = {h: i for i, h in enumerate(headers)}

            for col_header, col_spec in col_map.items():
                if col_header not in header_idx:
                    failures.append(
                        SourceRecordFailure(
                            source_ref=f'{card_key}:{heading}:{col_header}',
                            reason=f'column {col_header!r} missing from table headers {headers}',
                        )
                    )
                    continue
                cidx = header_idx[col_header]
                display_name, canon_query, org_slug, variant, availability = col_spec
                eval_results: list[EvaluationResult] = []
                category = ''

                for row_num, cells in enumerate(rows, 1):
                    if not cells:
                        continue
                    raw_bm = cells[0].strip()
                    if not raw_bm:
                        continue
                    # Category divider row (e.g. **World Knowledge** with empty data cells).
                    if raw_bm.startswith('**') and raw_bm.endswith('**') and all(
                        not c.strip() for c in cells[1:]
                    ):
                        category = raw_bm.strip('*').strip()
                        continue
                    if raw_bm in skip_rows:
                        continue
                    if cidx >= len(cells):
                        continue

                    raw_val = cells[cidx]
                    total_cells += 1
                    try:
                        score, cell_extra = _parse_cell_value(raw_val)
                        if score is None:
                            continue
                        bm_key = raw_bm.lower()
                        if bm_key not in BENCHMARK_SPECS:
                            raise ValueError(
                                f'unmapped benchmark row {raw_bm!r} in {card_key}'
                            )
                        eval_name, mspec = BENCHMARK_SPECS[bm_key]
                        (
                            metric_id,
                            metric_name,
                            metric_kind,
                            metric_unit,
                            lo,
                            hi,
                            lower_is_better,
                        ) = mspec
                        if not lo <= score <= hi:
                            raise ValueError(
                                f'{raw_bm} score {score} outside [{lo}, {hi}]'
                            )
                        details: dict[str, str] = {
                            'source_benchmark_label': raw_bm,
                            'source_table_heading': heading,
                            'source_cell': raw_val,
                            **cell_extra,
                        }
                        if category:
                            details['source_category'] = category
                        if has_shots and len(cells) > 1 and cells[1].strip():
                            details['shots'] = cells[1].strip()

                        gen_cfg = (
                            GenerationConfig(
                                additional_details={'source_variant': variant}
                            )
                            if variant
                            else None
                        )
                        hf_dataset_repo = BENCHMARK_HF_REPOS.get(eval_name)
                        if hf_dataset_repo:
                            source_data: SourceDataHf | SourceDataUrl = SourceDataHf(
                                dataset_name=eval_name,
                                source_type='hf_dataset',
                                hf_repo=hf_dataset_repo,
                                additional_details={
                                    'reported_in_model_card': blob_url,
                                    'model_card_commit': commit,
                                },
                            )
                        else:
                            source_data = SourceDataUrl(
                                dataset_name=eval_name,
                                source_type='url',
                                url=[blob_url, raw_url],
                                additional_details={
                                    'model_card_repo': repo,
                                    'model_card_commit': commit,
                                    'provenance_note': (
                                        'Benchmark dataset repo not verified on '
                                        'HF Hub; citing pinned model card report.'
                                    ),
                                },
                            )
                        eval_results.append(
                            EvaluationResult(
                                evaluation_name=eval_name,
                                source_data=source_data,
                                metric_config=MetricConfig(
                                    metric_id=metric_id,
                                    metric_name=metric_name,
                                    metric_kind=metric_kind,
                                    metric_unit=metric_unit,
                                    score_type='continuous',
                                    min_score=lo,
                                    max_score=hi,
                                    lower_is_better=lower_is_better,
                                ),
                                score_details=ScoreDetails(
                                    score=score,
                                    details=details,
                                ),
                                generation_config=gen_cfg,
                            )
                        )
                    except Exception as exc:
                        failures.append(
                            SourceRecordFailure(
                                source_ref=f'{card_key}:{heading}:{col_header}:row {row_num}',
                                reason=str(exc),
                                source_record={'benchmark': raw_bm, 'cell': raw_val},
                            )
                        )

                if not eval_results:
                    continue

                org_res = registry.org(org_slug)
                developer = org_res.canonical_id or org_slug
                path_prefix = hf_namespace_of(developer) or developer
                path_prefix = canonical_prefix_casing.get(
                    path_prefix.lower(), path_prefix
                )

                canonical_id: str | None = None
                reg_prov = {'model_registry_strategy': 'no_canonical'}
                for cand in (canon_query, display_name):
                    cid, prov = resolved_map.get(
                        cand, (None, {'model_registry_strategy': 'no_canonical'})
                    )
                    if cid and '/' in cid:
                        cpref, cleaf = cid.split('/', 1)
                        aligned = canonical_prefix_casing.get(cpref.lower(), cpref)
                        canonical_id = f'{aligned}/{cleaf}'
                        reg_prov = prov
                        break
                    reg_prov = prov

                if canonical_id:
                    model_id = canonical_id
                elif '/' in canon_query:
                    qpref, qleaf = canon_query.split('/', 1)
                    aligned = canonical_prefix_casing.get(qpref.lower(), qpref)
                    model_id = f'{aligned}/{qleaf}'
                else:
                    model_id = f'{path_prefix}/{_slugify(display_name)}'

                _, dev_dir, model_dir = datastore_path_components(
                    COLLECTION, model_id, developer
                )
                is_first_party = developer == card_spec['publisher_org']
                deployment_type = (
                    'externally_managed'
                    if availability == 'closed_weights'
                    else 'unknown'
                )

                dedup_key = f'{card_key}\0{heading}\0{col_header}'
                identity = hashlib.sha256(dedup_key.encode('utf-8')).hexdigest()[:16]
                log = EvaluationLog(
                    schema_version=SCHEMA_VERSION,
                    evaluation_id=f'{COLLECTION}/{card_key}/{identity}',
                    retrieved_timestamp=retrieved,
                    source_metadata=SourceMetadata(
                        source_name=f'Hugging Face Model Card: {repo}',
                        source_type='documentation',
                        source_organization_name=card_spec['organization'],
                        evaluator_relationship=(
                            'first_party' if is_first_party else 'third_party'
                        ),
                        additional_details={
                            'model_card_repo': repo,
                            'model_card_commit': commit,
                            'model_card_url': blob_url,
                            'source_table_heading': heading,
                            'source_column_header': col_header,
                        },
                    ),
                    eval_library=EvalLibrary(name='unknown', version='unknown'),
                    model_info=ModelInfo(
                        name=(
                            f'{display_name} ({variant})'
                            if variant
                            else display_name
                        ),
                        id=model_id,
                        developer=developer,
                        additional_details={
                            'deployment_type': deployment_type,
                            'model_availability': availability,
                            'source_column_header': col_header,
                            **reg_prov,
                        },
                    ),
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
        total_records=total_cells,
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the HF model-cards adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument(
        '--cards',
        nargs='+',
        choices=sorted(MODEL_CARDS),
        help='Optional subset of pinned model card keys to convert.',
    )
    parser.add_argument(
        '--snapshot-json',
        type=Path,
        help='Read a saved snapshot JSON offline instead of fetching HF Hub.',
    )
    parser.add_argument(
        '--save-snapshot',
        type=Path,
        help='Write the fetched snapshot JSON to this path before converting.',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument('--no-registry-resolve', action='store_true')
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a digest of the pinned MODEL_CARDS commits and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) pinned HF model cards, convert, and write EEE logs."""
    if args.emit_source_version:
        selected = args.cards or sorted(MODEL_CARDS)
        pins = [(k, MODEL_CARDS[k]['commit']) for k in sorted(selected)]
        digest = hashlib.sha256(
            json.dumps(pins, separators=(',', ':')).encode('utf-8')
        ).hexdigest()[:16]
        print(f'{COLLECTION}:{digest}')
        return []

    output_dir = args.output_dir or Path('data') / COLLECTION
    if args.save_snapshot and args.save_snapshot.resolve().is_relative_to(
        output_dir.resolve()
    ):
        raise SystemExit(
            '--save-snapshot must point outside --output-dir so the '
            'validator cannot mistake raw snapshots for evaluation data'
        )

    if args.snapshot_json:
        snapshot = json.loads(args.snapshot_json.read_text(encoding='utf-8'))
    else:
        snapshot = fetch_snapshot(cards=args.cards)
        if args.save_snapshot:
            args.save_snapshot.parent.mkdir(parents=True, exist_ok=True)
            args.save_snapshot.write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2),
                encoding='utf-8',
            )

    result = convert_snapshot(
        snapshot,
        output_dir,
        str(time.time()),
        resolve=not args.no_registry_resolve,
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} table-cells, '
        f'{len(paths)} model logs, {len(result.failures)} failures'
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

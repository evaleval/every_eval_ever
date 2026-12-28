"""Convert the WildBench v2 official leaderboard to the Every Eval Ever schema.

Data source:
- Leaderboard Space: https://huggingface.co/spaces/allenai/WildBench
- Dataset: https://huggingface.co/datasets/allenai/WildBench
- Paper: https://arxiv.org/abs/2406.04770 (ICLR 2025, Allen Institute for AI)
- Primary aggregate files:
  - ``data_dir/all_stat_wildbench.-1.json`` (overall, task-macro, category,
    pairwise reward, and Elo metrics for K=-1)
  - ``model_info.json`` (upstream display names and Hugging Face model IDs /
    vendor API links)
  - ``data_dir/score.json`` (evaluated instance counts and raw 1–10 checklist
    scores)

Only primary-source WildBench v2 metrics are converted; third-party reference
columns present in the Space table (e.g., Arena-Hard, AlpacaEval 2.0, LMSYS
Arena Elo) are intentionally ignored.

Usage:
    uv run python -m every_eval_ever.adapters.wildbench.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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
from every_eval_ever.helpers.fetch import fetch_json

COLLECTION = 'wildbench'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
SPACE_URL = 'https://huggingface.co/spaces/allenai/WildBench'
RAW_BASE_URL = f'{SPACE_URL}/raw/main'
STATS_URL = f'{RAW_BASE_URL}/data_dir/all_stat_wildbench.-1.json'
MODEL_INFO_URL = f'{RAW_BASE_URL}/model_info.json'
SCORE_URL = f'{RAW_BASE_URL}/data_dir/score.json'
DATASET_URL = 'https://huggingface.co/datasets/allenai/WildBench'
PAPER_URL = 'https://arxiv.org/abs/2406.04770'
SOURCE_ORG = 'Allen Institute for AI'
SOURCE_ORG_URL = 'https://allenai.org'
JUDGE_MODEL = 'gpt-4o-2024-05-13'
PAIRWISE_JUDGE_MODEL = 'gpt-4-turbo-2024-04-09'

#: Five official WildBench v2 macro task categories and their canonical slugs.
TASK_CATEGORIES: tuple[tuple[str, str], ...] = (
    ('Creative Tasks', 'creative_tasks'),
    ('Planning & Reasoning', 'planning_and_reasoning'),
    ('Math & Data Analysis', 'math_and_data_analysis'),
    ('Information/Advice seeking', 'information_advice_seeking'),
    ('Coding & Debugging', 'coding_and_debugging'),
)

#: Vendor homepage URL hosts in ``model_info.json`` -> developer labels.
_URL_HOST_TO_DEV: dict[str, str] = {
    'platform.openai.com': 'openai',
    'openai.com': 'openai',
    'www.anthropic.com': 'anthropic',
    'anthropic.com': 'anthropic',
    'blog.google': 'google',
    'deepmind.google': 'google',
    'ai.google.dev': 'google',
    'cohere.com': 'cohere',
    'www.reka.ai': 'reka',
    'reka.ai': 'reka',
    'platform.01.ai': '01-ai',
    '01.ai': '01-ai',
    'mistral.ai': 'mistralai',
}

#: Prefix fallbacks for models without a ``<org>/<repo>`` HF ID or vendor URL.
_PREFIX_TO_DEV: tuple[tuple[str, str], ...] = (
    ('gpt-', 'openai'),
    ('claude-', 'anthropic'),
    ('gemini-', 'google'),
    ('gemma-', 'google'),
    ('deepseek', 'deepseek-ai'),
    ('mistral', 'mistralai'),
    ('mixtral', 'mistralai'),
    ('qwen', 'Qwen'),
    ('llama', 'meta-llama'),
    ('meta-llama', 'meta-llama'),
    ('yi-', '01-ai'),
    ('command-r', 'cohere'),
    ('reka-', 'reka'),
    ('phi-', 'microsoft'),
    ('glm-', 'THUDM'),
    ('nemotron', 'nvidia'),
    ('dbrx', 'databricks'),
)

#: Developers whose non-HF API-URL rows in WildBench are closed-weights APIs.
_CLOSED_API_DEVELOPERS = frozenset(
    {'openai', 'anthropic', 'google', 'cohere', 'reka-ai', '01-ai'}
)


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


def _optional_finite(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip() in ('', '-', 'N/A', 'nan'):
        return None
    return require_finite_number(value, field)


def _checked_bounded(
    value: Any, field: str, lower: float, upper: float
) -> float | None:
    num = _optional_finite(value, field)
    if num is None:
        return None
    if not lower <= num <= upper:
        raise ValueError(
            f'{field} must be between {lower} and {upper}, got {value!r}'
        )
    return num


def _is_hf_repo_id(value: str) -> bool:
    s = value.strip()
    if not s or '://' in s or s.startswith('http'):
        return False
    parts = s.split('/')
    return len(parts) == 2 and all(bool(p.strip()) for p in parts)


def resolve_identity(
    model_key: str,
    info_entry: dict[str, Any] | None,
    registry: registry_mod.Registry,
) -> tuple[str, str, str, str, str, dict[str, Any]]:
    """Resolve ``(display_name, model_id, developer, dev_slug, model_slug, meta)``."""
    info = info_entry if isinstance(info_entry, dict) else {}
    display_name = str(info.get('pretty_name') or model_key).strip()
    raw_hf = str(info.get('hf_model_id') or '').strip()

    if _is_hf_repo_id(raw_hf):
        hf_org, hf_repo = raw_hf.split('/', 1)
        dev_res = registry.org(hf_org)
        developer = dev_res.canonical_id or hf_org
        dev_slug = sanitize_filename(hf_org)
        model_slug = sanitize_filename(hf_repo)
        meta: dict[str, Any] = {
            'deployment_type': 'unknown',
            'model_availability': 'open_weights',
            'model_id_verified': 'true',
            'model_id_source': 'upstream_hf_id',
            'source_model_key': model_key,
            **dev_res.provenance('developer'),
        }
        return display_name, raw_hf, developer, dev_slug, model_slug, meta

    raw_dev: str | None = None
    is_vendor_url = False
    if raw_hf.startswith(('http://', 'https://')):
        host = urlparse(raw_hf).netloc.lower()
        raw_dev = _URL_HOST_TO_DEV.get(host)
        is_vendor_url = True

    if raw_dev is None:
        lower_key = model_key.lower()
        for prefix, candidate in _PREFIX_TO_DEV:
            if lower_key.startswith(prefix):
                raw_dev = candidate
                break

    if raw_dev is None:
        raise ValueError(
            f'cannot resolve developer for model {model_key!r} '
            f'(hf_model_id={raw_hf!r})'
        )

    dev_res = registry.org(raw_dev)
    developer = dev_res.canonical_id or raw_dev
    dev_slug = slugify(developer)
    model_slug = slugify(model_key)
    is_closed = is_vendor_url and dev_slug in _CLOSED_API_DEVELOPERS

    meta = {
        'deployment_type': 'externally_managed' if is_closed else 'unknown',
        'model_availability': 'closed_weights' if is_closed else 'unknown',
        'model_id_verified': 'false',
        'model_id_source': 'leaderboard_labels',
        'source_model_key': model_key,
        'vendor_url': raw_hf if is_vendor_url else None,
        **dev_res.provenance('developer'),
    }
    return (
        display_name,
        f'{dev_slug}/{model_slug}',
        developer,
        dev_slug,
        model_slug,
        meta,
    )


def fetch_payload() -> dict[str, Any]:
    """Fetch the live WildBench Space JSON artifacts."""
    headers = {'User-Agent': 'every-eval-ever/wildbench-adapter'}
    all_stat = fetch_json(STATS_URL, headers=headers)
    model_info = fetch_json(MODEL_INFO_URL, headers=headers)
    score_data = fetch_json(SCORE_URL, headers=headers)
    if not isinstance(all_stat, dict):
        raise ValueError(
            'WildBench all_stat_wildbench.-1.json must be an object'
        )
    if not isinstance(model_info, dict):
        raise ValueError('WildBench model_info.json must be an object')
    if not isinstance(score_data, dict):
        raise ValueError('WildBench score.json must be an object')
    return {
        'all_stat': all_stat,
        'model_info': model_info,
        'score': score_data,
    }


def load_payload(path: Path) -> dict[str, Any]:
    """Load a combined WildBench JSON snapshot from disk."""
    loaded = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(loaded, dict):
        raise ValueError(f'{path} JSON root must be an object')
    if 'all_stat' in loaded:
        if not isinstance(loaded['all_stat'], dict):
            raise ValueError(f'{path} field "all_stat" must be an object')
        return {
            'all_stat': loaded['all_stat'],
            'model_info': loaded.get('model_info') or {},
            'score': loaded.get('score') or {},
        }
    return {'all_stat': loaded, 'model_info': {}, 'score': {}}


def source_version(payload: dict[str, Any]) -> str:
    """Return a deterministic freshness token for the WildBench snapshot."""
    all_stat = payload.get('all_stat')
    if not isinstance(all_stat, dict):
        raise ValueError('WildBench payload missing all_stat object')
    blob = json.dumps(
        {
            'all_stat': all_stat,
            'model_info': payload.get('model_info') or {},
            'score': payload.get('score') or {},
        },
        sort_keys=True,
    ).encode('utf-8')
    return f'{len(all_stat)}:{hashlib.sha256(blob).hexdigest()[:16]}'


def _generation_config(model_key: str) -> GenerationConfig | None:
    if model_key.lower().endswith('-greedy'):
        return GenerationConfig(
            generation_args=GenerationArgs(temperature=0.0),
            additional_details={
                'decoding_note': 'greedy decoding suffix in upstream key'
            },
        )
    return None


def _build_results(
    *,
    model_key: str,
    row: dict[str, Any],
    score_entry: dict[str, Any] | None,
    eval_id: str,
    source_data: SourceDataUrl,
    gen_cfg: GenerationConfig | None,
) -> list[EvaluationResult]:
    results: list[EvaluationResult] = []
    num_samples: int | None = None
    raw_1_10: float | None = None
    if isinstance(score_entry, dict):
        total = score_entry.get('total')
        if total is not None:
            t_num = require_finite_number(total, 'score.total')
            if t_num > 0 and t_num.is_integer():
                num_samples = int(t_num)
        raw_1_10 = _optional_finite(score_entry.get('score'), 'score.score')

    avg_len = _optional_finite(row.get('Length'), 'Length')
    if avg_len is not None and avg_len < 0:
        avg_len = None

    uncertainty = (
        Uncertainty(num_samples=num_samples)
        if num_samples is not None
        else None
    )
    checklist_meta = _details(
        {
            'judge_model': JUDGE_MODEL,
            'protocol': 'checklist_score_1_to_10',
        }
    )
    pairwise_meta = _details(
        {
            'judge_model': PAIRWISE_JUDGE_MODEL,
            'protocol': 'pairwise_comparison_vs_3_baselines',
            'reference_models': [
                'gpt-4-turbo-2024-04-09',
                'claude-3-haiku-20240307',
                'Llama-2-70b-chat-hf',
            ],
            'length_margin_k': -1,
        }
    )

    wb_score = _checked_bounded(row.get('WB_score'), 'WB_score', -80.0, 100.0)
    if wb_score is not None:
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#wb_score',
                evaluation_name=f'{COLLECTION}.wb_score',
                source_data=source_data,
                metric_config=MetricConfig(
                    evaluation_description=(
                        'WildBench v2 overall WB-Score: GPT-4o checklist rating '
                        '(1–10) rescaled via (score - 5) * 20 to [-80, 100].'
                    ),
                    metric_id='wildbench.wb_score',
                    metric_name='WB-Score',
                    metric_kind='score',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=-80.0,
                    max_score=100.0,
                    additional_details=checklist_meta,
                ),
                score_details=ScoreDetails(
                    score=wb_score,
                    details=_details(
                        {
                            'aggregation_level': 'overall',
                            'raw_1_to_10_score': (
                                round(raw_1_10, 6)
                                if raw_1_10 is not None
                                else None
                            ),
                            'avg_output_length_chars': (
                                round(avg_len, 2)
                                if avg_len is not None
                                else None
                            ),
                        }
                    ),
                    uncertainty=uncertainty,
                ),
                generation_config=gen_cfg,
            )
        )

    wb_macro = _checked_bounded(
        row.get('WB_score.task_macro'), 'WB_score.task_macro', -80.0, 100.0
    )
    if wb_macro is not None:
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#wb_score.task_macro',
                evaluation_name=f'{COLLECTION}.wb_score.task_macro',
                source_data=source_data,
                metric_config=MetricConfig(
                    evaluation_description=(
                        'WildBench v2 task-weighted macro WB-Score across the '
                        '5 WildBench task categories on [-80, 100].'
                    ),
                    metric_id='wildbench.wb_score_task_macro',
                    metric_name='WB-Score (Task Macro)',
                    metric_kind='score',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=-80.0,
                    max_score=100.0,
                    additional_details=checklist_meta,
                ),
                score_details=ScoreDetails(
                    score=wb_macro,
                    details=_details(
                        {
                            'aggregation_level': 'task_macro',
                            'rank_score_macro': row.get('Rank_ScoreMacro'),
                        }
                    ),
                    uncertainty=uncertainty,
                ),
                generation_config=gen_cfg,
            )
        )

    for cat_label, cat_slug in TASK_CATEGORIES:
        cat_val = _checked_bounded(
            row.get(f'WB_score.{cat_label}'),
            f'WB_score.{cat_label}',
            -80.0,
            100.0,
        )
        if cat_val is not None:
            results.append(
                EvaluationResult(
                    evaluation_result_id=f'{eval_id}#category.{cat_slug}',
                    evaluation_name=f'{COLLECTION}.category.{cat_slug}',
                    source_data=source_data,
                    metric_config=MetricConfig(
                        evaluation_description=(
                            f'WildBench v2 WB-Score for the {cat_label} task '
                            'category on [-80, 100].'
                        ),
                        metric_id='wildbench.wb_score',
                        metric_name='WB-Score',
                        metric_kind='score',
                        lower_is_better=False,
                        score_type=ScoreType.continuous,
                        min_score=-80.0,
                        max_score=100.0,
                        additional_details=checklist_meta,
                    ),
                    score_details=ScoreDetails(
                        score=cat_val,
                        details=_details(
                            {
                                'aggregation_level': f'category:{cat_slug}',
                                'category_label': cat_label,
                            }
                        ),
                    ),
                    generation_config=gen_cfg,
                )
            )

    tm_reward = _checked_bounded(
        row.get('task_macro_reward.K=-1'),
        'task_macro_reward.K=-1',
        -100.0,
        100.0,
    )
    if tm_reward is not None:
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#task_macro_reward',
                evaluation_name=f'{COLLECTION}.task_macro_reward',
                source_data=source_data,
                metric_config=MetricConfig(
                    evaluation_description=(
                        'WildBench v2 task-macro pairwise win-rate reward '
                        '(K=-1, averaged across 3 baseline models) on [-100, 100].'
                    ),
                    metric_id='wildbench.task_macro_reward',
                    metric_name='WB-Reward (Task Macro, K=-1)',
                    metric_kind='score',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=-100.0,
                    max_score=100.0,
                    additional_details=pairwise_meta,
                ),
                score_details=ScoreDetails(
                    score=tm_reward,
                    details=_details(
                        {
                            'aggregation_level': 'task_macro',
                            'length_margin_k': -1,
                        }
                    ),
                    uncertainty=uncertainty,
                ),
                generation_config=gen_cfg,
            )
        )

    rs_avg = _checked_bounded(
        row.get('RewardScore_Avg'), 'RewardScore_Avg', -90.0, 100.0
    )
    if rs_avg is not None:
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#reward_score_avg',
                evaluation_name=f'{COLLECTION}.reward_score_avg',
                source_data=source_data,
                metric_config=MetricConfig(
                    evaluation_description=(
                        'WildBench v2 combined average of task-macro WB-Score '
                        'and task-macro pairwise WB-Reward (K=-1).'
                    ),
                    metric_id='wildbench.reward_score_avg',
                    metric_name='WB Reward-Score Average',
                    metric_kind='score',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=-90.0,
                    max_score=100.0,
                ),
                score_details=ScoreDetails(
                    score=rs_avg,
                    details=_details({'aggregation_level': 'overall'}),
                    uncertainty=uncertainty,
                ),
                generation_config=gen_cfg,
            )
        )

    wb_elo = _optional_finite(row.get('WB_Elo'), 'WB_Elo')
    if wb_elo is not None:
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#wb_elo',
                evaluation_name=f'{COLLECTION}.wb_elo',
                source_data=source_data,
                metric_config=MetricConfig(
                    evaluation_description=(
                        'WildBench v2 Elo rating computed from pairwise '
                        'comparisons (unbounded Elo scale).'
                    ),
                    metric_id='wildbench.wb_elo',
                    metric_name='WB-Elo',
                    metric_kind='rating',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=float('-inf'),
                    max_score=float('inf'),
                ),
                score_details=ScoreDetails(
                    score=wb_elo,
                    details=_details(
                        {
                            'aggregation_level': 'overall',
                            'length_control': 'none',
                        }
                    ),
                ),
                generation_config=gen_cfg,
            )
        )

    wb_elo_lc = _optional_finite(row.get('WB_Elo_LC'), 'WB_Elo_LC')
    if wb_elo_lc is not None:
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#wb_elo_lc',
                evaluation_name=f'{COLLECTION}.wb_elo_lc',
                source_data=source_data,
                metric_config=MetricConfig(
                    evaluation_description=(
                        'WildBench v2 length-controlled Elo rating (LM=1500 '
                        'character margin, unbounded Elo scale).'
                    ),
                    metric_id='wildbench.wb_elo_lc',
                    metric_name='WB-Elo (Length-Controlled)',
                    metric_kind='rating',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=float('-inf'),
                    max_score=float('inf'),
                ),
                score_details=ScoreDetails(
                    score=wb_elo_lc,
                    details=_details(
                        {
                            'aggregation_level': 'overall',
                            'length_control': 'LM=1500',
                        }
                    ),
                ),
                generation_config=gen_cfg,
            )
        )

    if not results:
        raise ValueError(f'model {model_key!r} has no numeric WildBench scores')
    return results


def convert_model(
    *,
    model_key: str,
    row: dict[str, Any],
    info_entry: dict[str, Any] | None,
    score_entry: dict[str, Any] | None,
    retrieved_ts: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one WildBench v2 model row into an EvaluationLog."""
    key = require_identity(model_key, 'model_key')
    display_name, model_id, developer, dev_slug, model_slug, model_meta = (
        resolve_identity(key, info_entry, registry)
    )
    key_slug = slugify(key)
    eval_id = f'{COLLECTION}/{dev_slug}/{key_slug}'

    source_data = SourceDataUrl(
        dataset_name='allenai/WildBench',
        source_type='url',
        url=[SPACE_URL, DATASET_URL],
        additional_details=_details(
            {
                'split': 'v2/test',
                'stats_url': STATS_URL,
                'score_url': SCORE_URL,
            }
        ),
    )
    gen_cfg = _generation_config(key)
    results = _build_results(
        model_key=key,
        row=row,
        score_entry=score_entry,
        eval_id=eval_id,
        source_data=source_data,
        gen_cfg=gen_cfg,
    )

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=eval_id,
        retrieved_timestamp=retrieved_ts,
        source_metadata=SourceMetadata(
            source_name='WildBench v2 Leaderboard',
            source_type='documentation',
            source_organization_name=SOURCE_ORG,
            source_organization_url=SOURCE_ORG_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': SPACE_URL,
                    'paper_url': PAPER_URL,
                    'dataset_url': DATASET_URL,
                    'stats_url': STATS_URL,
                    'model_info_url': MODEL_INFO_URL,
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='wildbench',
            version='v2',
            additional_details=_details(
                registry.harness('wildbench').provenance('harness')
            ),
        ),
        model_info=ModelInfo(
            name=display_name,
            id=model_id,
            developer=developer,
            additional_details=_details(model_meta),
        ),
        evaluation_results=results,
    )
    return log, dev_slug, model_slug


def convert_payload(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every model in a WildBench v2 payload."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()
    all_stat = payload.get('all_stat')
    model_info = payload.get('model_info') or {}
    score_data = payload.get('score') or {}
    if not isinstance(all_stat, dict):
        raise ValueError('WildBench payload is missing all_stat object')

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []

    for model_key, row in all_stat.items():
        if not isinstance(row, dict):
            failures.append(
                SourceRecordFailure(
                    source_ref=str(model_key),
                    reason='model stats entry is not an object',
                )
            )
            continue
        try:
            log, dev_slug, model_slug = convert_model(
                model_key=str(model_key),
                row=row,
                info_entry=model_info.get(model_key),
                score_entry=score_data.get(model_key),
                retrieved_ts=ts,
                registry=reg,
            )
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
                    source_ref=str(model_key),
                    reason=str(err),
                    source_record={'model_key': model_key},
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='WildBench v2',
                reason='converted 0 model records',
            )
        )
    return SourceConversionResult(
        source_name='WildBench v2 Leaderboard',
        total_records=len(all_stat),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the WildBench v2 official leaderboard.'
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved combined WildBench JSON snapshot offline.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the fetched combined JSON payload outside --output-dir.',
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
        help='Skip eval-card-registry lookups and keep source developer names.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry for values the snapshot lacks.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a freshness token for the current source and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = (
        load_payload(args.input_json)
        if args.input_json is not None
        else fetch_payload()
    )
    if args.emit_source_version:
        print(source_version(payload))
        return 0
    if args.save_raw_json is not None and _is_subpath(
        args.save_raw_json, args.output_dir
    ):
        raise SystemExit(
            '--save-raw-json must point outside --output-dir so the '
            'validator cannot mistake source JSON for evaluation data'
        )
    if args.save_raw_json is not None:
        args.save_raw_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_raw_json.write_text(
            json.dumps(payload, indent=2) + '\n', encoding='utf-8'
        )

    reg = registry_mod.Registry(
        enabled=not args.no_registry_resolve, live=args.registry_live
    )
    result = convert_payload(payload, args.output_dir, registry=reg)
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

"""Convert the AppWorld official leaderboard to the Every Eval Ever schema.

Data source:
- Official leaderboard: https://appworld.dev/appworld/leaderboard
- Leaderboard repository: https://github.com/StonyBrookNLP/appworld-leaderboard
- Results JSON: ``experiments/outputs/_leaderboard.json`` at a resolved commit
- Benchmark repository: https://github.com/StonyBrookNLP/appworld
- Paper: https://arxiv.org/abs/2407.18901 (ACL 2024 Best Resource Paper)

Fetches ``experiments/outputs/_leaderboard.json`` via
``every_eval_ever.helpers.fetch.fetch_json`` (automatic ``raw_capture``
participation, zero extra dependencies) and emits one ``EvaluationLog`` per
leaderboard submission covering both splits (``test_normal``,
``test_challenge``):

- ``task_goal_completion`` (TGC, 0-100 percent) across ``all``, ``level 1``,
  ``level 2``, and ``level 3``;
- ``scenario_goal_completion`` (SGC, 0-100 percent) across ``all``,
  ``level 1``, ``level 2``, and ``level 3``;
- ``interactions`` (mean interaction steps per task, ``[0, inf)``) on the
  split-wide ``all`` slice (per-level raw values are preserved in
  ``score_details.details`` because upstream ``appworld/leaderboard.py``
  omitted the difficulty filter when collecting per-level interaction counts
  for most submissions).

Usage:
    uv run python -m every_eval_ever.adapters.appworld.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from every_eval_ever.eval_types import (
    AgenticEvalConfig,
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
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    FetchError,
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
from every_eval_ever.helpers.io import datastore_path_components

COLLECTION = 'appworld'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'

LEADERBOARD_REPO = 'StonyBrookNLP/appworld-leaderboard'
LEADERBOARD_REPO_URL = f'https://github.com/{LEADERBOARD_REPO}'
RESULTS_PATH = 'experiments/outputs/_leaderboard.json'
COMMITS_API = f'https://api.github.com/repos/{LEADERBOARD_REPO}/commits'
CONTENTS_API = (
    f'https://api.github.com/repos/{LEADERBOARD_REPO}/contents/{RESULTS_PATH}'
)
RAW_BASE = f'https://raw.githubusercontent.com/{LEADERBOARD_REPO}'

SITE_URL = 'https://appworld.dev/appworld/leaderboard'
BENCHMARK_REPO_URL = 'https://github.com/StonyBrookNLP/appworld'
PAPER_URL = 'https://arxiv.org/abs/2407.18901'

SPLITS: tuple[str, ...] = ('test_normal', 'test_challenge')
LEVELS: tuple[tuple[str, str, str], ...] = (
    ('all', 'all', 'overall'),
    ('level 1', 'level_1', 'difficulty_level'),
    ('level 2', 'level_2', 'difficulty_level'),
    ('level 3', 'level_3', 'difficulty_level'),
)

_COMMIT_SHA_RE = re.compile(r'^[0-9a-f]{40}$')
_EXACT_REPO_RE = re.compile(r'^([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)$')
_LEADING_REPO_RE = re.compile(r'^([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)(?:\s|$)')
_LEADING_TOKEN_RE = re.compile(r'^([A-Za-z0-9._-]+)')
_ISO_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')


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


def _percent(value: Any, field: str) -> float:
    score = require_finite_number(value, field)
    if not 0.0 <= score <= 100.0:
        raise ValueError(f'{field} must be between 0 and 100, got {value!r}')
    return score


def _non_negative(value: Any, field: str) -> float:
    score = require_finite_number(value, field)
    if score < 0.0:
        raise ValueError(f'{field} must be non-negative, got {value!r}')
    return score


def _github_headers(
    accept: str = 'application/vnd.github+json',
) -> dict[str, str]:
    headers = {
        'Accept': accept,
        'User-Agent': 'every-eval-ever/appworld-adapter',
    }
    # Unauthenticated GitHub REST calls share a 60/hour limit per runner IP.
    token = os.environ.get('GITHUB_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token}'
    return headers


def resolve_commit(ref: str = 'main') -> str:
    """Resolve a branch, tag, or SHA to the commit that last changed ``_leaderboard.json``."""
    cleaned = ref.strip()
    if _COMMIT_SHA_RE.fullmatch(cleaned):
        return cleaned
    payload = fetch_json(
        f'{COMMITS_API}?sha={cleaned}&path={RESULTS_PATH}&per_page=1',
        headers=_github_headers(),
    )
    if not isinstance(payload, list) or not payload:
        raise ValueError(f'no commit touches {RESULTS_PATH} at ref {cleaned!r}')
    return require_identity(payload[0].get('sha'), 'commit sha')


def fetch_payload(commit: str) -> list[dict[str, Any]]:
    """Fetch ``experiments/outputs/_leaderboard.json`` at a pinned commit."""
    raw_url = f'{RAW_BASE}/{commit}/{RESULTS_PATH}'
    try:
        payload = fetch_json(
            raw_url,
            headers={'User-Agent': 'every-eval-ever/appworld-adapter'},
        )
    except FetchError:
        # Fallback to GitHub Contents API raw media type when raw CDN resets.
        payload = fetch_json(
            f'{CONTENTS_API}?ref={commit}',
            headers=_github_headers('application/vnd.github.raw+json'),
        )
    if not isinstance(payload, list):
        raise ValueError(
            f'{RESULTS_PATH} returned {type(payload).__name__}, expected a JSON list'
        )
    return payload


def load_payload(path: Path) -> list[dict[str, Any]]:
    """Load a saved AppWorld ``_leaderboard.json`` snapshot from disk."""
    loaded = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(loaded, list):
        raise ValueError(f'{path} JSON root must be a list')
    return loaded


def source_version(
    payload: list[dict[str, Any]], commit: str | None = None
) -> str:
    """Return a deterministic freshness token for the AppWorld leaderboard."""
    blob = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode(
        'utf-8'
    )
    digest = hashlib.sha256(blob).hexdigest()[:16]
    prefix = commit[:12] if commit else 'local'
    return f'{prefix}:{len(payload)}:{digest}'


def _first_token(text: str) -> str | None:
    match = _LEADING_TOKEN_RE.match(text.strip())
    return match.group(1) if match else None


def _resolve_identity(
    llm_name: str,
    llm_tooltip: str,
    *,
    registry: registry_mod.Registry,
) -> tuple[str, str, str | None, str, str, str, str, dict[str, str]]:
    """Resolve model identity and deployment metadata from AppWorld's LLM fields.

    Returns ``(model_id, developer, inference_platform, deployment_type,
    model_availability, id_source, id_verified, dev_prov)``.
    """
    name = llm_name.strip()
    tooltip = llm_tooltip.strip()
    low_name = name.lower()
    low_tip = tooltip.lower()

    # 1. Exact Hugging Face repo id in tooltip (e.g. meta-llama/Llama-3-70b-chat-hf).
    exact_repo = _EXACT_REPO_RE.fullmatch(tooltip)
    if exact_repo:
        org, repo = exact_repo.group(1), exact_repo.group(2)
        org_res = registry.org(org)
        developer = org_res.canonical_id or org
        return (
            f'{org}/{repo}',
            developer,
            None,
            'unknown',
            'open_weights',
            'leaderboard_hf_tooltip',
            'true',
            org_res.provenance('developer'),
        )

    # 2. Leading org/model slug in tooltip (e.g. "z-ai/glm-5.3-flash via OpenRouter...").
    lead_repo = _LEADING_REPO_RE.match(tooltip)
    if lead_repo:
        org, repo = lead_repo.group(1), lead_repo.group(2)
        org_res = registry.org(org)
        developer = org_res.canonical_id or org
        platform = 'openrouter' if 'openrouter' in low_tip else None
        # Map API-router namespace aliases (e.g. OpenRouter's z-ai) to the
        # canonical HF namespace (zai-org) so one publisher stays in one dir.
        canonical_ns = (
            registry_mod.hf_namespace_of(developer)
            if org_res.resolved and platform is not None
            else None
        )
        namespace = canonical_ns or org
        deployment = (
            'externally_managed'
            if (platform or 'via ' in low_tip or 'api' in low_tip)
            else 'unknown'
        )
        return (
            f'{namespace}/{repo}',
            developer,
            platform,
            deployment,
            'unknown',
            'leaderboard_tooltip_slug',
            'false',
            org_res.provenance('developer'),
        )

    # 3. Third-party OpenAI-compatible provider carrying a gpt-* name (e.g. LongjiTech).
    if 'openai-compatible' in low_tip and low_name.startswith('gpt'):
        return (
            f'unattributed/{slugify(name)}',
            'unattributed',
            None,
            'externally_managed',
            'unknown',
            'leaderboard_labels',
            'false',
            {'developer_resolution': 'unattributed'},
        )

    # 4. OpenAI open-weights gpt-oss family.
    if low_name.startswith(('gptoss', 'gpt-oss')):
        org_res = registry.org('openai')
        developer = org_res.canonical_id or 'openai'
        return (
            f'openai/{slugify(name)}',
            developer,
            None,
            'unknown',
            'open_weights',
            'leaderboard_labels',
            'false',
            org_res.provenance('developer'),
        )

    # 5. OpenAI closed API models (gpt-4*, gpt-5*, o1*, o3*, o4*).
    tip_token = _first_token(tooltip)
    if low_name.startswith(('gpt-4', 'gpt-5', 'gpt-3', 'o1', 'o3', 'o4')):
        org_res = registry.org('openai')
        developer = org_res.canonical_id or 'openai'
        slug = (
            slugify(tip_token)
            if tip_token
            and tip_token.lower().startswith(('gpt-', 'o1', 'o3', 'o4'))
            else slugify(name)
        )
        return (
            f'openai/{slug}',
            developer,
            'openai',
            'externally_managed',
            'closed_weights',
            'leaderboard_tooltip_id' if tip_token else 'leaderboard_labels',
            'false',
            org_res.provenance('developer'),
        )

    # 6. Anthropic closed API models (Claude*).
    if low_name.startswith('claude'):
        org_res = registry.org('anthropic')
        developer = org_res.canonical_id or 'anthropic'
        slug = (
            slugify(tip_token)
            if tip_token and tip_token.lower().startswith('claude')
            else slugify(name)
        )
        return (
            f'anthropic/{slug}',
            developer,
            'anthropic',
            'externally_managed',
            'closed_weights',
            'leaderboard_tooltip_id' if tip_token else 'leaderboard_labels',
            'false',
            org_res.provenance('developer'),
        )

    # 7. Google Gemini closed API models.
    if low_name.startswith('gemini'):
        org_res = registry.org('google')
        developer = org_res.canonical_id or 'google'
        slug = (
            slugify(tip_token)
            if tip_token and tip_token.lower().startswith('gemini')
            else slugify(name)
        )
        return (
            f'google/{slug}',
            developer,
            'google',
            'externally_managed',
            'closed_weights',
            'leaderboard_tooltip_id' if tip_token else 'leaderboard_labels',
            'false',
            org_res.provenance('developer'),
        )

    # 8. Alibaba Qwen open-weights family.
    if low_name.startswith('qwen'):
        org_res = registry.org('Qwen')
        developer = org_res.canonical_id or 'alibaba'
        model_slug = (
            sanitize_filename(tip_token)
            if tip_token and tip_token.lower().startswith('qwen')
            else sanitize_filename(name)
        )
        return (
            f'Qwen/{model_slug}',
            developer,
            None,
            'unknown',
            'open_weights',
            'leaderboard_tooltip_id' if tip_token else 'leaderboard_labels',
            'false',
            org_res.provenance('developer'),
        )

    # 9. Zhipu / Z.ai GLM family.
    if low_name.startswith('glm') or 'zhipu' in low_tip:
        org_res = registry.org('zhipu')
        developer = org_res.canonical_id or 'zai'
        ns = registry_mod.hf_namespace_of(developer) or 'zai-org'
        deployment = (
            'externally_managed'
            if ('gateway' in low_tip or 'api' in low_tip or 'via ' in low_tip)
            else 'unknown'
        )
        return (
            f'{ns}/{slugify(name)}',
            developer,
            None,
            deployment,
            'unknown',
            'leaderboard_labels',
            'false',
            org_res.provenance('developer'),
        )

    # 10. Unattributed fallback (never guess an unknown developer).
    return (
        f'unattributed/{slugify(name)}',
        'unattributed',
        None,
        'unknown',
        'unknown',
        'leaderboard_labels',
        'false',
        {'developer_resolution': 'unattributed'},
    )


def convert_entry(
    entry: dict[str, Any],
    *,
    commit: str | None,
    retrieved_ts: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one AppWorld ``_leaderboard.json`` row into an ``EvaluationLog``."""
    if not isinstance(entry, dict):
        raise ValueError('leaderboard entry must be a JSON object')

    entry_id = require_identity(entry.get('id'), 'id')
    method_obj = entry.get('method')
    if not isinstance(method_obj, dict):
        raise ValueError('entry missing method object')
    method_name = require_identity(method_obj.get('name'), 'method.name')
    method_tooltip = str(method_obj.get('tooltip') or '').strip()

    llm_obj = entry.get('llm')
    if not isinstance(llm_obj, dict):
        raise ValueError('entry missing llm object')
    llm_name = require_identity(llm_obj.get('name'), 'llm.name')
    llm_tooltip = str(llm_obj.get('tooltip') or '').strip()

    entry_url = str(entry.get('url') or '').strip()
    raw_date = str(entry.get('date') or '').strip()
    eval_date = raw_date if _ISO_DATE_RE.fullmatch(raw_date) else None

    (
        model_id,
        developer,
        inference_platform,
        deployment_type,
        model_availability,
        id_source,
        id_verified,
        dev_prov,
    ) = _resolve_identity(llm_name, llm_tooltip, registry=registry)

    eval_id = f'{COLLECTION}/{sanitize_filename(entry_id)}'
    source_json_url = (
        f'{RAW_BASE}/{commit}/{RESULTS_PATH}'
        if commit
        else f'{RAW_BASE}/main/{RESULTS_PATH}'
    )

    gen_cfg = GenerationConfig(
        generation_args=GenerationArgs(
            max_attempts=1,
            agentic_eval_config=AgenticEvalConfig(
                additional_details=_details(
                    {
                        'agent_method': method_name,
                        'agent_method_tooltip': method_tooltip or None,
                        'submission_url': entry_url or None,
                    }
                )
            ),
        ),
        additional_details=_details(
            {
                'submission_id': entry_id,
                'llm_tooltip': llm_tooltip or None,
                'submission_policy': 'pass@1_single_attempt',
            }
        ),
    )

    results: list[EvaluationResult] = []
    for split in SPLITS:
        split_block = entry.get(split)
        if not isinstance(split_block, dict):
            continue

        source_data = SourceDataUrl(
            dataset_name='AppWorld',
            source_type='url',
            url=[BENCHMARK_REPO_URL, SITE_URL, PAPER_URL],
            additional_details=_details(
                {
                    'split': split,
                    'paper_url': PAPER_URL,
                }
            ),
        )

        for raw_level, level_slug, agg_level in LEVELS:
            level_block = split_block.get(raw_level)
            if not isinstance(level_block, dict):
                continue

            raw_interactions = level_block.get('interactions')
            interactions_val = (
                _non_negative(
                    raw_interactions, f'{split}.{level_slug}.interactions'
                )
                if raw_interactions is not None
                else None
            )

            common_details = _details(
                {
                    'split': split,
                    'difficulty_level': raw_level,
                    'aggregation_level': agg_level,
                    'agent_method': method_name,
                    'upstream_interactions': interactions_val,
                }
            )

            if level_block.get('task_goal_completion') is not None:
                tgc = _percent(
                    level_block['task_goal_completion'],
                    f'{split}.{level_slug}.task_goal_completion',
                )
                results.append(
                    EvaluationResult(
                        evaluation_result_id=f'{eval_id}#{split}.{level_slug}.tgc',
                        evaluation_name=f'{COLLECTION}.{split}.{level_slug}.tgc',
                        source_data=source_data,
                        evaluation_timestamp=eval_date,
                        metric_config=MetricConfig(
                            evaluation_description=(
                                f'AppWorld Task Goal Completion (TGC, percentage of '
                                f'tasks passing all unit-test assertions) on {split} '
                                f'({raw_level}).'
                            ),
                            metric_id='appworld.task_goal_completion',
                            metric_name='task goal completion',
                            metric_kind='accuracy',
                            metric_unit='percent',
                            lower_is_better=False,
                            score_type=ScoreType.continuous,
                            min_score=0.0,
                            max_score=100.0,
                        ),
                        score_details=ScoreDetails(
                            score=tgc,
                            details=common_details,
                        ),
                        generation_config=gen_cfg,
                    )
                )

            if level_block.get('scenario_goal_completion') is not None:
                sgc = _percent(
                    level_block['scenario_goal_completion'],
                    f'{split}.{level_slug}.scenario_goal_completion',
                )
                results.append(
                    EvaluationResult(
                        evaluation_result_id=f'{eval_id}#{split}.{level_slug}.sgc',
                        evaluation_name=f'{COLLECTION}.{split}.{level_slug}.sgc',
                        source_data=source_data,
                        evaluation_timestamp=eval_date,
                        metric_config=MetricConfig(
                            evaluation_description=(
                                f'AppWorld Scenario Goal Completion (SGC, percentage '
                                f'of scenarios passing all 3 task variants) on {split} '
                                f'({raw_level}).'
                            ),
                            metric_id='appworld.scenario_goal_completion',
                            metric_name='scenario goal completion',
                            metric_kind='accuracy',
                            metric_unit='percent',
                            lower_is_better=False,
                            score_type=ScoreType.continuous,
                            min_score=0.0,
                            max_score=100.0,
                        ),
                        score_details=ScoreDetails(
                            score=sgc,
                            details=common_details,
                        ),
                        generation_config=gen_cfg,
                    )
                )

            # Emit interactions as an evaluation result only on the split-wide
            # `all` slice; upstream appworld/leaderboard.py copied split-wide
            # means into level 1-3 for most submissions.
            if raw_level == 'all' and interactions_val is not None:
                results.append(
                    EvaluationResult(
                        evaluation_result_id=f'{eval_id}#{split}.all.interactions',
                        evaluation_name=f'{COLLECTION}.{split}.all.interactions',
                        source_data=source_data,
                        evaluation_timestamp=eval_date,
                        metric_config=MetricConfig(
                            evaluation_description=(
                                f'Mean number of agent-environment interaction steps '
                                f'per task on AppWorld {split} (all levels).'
                            ),
                            metric_id='appworld.mean_interactions',
                            metric_name='mean interactions',
                            metric_kind='count',
                            metric_unit='interactions',
                            lower_is_better=True,
                            score_type=ScoreType.continuous,
                            min_score=0.0,
                            max_score=float('inf'),
                        ),
                        score_details=ScoreDetails(
                            score=interactions_val,
                            details=_details(
                                {
                                    'split': split,
                                    'difficulty_level': 'all',
                                    'aggregation_level': 'overall',
                                    'agent_method': method_name,
                                }
                            ),
                        ),
                        generation_config=gen_cfg,
                    )
                )

    if not results:
        raise ValueError('entry produced 0 numeric evaluation results')

    model_info = ModelInfo(
        name=llm_name,
        id=model_id,
        developer=developer,
        inference_platform=inference_platform,
        additional_details=_details(
            {
                'deployment_type': deployment_type,
                'model_availability': model_availability,
                'model_id_verified': id_verified,
                'model_id_source': id_source,
                'llm_tooltip': llm_tooltip or None,
                'agent_method': method_name,
                'submission_url': entry_url or None,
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
        evaluation_timestamp=eval_date,
        source_metadata=SourceMetadata(
            source_name='AppWorld official leaderboard',
            source_type='documentation',
            source_organization_name='Stony Brook NLP',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': SITE_URL,
                    'leaderboard_repo_url': LEADERBOARD_REPO_URL,
                    'leaderboard_json_url': source_json_url,
                    'source_commit': commit,
                    'paper_url': PAPER_URL,
                    'submission_id': entry_id,
                    'submission_url': entry_url or None,
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='appworld',
            version='unknown',
            additional_details=_details(
                registry.harness('appworld').provenance('harness')
            ),
        ),
        model_info=model_info,
        evaluation_results=results,
    )
    return log, dev_dir, model_dir


def convert_payload(
    payload: list[dict[str, Any]],
    output_dir: Path,
    *,
    commit: str | None = None,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every submission in AppWorld ``_leaderboard.json``."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    seen_eval_ids: set[str] = set()

    for idx, entry in enumerate(payload):
        source_ref = (
            str(entry.get('id'))
            if isinstance(entry, dict) and entry.get('id')
            else f'entry[{idx}]'
        )
        try:
            log, dev_dir, model_dir = convert_entry(
                entry,
                commit=commit,
                retrieved_ts=ts,
                registry=reg,
            )
            if log.evaluation_id in seen_eval_ids:
                raise ValueError(
                    f'duplicate submission id {log.evaluation_id!r}'
                )
            seen_eval_ids.add(log.evaluation_id)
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
                    source_ref=source_ref,
                    reason=str(err),
                    source_record={
                        'id': entry.get('id')
                        if isinstance(entry, dict)
                        else None,
                        'method': entry.get('method')
                        if isinstance(entry, dict)
                        else None,
                        'llm': entry.get('llm')
                        if isinstance(entry, dict)
                        else None,
                    },
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='AppWorld leaderboard',
                reason='converted 0 submission records',
            )
        )
    return SourceConversionResult(
        source_name='AppWorld official leaderboard',
        total_records=len(payload),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the AppWorld official leaderboard.'
    )
    parser.add_argument(
        '--ref',
        default='main',
        help='Git branch, tag, or commit SHA in StonyBrookNLP/appworld-leaderboard (default: main).',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved _leaderboard.json snapshot offline.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the fetched JSON payload outside --output-dir.',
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
    if args.input_json is not None:
        commit: str | None = None
        payload = load_payload(args.input_json)
    else:
        commit = resolve_commit(args.ref)
        payload = fetch_payload(commit)

    if args.emit_source_version:
        print(source_version(payload, commit=commit))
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
    result = convert_payload(
        payload,
        args.output_dir,
        commit=commit,
        registry=reg,
    )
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

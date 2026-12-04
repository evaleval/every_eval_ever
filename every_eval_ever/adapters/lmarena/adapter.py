"""Convert LMArena's published leaderboard dataset into EEE records.

Data source: the Hugging Face dataset ``lmarena-ai/leaderboard-dataset``
(CC BY 4.0), one parquet config per arena (``text``, ``text_style_control``,
``vision``, ``webdev``, ``text_to_image``, ``agent``, ...). Every config has a
``latest`` split (the most recently published leaderboard of each category)
and a ``full`` split (every published leaderboard).

One record per (arena config, model, leaderboard publish date), with one
result per leaderboard category. Bradley-Terry configs carry the Arena Score
with its confidence interval, variance and vote count; Agent Arena configs
carry the IPS score with its 95% interval and observation count. By default
only the ``latest`` split is read; ``--publish-date`` reads the leaderboards
published on one date from the ``full`` split instead.

Usage:
    uv run python -m every_eval_ever.adapters.lmarena.adapter \
        --output-dir /tmp/lmarena/data/lmarena
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import requests

from every_eval_ever.eval_types import (
    ConfidenceInterval,
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataPrivate,
    SourceMetadata,
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    raw_capture,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.eval_card_registry import (
    REGISTRY_BASE_URL,
    Registry,
)
from every_eval_ever.helpers.io import require_finite_number, require_identity

SRC = 'lmarena'
COLLECTION = 'lmarena'
OUTPUT_DIR = f'data/{COLLECTION}'

HF_REPO = 'lmarena-ai/leaderboard-dataset'
HF_DATASET_URL = f'https://huggingface.co/datasets/{HF_REPO}'
LATEST_SPLIT = 'latest'
HISTORY_SPLIT = 'full'
LICENSE = 'CC-BY-4.0'

SOURCE_NAME = 'LMArena Leaderboard'
SOURCE_ORGANIZATION = 'LMArena'
SOURCE_ORGANIZATION_URL = 'https://arena.ai'
LEADERBOARD_URL = 'https://arena.ai/leaderboard'
CHANGELOG_URL = 'https://arena.ai/blog/leaderboard-changelog/'
AGENT_METHODOLOGY_URL = 'https://arena.ai/blog/agent-arena-methodology/'

REGISTRY_TIMEOUT = 60
REGISTRY_BATCH_SIZE = 200

#: Two-sided 95% normal quantile; the published Bradley-Terry interval is
#: checked against ``rating +/- Z_95 * sqrt(variance)`` before a level is set.
Z_95 = 1.959963984540054
CI_TOLERANCE = 1e-6

_PUBLISH_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_SPLIT_FILE_RE = re.compile(
    r'^(?P<subset>[A-Za-z0-9][A-Za-z0-9_.-]*)/'
    r'(?P<split>[a-z]+)-\d{5}-of-\d{5}\.parquet$'
)

IDENTITY_COLUMNS = frozenset(
    {
        'model_name',
        'organization',
        'license',
        'rank',
        'category',
        'leaderboard_publish_date',
    }
)
#: Columns of the Bradley-Terry configs, as the dataset card documents them.
BRADLEY_TERRY_COLUMNS = IDENTITY_COLUMNS | {
    'rating',
    'rating_lower',
    'rating_upper',
    'variance',
    'vote_count',
}
#: Columns of the Agent Arena IPS configs, as the dataset card documents them.
IPS_COLUMNS = IDENTITY_COLUMNS | {
    'score',
    'score_ci_lower',
    'score_ci_upper',
    'observation_count',
}
#: Configs whose columns the dataset card does not document. They are reported
#: as exclusions rather than converted with guessed semantics.
UNDOCUMENTED_SUBSETS = {
    'agent_capability': 'index_score/raw_score columns',
    'agent_task_outcome': 'index_score/raw_score columns',
    'agent_tool_efficiency': 'index_score/raw_score columns',
}

#: Arena names the dataset card gives for its configs.
ARENA_LABELS = {
    'text': 'Text Arena',
    'vision': 'Vision Arena',
    'search': 'Search Arena',
    'document': 'Document Arena',
    'webdev': 'Code Arena (WebDev)',
    'text_to_image': 'Text-to-Image Arena',
    'image_edit': 'Image Edit Arena',
    'text_to_video': 'Text-to-Video Arena',
    'image_to_video': 'Image-to-Video Arena',
    'video_edit': 'Video Edit Arena',
    'agent': 'Agent Arena (aggregate)',
    'agent_bash_recovery_steps': 'Agent Arena (bash recovery signal)',
    'agent_bash_reliability': 'Agent Arena (bash reliability signal)',
    'agent_praise_complaint': 'Agent Arena (praise/complaint signal)',
    'agent_steerability': 'Agent Arena (steerability signal)',
    'agent_task_outcome_explicit': 'Agent Arena (explicit task outcome signal)',
    'agent_tool_hallucination': 'Agent Arena (tool hallucination signal)',
}
STYLE_CONTROL_SUFFIX = '_style_control'
#: Arenas the dataset card says also publish a style-controlled config, so
#: the plain config is the one without style control.
STYLE_CONTROL_PAIRS = frozenset({'text', 'vision', 'search', 'document'})

#: eval-card-registry metric ``elo`` (reviewed): continuous, higher is better,
#: declared on [-Infinity, Infinity]. The bounds are the registry's, not ours.
ELO_METRIC_ID = 'elo'
IPS_METRIC_ID = 'lmarena.ips_score'
BT_SIGNAL = 'pairwise human-preference votes'
IPS_SIGNAL = 'agent session signals'


# -- source -------------------------------------------------------------------


def resolve_revision(revision: str) -> str:
    """Return the dataset commit sha that ``revision`` names right now."""
    from huggingface_hub import HfApi

    sha = HfApi().dataset_info(HF_REPO, revision=revision).sha
    if not sha:
        raise ValueError(f'{HF_REPO}@{revision}: no commit sha returned')
    return sha


def split_files(paths: Iterable[str], split: str) -> dict[str, list[str]]:
    """Group the repository's parquet files of one split by config."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        match = _SPLIT_FILE_RE.match(path)
        if match and match.group('split') == split:
            grouped[match.group('subset')].append(path)
    return {subset: sorted(files) for subset, files in sorted(grouped.items())}


def read_parquet_rows(
    paths: list[str], publish_date: str | None = None
) -> tuple[list[str], list[dict[str, Any]]]:
    """Read parquet files into column names and row dicts."""
    import duckdb

    connection = duckdb.connect()
    try:
        sql = 'SELECT * FROM read_parquet(?, union_by_name = true)'
        params: list[Any] = [[str(path) for path in paths]]
        if publish_date is not None:
            sql += ' WHERE leaderboard_publish_date = ?'
            params.append(publish_date)
        cursor = connection.execute(sql, params)
        columns = [column[0] for column in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    finally:
        connection.close()
    return columns, rows


def fetch_payload(
    revision: str,
    split: str,
    subsets: list[str] | None,
    publish_date: str | None,
) -> dict[str, Any]:
    """Download every requested config of one split at one dataset commit."""
    from huggingface_hub import HfApi, hf_hub_download

    sha = resolve_revision(revision)
    raw_capture.record_pointer(
        kind='hf_dataset',
        reference=HF_REPO,
        revision=sha,
        url=HF_DATASET_URL,
        label=f'{HF_REPO} split {split}',
        revision_required=True,
    )
    files = split_files(
        HfApi().list_repo_files(HF_REPO, repo_type='dataset', revision=sha),
        split,
    )
    if not files:
        raise ValueError(f'{HF_REPO}@{sha}: no parquet files for split {split}')
    if subsets:
        missing = sorted(set(subsets) - set(files))
        if missing:
            raise ValueError(
                f'{HF_REPO}@{sha} split {split} has no config(s): '
                f'{", ".join(missing)}'
            )
        files = {name: files[name] for name in subsets}

    payload_subsets: dict[str, Any] = {}
    for subset, paths in files.items():
        print(f'  {subset}: {", ".join(paths)}')
        local = [
            hf_hub_download(HF_REPO, path, repo_type='dataset', revision=sha)
            for path in paths
        ]
        columns, rows = read_parquet_rows(local, publish_date)
        payload_subsets[subset] = {
            'files': paths,
            'columns': columns,
            'rows': rows,
        }
    return {
        'hf_repo': HF_REPO,
        'revision': sha,
        'split': split,
        'publish_date': publish_date,
        'subsets': payload_subsets,
    }


# -- model display names --------------------------------------------------------

#: Parenthesised run settings LMArena appends to a model's display name. They
#: are run conditions of one model, so they come off the model identity and
#: are kept in additional_details; evaluation_id keeps the raw display name.
EFFORT_TOKENS = frozenset(
    {'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'}
)
THINKING_MODE_TOKENS = frozenset(
    {
        'thinking',
        'non-thinking',
        'no thinking',
        'no-thinking',
        'reasoning',
        'non-reasoning',
        'no reasoning',
        'instant',
    }
)
SEARCH_TOKENS = frozenset({'search', 'web search', 'grounding', 'online'})
HARNESS_TOKENS = frozenset({'codex harness'})
#: Parenthesised serving and output settings: a provider route, an output
#: resolution or audio track, a quality tier, prompt rewriting, an agent loop.
SERVING_TOKENS = {
    'fal': 'provider',
    'dev api': 'provider',
    'audio': 'audio_mode',
    'high res': 'output_resolution',
    'quality': 'quality_mode',
    'high fidelity': 'input_fidelity',
    'agentic': 'agentic_mode',
    'prompt extend': 'prompt_extend',
}
_BUDGET_RE = re.compile(r'^\d+[Kk]$')
_RESOLUTION_RE = re.compile(r'^(?:\d{3,4}p|\d+K)$', re.I)
#: Run settings glued onto a slug-shaped name (``gpt-5-high``,
#: ``...-no-thinking``, ``...:free``); the group name is the settings key.
#: ``-medium`` and ``-max`` are left alone: they end product names
#: (``mistral-medium``, ``qwen3-max``, ``flux-2-max``).
_SLUG_SETTING_SUFFIXES = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        r'[-_](?P<thinking_mode>thinking|reasoning)[-_]'
        r'(?P<thinking_budget>\d+k)$',
        r'[-_](?P<thinking_mode>thinking|reasoning)[-_]'
        r'(?P<reasoning_effort>xhigh|high|medium|low|minimal|max)$',
        r'-(?P<thinking_mode>(?:no|non)-(?:thinking|reasoning))$',
        r'-(?P<reasoning_effort>high-effort|xhigh|high|low|minimal|none)$',
        r'-(?P<agent_harness>(?:none-)?provider-adapter|atria-evaluation'
        r'|w-ctx-manage|w-context-management|agent-swarm|claude-code'
        r'|codex-harness|mini-swe-agent|multi-agent|longhorizon-harness'
        r'|search-agent)$',
        r'-(?P<tool_mode>with-tools|no-tools|w-tools|w-python'
        r'|w-code-execution|with-sam)$',
        r'-(?P<search_mode>web-search|search)$',
        r'-(?P<prompting>w-cot|\d+-shot(?:-cot)?|zero-shot|best-of-\d+)$',
        r'-(?P<config_label>default)$',
        r':(?P<routing_tag>free|nitro|online|exacto|extended|0)$',
    )
)
_SLUG_SHAPED_RE = re.compile(r'^[A-Za-z0-9._+:-]+$')
_THINKING_BUDGET_RE = re.compile(
    r'^(?P<mode>thinking)\s+(?P<budget>\d+[Kk])$', re.I
)
_TRAILING_GROUP_RE = re.compile(r'\s*\(([^()]*)\)\s*$')


def split_display_name(name: str) -> tuple[str, dict[str, str]]:
    """Split run settings out of an LMArena display name.

    Reads trailing parenthesised tokens and, on a slug-shaped name, trailing
    setting suffixes (:data:`_SLUG_SETTING_SUFFIXES`), so a product name that
    contains "Thinking" (``Qwen3-VL-235B-A22B-Thinking``) is left alone.
    Recognised in parentheses: an effort tier, a thinking/reasoning mode, a
    thinking token budget (``32K``, only next to an effort or thinking
    marker; otherwise a size is an output resolution), a search/grounding
    mode, an agent harness and the serving settings in
    :data:`SERVING_TOKENS`. Snapshot dates, version codes, codenames and
    precision variants (``FP8``, ``BF16``, ``NVFP4``) stay part of the base
    name. Returns ``(base_name, settings)``; settings are spelled as the
    source spells them.
    """
    groups: list[list[str]] = []
    rest = name.strip()
    while True:
        match = _TRAILING_GROUP_RE.search(rest)
        if not match or not rest[: match.start()].strip():
            break
        groups.insert(0, [t.strip() for t in match.group(1).split(',')])
        rest = rest[: match.start()].rstrip()

    settings: dict[str, str] = {}
    kept_groups: list[str] = []
    for tokens in groups:
        lowered = [t.lower() for t in tokens]
        has_reasoning_marker = any(
            t in EFFORT_TOKENS
            or t in THINKING_MODE_TOKENS
            or _THINKING_BUDGET_RE.match(t)
            for t in lowered
        )
        kept: list[str] = []
        for token, low in zip(tokens, lowered):
            budget = _THINKING_BUDGET_RE.match(token)
            if low in EFFORT_TOKENS and 'reasoning_effort' not in settings:
                settings['reasoning_effort'] = token
            elif (
                low in THINKING_MODE_TOKENS and 'thinking_mode' not in settings
            ):
                settings['thinking_mode'] = token
            elif budget and 'thinking_mode' not in settings:
                settings['thinking_mode'] = budget.group('mode')
                settings['thinking_budget'] = budget.group('budget')
            elif (
                _BUDGET_RE.match(token)
                and has_reasoning_marker
                and 'thinking_budget' not in settings
            ):
                settings['thinking_budget'] = token
            elif low in SEARCH_TOKENS and 'search_mode' not in settings:
                settings['search_mode'] = token
            elif low in HARNESS_TOKENS and 'agent_harness' not in settings:
                settings['agent_harness'] = token
            elif low in SERVING_TOKENS and SERVING_TOKENS[low] not in settings:
                settings[SERVING_TOKENS[low]] = token
            elif (
                _RESOLUTION_RE.match(token)
                and 'output_resolution' not in settings
            ):
                settings['output_resolution'] = token
            else:
                kept.append(token)
        if kept:
            kept_groups.append(f'({", ".join(kept)})')
    rest = _split_slug_suffixes(rest, settings)
    if not settings:
        return name.strip(), {}
    return ' '.join([rest, *kept_groups]), settings


def _split_slug_suffixes(name: str, settings: dict[str, str]) -> str:
    """Move trailing setting suffixes of a slug-shaped name into ``settings``.

    A suffix comes off only while what remains still carries a digit, so an
    agent product named by its suffix (``Amazon-Web-Search-Agent``) stays
    whole.
    """
    if not _SLUG_SHAPED_RE.match(name):
        return name
    stripped = True
    while stripped:
        stripped = False
        for pattern in _SLUG_SETTING_SUFFIXES:
            match = pattern.search(name)
            stem = name[: match.start()] if match else ''
            if not match or not re.search(r'\d', stem):
                continue
            found = {k: v for k, v in match.groupdict().items() if v}
            if any(key in settings for key in found):
                continue
            settings.update(found)
            name = stem
            stripped = True
            break
    return name


def model_slug(name: str) -> str:
    """A datastore-safe model id component for a name the registry can't place.

    A slug-shaped name keeps its spelling (it may be a HuggingFace repo name);
    a display name is lowercased, with every run of spaces, brackets and other
    punctuation folded to one hyphen (``Claude 3.5 Haiku (20241022)`` ->
    ``claude-3.5-haiku-20241022``). ``+`` is kept, so ``Command R+`` stays
    apart from ``Command R``.
    """
    if _SLUG_SHAPED_RE.match(name):
        return name
    return re.sub(r'[^a-z0-9._+]+', '-', name.lower()).strip('-')


# -- registry -----------------------------------------------------------------


def resolve_models(
    names: Iterable[str], base_url: str = REGISTRY_BASE_URL
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Resolve model names in the eval-card-registry without creating any.

    Uses ``mode="exact"``, the one resolver mode that never mints a draft
    canonical. Returns ``(resolutions, error)``; a network or payload fault
    yields an empty map and the error text, never an exception.
    """
    names = sorted(set(names))
    resolutions: dict[str, dict[str, Any]] = {}
    try:
        for start in range(0, len(names), REGISTRY_BATCH_SIZE):
            chunk = names[start : start + REGISTRY_BATCH_SIZE]
            response = requests.post(
                f'{base_url.rstrip("/")}/api/v1/resolve/batch',
                json=[
                    {'raw_value': name, 'entity_type': 'model', 'mode': 'exact'}
                    for name in chunk
                ],
                timeout=REGISTRY_TIMEOUT,
            )
            response.raise_for_status()
            for entry in response.json():
                canonical_id = entry.get('canonical_id')
                # A flat id names no datastore directory, and exact mode must
                # never report a created canonical.
                if (
                    not canonical_id
                    or entry.get('created_new')
                    or '/' not in canonical_id
                ):
                    continue
                resolutions[entry['raw_value']] = {
                    'canonical_id': canonical_id,
                    'strategy': entry.get('strategy'),
                    'confidence': entry.get('confidence'),
                    'review_status': entry.get('review_status'),
                }
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        return {}, f'{type(exc).__name__}: {exc}'
    return resolutions, None


def namespace_casing(model_ids: Iterable[str]) -> dict[str, str]:
    """One spelling per model-id namespace, keyed by its lowercase form.

    The registry spells some namespaces two ways (``Anthropic/...`` beside
    ``anthropic/...``), which would file one publisher under two datastore
    directories. The most common spelling wins; a tie goes to lowercase.
    """
    counts: dict[str, Counter] = defaultdict(Counter)
    for model_id in model_ids:
        namespace = model_id.split('/', 1)[0]
        counts[namespace.lower()][namespace] += 1
    return {
        key: min(spellings, key=lambda s: (-spellings[s], s != s.lower(), s))
        for key, spellings in counts.items()
    }


@dataclass(frozen=True)
class ModelIdentity:
    model_id: str
    developer: str
    details: dict[str, str]


def model_identity(
    name: str,
    organization: str,
    license_name: str,
    resolution: dict[str, Any] | None,
    unresolved_strategy: str,
    registry: Registry,
) -> ModelIdentity:
    """Resolve one source model to its id, developer and provenance.

    ``model_info.id`` is the registry canonical id when the registry places
    the base name, else ``<registry org id>/<model_slug(base name)>``. The developer is
    the registry's org id for the source organization; with no organization in
    the source, the resolved id's prefix stands in. A model with neither has
    no attributable identity and raises.
    """
    details: dict[str, str] = {}
    if organization:
        details['source_organization'] = organization
    if license_name:
        details['source_license'] = license_name
    if organization:
        org = registry.org(organization)
        developer = org.canonical_id or organization
        details.update(_strings(org.provenance('developer')))
    elif resolution:
        prefix = resolution['canonical_id'].split('/', 1)[0]
        org = registry.org(prefix)
        developer = org.canonical_id or prefix
        details.update(_strings(org.provenance('developer')))
    else:
        raise ValueError(
            f'{name!r}: the source names no organization and the registry '
            'has no canonical model for this name'
        )
    if resolution:
        model_id = resolution['canonical_id']
        details.update(
            {
                'model_registry_id': resolution['canonical_id'],
                'model_registry_strategy': str(resolution.get('strategy')),
                'model_registry_confidence': str(resolution.get('confidence')),
                'model_registry_review_status': str(
                    resolution.get('review_status')
                ),
            }
        )
    else:
        slug = model_slug(name)
        if not slug:
            raise ValueError(f'{name!r}: no model id can be spelled from it')
        model_id = f'{developer}/{slug}'
        details['model_registry_strategy'] = unresolved_strategy
    details.update(_availability(license_name))
    return ModelIdentity(
        model_id=model_id, developer=developer, details=details
    )


def _availability(license_name: str) -> dict[str, str]:
    """Deployment axes from the source's license column.

    ``Proprietary`` is a closed model served through its developer's API. Any
    other named license is a license on released weights; how the arena served
    such a model is not stated, so its deployment stays unknown.
    """
    if not license_name:
        return {'deployment_type': 'unknown', 'model_availability': 'unknown'}
    if license_name.strip().lower() == 'proprietary':
        return {
            'deployment_type': 'externally_managed',
            'model_availability': 'closed_weights',
        }
    return {'deployment_type': 'unknown', 'model_availability': 'open_weights'}


def _strings(values: dict[str, Any]) -> dict[str, str]:
    return {
        key: str(value) for key, value in values.items() if value is not None
    }


# -- conversion ---------------------------------------------------------------


def subset_kind(columns: Iterable[str]) -> str | None:
    """``bradley_terry``, ``ips``, or None for a config of unknown shape."""
    present = set(columns)
    if BRADLEY_TERRY_COLUMNS <= present:
        return 'bradley_terry'
    if IPS_COLUMNS <= present:
        return 'ips'
    return None


def _text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ''
    return str(value).strip()


def _count(value: Any, field_name: str) -> int:
    number = require_finite_number(value, field_name)
    if number < 0 or number != int(number):
        raise ValueError(
            f'{field_name} must be a non-negative integer; got {value!r}'
        )
    return int(number)


def _optional_count(value: Any, field_name: str) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return _count(value, field_name)


def _number_text(value: Any) -> str | None:
    """A source number as a string, integral values without a ``.0``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value.is_integer():
            return str(int(value))
    return str(value)


def _extra_details(
    row: dict[str, Any], documented: frozenset[str]
) -> dict[str, str]:
    """Columns the dataset card does not document, kept verbatim as strings."""
    extra = {}
    for column, value in sorted(row.items()):
        if column in documented:
            continue
        text = _number_text(value) if not isinstance(value, str) else value
        if text is not None:
            extra[f'source_{column}'] = text
    return extra


def _style_control(subset: str) -> bool | None:
    if subset.endswith(STYLE_CONTROL_SUFFIX):
        return True
    if subset in STYLE_CONTROL_PAIRS:
        return False
    return None


def _arena_label(subset: str) -> str:
    base = subset.removesuffix(STYLE_CONTROL_SUFFIX)
    label = ARENA_LABELS.get(base)
    if label is None:
        return f'LMArena config {subset!r}'
    if subset.endswith(STYLE_CONTROL_SUFFIX):
        return f'{label}, style control'
    return label


def _metric_parameters(
    subset: str, category: str
) -> dict[str, str | float | bool | None]:
    parameters: dict[str, str | float | bool | None] = {
        'hf_config': subset,
        'category': category,
    }
    style_control = _style_control(subset)
    if style_control is not None:
        parameters['style_control'] = style_control
    return parameters


def bradley_terry_result(subset: str, row: dict[str, Any]) -> EvaluationResult:
    """One Bradley-Terry category row -> one Arena Score result."""
    category = require_identity(_text(row.get('category')), 'category')
    score = require_finite_number(row.get('rating'), 'rating')
    lower = require_finite_number(row.get('rating_lower'), 'rating_lower')
    upper = require_finite_number(row.get('rating_upper'), 'rating_upper')
    variance = require_finite_number(row.get('variance'), 'variance')
    if variance < 0:
        raise ValueError(f'variance must be non-negative; got {variance!r}')
    votes = _count(row.get('vote_count'), 'vote_count')
    rank = _optional_count(row.get('rank'), 'rank')

    standard_error = math.sqrt(variance)
    # The card does not state the interval's level. Where the published
    # bounds are exactly rating +/- 1.96 * sqrt(variance), it is a 95% normal
    # interval; anywhere else the level is left unstated.
    half_width = Z_95 * standard_error
    tolerance = CI_TOLERANCE * max(1.0, abs(score))
    is_normal_95 = (
        abs((upper - score) - half_width) <= tolerance
        and abs((score - lower) - half_width) <= tolerance
    )
    interval = ConfidenceInterval(
        lower=lower,
        upper=upper,
        confidence_level=0.95 if is_normal_95 else None,
        method=(
            'normal: rating +/- 1.96 * sqrt(variance) (bounds verified '
            'against the published variance)'
            if is_normal_95
            else None
        ),
    )
    details = {
        'variance': repr(variance),
        'vote_count': str(votes),
        'leaderboard_publish_date': _text(row.get('leaderboard_publish_date')),
    }
    if rank is not None:
        details['rank'] = str(rank)
    details.update(_extra_details(row, BRADLEY_TERRY_COLUMNS))

    style = _style_control(subset)
    style_text = {
        True: ' Style control is applied.',
        False: ' Without style control.',
        None: '',
    }[style]
    return EvaluationResult(
        evaluation_result_id=f'{SRC}.{subset}.{category}',
        evaluation_name=f'{SRC}.{subset}.{category}',
        source_data=_source_data(subset, category, BT_SIGNAL),
        metric_config=MetricConfig(
            evaluation_description=(
                f'{_arena_label(subset)}, category {category!r}: Arena Score, '
                'a Bradley-Terry rating fitted to pairwise human-preference '
                f'votes.{style_text}'
            ),
            metric_id=ELO_METRIC_ID,
            metric_name='Arena Score',
            metric_kind='elo',
            metric_unit='points',
            metric_parameters=_metric_parameters(subset, category),
            lower_is_better=False,
            score_type=ScoreType.continuous,
            min_score=float('-inf'),
            max_score=float('inf'),
            additional_details={
                'rating_system': 'bradley_terry',
                'bounds_source': (
                    "eval-card-registry metric 'elo' (reviewed): "
                    'unbounded rating scale'
                ),
                'methodology_changelog': CHANGELOG_URL,
            },
        ),
        score_details=ScoreDetails(
            score=score,
            uncertainty=Uncertainty(
                standard_error=StandardError(
                    value=standard_error,
                    method='square root of the published rating variance',
                ),
                confidence_interval=interval,
                num_samples=votes,
            ),
            details=details,
        ),
    )


def ips_result(subset: str, row: dict[str, Any]) -> EvaluationResult:
    """One Agent Arena category row -> one IPS score result."""
    category = require_identity(_text(row.get('category')), 'category')
    score = require_finite_number(row.get('score'), 'score')
    lower = require_finite_number(row.get('score_ci_lower'), 'score_ci_lower')
    upper = require_finite_number(row.get('score_ci_upper'), 'score_ci_upper')
    observations = _count(row.get('observation_count'), 'observation_count')
    sessions = _optional_count(row.get('session_count'), 'session_count')
    rank = _optional_count(row.get('rank'), 'rank')

    details = {
        'observation_count': str(observations),
        'leaderboard_publish_date': _text(row.get('leaderboard_publish_date')),
    }
    if sessions is not None:
        details['session_count'] = str(sessions)
    if rank is not None:
        details['rank'] = str(rank)
    details.update(_extra_details(row, IPS_COLUMNS | {'session_count'}))

    return EvaluationResult(
        evaluation_result_id=f'{SRC}.{subset}.{category}',
        evaluation_name=f'{SRC}.{subset}.{category}',
        source_data=_source_data(subset, category, IPS_SIGNAL),
        metric_config=MetricConfig(
            evaluation_description=(
                f'{_arena_label(subset)}, category {category!r}: inverse '
                'propensity score (IPS) estimate from Agent Arena session '
                'signals.'
            ),
            metric_id=IPS_METRIC_ID,
            metric_name='IPS Score',
            metric_kind='score',
            metric_unit='points',
            metric_parameters=_metric_parameters(subset, category),
            lower_is_better=False,
            # The range of the IPS estimate is not published, so no bounds
            # and no score_type are declared.
            additional_details={
                'bounds_status': 'unknown',
                'methodology': AGENT_METHODOLOGY_URL,
            },
        ),
        score_details=ScoreDetails(
            score=score,
            uncertainty=Uncertainty(
                confidence_interval=ConfidenceInterval(
                    lower=lower,
                    upper=upper,
                    confidence_level=0.95,
                ),
                num_samples=observations,
            ),
            details=details,
        ),
    )


def _source_data(subset: str, category: str, signal: str) -> SourceDataPrivate:
    """What the leaderboard was fitted to; the dataset publishes only fits.

    Named after the arena, not the config: a style-controlled config is a
    second fit to the same votes.
    """
    arena = _arena_label(subset.removesuffix(STYLE_CONTROL_SUFFIX))
    return SourceDataPrivate(
        dataset_name=f'{arena} {signal}',
        source_type='other',
        additional_details={
            'description': (
                f'{signal.capitalize()} collected on arena.ai. They are not '
                f'part of {HF_REPO}, which publishes the fitted leaderboards.'
            ),
            'hf_config': subset,
            'category': category,
            'leaderboard_url': LEADERBOARD_URL,
        },
    )


def _row_ref(subset: str, split: str, row: dict[str, Any]) -> str:
    return (
        f'{HF_REPO}/{subset}/{split}: {_text(row.get("model_name"))!r} '
        f'category={_text(row.get("category"))!r} '
        f'date={_text(row.get("leaderboard_publish_date"))!r}'
    )


def _identities(
    groups: dict[tuple[str, str, str], list[dict[str, Any]]],
    model_resolutions: dict[str, dict[str, Any]],
    unresolved_strategy: str,
    registry: Registry,
) -> tuple[dict[str, ModelIdentity], dict[str, str]]:
    """Resolve every base model name once; return identities and errors.

    Keyed by the base name (:func:`split_display_name`), so effort and mode
    variants of one model share one identity.

    Namespaces are respelled after all ids are known, so one publisher keeps
    one datastore directory (:func:`namespace_casing`).
    """
    rows_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (_, name, _), rows in groups.items():
        rows_by_name[split_display_name(name)[0]].extend(rows)

    identities: dict[str, ModelIdentity] = {}
    errors: dict[str, str] = {}
    for name, rows in sorted(rows_by_name.items()):
        # One name is one model across every config; a config that leaves
        # the organization blank takes the one the others state.
        orgs = sorted({_text(row.get('organization')) for row in rows} - {''})
        licenses = sorted({_text(row.get('license')) for row in rows} - {''})
        if len(orgs) > 1:
            errors[name] = f'{name!r}: conflicting organizations {orgs}'
            continue
        try:
            identities[name] = model_identity(
                name,
                orgs[0] if orgs else '',
                licenses[0] if len(licenses) == 1 else '',
                model_resolutions.get(name)
                or model_resolutions.get(model_slug(name)),
                unresolved_strategy,
                registry,
            )
        except ValueError as exc:
            errors[name] = str(exc)

    casing = namespace_casing(i.model_id for i in identities.values())
    for name, identity in identities.items():
        namespace, _, rest = identity.model_id.partition('/')
        identities[name] = ModelIdentity(
            model_id=f'{casing.get(namespace.lower(), namespace)}/{rest}',
            developer=identity.developer,
            details=identity.details,
        )
    return identities, errors


def convert_payload(
    payload: dict[str, Any],
    retrieved_timestamp: str,
    output_dir: str | Path = OUTPUT_DIR,
    model_resolutions: dict[str, dict[str, Any]] | None = None,
    unresolved_strategy: str = 'registry_disabled',
    registry: Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert a fetched payload; every source row is converted or reported.

    ``model_resolutions`` maps a base model name, or its :func:`model_slug`,
    to its registry entry (see :func:`resolve_models`); a name missing from it
    gets ``<developer>/<model_slug(name)>`` and is marked with
    ``unresolved_strategy``.
    """
    registry = registry or Registry(enabled=False)
    model_resolutions = model_resolutions or {}
    split = payload['split']
    subsets: dict[str, Any] = payload['subsets']
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    total_rows = 0

    # (subset, model, date) -> rows; each group is one EvaluationLog.
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    kinds: dict[str, str] = {}
    for subset, data in sorted(subsets.items()):
        rows = data.get('rows') or []
        kind = subset_kind(data.get('columns') or [])
        if kind is None:
            reason = (
                f'columns {sorted(data.get("columns") or [])} match neither '
                'the Bradley-Terry nor the IPS schema in the dataset card'
            )
            if subset in UNDOCUMENTED_SUBSETS:
                exclusions.append(
                    SourceRecordExclusion(
                        source_ref=f'{HF_REPO}/{subset}/{split}',
                        reason=(
                            f'{len(rows)} row(s) not converted: '
                            f'{UNDOCUMENTED_SUBSETS[subset]} are not '
                            'documented in the dataset card'
                        ),
                    )
                )
            else:
                total_rows += len(rows)
                failures.append(
                    SourceRecordFailure(
                        source_ref=f'{HF_REPO}/{subset}/{split}',
                        reason=f'{len(rows)} row(s) not converted: {reason}',
                    )
                )
            continue
        kinds[subset] = kind
        total_rows += len(rows)
        seen = Counter(
            (
                _text(row.get('model_name')),
                _text(row.get('category')),
                _text(row.get('leaderboard_publish_date')),
            )
            for row in rows
        )
        for row in rows:
            name = _text(row.get('model_name'))
            category = _text(row.get('category'))
            date = _text(row.get('leaderboard_publish_date'))
            if not name or not category or not _PUBLISH_DATE_RE.match(date):
                failures.append(
                    SourceRecordFailure(
                        source_ref=_row_ref(subset, split, row),
                        reason='row lacks a model name, category or '
                        'YYYY-MM-DD publish date',
                        source_record=row,
                    )
                )
                continue
            if seen[(name, category, date)] > 1:
                failures.append(
                    SourceRecordFailure(
                        source_ref=_row_ref(subset, split, row),
                        reason=(
                            f'{seen[(name, category, date)]} rows share this '
                            'model name, category and publish date with '
                            'different values; which one the leaderboard '
                            'means is ambiguous'
                        ),
                        source_record=row,
                    )
                )
                continue
            groups[(subset, name, date)].append(row)

    publish_filter = (
        {'publish_date_filter': payload['publish_date']}
        if payload.get('publish_date')
        else {}
    )
    identities, identity_errors = _identities(
        groups, model_resolutions, unresolved_strategy, registry
    )
    outputs: list[EvaluationLogOutput] = []
    for (subset, name, date), rows in sorted(groups.items()):
        base, settings = split_display_name(name)
        if base in identity_errors:
            for row in rows:
                failures.append(
                    SourceRecordFailure(
                        source_ref=_row_ref(subset, split, row),
                        reason=f'unattributable model: {identity_errors[base]}',
                        source_record=row,
                    )
                )
            continue

        build = (
            bradley_terry_result
            if kinds[subset] == 'bradley_terry'
            else ips_result
        )
        results = []
        for row in sorted(rows, key=lambda r: _text(r.get('category'))):
            try:
                results.append(build(subset, row))
            except (ValueError, TypeError) as exc:
                failures.append(
                    SourceRecordFailure(
                        source_ref=_row_ref(subset, split, row),
                        reason=str(exc),
                        source_record=row,
                    )
                )
        if not results:
            continue
        identity = identities[base]
        log = EvaluationLog(
            schema_version=SCHEMA_VERSION,
            # Keyed on the raw source name and the publish date, so the same
            # leaderboard gives the same id from either split and any
            # dataset revision, whatever the registry resolves the name to.
            evaluation_id=f'{SRC}/{subset}/{name}/{date}',
            evaluation_timestamp=date,
            retrieved_timestamp=retrieved_timestamp,
            source_metadata=SourceMetadata(
                source_name=SOURCE_NAME,
                source_type='documentation',
                source_organization_name=SOURCE_ORGANIZATION,
                source_organization_url=SOURCE_ORGANIZATION_URL,
                evaluator_relationship=EvaluatorRelationship.third_party,
                additional_details={
                    'source_role': 'aggregator',
                    'hf_repo': HF_REPO,
                    'hf_config': subset,
                    'hf_split': split,
                    'hf_revision': payload['revision'],
                    'hf_files': json.dumps(subsets[subset].get('files') or []),
                    **publish_filter,
                    'license': LICENSE,
                    'leaderboard_url': LEADERBOARD_URL,
                    'leaderboard_publish_date': date,
                },
            ),
            eval_library=EvalLibrary(name='unknown', version='unknown'),
            model_info=ModelInfo(
                name=base,
                id=identity.model_id,
                developer=identity.developer,
                additional_details={
                    **identity.details,
                    'lmarena_display_name': name,
                    **settings,
                },
            ),
            evaluation_results=results,
        )
        developer_dir, _, model_dir = identity.model_id.partition('/')
        try:
            outputs.append(
                EvaluationLogOutput(
                    eval_log=log,
                    base_dir=output_dir,
                    developer=developer_dir,
                    model_name=model_dir,
                )
            )
        except ValueError as exc:
            for row in rows:
                failures.append(
                    SourceRecordFailure(
                        source_ref=_row_ref(subset, split, row),
                        reason=f'no datastore path: {exc}',
                        source_record=row,
                    )
                )

    return SourceConversionResult(
        source_name=f'{SOURCE_NAME} ({HF_REPO} {split})',
        total_records=total_rows,
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


# -- CLI ----------------------------------------------------------------------


def load_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    for key in ('revision', 'split', 'subsets'):
        if key not in payload:
            raise ValueError(f'{path}: payload has no {key!r}')
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f'Convert {HF_REPO} leaderboards to EEE records.'
    )
    parser.add_argument(
        '--output-dir',
        default=OUTPUT_DIR,
        help='Datastore collection directory (data/<collection>).',
    )
    parser.add_argument(
        '--subset',
        action='append',
        default=None,
        help='Dataset config to convert (repeatable); default: every config.',
    )
    parser.add_argument(
        '--publish-date',
        default=None,
        help=(
            'Convert the leaderboards published on this YYYY-MM-DD date, '
            'read from the full split, instead of the latest split.'
        ),
    )
    parser.add_argument(
        '--revision',
        default='main',
        help='Dataset revision to read; resolved to its commit sha.',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        default=None,
        help='Replay a payload saved with --save-raw-json instead of fetching.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        default=None,
        help='Write the fetched payload to this path.',
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Do not resolve model names in the eval-card-registry.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the dataset commit sha and exit without converting.',
    )
    args = parser.parse_args(argv)
    if args.publish_date is not None and not _PUBLISH_DATE_RE.match(
        args.publish_date
    ):
        parser.error('--publish-date must be YYYY-MM-DD')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.emit_source_version:
        print(resolve_revision(args.revision))
        return 0
    retrieved_timestamp = str(time.time())

    if args.input_json is not None:
        payload = load_payload(args.input_json)
    else:
        split = HISTORY_SPLIT if args.publish_date else LATEST_SPLIT
        print(f'Fetching {HF_REPO} split {split}...')
        payload = fetch_payload(
            args.revision, split, args.subset, args.publish_date
        )
        if args.save_raw_json is not None:
            args.save_raw_json.parent.mkdir(parents=True, exist_ok=True)
            args.save_raw_json.write_text(
                json.dumps(payload, default=str), encoding='utf-8'
            )
            print(f'Saved raw payload: {args.save_raw_json}')

    names = {
        split_display_name(_text(row.get('model_name')))[0]
        for data in payload['subsets'].values()
        for row in data.get('rows') or []
    } - {''}
    # A display name is also asked for by its slug (`o3 (2025-04-16)` ->
    # `o3-2025-04-16`), the spelling registry canonicals use.
    names |= {model_slug(name) for name in names} - {''}
    if args.no_registry_resolve:
        resolutions, strategy = {}, 'registry_disabled'
    else:
        resolutions, error = resolve_models(names)
        strategy = 'registry_unavailable' if error else 'no_canonical'
        if error:
            print(f'Registry unavailable, model ids stay unverified: {error}')
        else:
            print(
                f'Registry resolved {len(resolutions)} of {len(names)} base '
                'model names'
            )

    result = convert_payload(
        payload,
        retrieved_timestamp,
        args.output_dir,
        model_resolutions=resolutions,
        unresolved_strategy=strategy,
        registry=Registry(enabled=not args.no_registry_resolve),
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.total_records} source rows -> {len(paths)} records, '
        f'{len(result.failures)} failure(s), '
        f'{len(result.exclusions)} excluded config(s) '
        f'[{HF_REPO}@{payload["revision"]} split {payload["split"]}]'
    )
    if result.failures or result.exclusions:
        report = save_failure_report(
            result, default_failure_report_path(args.output_dir)
        )
        print(f'Failure report: {report}')
    result.raise_if_incomplete()
    return len(paths)


if __name__ == '__main__':
    main()

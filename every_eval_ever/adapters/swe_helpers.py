"""Shared helpers for SWE-bench family adapters, and model identity resolution."""

import re

from every_eval_ever.helpers.developer import (
    canonical_developer,
    developer_for,
    get_developer,
)
from every_eval_ever.helpers.eval_card_registry import hf_namespace_of
from every_eval_ever.helpers.run_settings import split_run_settings

#: Explicit model-id prefix replacements decided for the datastore.
ID_PREFIX_REPLACEMENTS = {'google-deepmind': 'google'}

#: Names split_run_settings would peel that a vendor ships as one model.
_KEEP_WHOLE = re.compile(r'^seed[\d.]+(?:-[a-z]+)?-thinking$', re.IGNORECASE)

#: Community finetunes the shared developer helper does not know yet,
#: matched as a whole token: the finetune's author, not the base model's lab.
_FINETUNE_AUTHORS = {'smaug': 'abacusai'}

#: Registry orgs named after another lab's model family; never an answer
#: for a model whose name merely starts with that word.
_NOT_A_PUBLISHER = {'qwq', 'ministral'}

_FAMILY_TOKEN = re.compile(r'[A-Za-z]{3,}')
_DISPLAY_SEPARATORS = re.compile(r'[\s()]+')


def parse_date_from_dir(dir_name: str) -> str | None:
    """Extract ISO date from directory name prefix like '20250225_sweagent_...'"""
    m = re.match(r'^(\d{4})(\d{2})(\d{2})_', dir_name)
    if m:
        return f'{m.group(1)}-{m.group(2)}-{m.group(3)}'
    return None


def parse_model_from_dir(dir_name: str) -> tuple[str, str | None]:
    """Return (agent, model) parsed from a ``YYYYMMDD_<agent>_<model>`` dir name.

    ``model`` is ``None`` when the name carries no model part: a two-part
    name (``20251208_atlassian-rovo-dev``) or a purely alphabetic tail, which
    is the rest of the agent's name (``20260201_iswe_agent``).
    """
    parts = dir_name.split('_')
    if len(parts) >= 3:
        model = '_'.join(parts[2:])
        if re.match(r'^[a-zA-Z]+$', model):
            return '_'.join(parts[1:]), None
        return parts[1], model
    if len(parts) == 2:
        return parts[1], None
    return dir_name, None


def split_agent_and_model(submission_name: str) -> tuple[str, str] | None:
    """Split a ``<agent> + <model>`` submission name; ``None`` unless exactly one model."""
    parts = [part.strip() for part in str(submission_name or '').split(' + ')]
    if len(parts) != 2 or not all(parts):
        return None
    return parts[0], parts[1]


def split_model_settings(name: str) -> tuple[str, dict[str, str]]:
    """``split_run_settings`` with this repo's exceptions.

    A ``:tag`` tail is left whole (``amazon.nova-premier-v1:0`` is a Bedrock
    model version, not a routing tag), and so are ByteDance's
    ``Seed<version>-Thinking`` releases.
    """
    base, settings = split_run_settings(name)
    if 'routing' in settings:
        return name, {}
    if _KEEP_WHOLE.match(name.rsplit('/', 1)[-1]):
        return name, {}
    return base, settings


def slug_display_name(name: str) -> str:
    """Replace the spaces and parentheses of a display name with hyphens."""
    slug = _DISPLAY_SEPARATORS.sub('-', name.strip())
    return re.sub(r'-{2,}', '-', slug).strip('-')


def _registry_family(name: str) -> str | None:
    """The registry org whose id or alias is the model name's leading word."""
    match = _FAMILY_TOKEN.match(name)
    if not match:
        return None
    canonical = canonical_developer(match.group(0))
    return None if canonical in _NOT_A_PUBLISHER else canonical


def _finetune_author(name: str) -> str | None:
    tokens = set(re.split(r'[^a-z0-9]+', name.lower()))
    for marker, author in _FINETUNE_AUTHORS.items():
        if marker in tokens:
            return author
    return None


def _prefix_for(namespace: str) -> str:
    """Keep a namespace the registry records for its org; otherwise the org id."""
    namespace = ID_PREFIX_REPLACEMENTS.get(namespace, namespace)
    canonical = canonical_developer(namespace)
    if not canonical:
        return namespace
    accepted = {canonical.lower(), (hf_namespace_of(canonical) or '').lower()}
    return namespace if namespace.lower() in accepted else canonical


def id_prefix(developer: str, model_name: str) -> str:
    """The ``model_info.id`` prefix for a model whose developer the source states.

    The publishing namespace :func:`get_developer` knows for the name's family
    when it belongs to *developer* (``Qwen``, ``deepseek-ai``), else
    *developer* itself.
    """
    namespace = get_developer(model_name)
    if namespace != 'unknown' and developer_for(namespace) == developer:
        return _prefix_for(namespace)
    return developer


def resolve_model_identity(
    model: str,
) -> tuple[str, str, dict[str, str]] | None:
    """Return ``(model_info.id, developer, run settings)`` for a source model name.

    The id prefix is the name's own ``org/`` prefix when it has one (a second
    spelling of a registry org becomes that org), else the publishing
    namespace :func:`get_developer` knows for the family, else the registry org
    named by the leading word (``MiniMax-Text-01`` -> ``minimax``). ``None``
    when none of those attributes the name. ``developer`` is the registry's
    canonical org. Trailing run settings are split off the id and returned.
    """
    name = str(model or '').strip()
    if not name:
        return None
    base, settings = split_model_settings(name)
    if '/' in base:
        namespace, rest = base.split('/', 1)
        prefix = _prefix_for(namespace)
    else:
        rest = base
        namespace = _finetune_author(base) or get_developer(base)
        if namespace != 'unknown':
            prefix = _prefix_for(namespace)
        else:
            prefix = namespace = _registry_family(base)
            if prefix is None:
                return None
    developer = developer_for(namespace)
    if not developer:
        return None
    return f'{prefix}/{slug_display_name(rest)}', developer, settings


def resolved_rate_metric_fields(metric_id: str) -> dict[str, str]:
    """The metric identity SWE leaderboard adapters publish for a resolved rate."""
    return {
        'metric_id': metric_id,
        'metric_name': 'Resolved rate',
        'metric_kind': 'pass_rate',
        'metric_unit': 'proportion',
    }


def repair_resolved_rate_result(
    result: dict, metric_id: str, agentic_details: dict[str, str]
) -> dict:
    """Bring one published SWE leaderboard result to what the adapter emits now.

    Sets the resolved-rate metric identity, replaces the asserted ``bash``
    tool with the submission's agentic details, and drops the
    ``max_attempts: 1`` older runs wrote without a source. Mutates and returns
    *result*.
    """
    metric = result.setdefault('metric_config', {})
    metric.update(resolved_rate_metric_fields(metric_id))
    args = result.setdefault('generation_config', {}).setdefault(
        'generation_args', {}
    )
    if args.get('max_attempts') == 1:
        args.pop('max_attempts')
    agentic = args.setdefault('agentic_eval_config', {})
    agentic.pop('available_tools', None)
    if agentic_details:
        agentic['additional_details'] = dict(agentic_details)
    return result

"""Split run settings that a source glued onto a model name.

Reasoning effort, thinking mode and budget, scaffolds, tools, prompting and
routing tags are conditions of one run, not models. A source that writes
``claude-opus-4-6-thinking-120k-high`` or ``gpt-oss-120b (high)`` is naming
model ``claude-opus-4-6`` / ``gpt-oss-120b`` under settings, and
:func:`split_run_settings` returns the two apart so the settings can go in
``model_info.additional_details`` (or the generation / agentic config) while
``model_info.id`` names the model.

Only a trailing run of recognised tokens is peeled, and a name a vendor really
ships (``qwen3-max``, ``gpt-5.1-codex-max``, ``kimi-k2-thinking``,
``deepseek-r1-hide-reasoning``) is left whole. A dated snapshot keeps its date:
``gpt-5-high-2025-08-07`` becomes ``gpt-5-2025-08-07``.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

EFFORT_TIERS = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')

#: Whole slugs (lowercased, final path segment) that are shipped names and
#: must not lose their tail.
PRODUCT_NAMES = [
    re.compile(pattern)
    for pattern in (
        r'qwen.*-max(-thinking)?(-preview)?$',
        r'codex-max$',
        r'^(mistral|magistral|devstral)-medium',
        r'^gpt-?2-medium$',
        r'^phi-3(\.5)?-medium',
        r'^kimi-k2-thinking',
        r'^qwen3[-.].*thinking-\d{4}',
        r'^qwen3-next-.*thinking',
        r'^qwen3-vl-.*thinking',
        r'^qwq',
        r'^glm-4\.\dv.*thinking',
        r'^(ring|ling)-',
        r'^ernie-.*thinking',
        r'^longcat-flash-thinking',
        r'^trinity-.*thinking',
        r'^lfm.*thinking',
        r'deepseek-r1-hide-reasoning',
        r'sonar-reasoning',
        r'^jamba-reasoning',
        r'^phi-4(-mini)?-reasoning',
        r'^grok-[\d.-]+-fast-(non-)?reasoning$',
        r'^gemini-.*-thinking-exp',
    )
]

_SEP = r'[-_ ]'
_DATE_TAIL = re.compile(r'(?P<date>[-_](?:\d{4}-\d{2}-\d{2}|\d{8}))$')
_PAREN_TAIL = re.compile(r'\s*\((?P<body>[^()]*)\)\s*$')
_ROUTING_TAIL = re.compile(
    r':(?P<tag>free|nitro|online|exacto|extended|floor|beta)$', re.IGNORECASE
)

#: (pattern for one trailing token, setting key, value or None for the match)
_TOKENS: list[Tuple[re.Pattern[str], str, Optional[str]]] = [
    (
        re.compile(rf'{_SEP}(?:none-)?provider-adapter$'),
        'harness',
        'provider-adapter',
    ),
    (re.compile(rf'{_SEP}atria-evaluation$'), 'harness', 'atria-evaluation'),
    (
        re.compile(rf'{_SEP}w-(?:ctx-manage|context-management)$'),
        'harness',
        'context-management',
    ),
    (re.compile(rf'{_SEP}agent-swarm$'), 'harness', 'agent-swarm'),
    (re.compile(rf'{_SEP}claude-code$'), 'harness', 'claude-code'),
    (re.compile(rf'{_SEP}codex-harness$'), 'harness', 'codex'),
    (re.compile(rf'{_SEP}mini-swe-agent$'), 'harness', 'mini-swe-agent'),
    (re.compile(rf'{_SEP}multi-agent$'), 'harness', 'multi-agent'),
    (re.compile(rf'{_SEP}longhorizon-harness$'), 'harness', 'longhorizon'),
    (re.compile(rf'{_SEP}search-agent$'), 'harness', 'search-agent'),
    (re.compile(rf'{_SEP}(?:with|w)-tools$'), 'tools', 'enabled'),
    (re.compile(rf'{_SEP}no-tools$'), 'tools', 'disabled'),
    (re.compile(rf'{_SEP}w-python$'), 'tools', 'python'),
    (re.compile(rf'{_SEP}w-code-execution$'), 'tools', 'code-execution'),
    (re.compile(rf'{_SEP}web-search$'), 'tools', 'web-search'),
    (re.compile(rf'{_SEP}with-sam$'), 'tools', 'sam'),
    (re.compile(rf'{_SEP}(?P<v>\d+-shot(?:-cot)?)$'), 'prompting', None),
    (re.compile(rf'{_SEP}(?:w-)?cot$'), 'prompting', 'cot'),
    (re.compile(rf'{_SEP}zero-shot$'), 'prompting', '0-shot'),
    (re.compile(rf'{_SEP}best-of-(?P<v>\d+)$'), 'best_of', None),
    (re.compile(rf'{_SEP}default$'), 'config_label', 'default'),
    (
        re.compile(
            rf'{_SEP}(?P<v>{"|".join(EFFORT_TIERS)})-(?:effort|reasoning)$'
        ),
        'reasoning_effort',
        None,
    ),
    (
        re.compile(rf'{_SEP}(?P<v>{"|".join(EFFORT_TIERS)})thinking$'),
        'reasoning_effort',
        None,
    ),
    (
        # HELM's '-safety-block-none' is a safety-filter setting, not effort.
        re.compile(rf'(?<!block){_SEP}(?P<v>{"|".join(EFFORT_TIERS)})$'),
        'reasoning_effort',
        None,
    ),
    (
        re.compile(rf'{_SEP}thinking{_SEP}(?P<v>\d+k|auto)$'),
        'thinking_budget',
        None,
    ),
    (re.compile(rf'{_SEP}(?P<v>\d+k){_SEP}thinking$'), 'thinking_budget', None),
    (
        re.compile(rf'{_SEP}(?:no|non){_SEP}?(?:thinking|reasoning)$'),
        'reasoning',
        'false',
    ),
    (re.compile(rf'{_SEP}nothinking$'), 'reasoning', 'false'),
    (re.compile(rf'{_SEP}(?:thinking|reasoning)$'), 'reasoning', 'true'),
]


def is_product_name(slug: str) -> bool:
    """True when *slug* (one path segment) is a name a vendor ships as is."""
    lowered = slug.lower()
    return any(pattern.search(lowered) for pattern in PRODUCT_NAMES)


def _parse_parenthetical(body: str) -> Optional[Dict[str, str]]:
    """Settings in ``(Non-reasoning, Low)`` / ``(32k thinking)``; None if any part is not one."""
    settings: Dict[str, str] = {}
    for raw in body.split(','):
        part = raw.strip().lower()
        if not part:
            continue
        if part in EFFORT_TIERS:
            settings['reasoning_effort'] = part
        elif (
            part.endswith(' effort') and part[: -len(' effort')] in EFFORT_TIERS
        ):
            settings['reasoning_effort'] = part[: -len(' effort')]
        elif part in ('reasoning', 'thinking', 'adaptive reasoning'):
            settings['reasoning'] = 'true'
        elif part in (
            'non-reasoning',
            'no thinking',
            'no think',
            'non-thinking',
            'nothinking',
        ):
            settings['reasoning'] = 'false'
        elif m := re.fullmatch(r'(\d+k)(?: thinking)?', part):
            settings['thinking_budget'] = m.group(1)
            if part.endswith('thinking'):
                settings['reasoning'] = 'true'
        elif m := re.fullmatch(
            rf'thinking ({"|".join(EFFORT_TIERS)})|({"|".join(EFFORT_TIERS)}) thinking',
            part,
        ):
            settings['reasoning'] = 'true'
            settings['reasoning_effort'] = m.group(1) or m.group(2)
        else:
            return None
    return settings or None


def split_run_settings(model: str) -> Tuple[str, Dict[str, str]]:
    """Return ``(model without trailing run settings, settings)``.

    Works on the last path segment and keeps any ``org/`` prefix and the
    source's casing. Settings keys: ``reasoning_effort``, ``reasoning``
    (``'true'``/``'false'``), ``thinking_budget``, ``harness``, ``tools``,
    ``prompting``, ``best_of``, ``config_label``, ``routing``. An empty dict
    means the name carried none, and the name comes back unchanged.
    """
    if not isinstance(model, str) or not model.strip():
        return model, {}
    prefix, _, name = model.strip().rpartition('/')
    settings: Dict[str, str] = {}

    if m := _ROUTING_TAIL.search(name):
        settings['routing'] = m.group('tag').lower()
        name = name[: m.start()]

    if m := _PAREN_TAIL.search(name):
        parsed = _parse_parenthetical(m.group('body'))
        if parsed is not None:
            settings.update(parsed)
            name = name[: m.start()]

    date = ''
    if m := _DATE_TAIL.search(name):
        date = m.group('date')
        name = name[: m.start()]

    changed = True
    while changed and not is_product_name(name):
        changed = False
        lowered = name.lower()
        for pattern, key, value in _TOKENS:
            m = pattern.search(lowered)
            if not m or key in settings:
                continue
            candidate = name[: m.start()]
            if not candidate.strip('-_ '):
                continue
            settings[key] = value if value is not None else m.group('v').lower()
            if key != 'reasoning' and 'thinking' in m.group(0):
                settings.setdefault('reasoning', 'true')
            name = candidate
            changed = True
            break

    name = name.rstrip('-_ ') + date
    return (f'{prefix}/{name}' if prefix else name), settings

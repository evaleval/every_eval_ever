"""High-precision blocking secret scanner for all three EEE layers.

Runs as a separate pass (never truncated by ``max_errors``) across aggregates,
items, and traces. Emits masked findings only: ``(loc, rule_name, short_hash)``
with no ``input`` field so raw credentials never enter CI logs or JSON reports.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache
from importlib import resources
from typing import Any

# Placeholder a secret or PII scrubber writes in place of what it matched.
_REDACTION_PLACEHOLDER_RE = re.compile(
    r'<[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)+>|<[A-Z][A-Z0-9]{4,}>'
)

# Documented AWS / provider example keys excluded from blocking hits.
_EXAMPLE_TOKENS = frozenset(
    {
        'AKIAIOSFODNN7EXAMPLE',
        'wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY',
    }
)

_BEARER_RE = re.compile(
    r'(?i)Authorization\s*:\s*Bearer\s+([A-Za-z0-9._~+/=-]{16,})'
)
_KNOWN_BEARER_PREFIX_RE = re.compile(
    r'^(?:eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|'
    r'sk-(?:proj-|ant-)?|hf_|gh[po]_|github_pat_|xox[baprs]-)'
)

SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        'openai_or_anthropic_key',
        re.compile(r'(?<![A-Za-z0-9_-])sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}'),
    ),
    (
        'slack_token',
        re.compile(r'(?<![A-Za-z0-9_-])xox[baprs]-[A-Za-z0-9-]{10,}'),
    ),
    (
        'aws_access_key',
        re.compile(r'(?<![A-Za-z0-9_])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])'),
    ),
    (
        'hf_token',
        re.compile(r'(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}'),
    ),
    (
        'github_token',
        re.compile(r'(?<![A-Za-z0-9_])gh[po]_[A-Za-z0-9]{36}(?![A-Za-z0-9])'),
    ),
    (
        'github_pat',
        re.compile(r'(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{22,}'),
    ),
    (
        'pem_private_key',
        re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----'),
    ),
)


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(text)
    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


def _is_low_entropy_placeholder(token: str) -> bool:
    if token in _EXAMPLE_TOKENS:
        return True
    if _REDACTION_PLACEHOLDER_RE.search(token):
        return True
    lower = token.lower()
    if any(
        marker in lower
        for marker in ('example', 'placeholder', 'your_api_key', 'your-api-key', 'dummy', 'fake')
    ):
        return True
    # Strip known prefix before checking character diversity / entropy so
    # repeated-character dummy tokens like sk-00000000000000000000 do not trip.
    body = re.sub(
        r'^(?:sk-(?:proj-|ant-)?|hf_|gh[po]_|github_pat_|xox[baprs]-)',
        '',
        token,
    )
    if len(set(body)) <= 3:
        return True
    return False


def _short_hash(token: str) -> str:
    return hashlib.sha256(token.encode('utf-8')).hexdigest()[:12]


@lru_cache(maxsize=1)
def load_allowlist() -> frozenset[str]:
    """Load the packaged match-hash allowlist."""
    try:
        resource = resources.files('every_eval_ever.validator').joinpath(
            'secret_scan_allowlist.json'
        )
        payload = json.loads(resource.read_text(encoding='utf-8'))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return frozenset()
    hashes = payload.get('allowed_hashes') if isinstance(payload, dict) else []
    if not isinstance(hashes, list):
        return frozenset()
    return frozenset(
        item.strip().lower()
        for item in hashes
        if isinstance(item, str) and item.strip()
    )


def scan_string(
    text: str,
    *,
    allowlist: frozenset[str] | None = None,
) -> list[tuple[str, str]]:
    """Return ``[(rule_name, short_hash), ...]`` for secret matches in ``text``."""
    allowed = load_allowlist() if allowlist is None else allowlist
    hits: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for rule_name, pattern in SECRET_RULES:
        for match in pattern.finditer(text):
            token = match.group(0)
            if rule_name != 'pem_private_key' and _is_low_entropy_placeholder(
                token
            ):
                continue
            digest = _short_hash(token)
            if digest in allowed:
                continue
            pair = (rule_name, digest)
            if pair not in seen:
                seen.add(pair)
                hits.append(pair)

    for match in _BEARER_RE.finditer(text):
        token = match.group(1)
        if _is_low_entropy_placeholder(token):
            continue
        is_known = _KNOWN_BEARER_PREFIX_RE.match(token) is not None
        is_high_entropy = len(token) >= 32 and _shannon_entropy(token) >= 3.5
        if not (is_known or is_high_entropy):
            continue
        digest = _short_hash(token)
        if digest in allowed:
            continue
        pair = ('authorization_bearer', digest)
        if pair not in seen:
            seen.add(pair)
            hits.append(pair)

    return hits


def scan_json_value(
    value: Any,
    *,
    line_num: int | None = None,
    allowlist: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Walk a parsed JSON value and return masked ``secret_detected`` findings.

    Findings never include an ``input`` key or echo raw matched tokens.
    """
    allowed = load_allowlist() if allowlist is None else allowlist
    findings: list[dict[str, Any]] = []
    prefix = f'line {line_num} -> ' if line_num is not None else ''

    def walk(node: Any, path: str) -> None:
        if isinstance(node, str):
            for rule_name, digest in scan_string(node, allowlist=allowed):
                loc = f'{prefix}{path}' if path else (
                    f'line {line_num}' if line_num is not None else '(root)'
                )
                findings.append(
                    {
                        'loc': loc,
                        'msg': (
                            f'potential secret detected (rule={rule_name}, '
                            f'hash={digest}); redact or add hash to '
                            'secret_scan_allowlist.json if vetted false positive'
                        ),
                        'type': 'secret_detected',
                    }
                )
        elif isinstance(node, dict):
            for key, item in node.items():
                child_path = f'{path}/{key}' if path else f'/{key}'
                walk(item, child_path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                walk(item, f'{path}/{idx}')

    walk(value, '')
    return findings


__all__ = [
    'SECRET_RULES',
    'load_allowlist',
    'scan_json_value',
    'scan_string',
]

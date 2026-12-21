"""Encoders for the judge and agentic configuration carried in additional_details.

Schema 0.4.0 has no structured slot for an LLM judge or for an agentic
harness's tools, plan and limits. Each is recorded as one string-valued entry
of the neighbouring ``additional_details``, keyed by the name below and holding
the object JSON-encoded, so every producer spells them the same way:

- ``metric_config.additional_details['llm_scoring']``
- ``generation_config.additional_details['agentic_eval_config']``
- ``generation_config.additional_details['eval_plan']``
- ``generation_config.additional_details['eval_limits']``
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

LLM_SCORING_KEY = 'llm_scoring'
AGENTIC_EVAL_CONFIG_KEY = 'agentic_eval_config'
EVAL_PLAN_KEY = 'eval_plan'
EVAL_LIMITS_KEY = 'eval_limits'


def _plain(value: Any) -> Any:
    """Return ``value`` as JSON-ready data with unset (None) members dropped."""
    if isinstance(value, BaseModel):
        return _plain(value.model_dump(mode='json', exclude_none=True))
    if isinstance(value, Mapping):
        return {
            str(key): _plain(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def encode_detail(value: Any) -> str:
    """JSON-encode a structured value for a string-valued additional_details entry."""
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False)


def merge_details(
    *parts: Mapping[str, str] | None,
) -> dict[str, str] | None:
    """Merge additional_details mappings left to right; None when all are empty."""
    merged: dict[str, str] = {}
    for part in parts:
        if part:
            merged.update(part)
    return merged or None


def llm_scoring_details(
    judges: Sequence[Mapping[str, Any]],
    input_prompt: str | None = None,
    *,
    aggregation_method: str | None = None,
    expert_baseline: float | None = None,
    additional_details: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the ``llm_scoring`` entry for ``metric_config.additional_details``.

    Each judge is a mapping with ``model_info`` (a ``ModelInfo`` or its dict
    form) and optionally ``temperature``, ``weight`` and
    ``additional_details``. More than one judge describes a jury.
    """
    if not judges:
        raise ValueError('llm_scoring requires at least one judge')
    return {
        LLM_SCORING_KEY: encode_detail(
            {
                'judges': list(judges),
                'input_prompt': input_prompt,
                'aggregation_method': aggregation_method,
                'expert_baseline': expert_baseline,
                'additional_details': dict(additional_details or {}) or None,
            }
        )
    }


def agentic_eval_details(
    *,
    available_tools: Sequence[Mapping[str, Any]] | None = None,
    agentic_additional_details: Mapping[str, str] | None = None,
    eval_plan: Mapping[str, Any] | None = None,
    eval_limits: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Build the agentic entries for ``generation_config.additional_details``.

    ``available_tools`` items carry ``name`` and optionally ``description``
    and ``parameters``; together with ``agentic_additional_details`` they form
    the ``agentic_eval_config`` entry. ``eval_plan`` (``name``, ``steps``,
    ``config``) and ``eval_limits`` (``time_limit``, ``message_limit``,
    ``token_limit``) each get their own entry. An argument with nothing set
    produces no entry.
    """
    details: dict[str, str] = {}
    agentic = _plain(
        {
            'available_tools': list(available_tools)
            if available_tools
            else None,
            'additional_details': dict(agentic_additional_details or {})
            or None,
        }
    )
    if agentic:
        details[AGENTIC_EVAL_CONFIG_KEY] = encode_detail(agentic)
    for key, value in (
        (EVAL_PLAN_KEY, eval_plan),
        (EVAL_LIMITS_KEY, eval_limits),
    ):
        plain = _plain(value) if value is not None else None
        if plain:
            details[key] = encode_detail(plain)
    return details

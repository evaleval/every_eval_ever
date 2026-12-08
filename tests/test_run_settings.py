"""`split_run_settings` separates run conditions from the model a name names."""

from __future__ import annotations

import pytest

from every_eval_ever.helpers.run_settings import split_run_settings

PEELED = [
    (
        'anthropic/claude-opus-4-6-thinking-120k-high',
        'anthropic/claude-opus-4-6',
        {
            'reasoning_effort': 'high',
            'thinking_budget': '120k',
            'reasoning': 'true',
        },
    ),
    (
        'openai/gpt-oss-120b-low',
        'openai/gpt-oss-120b',
        {'reasoning_effort': 'low'},
    ),
    ('gpt-oss-120b (high)', 'gpt-oss-120b', {'reasoning_effort': 'high'}),
    (
        'Claude Opus 4.6 (Non-reasoning, Low)',
        'Claude Opus 4.6',
        {'reasoning': 'false', 'reasoning_effort': 'low'},
    ),
    (
        'claude-sonnet-4-20250514 (32k thinking)',
        'claude-sonnet-4-20250514',
        {'thinking_budget': '32k', 'reasoning': 'true'},
    ),
    (
        'openai/gpt-5-high-2025-08-07',
        'openai/gpt-5-2025-08-07',
        {'reasoning_effort': 'high'},
    ),
    (
        'anthropic/claude-opus-4-8-claude-code',
        'anthropic/claude-opus-4-8',
        {'harness': 'claude-code'},
    ),
    (
        'claude-opus-4-5-20251101-thinking-64k-high-effort',
        'claude-opus-4-5-20251101',
        {
            'reasoning_effort': 'high',
            'thinking_budget': '64k',
            'reasoning': 'true',
        },
    ),
    (
        'gemini-2.5-pro-06-05-highthinking',
        'gemini-2.5-pro-06-05',
        {'reasoning_effort': 'high', 'reasoning': 'true'},
    ),
    (
        'gpt-5.1-2025-11-13-nothinking',
        'gpt-5.1-2025-11-13',
        {'reasoning': 'false'},
    ),
    ('deepseek-v3.2-exp-thinking', 'deepseek-v3.2-exp', {'reasoning': 'true'}),
    ('deepseek-v3-2-non-reasoning', 'deepseek-v3-2', {'reasoning': 'false'}),
    (
        'claude-opus-4-6-provider-adapter',
        'claude-opus-4-6',
        {'harness': 'provider-adapter'},
    ),
    (
        'meta-llama/llama-3.3-70b-instruct:free',
        'meta-llama/llama-3.3-70b-instruct',
        {'routing': 'free'},
    ),
    ('ultralm-13b-best-of-16', 'ultralm-13b', {'best_of': '16'}),
    (
        'claude-3-5-sonnet-default',
        'claude-3-5-sonnet',
        {'config_label': 'default'},
    ),
    (
        'deepseek/deepseek-v4-pro-max',
        'deepseek/deepseek-v4-pro',
        {'reasoning_effort': 'max'},
    ),
    ('athene-v2-chat-0-shot', 'athene-v2-chat', {'prompting': '0-shot'}),
    ('llama-3-8b-3-shot-cot', 'llama-3-8b', {'prompting': '3-shot-cot'}),
    ('olmo-2-7b-5-shot', 'olmo-2-7b', {'prompting': '5-shot'}),
    (
        'gemini-3.1-pro (xhigh thinking)',
        'gemini-3.1-pro',
        {'reasoning': 'true', 'reasoning_effort': 'xhigh'},
    ),
    (
        'claude-opus-4-thinking-auto',
        'claude-opus-4',
        {'thinking_budget': 'auto', 'reasoning': 'true'},
    ),
    ('qwen3-32b-thinking', 'qwen3-32b', {'reasoning': 'true'}),
    ('grok-4-20-0309-non-reasoning', 'grok-4-20-0309', {'reasoning': 'false'}),
]


@pytest.mark.parametrize('raw,base,settings', PEELED)
def test_trailing_settings_are_peeled(raw, base, settings):
    assert split_run_settings(raw) == (base, settings)


KEPT = [
    'qwen3-max',
    'qwen/qwen3-max-thinking',
    'Qwen2.5-Max',
    'openai/gpt-5.1-codex-max',
    'mistral-medium-3',
    'gpt2-medium',
    'Phi-3-medium-4k-instruct',
    'moonshotai/Kimi-K2-Thinking',
    'Qwen/Qwen3-235B-A22B-Thinking-2507',
    'Qwen/Qwen3-VL-235B-A22B-Thinking',
    'deepseek-r1-hide-reasoning',
    'sonar-reasoning-pro',
    'phi-4-reasoning-plus',
    'grok-4-fast-reasoning',
    'grok-4-1-fast-non-reasoning',
    'gpt-4o-2024-08-06',
    'claude-3-5-sonnet-20241022',
    'Qwen3-8B-FP8',
    'Gopher (280B)',
    'claude-3-haiku-safety-block-none',
    'gpt-5-mini',
    'olmo-3-7b-think',
    'jamba-reasoning-3b',
]


@pytest.mark.parametrize('raw', KEPT)
def test_shipped_names_are_left_whole(raw):
    assert split_run_settings(raw) == (raw, {})

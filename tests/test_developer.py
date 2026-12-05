"""`get_developer` must answer with the publishing namespace, not the company.

The datastore's developer folder is `model_info.id`'s prefix
(`datastore-gate.md` §path), so a bare model name has to resolve to the same
namespace its slashed id would carry. When it folded to the parent company
instead, one model reached two directories depending on how a source happened to
spell it, which is #272 and a meaningful share of the 996 publisher directories
in the published datastore.
"""

from __future__ import annotations

import pytest

from every_eval_ever.helpers.developer import (
    DEVELOPER_PATTERNS,
    get_developer,
)

#: (slashed id, bare name) for one model. Every namespace here is HuggingFace's
#: own spelling, taken from its organization record rather than inferred.
SAME_MODEL_TWO_SPELLINGS = [
    ('Qwen/Qwen3-32B', 'qwen3-32b'),
    ('meta-llama/Llama-3.1-8B-Instruct', 'llama-3.1-8b-instruct'),
    ('facebook/opt-1.3b', 'opt-1.3b'),
    ('mistralai/Mistral-Large-2411', 'mistral-large-2411'),
    ('deepseek-ai/DeepSeek-V3', 'deepseek-v3'),
    ('zai-org/GLM-4.6', 'glm-4.6'),
    ('EleutherAI/pythia-1b', 'pythia-1b'),
    ('CohereForAI/c4ai-command-r-plus', 'command-r-plus'),
    ('ai21labs/AI21-Jamba-1.5-Large', 'jamba-1.5-large'),
    ('Snowflake/snowflake-arctic-instruct', 'arctic-instruct'),
    ('togethercomputer/RedPajama-INCITE-7B-Base', 'redpajama-incite-7b-base'),
    ('allenai/OLMo-2-1124-7B', 'olmo-2-1124-7b'),
    ('microsoft/phi-4', 'phi-4'),
    ('google/gemma-3-27b-it', 'gemma-3-27b-it'),
]


@pytest.mark.parametrize('slashed,bare', SAME_MODEL_TWO_SPELLINGS)
def test_one_model_gets_one_developer_however_it_is_spelled(
    slashed: str, bare: str
) -> None:
    assert (
        get_developer(bare) == get_developer(slashed) == slashed.split('/')[0]
    )


def test_a_closed_model_keeps_its_company_because_it_has_no_namespace():
    """A model with no HF repo is addressed `{org}/{slug}`, so the org is right."""
    for bare, developer in (
        ('gpt-4.1-mini', 'openai'),
        ('claude-opus-4-5', 'anthropic'),
        ('grok-4', 'xai'),
        ('nova-pro', 'amazon'),
    ):
        assert get_developer(bare) == developer


def test_every_pattern_answers_with_one_path_component():
    """A value with a slash would be flattened into a different directory."""
    for pattern, developer in DEVELOPER_PATTERNS.items():
        assert '/' not in developer, pattern
        assert developer == developer.strip(), pattern
        assert developer, pattern


def test_an_unknown_model_is_not_guessed_at():
    assert get_developer('some-model-nobody-registered') == 'unknown'
    assert get_developer('') == 'unknown'


@pytest.mark.parametrize(
    'name,developer',
    [
        ('GPT-J-6B', 'EleutherAI'),
        ('gpt-neox-20b', 'EleutherAI'),
        ('Palmyra-X-43B', 'Writer'),
        ('deepseek-r1-distill-llama-70b', 'deepseek-ai'),
        ('DeepSeek-R1-Distill-Qwen-7B', 'deepseek-ai'),
        ('gemma-2-9b-it-SimPO', 'princeton-nlp'),
        ('Infinity-Instruct-3M-0625-Llama3-70B', 'BAAI'),
        ('Hermes-3-Llama-3.1-8B', 'NousResearch'),
        ('openhermes-2.5-mistral-7b', 'teknium'),
        ('Llama-3.1-Nemotron-70B-Instruct', 'nvidia'),
        ('gpt-sw3-6.7b', 'AI-Sweden-Models'),
        ('gpt4all-j', 'nomic-ai'),
        ('marco-o1', 'AIDC-AI'),
        ('SWE-Llama 13B', 'princeton-nlp'),
        ('snowflake-arctic-instruct', 'Snowflake'),
        ('medgemma-4b-it', 'google'),
        ('OLMoE-1B-7B', 'allenai'),
        ('step-2-16k', 'stepfun-ai'),
    ],
)
def test_a_finetune_or_lookalike_family_is_not_credited_to_another_lab(
    name: str, developer: str
) -> None:
    assert get_developer(name) == developer


@pytest.mark.parametrize(
    'name',
    [
        'Seed1.6-Ada-Thinking',
        'Lingma SWE-GPT 72b',
        'adamant',
        'optimus',
        'llamagen',
        'gemmax2',
    ],
)
def test_a_family_name_inside_another_name_is_not_a_match(name: str) -> None:
    assert get_developer(name) == 'unknown'


def test_canonical_developer_folds_namespaces_to_the_company():
    from every_eval_ever.helpers.developer import (
        canonical_developer,
        developer_for,
    )

    assert canonical_developer('Qwen') == 'alibaba'
    assert canonical_developer('meta-llama') == 'meta'
    assert canonical_developer('zhipu-ai') == 'zai'
    assert canonical_developer('no-such-org-anywhere') is None
    assert developer_for('Moonshot AI') == 'moonshotai'
    assert developer_for('Some New Lab') == 'some-new-lab'
    assert developer_for('') is None
    assert canonical_developer('unknown') is None
    assert developer_for('Unknown') is None
    assert get_developer('whisper-large-v3') == 'openai'

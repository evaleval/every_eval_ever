"""Unified developer/organization extraction from model names."""

import re
from typing import Optional

DEVELOPER_PATTERNS = {
    # OpenAI models
    'gpt': 'openai',
    'text-davinci': 'openai',
    'text-curie': 'openai',
    'text-babbage': 'openai',
    'text-ada': 'openai',
    'davinci': 'openai',
    'curie': 'openai',
    'babbage': 'openai',
    'ada': 'openai',
    'o1': 'openai',
    'o3': 'openai',
    'o4': 'openai',
    # Anthropic models
    'claude': 'anthropic',
    'anthropic-lm': 'anthropic',
    # Google models
    'gemini': 'google',
    'gemma': 'google',
    'palm': 'google',
    't5': 'google',
    'flan-t5': 'google',
    'flan-ul2': 'google',
    'flan-palm': 'google',
    'flan-u-palm': 'google',
    'med-palm': 'google',
    't5gemma': 'google',
    'recurrentgemma': 'google',
    'medgemma': 'google',
    'embeddinggemma': 'google',
    'ul2': 'google',
    'text-bison': 'google',
    'text-unicorn': 'google',
    # Meta models
    'llama': 'meta-llama',
    'meta-llama': 'meta-llama',
    'opt': 'facebook',  # OPT ships under facebook/, not meta-llama/
    # Mistral models
    'mistral': 'mistralai',
    'mixtral': 'mistralai',
    'devstral': 'mistralai',
    'mathstral': 'mistralai',
    'ministral': 'mistralai',
    # Alibaba models
    'qwen': 'Qwen',
    'qwq': 'Qwen',
    # Hugging Face models
    'smollm': 'HuggingFaceTB',
    'smollm2': 'HuggingFaceTB',
    'zephyr': 'HuggingFaceH4',
    # Microsoft models
    'phi': 'microsoft',
    'tnlg': 'microsoft',
    # AI21 models
    'j1': 'ai21labs',
    'j2': 'ai21labs',
    'jamba': 'ai21labs',
    'jurassic': 'ai21labs',
    # Cohere models
    'command': 'CohereForAI',
    'c4ai': 'CohereForAI',
    'cohere': 'CohereForAI',
    'aya': 'CohereForAI',
    'granite': 'ibm',
    'merlinite': 'ibm',
    # Other providers
    'falcon': 'tiiuae',
    'bloom': 'bigscience',
    't0pp': 'bigscience',
    'pythia': 'EleutherAI',
    'gpt-j': 'EleutherAI',
    'gpt-neox': 'EleutherAI',
    'luminous': 'Aleph-Alpha',
    'mpt': 'mosaicml',
    'redpajama': 'togethercomputer',
    'vicuna': 'lmsys',
    'alpaca': 'tatsu-lab',
    'palmyra': 'Writer',
    'instructpalmyra': 'Writer',
    'gpt-sw3': 'AI-Sweden-Models',
    'gpt4all': 'nomic-ai',
    'marco-o1': 'AIDC-AI',
    'yalm': 'yandex',
    'glm': 'zai-org',
    'deepseek': 'deepseek-ai',
    'deepseekmath': 'deepseek-ai',
    'yi': '01-ai',
    'solar': 'upstage',
    'arctic': 'Snowflake',
    'snowflake-arctic': 'Snowflake',
    'step': 'stepfun-ai',
    'dbrx': 'databricks',
    'olmo': 'allenai',
    'olmoe': 'allenai',
    'olmocr': 'allenai',
    'nova': 'amazon',
    'grok': 'xai',
    'whisper': 'openai',
    'kimi': 'moonshotai',
}


_PATTERNS_LONGEST_FIRST = sorted(DEVELOPER_PATTERNS, key=len, reverse=True)

#: Finetune families whose author is not the lab of the base model they are
#: built on, matched as a whole token anywhere in the name. Checked before
#: ``DEVELOPER_PATTERNS``, longest marker first.
_FINETUNE_MARKERS = [
    (re.compile(rf'(?:^|[^a-z0-9]){marker}(?:$|[^a-z0-9])'), developer)
    for marker, developer in sorted(
        {
            'deepseek-r1-distill': 'deepseek-ai',
            'openhermes': 'teknium',
            'hermes': 'NousResearch',
            'nous-hermes': 'NousResearch',
            'tulu': 'allenai',
            'infinity-instruct': 'BAAI',
            'simpo': 'princeton-nlp',
            'swe-llama': 'princeton-nlp',
            'nemotron': 'nvidia',
            'dracarys': 'abacusai',
            'smaug': 'abacusai',
            'dolphin': 'cognitivecomputations',
            'swallow': 'tokyotech-llm',
            'allam': 'humain-ai',
        }.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )
]


def get_developer(model_name: str) -> str:
    """
    Extract developer/organization name from a model name.

    Uses a two-step approach:
    1. If model_name contains '/', use the prefix as the developer
    2. Otherwise, pattern match against known model families

    Args:
        model_name: The model name (e.g., "meta-llama/Llama-3-8B" or "gpt-4")

    Both steps answer with the **publishing namespace**, never the parent
    company, because that is what the datastore's developer folder is (see
    ``datastore_path_components``). So the two agree for one model however a
    source spells it: ``Qwen/Qwen3-32B`` and ``qwen3-32b`` both give ``Qwen``.
    ``test_developer.py`` pins that agreement pair by pair — a new pattern whose
    value is a company rather than a namespace fails there.

    A bare name resolved through the eval-card-registry is still better where an
    adapter can afford the lookup, because this table only knows the families
    listed in it.

    Returns:
        Developer name (lowercase), or "unknown" if not recognized

    Examples:
        >>> get_developer("meta-llama/Llama-3-8B")
        "meta-llama"
        >>> get_developer("gpt-4-turbo")
        "openai"
        >>> get_developer("claude-3-opus")
        "anthropic"
        >>> get_developer("some-random-model")
        "unknown"
    """
    if not model_name:
        return 'unknown'

    # If already has org prefix (e.g., "meta-llama/Llama-3-8B"), use it
    if '/' in model_name:
        return model_name.split('/')[0]

    lower_name = model_name.lower()
    # A community finetune is its author's model, not the base lab's.
    for marker, developer in _FINETUNE_MARKERS:
        if marker.search(lower_name):
            return developer

    # Longest family first, anchored at the start: 'gpt' must not claim
    # 'gpt-j', 'palm' must not claim 'palmyra', and 'llama' must not claim
    # 'deepseek-r1-distill-llama'.
    for pattern in _PATTERNS_LONGEST_FIRST:
        if _family_match(lower_name, pattern):
            return DEVELOPER_PATTERNS[pattern]

    return 'unknown'


def _family_match(lower_name: str, pattern: str) -> bool:
    """True when *lower_name* starts with the family *pattern* as a whole token."""
    if not lower_name.startswith(pattern):
        return False
    rest = lower_name[len(pattern) :]
    # The family must end at a token boundary or a version digit, so 'ada'
    # does not claim 'adamant' and 'llama' does not claim 'llamagen'.
    return not rest or not rest[0].isalpha()


def get_model_id(model_name: str, developer: Optional[str] = None) -> str:
    """
    Generate a standardized model ID in the format 'developer/model'.

    Args:
        model_name: The model name
        developer: Optional developer override; if not provided, will be extracted

    Returns:
        Model ID in 'developer/model' format

    Examples:
        >>> get_model_id("Llama-3-8B", "meta")
        "meta/Llama-3-8B"
        >>> get_model_id("openai/gpt-4")
        "openai/gpt-4"
    """
    if '/' in model_name:
        return model_name

    dev = developer or get_developer(model_name)
    return f'{dev}/{model_name}'


#: Values that say the developer is not known; never an org.
PLACEHOLDER_DEVELOPERS = frozenset(
    {'unknown', 'unattributed', 'none', 'null', 'n/a', 'na', '-'}
)


def canonical_developer(value: Optional[str]) -> Optional[str]:
    """Return the eval-card-registry org id for a namespace, org name or slug.

    ``Qwen`` -> ``alibaba``, ``meta-llama`` -> ``meta``, ``mistral`` ->
    ``mistralai``. Unlike :func:`get_developer`, this answers with the
    **company**, which is what ``model_info.developer`` carries; the id prefix
    stays the publishing namespace. ``None`` when the registry does not know
    the value, so a caller keeps the source's own spelling rather than a guess.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    if value.strip().lower() in PLACEHOLDER_DEVELOPERS:
        return None
    from every_eval_ever.helpers.eval_card_registry import Registry

    return Registry().org(value.strip()).canonical_id


def developer_for(value: Optional[str]) -> Optional[str]:
    """``canonical_developer(value)``, else *value* lowercased and slugged.

    For writing ``model_info.developer`` from a source's org label: a known
    org becomes its canonical id, an unknown one is kept as the source spelled
    it (slugged so it is one path-safe token). ``None`` for a blank value.
    """
    canonical = canonical_developer(value)
    if canonical:
        return canonical
    if not isinstance(value, str) or not value.strip():
        return None
    if value.strip().lower() in PLACEHOLDER_DEVELOPERS:
        return None
    slug = re.sub(r'[^a-z0-9.]+', '-', value.strip().lower()).strip('-')
    return slug or None

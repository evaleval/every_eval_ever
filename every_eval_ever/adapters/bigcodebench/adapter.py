"""Convert the BigCodeBench leaderboard to the Every Eval Ever schema.

Data source:
- Leaderboard page: https://bigcode-bench.github.io/
- The JSON that page reads: ``results.json`` (full set, 1140 tasks) and
  ``results-hard.json`` (hard set) on the same site
- Harness and benchmark: https://github.com/bigcode-project/bigcodebench
  (Apache-2.0)

Both files map a model display name to its (calibrated) pass@1 on the
Complete and Instruct splits (percent, greedy decoding unless the name says
otherwise, run by the BigCodeBench team) plus model metadata. Each model
becomes one ``EvaluationLog`` with up to four results, one per
(set, split) the leaderboard scored; a ``null`` cell is a split the
leaderboard did not run and gets no result. The page's "Average" view is the
mean of Complete and Instruct computed in the browser and is not emitted.

Some display names carry run settings in a trailing parenthetical
(``o1-2024-12-17 (temperature=1, reasoning=medium)``). Those settings go to
``generation_config``, and the name without them is what the registry is
asked about; ``evaluation_id`` keeps the full name, so the variants of one
model stay separate records.

Model identity: a Hugging Face link gives the model's repo id; otherwise the
display name must resolve in the eval-card-registry. Resolutions are pinned
in :data:`REGISTRY_PINS` (refresh with ``--refresh-registry-pins``). A row
with neither is reported as a failure rather than given an invented id.

Usage:
    uv run python -m every_eval_ever.adapters.bigcodebench.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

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
    SourceDataHf,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    fetch_json,
    require_finite_number,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod
from every_eval_ever.helpers.io import datastore_path_components

COLLECTION = 'bigcodebench'
OUTPUT_DIR = f'data/{COLLECTION}'
SOURCE_NAME = 'BigCodeBench Leaderboard'
SITE_URL = 'https://bigcode-bench.github.io'
FULL_URL = f'{SITE_URL}/results.json'
HARD_URL = f'{SITE_URL}/results-hard.json'
REPO_URL = 'https://github.com/bigcode-project/bigcodebench'
PAPER_URL = 'https://openreview.net/forum?id=YrycTjllL0'
#: What the page's "Evaluated using BigCodeBench" note links to.
EVALUATED_USING_URL = (
    'https://github.com/bigcode-project/bigcodebench-annotation/releases/'
    'tag/v0.1.0'
)

#: HF namespace of the BigCode project, which publishes BigCodeBench and the
#: models it evaluates under this namespace as their developer.
FIRST_PARTY_NAMESPACES = frozenset({'bigcode'})

#: Row metadata the leaderboard shows; the two files must agree on it.
METADATA_KEYS = (
    'link',
    'open-data',
    'prompted',
    'moe',
    'size',
    'act_param',
    'date',
    'prefill',
)

REGISTRY_RESOLVE_URL = f'{registry_mod.REGISTRY_BASE_URL}/api/v1/resolve/batch'
REGISTRY_TIMEOUT = 180

#: The non-model entities this adapter asks the registry about, spelled as
#: the source spells them. ``<set>-<split>`` asks for a split-level child of
#: the set's benchmark.
ENTITY_QUERIES: tuple[tuple[str, str], ...] = (
    ('benchmark', 'bigcodebench'),
    ('benchmark', 'bigcodebench-hard'),
    ('benchmark', 'bigcodebench-complete'),
    ('benchmark', 'bigcodebench-instruct'),
    ('benchmark', 'bigcodebench-hard-complete'),
    ('benchmark', 'bigcodebench-hard-instruct'),
    ('metric', 'pass@1'),
    ('harness', 'bigcodebench'),
)

#: Registry resolutions (``mode="exact"``, side-effect free) of this source's
#: model identities: a Hugging Face repo id, or a display name (run settings
#: stripped) for a row with no Hugging Face link. ``query -> (canonical_id,
#: strategy, confidence, review_status, open_weights, resolution_source)``. A
#: query absent here had no canonical when pinned. Regenerate with
#: ``--refresh-registry-pins``.
# fmt: off
REGISTRY_PINS_META = {
    'endpoint': REGISTRY_RESOLVE_URL,
    'mode': 'exact',
    'refreshed': '2026-12-04',
}
#: ``(entity_type, query) -> (canonical_id, strategy, confidence,
#: review_status, min_score, max_score)``; the bounds are the registry's own,
#: set for metrics only. An absent query had no canonical when pinned.
ENTITY_PINS: dict[tuple[str, str], tuple[str, str, float, str | None, float | None, float | None]] = {
    ('benchmark', 'bigcodebench'): ('bigcodebench', 'exact', 1.0, 'reviewed', None, None),
    ('benchmark', 'bigcodebench-hard'): ('bigcodebench-hard', 'exact', 1.0, 'reviewed', None, None),
    ('metric', 'pass@1'): ('pass-at-1', 'normalized', 0.95, 'reviewed', 0.0, 1.0),
}
REGISTRY_PINS: dict[str, tuple[str, str, float, str | None, bool | None, str | None]] = {
    '01-ai/Yi-1.5-34B': ('01-ai/Yi-1.5-34B', 'exact', 1.0, 'reviewed', True, 'hf'),
    '01-ai/Yi-1.5-34B-Chat': ('01-ai/Yi-1.5-34B-Chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    '01-ai/Yi-1.5-6B': ('01-ai/Yi-1.5-6B', 'exact', 1.0, 'reviewed', True, 'hf'),
    '01-ai/Yi-1.5-6B-Chat': ('01-ai/Yi-1.5-6B-Chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    '01-ai/Yi-1.5-9B': ('01-ai/Yi-1.5-9B', 'exact', 1.0, 'reviewed', True, 'hf'),
    '01-ai/Yi-1.5-9B-Chat': ('01-ai/Yi-1.5-9B-Chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    '01-ai/Yi-Coder-9B-Chat': ('01-ai/Yi-Coder-9B-Chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Claude-3-Opus-20240229': ('Anthropic/claude-3-opus-20240229', 'normalized', 0.95, 'draft', False, 'inferred'),
    'Claude-3-Sonnet-20240229': ('Anthropic/claude-3-sonnet-20240229', 'normalized', 0.95, 'draft', False, 'inferred'),
    'CohereForAI/c4ai-command-r-08-2024': ('CohereLabs/c4ai-command-r-08-2024', 'normalized', 0.95, 'reviewed', True, 'hf'),
    'CohereForAI/c4ai-command-r-plus': ('CohereLabs/c4ai-command-r-plus', 'exact', 1.0, 'reviewed', True, 'hf'),
    'CohereForAI/c4ai-command-r-plus-08-2024': ('CohereLabs/c4ai-command-r-plus-08-2024', 'exact', 1.0, 'reviewed', True, 'hf'),
    'DeepSeek-V2.5': ('deepseek-ai/DeepSeek-V2.5', 'normalized', 0.95, 'reviewed', True, 'hf'),
    'GPT-3.5-Turbo-0125': ('openai/gpt-3-5-turbo-0125', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'GPT-4-0613': ('openai/gpt-4-0613', 'normalized', 0.95, 'draft', False, 'inferred'),
    'GPT-4.1-Mini-2025-04-14': ('openai/gpt-4.1-mini-2025-04-14', 'normalized', 0.95, 'draft', False, 'inferred'),
    'GPT-4o-2024-05-13': ('openai/gpt-4o-2024-05-13', 'normalized', 0.95, 'reviewed', False, None),
    'GPT-4o-2024-08-06': ('openai/gpt-4o-2024-08-06', 'normalized', 0.95, 'reviewed', False, None),
    'GPT-4o-2024-11-20': ('openai/gpt-4o-2024-11-20', 'normalized', 0.95, 'reviewed', False, None),
    'GPT-4o-mini-2024-07-18': ('openai/gpt-4o-mini-2024-07-18', 'normalized', 0.95, 'draft', False, 'inferred'),
    'Gemini-1.5-Pro-002': ('google/gemini-1.5-pro-002', 'normalized', 0.95, 'draft', None, 'inferred'),
    'Gemini-2.0-Flash-001': ('google/gemini-2-0-flash-001', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Gemini-2.0-Flash-Exp': ('google/gemini-2.0-flash', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Gemini-2.0-Flash-Lite-Preview-02-05': ('google/gemini-2.0-flash-lite', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Gemini-2.0-Flash-Thinking-Exp-01-21': ('google/gemini-2-0-flash-thinking-exp-01-21', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Gemini-2.0-Flash-Thinking-Exp-1219': ('google/gemini-2-0-flash-thinking-exp-1219', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Gemini-2.0-Pro-Exp-02-05': ('google/gemini-2-0-pro-exp-02-05', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Gemini-2.5-Pro-Exp-03-25': ('google/gemini-2-5-pro-exp-03-25', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Gemini-Exp-1206': ('google/gemini-exp-1206', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Grok-3-Beta': ('xai/grok-3-beta', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Grok-3-Mini-Beta': ('xai/grok-3-mini-beta', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Mistral-Large-2402': ('mistralai/mistral-large-2402', 'normalized', 0.95, 'draft', False, 'models_dev'),
    'Mistral-Small-2402': ('mistralai/mistral-small-legacy', 'exact', 1.0, 'reviewed', True, None),
    'NTQAI/Nxcode-CQ-7B-orpo': ('NTQAI/Nxcode-CQ-7B-orpo', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Nexusflow/Athene-V2-Chat': ('Nexusflow/Athene-V2-Chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/QwQ-32B': ('Qwen/QwQ-32B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/QwQ-32B-Preview': ('Qwen/QwQ-32B-Preview', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen1.5-110B-Chat': ('Qwen/Qwen1.5-110B-Chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen1.5-32B-Chat': ('Qwen/Qwen1.5-32B-Chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen1.5-72B-Chat': ('Qwen/Qwen1.5-72B-Chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2-57B-A14B': ('Qwen/Qwen2-57B-A14B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2-72B-Chat': ('Qwen/Qwen2-72B-Instruct', 'normalized', 0.95, 'reviewed', True, 'hf'),
    'Qwen/Qwen2-7B-Instruct': ('Qwen/Qwen2-7B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2.5-0.5B-Instruct': ('Qwen/Qwen2.5-0.5B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2.5-1.5B-Instruct': ('Qwen/Qwen2.5-1.5B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2.5-14B-Instruct': ('Qwen/Qwen2.5-14B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2.5-32B-Instruct': ('Qwen/Qwen2.5-32B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2.5-72B-Instruct': ('Qwen/Qwen2.5-72B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2.5-7B-Instruct': ('Qwen/Qwen2.5-7B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2.5-Coder-14B-Instruct': ('Qwen/Qwen2.5-Coder-14B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2.5-Coder-32B-Instruct': ('Qwen/Qwen2.5-Coder-32B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2.5-Coder-7B-Instruct': ('Qwen/Qwen2.5-Coder-7B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen2.5-Max': ('qwen/qwen2.5-max', 'normalized', 0.95, 'draft', None, 'inferred'),
    'SenseLLM/ReflectionCoder-CL-34B': ('SenseLLM/ReflectionCoder-CL-34B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'SenseLLM/ReflectionCoder-DS-33B': ('SenseLLM/ReflectionCoder-DS-33B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'THUDM/codegeex4-all-9b': ('zai-org/codegeex4-all-9b', 'normalized', 0.95, None, None, 'hf_live'),
    'Yi-Large': ('01-ai/yi-large', 'normalized', 0.95, 'draft', False, 'inferred'),
    'abacusai/Dracarys-72B-Instruct': ('abacusai/Dracarys-72B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'abacusai/Dracarys-Llama-3.1-70B-Instruct': ('abacusai/Dracarys-Llama-3.1-70B-Instruct', 'exact', 1.0, 'reviewed', True, 'models_dev'),
    'bigcode/starcoder2-15b': ('bigcode/starcoder2-15b', 'exact', 1.0, 'reviewed', True, 'hf'),
    'bigcode/starcoder2-3b': ('bigcode/starcoder2-3b', 'exact', 1.0, 'reviewed', True, 'hf'),
    'bigcode/starcoder2-7b': ('bigcode/starcoder2-7b', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-Coder-V2-Instruct': ('deepseek-ai/DeepSeek-Coder-V2-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-Coder-V2-Lite-Base': ('deepseek-ai/DeepSeek-Coder-V2-Lite-Base', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct': ('deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-R1': ('deepseek-ai/DeepSeek-R1', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-R1-Distill-Llama-70B': ('deepseek-ai/DeepSeek-R1-Distill-Llama-70B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-R1-Distill-Llama-8B': ('deepseek-ai/DeepSeek-R1-Distill-Llama-8B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B': ('deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B': ('deepseek-ai/DeepSeek-R1-Distill-Qwen-14B', 'exact', 1.0, 'reviewed', False, 'hf'),
    'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B': ('deepseek-ai/DeepSeek-R1-Distill-Qwen-32B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B': ('deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', 'exact', 1.0, 'reviewed', False, 'hf'),
    'deepseek-ai/DeepSeek-V2-Chat': ('deepseek-ai/DeepSeek-V2-Chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-V3': ('deepseek-ai/DeepSeek-V3', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-V3-0324': ('deepseek-ai/DeepSeek-V3-0324', 'exact', 1.0, 'reviewed', True, 'models_dev'),
    'deepseek-ai/deepseek-coder-33b-instruct': ('deepseek-ai/deepseek-coder-33b-instruct', 'exact', 1.0, 'reviewed', True, None),
    'deepseek-ai/deepseek-coder-6.7b-instruct': ('deepseek-ai/deepseek-coder-6.7b-instruct', 'exact', 1.0, 'reviewed', True, None),
    'google/codegemma-2b': ('google/codegemma-2b', 'exact', 1.0, 'reviewed', True, None),
    'google/codegemma-7b': ('google/codegemma-7b', 'exact', 1.0, 'reviewed', True, None),
    'google/codegemma-7b-it': ('google/codegemma-7b-it', 'exact', 1.0, 'reviewed', True, None),
    'google/gemma-2-27b-it': ('google/gemma-2-27b-it', 'exact', 1.0, 'reviewed', True, 'hf'),
    'google/gemma-2-9b-it': ('google/gemma-2-9b-it', 'exact', 1.0, 'reviewed', True, 'hf'),
    'google/gemma-3-27b-it': ('google/gemma-3-27b-it', 'exact', 1.0, 'reviewed', True, 'hf'),
    'ibm-granite/granite-20b-code-base': ('ibm-granite/granite-20b-code-base-8k', 'normalized', 0.95, None, None, 'hf_live'),
    'ibm-granite/granite-20b-code-instruct': ('ibm-granite/granite-20b-code-instruct-8k', 'normalized', 0.95, None, None, 'hf_live'),
    'ibm-granite/granite-3.0-2b-instruct': ('ibm-granite/granite-3.0-2b-instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'ibm-granite/granite-3.0-8b-instruct': ('ibm-granite/granite-3.0-8b-instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'ibm-granite/granite-34b-code-base': ('ibm-granite/granite-34b-code-base-8k', 'normalized', 0.95, None, None, 'hf_live'),
    'ibm-granite/granite-34b-code-instruct': ('ibm-granite/granite-34b-code-instruct-8k', 'normalized', 0.95, None, None, 'hf_live'),
    'ibm-granite/granite-3b-code-base': ('ibm-granite/granite-3b-code-base-2k', 'normalized', 0.95, None, None, 'hf_live'),
    'ibm-granite/granite-3b-code-instruct': ('ibm-granite/granite-3b-code-instruct-2k', 'normalized', 0.95, None, None, 'hf_live'),
    'ibm-granite/granite-8b-code-base': ('ibm-granite/granite-8b-code-base-4k', 'normalized', 0.95, None, None, 'hf_live'),
    'ibm-granite/granite-8b-code-instruct': ('ibm-granite/granite-8b-code-instruct-4k', 'normalized', 0.95, None, None, 'hf_live'),
    'internlm/internlm2_5-7b-chat': ('internlm/internlm2_5-7b-chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    'ise-uiuc/Magicoder-S-DS-6.7B': ('ise-uiuc/Magicoder-S-DS-6.7B', 'exact', 1.0, 'reviewed', True, None),
    'meta-llama/Llama-3.2-1B-Instruct': ('meta-llama/Llama-3.2-1B-Instruct', 'exact', 1.0, 'reviewed', True, 'models_dev'),
    'meta-llama/Llama-3.2-3B-Instruct': ('meta-llama/Llama-3.2-3B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Llama-3.3-70B-Instruct': ('meta-llama/Llama-3.3-70B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Llama-4-Maverick-17B-128E-Instruct': ('meta-llama/Llama-4-Maverick-17B-128E-Instruct', 'exact', 1.0, 'reviewed', True, None),
    'meta-llama/Llama-4-Scout-17B-16E-Instruct': ('meta-llama/Llama-4-Scout-17B-16E-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Meta-Llama-3-70B': ('meta-llama/Meta-Llama-3-70B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Meta-Llama-3-70B-Instruct': ('meta-llama/Meta-Llama-3-70B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Meta-Llama-3-8B': ('meta-llama/Meta-Llama-3-8B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Meta-Llama-3-8B-Instruct': ('meta-llama/Meta-Llama-3-8B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Meta-Llama-3.1-405B-Instruct': ('meta-llama/Llama-3.1-405B-Instruct', 'exact', 1.0, 'reviewed', True, 'models_dev'),
    'meta-llama/Meta-Llama-3.1-70B-Instruct': ('meta-llama/Llama-3.1-70B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Meta-Llama-3.1-8B-Instruct': ('meta-llama/Llama-3.1-8B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'microsoft/Phi-3-medium-128k-instruct': ('microsoft/Phi-3-medium-128k-instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'microsoft/Phi-3-mini-128k-instruct': ('microsoft/Phi-3-mini-128k-instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'microsoft/Phi-3-small-128k-instruct': ('microsoft/Phi-3-small-128k-instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'microsoft/Phi-3.5-mini-instruct': ('microsoft/Phi-3.5-mini-instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'microsoft/phi-4': ('microsoft/phi-4', 'exact', 1.0, 'reviewed', True, 'hf'),
    'migtissera/Llama-3-70B-Synthia-v3.5': ('migtissera/Llama-3-70B-Synthia-v3.5', 'exact', 1.0, 'reviewed', True, 'hf'),
    'migtissera/Tess-v2.5.2-Qwen2-72B': ('migtissera/Tess-v2.5.2-Qwen2-72B', 'exact', 1.0, 'reviewed', None, 'hf'),
    'mistralai/Codestral-22B-v0.1': ('mistralai/Codestral-22B-v0.1', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Mistral-7B-Instruct-v0.3': ('mistralai/Mistral-7B-Instruct-v0.3', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Mistral-7B-v0.3': ('mistralai/Mistral-7B-v0.3', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Mistral-Large-Instruct-2407': ('mistralai/Mistral-Large-Instruct-2407', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Mistral-Small-24B-Instruct-2501': ('mistralai/Mistral-Small-24B-Instruct-2501', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Mistral-Small-Instruct-2409': ('mistralai/Mistral-Small-Instruct-2409', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Mixtral-8x22B-Instruct-v0.1': ('mistralai/Mixtral-8x22B-Instruct-v0.1', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Mixtral-8x22B-v0.1': ('mistralai/Mixtral-8x22B-v0.1', 'exact', 1.0, 'reviewed', None, 'hf'),
    'mistralai/mamba-codestral-7B-v0.1': ('mistralai/Mamba-Codestral-7B-v0.1', 'exact', 1.0, None, None, 'hub_stats_index'),
    'nvidia/Llama-3.1-Nemotron-70B-Instruct-HF': ('nvidia/Llama-3.1-Nemotron-70B-Instruct-HF', 'exact', 1.0, 'reviewed', True, 'hf'),
    'openchat/openchat-3.6-8b-20240522': ('openchat/openchat-3.6-8b-20240522', 'exact', 1.0, 'reviewed', True, 'hf'),
}
# fmt: on


#: Leaderboard set -> (registry query, dataset_name, hf_repo,
#: samples_number, description). ``samples_number`` is left unset for the
#: hard set, which the page describes only as "~150" tasks.
SETS: dict[str, tuple[str, str, str, int | None, str]] = {
    'full': (
        'bigcodebench',
        'BigCodeBench',
        'bigcode/bigcodebench',
        1140,
        'the full set of 1140 BigCodeBench tasks',
    ),
    'hard': (
        'bigcodebench-hard',
        'BigCodeBench-Hard',
        'bigcode/bigcodebench-hard',
        None,
        'BigCodeBench-Hard, a user-facing and challenging subset of '
        'BigCodeBench',
    ),
}

#: The page's description of each split.
SPLITS = {
    'complete': (
        'Code Completion based on the structured long-context docstring'
    ),
    'instruct': (
        'Code Generation based on brief natural-language instructions'
    ),
}

_HF_LINK = re.compile(
    r'^(?:https?://(?:www\.)?huggingface\.co/)?'
    r'(?P<ns>[A-Za-z0-9][\w.-]*)/(?P<name>[A-Za-z0-9][\w.-]*)/?$'
)
_SETTINGS = re.compile(r'^(?P<base>.*\S)\s*\((?P<settings>[^()]+)\)\s*$')
_EFFORT = re.compile(
    r'^(?:none|minimal|low|medium|high|xhigh|max)$', re.IGNORECASE
)
_TOKEN_BUDGET = re.compile(r'^\d+(?:\.\d+)?k tokens$', re.IGNORECASE)


# -- source --------------------------------------------------------------------


def fetch_payload(url: str) -> dict[str, Any]:
    """Fetch one results file (raw-captured by ``fetch_json``)."""
    payload = fetch_json(url, headers={'Accept': 'application/json'})
    if not isinstance(payload, dict):
        raise ValueError(
            f'{url} returned {type(payload).__name__}, expected an object'
        )
    return payload


def load_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'{path} must contain a JSON object')
    return payload


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(',', ':'), ensure_ascii=False
        ).encode('utf-8')
    ).hexdigest()


def source_version(full: dict[str, Any], hard: dict[str, Any]) -> str:
    """A token that changes exactly when either published file changes."""
    digest = _digest({'full': full, 'hard': hard})
    return f'sha256:{digest[:16]}:{len(full)}:{len(hard)}'


def hf_repo_id(link: Any) -> str | None:
    """The Hugging Face repo id a model link names, if it names one.

    A full ``https://huggingface.co/<ns>/<name>`` URL, or a bare
    ``<ns>/<name>``; any other host is not a repo id.
    """
    if not isinstance(link, str):
        return None
    link = link.strip()
    if (
        link.startswith(('http://', 'https://'))
        and 'huggingface.co/' not in link
    ):
        return None
    match = _HF_LINK.match(link)
    return f'{match["ns"]}/{match["name"]}' if match else None


def parse_name_settings(name: str) -> tuple[str, dict[str, Any], str | None]:
    """Split a trailing run-settings parenthetical off a display name.

    Returns ``(base_name, settings, raw_settings)``. A parenthetical is only
    treated as settings when every comma-separated item is one this function
    recognizes; anything else (a date, a version) stays part of the name.
    Recognized items: ``temperature=<float>``, ``reasoning=<effort>`` (one of
    ``none|minimal|low|medium|high|xhigh|max``; ``none`` turns reasoning
    off), ``reasoning=<int>`` (a reasoning token budget), ``w/ Reasoning``,
    ``Reproduced``, ``length=<int>`` and ``<n>k tokens``; the last two have
    no typed field and are kept only in the raw string.
    """
    match = _SETTINGS.match(name)
    if not match:
        return name, {}, None
    raw = match['settings'].strip()
    settings: dict[str, Any] = {}
    for item in (part.strip() for part in raw.split(',')):
        key, sep, value = item.partition('=')
        key, value = key.strip().lower(), value.strip()
        if sep and key == 'temperature':
            try:
                settings['temperature'] = float(value)
            except ValueError:
                return name, {}, None
        elif sep and key == 'reasoning' and _EFFORT.match(value):
            settings['reasoning'] = value.lower() != 'none'
            settings['reasoning_effort'] = value.lower()
        elif sep and key == 'reasoning' and value.isdigit():
            settings['reasoning'] = True
            settings['max_reasoning_tokens'] = int(value)
        elif sep and key == 'length' and value.isdigit():
            continue
        elif not sep and item.lower() == 'w/ reasoning':
            settings['reasoning'] = True
        elif not sep and item.lower() == 'reproduced':
            settings['reproduced'] = True
        elif not sep and _TOKEN_BUDGET.match(item):
            continue
        else:
            return name, {}, None
    return match['base'], settings, raw


# -- registry ------------------------------------------------------------------


def refresh_registry_pins(
    queries: list[str], base_url: str = registry_mod.REGISTRY_BASE_URL
) -> dict[str, tuple]:
    """Resolve model queries in ``exact`` mode and return pins to vendor.

    A resolution is kept when it names a ``<ns>/<name>`` canonical with a
    registry model record (``open_weights`` is read from it), or a Hugging
    Face repo the queried id was renamed to.
    """
    base_url = base_url.rstrip('/')
    response = requests.post(
        f'{base_url}/api/v1/resolve/batch',
        json=[
            {'raw_value': query, 'entity_type': 'model', 'mode': 'exact'}
            for query in queries
        ],
        timeout=REGISTRY_TIMEOUT,
    )
    response.raise_for_status()
    pins: dict[str, tuple] = {}
    for resolution in response.json():
        query = resolution['raw_value']
        canonical_id = resolution.get('canonical_id')
        if (
            not canonical_id
            or resolution.get('created_new')
            or '/' not in canonical_id
        ):
            continue
        record = requests.get(
            f'{base_url}/api/v1/models/{quote(canonical_id, safe="")}',
            timeout=REGISTRY_TIMEOUT,
        )
        if record.status_code == 404:
            # The resolver echoes a well-formed HF repo id it has no entity
            # for: no canonical. A different id is a repo rename it followed.
            if canonical_id == query:
                continue
            open_weights = None
        else:
            record.raise_for_status()
            open_weights = record.json().get('open_weights')
        pins[query] = (
            canonical_id,
            resolution.get('strategy'),
            resolution.get('confidence'),
            resolution.get('review_status'),
            open_weights,
            resolution.get('resolution_source'),
        )
    return dict(sorted(pins.items()))


def refresh_entity_pins(
    queries: tuple[tuple[str, str], ...] = ENTITY_QUERIES,
    base_url: str = registry_mod.REGISTRY_BASE_URL,
) -> dict[tuple[str, str], tuple]:
    """Resolve benchmark/metric/harness queries in ``exact`` mode.

    A metric's bounds are read from its registry record.
    """
    base_url = base_url.rstrip('/')
    response = requests.post(
        f'{base_url}/api/v1/resolve/batch',
        json=[
            {'raw_value': query, 'entity_type': entity_type, 'mode': 'exact'}
            for entity_type, query in queries
        ],
        timeout=REGISTRY_TIMEOUT,
    )
    response.raise_for_status()
    pins: dict[tuple[str, str], tuple] = {}
    for (entity_type, query), resolution in zip(queries, response.json()):
        canonical_id = resolution.get('canonical_id')
        if not canonical_id or resolution.get('created_new'):
            continue
        low = high = None
        if entity_type == 'metric':
            record = requests.get(
                f'{base_url}/api/v1/metrics/{quote(canonical_id, safe="")}',
                timeout=REGISTRY_TIMEOUT,
            )
            record.raise_for_status()
            low = record.json().get('min_score')
            high = record.json().get('max_score')
        pins[(entity_type, query)] = (
            canonical_id,
            resolution.get('strategy'),
            resolution.get('confidence'),
            resolution.get('review_status'),
            low,
            high,
        )
    return pins


def format_pins(
    pins: dict[str, tuple], entity_pins: dict[tuple[str, str], tuple]
) -> str:
    """Python source for the pinned registry block, ready to paste."""
    lines = [
        'REGISTRY_PINS_META = {',
        "    'endpoint': REGISTRY_RESOLVE_URL,",
        "    'mode': 'exact',",
        f"    'refreshed': {time.strftime('%Y-%m-%d', time.gmtime())!r},",
        '}',
        '#: ``(entity_type, query) -> (canonical_id, strategy, confidence,',
        "#: review_status, min_score, max_score)``; the bounds are the registry's own,",
        '#: set for metrics only. An absent query had no canonical when pinned.',
        'ENTITY_PINS: dict[tuple[str, str], tuple[str, str, float, str | None, '
        'float | None, float | None]] = {',
    ]
    lines += [f'    {key!r}: {pin!r},' for key, pin in entity_pins.items()]
    lines += [
        '}',
        'REGISTRY_PINS: dict[str, tuple[str, str, float, str | None, '
        'bool | None, str | None]] = {',
    ]
    lines += [f'    {query!r}: {pin!r},' for query, pin in pins.items()]
    lines.append('}')
    return '\n'.join(lines)


def entity_resolution(
    entity_type: str, query: str, entity_pins: dict | None
) -> tuple[str | None, dict[str, Any]]:
    """Return ``(canonical_id or None, provenance details)`` for one entity.

    ``entity_pins`` is ``None`` under ``--no-registry-resolve``.
    """
    pin = (entity_pins or {}).get((entity_type, query))
    if not pin:
        strategy = (
            'registry_disabled' if entity_pins is None else 'no_canonical'
        )
        return None, {
            f'{entity_type}_registry_query': query,
            f'{entity_type}_registry_strategy': strategy,
        }
    canonical_id, strategy, confidence, review_status, low, high = pin
    return canonical_id, {
        f'{entity_type}_registry_query': query,
        f'{entity_type}_registry_id': canonical_id,
        f'{entity_type}_registry_strategy': strategy,
        f'{entity_type}_registry_confidence': confidence,
        f'{entity_type}_registry_review_status': review_status,
        f'{entity_type}_registry_min_score': low,
        f'{entity_type}_registry_max_score': high,
    }


def registry_query(name: str, link: Any) -> str:
    """The value the registry is asked about for one row."""
    return hf_repo_id(link) or parse_name_settings(name)[0]


def namespace_casing(model_ids: list[str]) -> dict[str, str]:
    """One spelling per model-id namespace, keyed by its lowercase form.

    The registry spells some namespaces two ways (``Qwen/...`` beside
    ``qwen/...``), which would file one publisher under two datastore
    directories. The spelling most ids in the run use wins; a tie goes to the
    lowercase one.
    """
    counts: dict[str, dict[str, int]] = {}
    for model_id in model_ids:
        namespace = model_id.split('/', 1)[0]
        spellings = counts.setdefault(namespace.lower(), {})
        spellings[namespace] = spellings.get(namespace, 0) + 1
    return {
        key: min(spellings, key=lambda s: (-spellings[s], s != s.lower(), s))
        for key, spellings in counts.items()
    }


def _pin_details(pin: tuple) -> dict[str, Any]:
    canonical_id, strategy, confidence, review_status, _, source = pin
    return {
        'model_registry_id': canonical_id,
        'model_registry_strategy': strategy,
        'model_registry_confidence': confidence,
        'model_registry_review_status': review_status,
        'model_registry_resolution_source': source,
    }


def resolve_identity(
    name: str, link: Any, pins: dict[str, tuple] | None
) -> tuple[str, dict[str, Any], str]:
    """Return ``(model_id, details, model_availability)`` for one row.

    Raises when the source names no identity. ``pins`` is ``None`` under
    ``--no-registry-resolve``.
    """
    repo = hf_repo_id(link)
    if repo is not None:
        pin = (pins or {}).get(repo)
        details: dict[str, Any] = {
            'model_id_source': 'hf_link',
            'hf_repo': repo,
        }
        if pin:
            details.update(_pin_details(pin))
        else:
            details['model_registry_strategy'] = (
                'registry_disabled' if pins is None else 'no_canonical'
            )
        details['model_id_verified'] = bool(pin)
        # The link is a public Hugging Face weights repo.
        return (pin[0] if pin else repo), details, 'open_weights'
    query = parse_name_settings(name)[0]
    if pins is None:
        raise ValueError(
            f'{name!r}: no Hugging Face link and registry resolution is '
            'disabled, so the row names no model identity'
        )
    pin = pins.get(query)
    if not pin:
        raise ValueError(
            f'{name!r}: no Hugging Face link (link: {link!r}) and the '
            f'eval-card-registry has no canonical model for {query!r}; add '
            'an alias in eval-card-registry, then --refresh-registry-pins'
        )
    open_weights = pin[4]
    availability = (
        'open_weights'
        if open_weights is True
        else 'closed_weights'
        if open_weights is False
        else 'unknown'
    )
    details = {
        'model_id_source': 'registry_name',
        'model_registry_query': query,
        'model_id_verified': True,
        **_pin_details(pin),
    }
    return pin[0], details, availability


# -- conversion ----------------------------------------------------------------


def _details(values: dict[str, Any]) -> dict[str, str]:
    """Stringify a detail map; EEE string-maps reject non-strings."""
    return {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in values.items()
        if value is not None
    }


def _percent(value: Any, field_name: str) -> float:
    score = require_finite_number(value, field_name)
    if not 0.0 <= score <= 100.0:
        raise ValueError(f'{field_name} must lie in [0, 100], got {value!r}')
    return score


def _metric_config(description: str, entity_pins: dict | None) -> MetricConfig:
    """Calibrated pass@1 on the leaderboard's own percent scale.

    The metric id is the registry's canonical for ``pass@1``. The registry
    declares that metric on ``[0, 1]`` (recorded beside it); these scores are
    published as percentages and kept so, with bounds that say so. Without a
    canonical the id is namespaced to this source.
    """
    metric_id, provenance = entity_resolution('metric', 'pass@1', entity_pins)
    return MetricConfig(
        evaluation_description=description,
        metric_id=metric_id or f'{COLLECTION}.pass_at_1',
        metric_name='pass@1',
        metric_kind='pass_rate',
        metric_unit='percent',
        metric_parameters={'k': 1, 'calibrated': True},
        lower_is_better=False,
        score_type=ScoreType.continuous,
        min_score=0.0,
        max_score=100.0,
        additional_details=_details(provenance),
    )


def _generation_config(
    row: dict[str, Any], settings: dict[str, Any], raw_settings: str | None
) -> GenerationConfig:
    # Schema 0.3.0 types only temperature and reasoning (a bool); an effort
    # level and a reasoning token budget go to additional_details.
    typed = {
        key: settings[key]
        for key in ('temperature', 'reasoning')
        if key in settings
    }
    prompted = row['prompted']
    return GenerationConfig(
        generation_args=GenerationArgs(**typed) if typed else None,
        additional_details=_details(
            {
                # The page's notes state greedy decoding; a row whose name
                # states a temperature says otherwise, so no claim is made.
                'decoding': None if 'temperature' in settings else 'greedy',
                'prompted': prompted,
                # The page's legend for the two flags.
                'prompting_mode': ('chat' if prompted else 'direct_completion'),
                'response_prefill': row.get('prefill'),
                'reasoning_effort': settings.get('reasoning_effort'),
                'max_reasoning_tokens': settings.get('max_reasoning_tokens'),
                'model_name_settings': raw_settings,
            }
        ),
    )


def _results(
    full: dict[str, Any] | None,
    hard: dict[str, Any] | None,
    evaluation_id: str,
    generation_config: GenerationConfig,
    entity_pins: dict | None = None,
) -> list[EvaluationResult]:
    results = []
    for set_key, row in (('full', full), ('hard', hard)):
        if row is None:
            continue
        scores = row.get('pass@1')
        if not isinstance(scores, dict):
            raise ValueError(f'{set_key} row has no pass@1 object')
        unknown = sorted(set(scores) - set(SPLITS))
        if unknown:
            raise ValueError(f'unknown {set_key} pass@1 split keys: {unknown}')
        query, dataset, repo, n, set_description = SETS[set_key]
        parent_id, parent = entity_resolution('benchmark', query, entity_pins)
        for split, split_description in SPLITS.items():
            value = scores.get(split)
            # A split the leaderboard did not run: no result, never a 0.
            if value is None:
                continue
            child_id, child = entity_resolution(
                'benchmark', f'{query}-{split}', entity_pins
            )
            # The registry's split-level benchmark where it has one, else the
            # split under the set's (canonical, else raw) benchmark id.
            name = child_id or f'{parent_id or query}.{split}'
            provenance = {
                **parent,
                **{f'split_{key}': item for key, item in child.items()},
            }
            results.append(
                EvaluationResult(
                    evaluation_result_id=f'{evaluation_id}#{name}',
                    evaluation_name=name,
                    source_data=SourceDataHf(
                        dataset_name=dataset,
                        source_type='hf_dataset',
                        hf_repo=repo,
                        samples_number=n,
                        additional_details=_details(
                            {
                                **provenance,
                                'set': set_key,
                                'split': split,
                                'results_url': (
                                    FULL_URL if set_key == 'full' else HARD_URL
                                ),
                                # The Hub repo's splits are dataset versions
                                # (v0.1.0_hf to v0.1.4); the page states none
                                # beyond this link.
                                'evaluated_using_url': EVALUATED_USING_URL,
                            }
                        ),
                    ),
                    metric_config=_metric_config(
                        f'Calibrated pass@1 on '
                        f'{set_description}, {split.capitalize()} split: '
                        f'{split_description}',
                        entity_pins,
                    ),
                    score_details=ScoreDetails(
                        score=_percent(value, f'{set_key} pass@1.{split}'),
                        details={'source_scale': 'percent'},
                    ),
                    generation_config=generation_config,
                )
            )
    return results


def _metadata(
    name: str, full: dict[str, Any] | None, hard: dict[str, Any] | None
) -> dict[str, Any]:
    """The row's model metadata, which both files must state identically."""
    rows = [row for row in (full, hard) if row is not None]
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('row is not an object')
    metadata = {key: rows[0].get(key) for key in METADATA_KEYS}
    if len(rows) == 2:
        other = {key: rows[1].get(key) for key in METADATA_KEYS}
        differing = sorted(k for k in METADATA_KEYS if metadata[k] != other[k])
        if differing:
            raise ValueError(
                f'{name!r}: results.json and results-hard.json disagree on '
                f'{differing}'
            )
    if not isinstance(metadata['prompted'], bool):
        raise ValueError(
            f'prompted must be a boolean, got {metadata["prompted"]!r}'
        )
    return metadata


def convert_model(
    name: str,
    full: dict[str, Any] | None,
    hard: dict[str, Any] | None,
    retrieved_timestamp: str,
    registry: registry_mod.Registry,
    pins: dict[str, tuple] | None,
    entity_pins: dict | None = None,
) -> EvaluationLog:
    """One model's rows from the two files -> one log."""
    metadata = _metadata(name, full, hard)
    model_id, identity_details, availability = resolve_identity(
        name, metadata['link'], pins
    )
    _, settings, raw_settings = parse_name_settings(name)
    namespace = model_id.split('/', 1)[0]
    org = registry.org(namespace)
    # Keyed on the raw display name plus this model's rows, never on `now` or
    # the resolved id: unchanged rows convert to the same id.
    evaluation_id = (
        f'{COLLECTION}/{name}/{_digest({"full": full, "hard": hard})[:12]}'
    )
    generation_config = _generation_config(metadata, settings, raw_settings)
    return EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        retrieved_timestamp=retrieved_timestamp,
        source_metadata=SourceMetadata(
            source_name=SOURCE_NAME,
            source_type='documentation',
            source_organization_name='BigCode',
            source_organization_url=SITE_URL,
            evaluator_relationship=(
                EvaluatorRelationship.first_party
                if namespace in FIRST_PARTY_NAMESPACES
                else EvaluatorRelationship.third_party
            ),
            additional_details=_details(
                {
                    'leaderboard_url': SITE_URL,
                    'repository_url': REPO_URL,
                    'paper_url': PAPER_URL,
                    'license': 'Apache-2.0',
                    'reproduced_by_leaderboard': settings.get('reproduced'),
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='bigcodebench',
            version='unknown',
            additional_details=_details(
                {
                    'repository_url': REPO_URL,
                    **entity_resolution('harness', 'bigcodebench', entity_pins)[
                        1
                    ],
                }
            ),
        ),
        model_info=ModelInfo(
            name=name,
            id=model_id,
            developer=org.canonical_id or namespace,
            additional_details=_details(
                {
                    # Open weights are run by the leaderboard or through a
                    # provider; the source does not say which.
                    'deployment_type': (
                        'externally_managed'
                        if availability == 'closed_weights'
                        else 'unknown'
                    ),
                    'model_availability': availability,
                    'model_url': metadata['link'],
                    # The page: "the number of model parameters during
                    # inference"; act_param is the activated share (billions).
                    'params_billions': metadata['size'],
                    'active_params_billions': metadata['act_param'],
                    'moe': metadata['moe'],
                    'open_data': metadata['open-data'],
                    # The date the page's Time View plots the model at.
                    'leaderboard_date': metadata['date'],
                    **identity_details,
                    **org.provenance('developer'),
                }
            ),
        ),
        evaluation_results=_results(
            full, hard, evaluation_id, generation_config, entity_pins
        ),
    )


def convert_payloads(
    full: dict[str, Any],
    hard: dict[str, Any],
    output_dir: Path,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
    pins: dict[str, tuple] | None = REGISTRY_PINS,
    entity_pins: dict | None = ENTITY_PINS,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every model in either file; account for the rest.

    One source record is one model name (its row in each file it appears
    in). ``pins=None`` / ``entity_pins=None`` disable registry resolution of
    models / of benchmarks, the metric and the harness.
    """
    timestamp = retrieved_timestamp or str(time.time())
    registry = registry if registry is not None else registry_mod.Registry()
    names = list(dict.fromkeys([*full, *hard]))
    converted: list[tuple[str, EvaluationLog]] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []

    def record_of(name: str) -> dict[str, Any]:
        return {'full': full.get(name), 'hard': hard.get(name)}

    for name in names:
        source_ref = f'model {name!r}'
        try:
            log = convert_model(
                name,
                full.get(name),
                hard.get(name),
                timestamp,
                registry,
                pins,
                entity_pins,
            )
        except Exception as error:
            failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason=str(error),
                    source_record=record_of(name),
                )
            )
            continue
        if not log.evaluation_results:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=source_ref,
                    reason='the leaderboard publishes no pass@1 for this model',
                    source_record=record_of(name),
                )
            )
            continue
        converted.append((name, log))

    casing = namespace_casing([log.model_info.id for _, log in converted])
    outputs: list[EvaluationLogOutput] = []
    for name, log in converted:
        namespace, _, rest = log.model_info.id.partition('/')
        log.model_info.id = f'{casing[namespace.lower()]}/{rest}'
        try:
            _, developer, model = datastore_path_components(
                COLLECTION, log.model_info.id, log.model_info.developer
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=EvaluationLog.model_validate(log.model_dump()),
                    base_dir=output_dir,
                    developer=developer,
                    model_name=model,
                )
            )
        except Exception as error:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'model {name!r}',
                    reason=str(error),
                    source_record=record_of(name),
                )
            )
    if not names:
        failures.append(
            SourceRecordFailure(
                source_ref=SITE_URL, reason='both results files are empty'
            )
        )
    return SourceConversionResult(
        source_name=SOURCE_NAME,
        total_records=len(names),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


# -- CLI -----------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the BigCodeBench leaderboard.'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(OUTPUT_DIR),
        help=f'Collection directory (default: {OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved results.json (needs --input-hard-json).',
    )
    parser.add_argument(
        '--input-hard-json',
        type=Path,
        help='Replay a saved results-hard.json (needs --input-json).',
    )
    parser.add_argument(
        '--save-raw-dir',
        type=Path,
        help='Save both fetched files here (outside --output-dir).',
    )
    parser.add_argument('--full-url', default=FULL_URL)
    parser.add_argument('--hard-url', default=HARD_URL)
    parser.add_argument(
        '--failure-report',
        type=Path,
        help='Where to write rejected rows (default: beside --output-dir).',
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help=(
            'Use no eval-card-registry data: Hugging Face rows keep their '
            'link ids and rows without one fail.'
        ),
    )
    parser.add_argument(
        '--refresh-registry-pins',
        action='store_true',
        help=(
            'Resolve every model identity in the source against the hosted '
            'registry (exact mode), print a new REGISTRY_PINS block, and '
            'convert nothing.'
        ),
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a content hash of both results files and exit.',
    )
    args = parser.parse_args(argv)
    if (args.input_json is None) != (args.input_hard_json is None):
        parser.error('--input-json and --input-hard-json go together')
    return args


def _is_subpath(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.save_raw_dir and _is_subpath(args.save_raw_dir, args.output_dir):
        raise SystemExit('--save-raw-dir must point outside --output-dir')
    if args.input_json is not None:
        full = load_payload(args.input_json)
        hard = load_payload(args.input_hard_json)
    else:
        full = fetch_payload(args.full_url)
        hard = fetch_payload(args.hard_url)
    if args.emit_source_version:
        print(source_version(full, hard))
        return 0
    if args.save_raw_dir is not None:
        args.save_raw_dir.mkdir(parents=True, exist_ok=True)
        for filename, payload in (
            ('results.json', full),
            ('results-hard.json', hard),
        ):
            (args.save_raw_dir / filename).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding='utf-8',
            )
    if args.refresh_registry_pins:
        queries = sorted(
            {
                registry_query(name, row.get('link'))
                for payload in (full, hard)
                for name, row in payload.items()
                if isinstance(row, dict)
            }
        )
        print(
            format_pins(refresh_registry_pins(queries), refresh_entity_pins())
        )
        return 0

    registry = registry_mod.Registry(enabled=not args.no_registry_resolve)
    result = convert_payloads(
        full,
        hard,
        args.output_dir,
        registry=registry,
        pins=None if args.no_registry_resolve else REGISTRY_PINS,
        entity_pins=None if args.no_registry_resolve else ENTITY_PINS,
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.total_records} source models -> {len(paths)} records in '
        f'{args.output_dir}/, {len(result.failures)} failures, '
        f'{len(result.exclusions)} exclusions'
    )
    if result.failures or result.exclusions:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Failure report: {report}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

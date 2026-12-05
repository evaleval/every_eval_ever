"""Convert the EvalPlus leaderboard to the Every Eval Ever schema.

Data source:
- Leaderboard page: https://evalplus.github.io/leaderboard.html
- The JSON that page reads: https://evalplus.github.io/results.json
- Harness and benchmarks: https://github.com/evalplus/evalplus (Apache-2.0)

``results.json`` maps a model display name to its pass@1 on HumanEval,
HumanEval+, MBPP and MBPP+ (percent, greedy decoding, run by the EvalPlus
team) plus a link, a size, an ``open-data`` label and a ``prompted`` flag.
Each model becomes one ``EvaluationLog`` with one result per benchmark the
leaderboard scored; a ``null`` cell is a benchmark the leaderboard did not
run and gets no result. The page's "Average" view is computed in the browser
from two of these columns and is not emitted.

Model identity: a Hugging Face link gives the model's repo id; otherwise the
display name must resolve in the eval-card-registry. Resolutions are pinned
in :data:`REGISTRY_PINS` (refresh with ``--refresh-registry-pins``). A row
with neither is reported as a failure rather than given an invented id.

Usage:
    uv run python -m every_eval_ever.adapters.evalplus.adapter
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

COLLECTION = 'evalplus'
OUTPUT_DIR = f'data/{COLLECTION}'
SOURCE_NAME = 'EvalPlus Leaderboard'
SITE_URL = 'https://evalplus.github.io'
LEADERBOARD_URL = f'{SITE_URL}/leaderboard.html'
RESULTS_URL = f'{SITE_URL}/results.json'
REPO_URL = 'https://github.com/evalplus/evalplus'
PAPER_URL = 'https://openreview.net/forum?id=1qvx610Cu7'

#: Dataset versions the leaderboard's notes state it evaluated with.
HUMANEVAL_PLUS_VERSION = 'v0.1.10'
MBPP_PLUS_VERSION = 'v0.2.0'
#: The leaderboard's notes; the MBPP+ v0.2.0 release on the Hub has 378 rows.
MBPP_SUBSET_NOTE = (
    'The leaderboard notes state MBPP and MBPP+ use a hand-verified subset '
    '(399 tasks) of MBPP-sanitized (427 tasks)'
)

#: HF namespace of the EvalPlus team's own lab (UIUC ISE), whose models the
#: leaderboard evaluates as their developer rather than as a third party.
FIRST_PARTY_NAMESPACES = frozenset({'ise-uiuc'})

REGISTRY_RESOLVE_URL = f'{registry_mod.REGISTRY_BASE_URL}/api/v1/resolve/batch'
REGISTRY_TIMEOUT = 180

#: The non-model entities this adapter asks the registry about, spelled as
#: the source spells them.
ENTITY_QUERIES: tuple[tuple[str, str], ...] = (
    ('benchmark', 'humaneval'),
    ('benchmark', 'humaneval+'),
    ('benchmark', 'mbpp'),
    ('benchmark', 'mbpp+'),
    ('metric', 'pass@1'),
    ('harness', 'evalplus'),
)

#: Registry resolutions (``mode="exact"``, side-effect free) of this source's
#: model identities: a Hugging Face repo id, or a display name for a row with
#: no Hugging Face link. ``query -> (canonical_id, strategy, confidence,
#: review_status, open_weights, resolution_source)``. A query absent here had
#: no canonical when pinned. Regenerate with ``--refresh-registry-pins``.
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
    ('benchmark', 'humaneval'): ('humaneval', 'exact', 1.0, 'reviewed', None, None),
    ('benchmark', 'humaneval+'): ('humaneval-plus', 'exact', 1.0, 'reviewed', None, None),
    ('benchmark', 'mbpp'): ('mbpp', 'exact', 1.0, 'reviewed', None, None),
    ('benchmark', 'mbpp+'): ('mbpp-plus', 'normalized', 0.95, 'reviewed', None, None),
    ('metric', 'pass@1'): ('pass-at-1', 'normalized', 0.95, 'reviewed', 0.0, 1.0),
}
REGISTRY_PINS: dict[str, tuple[str, str, float, str | None, bool | None, str | None]] = {
    'CodeGen-16B': ('Salesforce/codegen-16b', 'normalized', 0.95, 'reviewed', True, None),
    'CodeGen-2B': ('Salesforce/codegen-2b', 'normalized', 0.95, 'reviewed', True, None),
    'CodeGen-6B': ('Salesforce/codegen-6b', 'normalized', 0.95, 'reviewed', True, None),
    'CodeLlama-13B': ('meta/codellama-13b', 'normalized', 0.95, 'reviewed', True, None),
    'CodeLlama-34B': ('meta/codellama-34b', 'normalized', 0.95, 'reviewed', True, None),
    'CodeLlama-7B': ('meta/codellama-7b', 'normalized', 0.95, 'reviewed', True, None),
    'CohereForAI/c4ai-command-r-plus': ('CohereLabs/c4ai-command-r-plus', 'exact', 1.0, 'reviewed', True, 'hf'),
    'GPT-J-6B': ('EleutherAI/gpt-j-6b', 'normalized', 0.95, 'reviewed', None, 'hf'),
    'GPT-Neo-2.7B': ('EleutherAI/gpt-neo-2.7B', 'normalized', 0.95, 'reviewed', True, 'hf'),
    'Gemini 1.5 Flash 002': ('google/gemini-1.5-flash-002', 'exact', 1.0, 'draft', None, 'inferred'),
    'Gemini 1.5 Pro 002': ('google/gemini-1.5-pro-002', 'exact', 1.0, 'draft', None, 'inferred'),
    'Gemini Pro 1.5': ('google/gemini-1.5-pro', 'normalized', 0.95, 'draft', None, 'inferred'),
    'HuggingFaceH4/starchat2-15b-v0.1': ('HuggingFaceH4/starchat2-15b-v0.1', 'exact', 1.0, 'reviewed', True, 'hf'),
    'HuggingFaceH4/zephyr-7b-beta': ('HuggingFaceH4/zephyr-7b-beta', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Mistral-7B': ('mistralai/mistral-7b', 'normalized', 0.95, 'reviewed', True, None),
    'Qwen/Qwen1.5-72B-Chat': ('Qwen/Qwen1.5-72B-Chat', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Qwen/Qwen2.5-Coder-32B-Instruct': ('Qwen/Qwen2.5-Coder-32B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'Vicuna-13B': ('lmsys/vicuna-13b', 'normalized', 0.95, 'reviewed', True, None),
    'Vicuna-7B': ('lmsys/vicuna-7b', 'normalized', 0.95, 'reviewed', True, None),
    'WizardLM/WizardCoder-15B-V1.0': ('WizardLMTeam/WizardCoder-15B-V1.0', 'normalized', 0.95, 'reviewed', True, None),
    'WizardLM/WizardCoder-33B-V1.1': ('WizardLMTeam/WizardCoder-33B-V1.1', 'normalized', 0.95, None, None, 'hf_live'),
    'WizardLM/WizardCoder-Python-34B-V1.0': ('WizardLMTeam/WizardCoder-Python-34B-V1.0', 'normalized', 0.95, 'reviewed', True, None),
    'aihub-app/zyte-1B': ('venkycs/Zyte-1B', 'normalized', 0.95, None, None, 'hf_live'),
    'bigcode/starcoder': ('bigcode/starcoder', 'exact', 1.0, 'reviewed', True, None),
    'bigcode/starcoder2-15b': ('bigcode/starcoder2-15b', 'exact', 1.0, 'reviewed', True, 'hf'),
    'bigcode/starcoder2-3b': ('bigcode/starcoder2-3b', 'exact', 1.0, 'reviewed', True, 'hf'),
    'bigcode/starcoder2-7b': ('bigcode/starcoder2-7b', 'exact', 1.0, 'reviewed', True, 'hf'),
    'cognitivecomputations/dolphin-2.6-mixtral-8x7b': ('dphn/dolphin-2.6-mixtral-8x7b', 'normalized', 0.95, None, None, 'hf_live'),
    'databricks/dbrx-instruct': ('databricks/dbrx-instruct', 'exact', 1.0, 'draft', None, 'inferred'),
    'deepseek-ai/DeepSeek-Coder-V2-Instruct': ('deepseek-ai/DeepSeek-Coder-V2-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-V2.5': ('deepseek-ai/DeepSeek-V2.5', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/DeepSeek-V3': ('deepseek-ai/DeepSeek-V3', 'exact', 1.0, 'reviewed', True, 'hf'),
    'deepseek-ai/deepseek-coder-33b-instruct': ('deepseek-ai/deepseek-coder-33b-instruct', 'exact', 1.0, 'reviewed', True, None),
    'deepseek-ai/deepseek-coder-6.7b-instruct': ('deepseek-ai/deepseek-coder-6.7b-instruct', 'exact', 1.0, 'reviewed', True, None),
    'google/codegemma-2b': ('google/codegemma-2b', 'exact', 1.0, 'reviewed', True, None),
    'google/codegemma-7b': ('google/codegemma-7b', 'exact', 1.0, 'reviewed', True, None),
    'google/codegemma-7b-it': ('google/codegemma-7b-it', 'exact', 1.0, 'reviewed', True, None),
    'google/gemma-1.1-2b-it': ('google/gemma-1.1-2b-it', 'exact', 1.0, 'reviewed', True, 'hf'),
    'google/gemma-1.1-7b-it': ('google/gemma-1.1-7b-it', 'exact', 1.0, 'reviewed', True, 'hf'),
    'google/gemma-2b': ('google/gemma-2b', 'exact', 1.0, 'reviewed', True, 'hf'),
    'google/gemma-2b-it': ('google/gemma-2b-it', 'exact', 1.0, 'reviewed', True, 'hf'),
    'google/gemma-7b': ('google/gemma-7b', 'exact', 1.0, 'reviewed', True, 'hf'),
    'google/gemma-7b-it': ('google/gemma-7b-it', 'exact', 1.0, 'reviewed', True, 'hf'),
    'ise-uiuc/Magicoder-S-CL-7B': ('ise-uiuc/Magicoder-S-CL-7B', 'exact', 1.0, 'reviewed', True, None),
    'ise-uiuc/Magicoder-S-DS-6.7B': ('ise-uiuc/Magicoder-S-DS-6.7B', 'exact', 1.0, 'reviewed', True, None),
    'meta-llama/Llama-3.1-8B-Instruct': ('meta-llama/Llama-3.1-8B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Meta-Llama-3-70B-Instruct': ('meta-llama/Meta-Llama-3-70B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Meta-Llama-3-8B': ('meta-llama/Meta-Llama-3-8B', 'exact', 1.0, 'reviewed', True, 'hf'),
    'meta-llama/Meta-Llama-3-8B-Instruct': ('meta-llama/Meta-Llama-3-8B-Instruct', 'exact', 1.0, 'reviewed', True, 'hf'),
    'microsoft/Phi-3-mini-4k-instruct': ('microsoft/Phi-3-mini-4k-instruct', 'exact', 1.0, 'reviewed', True, 'models_dev'),
    'microsoft/phi-2': ('microsoft/phi-2', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Codestral-22B-v0.1': ('mistralai/Codestral-22B-v0.1', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Mistral-7B-Instruct-v0.2': ('mistralai/Mistral-7B-Instruct-v0.2', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Mixtral-8x22B-Instruct-v0.1': ('mistralai/Mixtral-8x22B-Instruct-v0.1', 'exact', 1.0, 'reviewed', True, 'hf'),
    'mistralai/Mixtral-8x7B-Instruct-v0.1': ('mistralai/Mixtral-8x7B-Instruct-v0.1', 'exact', 1.0, 'reviewed', True, 'hf'),
    'openchat/openchat-3.5-0106': ('openchat/openchat-3.5-0106', 'exact', 1.0, 'reviewed', True, 'hf'),
    'upstage/SOLAR-10.7B-Instruct-v1.0': ('upstage/SOLAR-10.7B-Instruct-v1.0', 'exact', 1.0, 'reviewed', True, 'hf'),
    'uukuguy/speechless-code-mistral-7b-v1.0': ('uukuguy/speechless-code-mistral-7b-v1.0', 'exact', 1.0, 'reviewed', None, 'hf'),
    'uukuguy/speechless-codellama-34b-v2.0': ('uukuguy/speechless-codellama-34b-v2.0', 'exact', 1.0, 'reviewed', None, 'hf'),
    'uukuguy/speechless-coder-ds-6.7b': ('uukuguy/speechless-coder-ds-6.7b', 'exact', 1.0, 'reviewed', True, 'hf'),
}
# fmt: on


#: Leaderboard benchmark key -> (dataset_name, hf_repo, hf_split,
#: samples_number, tests, description). The evaluation name is the key's
#: registry benchmark id (see :data:`ENTITY_PINS`).
BENCHMARKS: dict[str, tuple[str, str, str, int | None, str, str]] = {
    'humaneval': (
        'HumanEval',
        'openai/openai_humaneval',
        'test',
        164,
        'base',
        'pass@1 (greedy) on the 164 HumanEval tasks with their original '
        'tests, run by the EvalPlus harness',
    ),
    'humaneval+': (
        'HumanEval+',
        'evalplus/humanevalplus',
        'test',
        164,
        'plus',
        f'pass@1 (greedy) on HumanEval+ {HUMANEVAL_PLUS_VERSION}: the 164 '
        'HumanEval tasks with EvalPlus-extended tests',
    ),
    'mbpp': (
        'MBPP',
        'evalplus/mbppplus',
        'test',
        None,
        'base',
        'pass@1 (greedy) on the EvalPlus MBPP subset with its original '
        'MBPP tests, run by the EvalPlus harness',
    ),
    'mbpp+': (
        'MBPP+',
        'evalplus/mbppplus',
        'test',
        None,
        'plus',
        f'pass@1 (greedy) on MBPP+ {MBPP_PLUS_VERSION}: the EvalPlus MBPP '
        'subset with EvalPlus-extended tests',
    ),
}

_HF_LINK = re.compile(
    r'^(?:https?://(?:www\.)?huggingface\.co/)?'
    r'(?P<ns>[A-Za-z0-9][\w.-]*)/(?P<name>[A-Za-z0-9][\w.-]*)/?$'
)


# -- source --------------------------------------------------------------------


def fetch_payload(url: str = RESULTS_URL) -> dict[str, Any]:
    """Fetch ``results.json`` (raw-captured by ``fetch_json``)."""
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


def source_version(payload: dict[str, Any]) -> str:
    """A token that changes exactly when the published JSON changes."""
    return f'sha256:{_digest(payload)[:16]}:{len(payload)}'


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


class ModelIdentity:
    """The model id a row resolves to, and how it was reached."""

    def __init__(
        self,
        model_id: str,
        details: dict[str, Any],
        availability: str,
    ) -> None:
        self.model_id = model_id
        self.details = details
        self.availability = availability


def resolve_identity(
    name: str, link: Any, pins: dict[str, tuple] | None
) -> ModelIdentity:
    """Resolve one row's model id; raise when the source names no identity.

    ``pins`` is ``None`` under ``--no-registry-resolve``.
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
        return ModelIdentity(pin[0] if pin else repo, details, 'open_weights')
    if pins is None:
        raise ValueError(
            f'{name!r}: no Hugging Face link and registry resolution is '
            'disabled, so the row names no model identity'
        )
    pin = pins.get(name)
    if not pin:
        raise ValueError(
            f'{name!r}: no Hugging Face link (link: {link!r}) and the '
            'eval-card-registry has no canonical model for this name; add an '
            'alias in eval-card-registry, then --refresh-registry-pins'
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
        'model_id_verified': True,
        **_pin_details(pin),
    }
    return ModelIdentity(pin[0], details, availability)


def _pin_details(pin: tuple) -> dict[str, Any]:
    canonical_id, strategy, confidence, review_status, _, source = pin
    return {
        'model_registry_id': canonical_id,
        'model_registry_strategy': strategy,
        'model_registry_confidence': confidence,
        'model_registry_review_status': review_status,
        'model_registry_resolution_source': source,
    }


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
    """pass@1 on the leaderboard's own percent scale.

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
        metric_parameters={'k': 1},
        lower_is_better=False,
        score_type=ScoreType.continuous,
        min_score=0.0,
        max_score=100.0,
        additional_details=_details(provenance),
    )


def _generation_config(prompted: bool) -> GenerationConfig:
    return GenerationConfig(
        additional_details=_details(
            {
                'decoding': 'greedy',
                'prompted': prompted,
                # The page's legend for the flag.
                'prompting_mode': ('chat' if prompted else 'direct_completion'),
            }
        )
    )


def _results(
    scores: dict[str, Any],
    evaluation_id: str,
    prompted: bool,
    entity_pins: dict | None,
) -> list[EvaluationResult]:
    unknown = sorted(set(scores) - set(BENCHMARKS))
    if unknown:
        raise ValueError(f'unknown pass@1 benchmark keys: {unknown}')
    results = []
    for key, spec in BENCHMARKS.items():
        value = scores.get(key)
        if value is None:
            continue
        dataset, repo, split, n, tests, description = spec
        benchmark_id, provenance = entity_resolution(
            'benchmark', key, entity_pins
        )
        name = benchmark_id or key
        details = {
            **provenance,
            'leaderboard_key': key,
            'tests': tests,
            'leaderboard_url': LEADERBOARD_URL,
        }
        if key == 'humaneval+':
            details['dataset_version'] = HUMANEVAL_PLUS_VERSION
        if key.startswith('mbpp'):
            details['dataset_version'] = MBPP_PLUS_VERSION
            details['subset_note'] = MBPP_SUBSET_NOTE
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{evaluation_id}#{name}',
                evaluation_name=name,
                source_data=SourceDataHf(
                    dataset_name=dataset,
                    source_type='hf_dataset',
                    hf_repo=repo,
                    hf_split=split,
                    samples_number=n,
                    additional_details=_details(details),
                ),
                metric_config=_metric_config(description, entity_pins),
                score_details=ScoreDetails(
                    score=_percent(value, f'pass@1.{key}'),
                    details={'source_scale': 'percent'},
                ),
                generation_config=_generation_config(prompted),
            )
        )
    return results


def convert_row(
    name: str,
    row: dict[str, Any],
    retrieved_timestamp: str,
    registry: registry_mod.Registry,
    pins: dict[str, tuple] | None,
    entity_pins: dict | None = None,
) -> EvaluationLog:
    """One leaderboard row -> one log."""
    if not isinstance(row, dict):
        raise ValueError('row is not an object')
    scores = row.get('pass@1')
    if not isinstance(scores, dict):
        raise ValueError('row has no pass@1 object')
    prompted = row.get('prompted')
    if not isinstance(prompted, bool):
        raise ValueError(f'prompted must be a boolean, got {prompted!r}')

    identity = resolve_identity(name, row.get('link'), pins)
    namespace = identity.model_id.split('/', 1)[0]
    org = registry.org(namespace)
    # Keyed on the raw display name plus this row's content, never on `now`
    # or the resolved id: an unchanged row converts to the same id.
    evaluation_id = f'{COLLECTION}/{name}/{_digest(row)[:12]}'
    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        retrieved_timestamp=retrieved_timestamp,
        source_metadata=SourceMetadata(
            source_name=SOURCE_NAME,
            source_type='documentation',
            source_organization_name='EvalPlus',
            source_organization_url=SITE_URL,
            evaluator_relationship=(
                EvaluatorRelationship.first_party
                if namespace in FIRST_PARTY_NAMESPACES
                else EvaluatorRelationship.third_party
            ),
            additional_details=_details(
                {
                    'leaderboard_url': LEADERBOARD_URL,
                    'results_url': RESULTS_URL,
                    'repository_url': REPO_URL,
                    'paper_url': PAPER_URL,
                    'license': 'Apache-2.0',
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='evalplus',
            version='unknown',
            additional_details=_details(
                {
                    'repository_url': REPO_URL,
                    **entity_resolution('harness', 'evalplus', entity_pins)[1],
                }
            ),
        ),
        model_info=ModelInfo(
            name=name,
            id=identity.model_id,
            developer=org.canonical_id or namespace,
            additional_details=_details(
                {
                    # Open weights are run by the leaderboard or through a
                    # provider; the source does not say which.
                    'deployment_type': (
                        'externally_managed'
                        if identity.availability == 'closed_weights'
                        else 'unknown'
                    ),
                    'model_availability': identity.availability,
                    'model_url': row.get('link'),
                    # The page: "the amount of activated model weight during
                    # inference", in billions.
                    'active_params_billions': row.get('size'),
                    'open_data': row.get('open-data'),
                    **identity.details,
                    **org.provenance('developer'),
                }
            ),
        ),
        evaluation_results=_results(
            scores, evaluation_id, prompted, entity_pins
        ),
    )
    return log


def convert_payload(
    payload: dict[str, Any],
    output_dir: Path,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
    pins: dict[str, tuple] | None = REGISTRY_PINS,
    entity_pins: dict | None = ENTITY_PINS,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every leaderboard row; account for the rest.

    ``pins=None`` / ``entity_pins=None`` disable registry resolution of models
    / of benchmarks, the metric and the harness.
    """
    timestamp = retrieved_timestamp or str(time.time())
    registry = registry if registry is not None else registry_mod.Registry()
    converted: list[tuple[str, EvaluationLog]] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    for name, row in payload.items():
        source_ref = f'results.json[{name!r}]'
        record = row if isinstance(row, dict) else {'value': row}
        try:
            log = convert_row(name, row, timestamp, registry, pins, entity_pins)
        except Exception as error:
            failures.append(
                SourceRecordFailure(
                    source_ref=source_ref,
                    reason=str(error),
                    source_record=record,
                )
            )
            continue
        if not log.evaluation_results:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=source_ref,
                    reason='the leaderboard publishes no pass@1 for this row',
                    source_record=record,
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
                    source_ref=f'results.json[{name!r}]',
                    reason=str(error),
                    source_record=payload[name],
                )
            )
    if not payload:
        failures.append(
            SourceRecordFailure(
                source_ref=RESULTS_URL, reason='results.json has no rows'
            )
        )
    return SourceConversionResult(
        source_name=SOURCE_NAME,
        total_records=len(payload),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


# -- CLI -----------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the EvalPlus leaderboard.'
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
        help='Replay a saved results.json instead of fetching.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the fetched results.json here (outside --output-dir).',
    )
    parser.add_argument(
        '--results-url',
        default=RESULTS_URL,
        help=f'Source JSON (default: {RESULTS_URL}).',
    )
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
        help='Print a content hash of results.json and exit.',
    )
    return parser.parse_args(argv)


def _is_subpath(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.save_raw_json and _is_subpath(args.save_raw_json, args.output_dir):
        raise SystemExit('--save-raw-json must point outside --output-dir')
    if args.input_json is not None:
        payload = load_payload(args.input_json)
    else:
        payload = fetch_payload(args.results_url)
    if args.emit_source_version:
        print(source_version(payload))
        return 0
    if args.save_raw_json is not None:
        args.save_raw_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_raw_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8'
        )
    if args.refresh_registry_pins:
        queries = sorted(
            {
                hf_repo_id(row.get('link')) or name
                for name, row in payload.items()
                if isinstance(row, dict)
            }
        )
        print(
            format_pins(refresh_registry_pins(queries), refresh_entity_pins())
        )
        return 0

    registry = registry_mod.Registry(enabled=not args.no_registry_resolve)
    result = convert_payload(
        payload,
        args.output_dir,
        registry=registry,
        pins=None if args.no_registry_resolve else REGISTRY_PINS,
        entity_pins=None if args.no_registry_resolve else ENTITY_PINS,
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.total_records} source rows -> {len(paths)} records in '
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

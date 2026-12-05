import json
import logging
import re
from typing import Any, Dict, List, Type

from every_eval_ever.converters.inspect.supplemental_eval_details import (
    SupplementalAgenticEvalConfig,
    SupplementalEvalDetails,
    SupplementalForEvaluationResults,
    SupplementalGenerationConfig,
    SupplementalSourceData,
)
from every_eval_ever.eval_types import (
    EvaluationResult,
    GenerationConfig,
    InferenceEngine,
    MetricConfig,
    ModelInfo,
)
from every_eval_ever.helpers.details import (
    AGENTIC_EVAL_CONFIG_KEY,
    encode_detail,
)
from every_eval_ever.helpers.developer import developer_for, get_developer

logger = logging.getLogger(__name__)


class ModelPathHandler:
    """Base class for all model path parsing strategies."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.parts = model_path.split('/')

    def handle(self) -> ModelInfo:
        """Must be implemented by subclasses to return the parsed ModelInfo."""
        raise NotImplementedError


#: Bedrock cross-region inference profile prefixes (``us.anthropic.claude-...``).
_BEDROCK_REGION = re.compile(r'^(?:us|eu|apac|global|us-gov|ca|jp|au)\.')
#: Bedrock model version suffixes: ``-v2:0``, ``-v1``, ``:0``.
_BEDROCK_VERSION = re.compile(r'(?:-v\d+(?:\.\d+)?)?(?::\d+)?$')
#: A provider routing tag on a hosted model (``:free``, ``:nitro``, ``:cerebras``).
_ROUTING_TAG = re.compile(r'^(?P<model>.+?):(?P<tag>[A-Za-z][A-Za-z0-9._-]*)$')


def split_bedrock_model_id(model_id: str) -> tuple:
    """``(vendor or None, model)`` of a Bedrock model id.

    Drops the cross-region prefix and the version suffix:
    ``us.anthropic.claude-3-5-sonnet-20241022-v2:0`` ->
    ``('anthropic', 'claude-3-5-sonnet-20241022')``.
    """
    name = _BEDROCK_REGION.sub('', model_id)
    vendor, _, model = name.partition('.')
    if not model:
        vendor, model = None, name
    return vendor, _BEDROCK_VERSION.sub('', model) or model


def normalize_claude_model_name(model_str: str) -> str:
    """Normalize a dated Claude identifier to ``claude-3-5-sonnet@YYYYMMDD``.

    A Bedrock id is unwrapped first. A name that states no date, or whose
    family is not ``claude-<n>-<n>-<tier>``, is returned as stated.
    """
    if '.' in model_str and 'claude' in model_str.split('.', 1)[1]:
        _, model_str = split_bedrock_model_id(model_str)
    base_match = re.search(r'(claude-\d+-\d+-[a-z]+)', model_str)
    date_match = re.search(r'@?(\d{8})', model_str)
    if not base_match or not date_match:
        return model_str
    return f'{base_match.group(1)}@{date_match.group(1)}'


def _developer_from_name(model_name: str, model_path: str) -> str:
    """The namespace a bare model name publishes under; raises when none is known."""
    developer = get_developer(model_name)
    if developer == 'unknown':
        raise ValueError(
            f'Cannot determine the model developer from {model_path!r}; '
            'provide a developer/model path'
        )
    return developer


def _split_routing_tag(model_name: str) -> tuple:
    """``(model, routing tag or None)`` for ``llama-3.3-70b-instruct:free``."""
    match = _ROUTING_TAG.match(model_name)
    if not match:
        return model_name, None
    return match.group('model'), match.group('tag')


class ClosedApiHandler(ModelPathHandler):
    """Handles paths for closed API providers like OpenAI, Anthropic, Google, etc."""

    def handle(self) -> ModelInfo:
        developer = self.parts[0]
        inference_platform = self.parts[0]
        model_id = self.model_path

        # Special handling for Anthropic models running on cloud platforms (Vertex/Bedrock)
        if self.model_path.startswith(
            'anthropic/vertex'
        ) or self.model_path.startswith('anthropic/bedrock'):
            if len(self.parts) >= 3:
                # e.g., anthropic/vertex/claude-3-5-sonnet-v2@20241022
                developer = self.parts[0]
                inference_platform = self.parts[1]
                model_id = (
                    f'{developer}/{normalize_claude_model_name(self.parts[2])}'
                )

        # General handling for Azure or Vertex (non-Anthropic)
        elif 'azure' in self.model_path or 'vertex' in self.model_path:
            # Assumes the format: developer/platform/model_name
            if len(self.parts) >= 3:
                developer = self.parts[0]
                inference_platform = self.parts[1]
                model_id = f'{developer}/{self.parts[2]}'

        return ModelInfo(
            name=self.model_path,
            id=model_id,
            developer=developer,
            inference_platform=inference_platform,
        )


class BedrockParser:
    @staticmethod
    def parse(model_path: str) -> ModelInfo:
        developer, model = split_bedrock_model_id(model_path.split('/')[1])
        if developer is None:
            developer = _developer_from_name(model, model_path)

        return ModelInfo(
            name=model_path,
            id=f'{developer}/{model}' if developer else model,
            developer=developer,
            inference_platform='bedrock',
        )


class AzureAiParser:
    @staticmethod
    def parse(model_name: str) -> ModelInfo:
        parts = model_name.split('/')
        inference_platform = parts[0]
        base_model_name = parts[-1]
        developer = (
            parts[1]
            if len(parts) >= 3
            else _developer_from_name(base_model_name, model_name)
        )

        return ModelInfo(
            name=model_name,
            id=f'{developer}/{base_model_name}',
            developer=developer,
            inference_platform=inference_platform,
        )


class CloudApiHandler(ModelPathHandler):
    """Handles paths for cloud API providers like AWS Bedrock and Azure AI."""

    def handle(self) -> ModelInfo:
        if self.model_path.startswith('bedrock'):
            return BedrockParser.parse(self.model_path)

        elif self.model_path.startswith(('azureai', 'azure-ai')):
            return AzureAiParser.parse(self.model_path)

        raise ValueError(f'Unsupported cloud model path: {self.model_path}')


class HostedOpenHandler(ModelPathHandler):
    """Handles paths for hosted open models (Together, Groq, Fireworks, etc.)."""

    #: Sambanova-hosted finetune families ``get_developer`` does not know,
    #: matched as a whole token anywhere in the name.
    SAMBANOVA_FINETUNES = {
        'swallow': 'tokyotech-llm',
        'allam': 'humain-ai',
    }

    def _sambanova_developer(self, model_name: str) -> str:
        tokens = re.split(r'[^a-z0-9]+', model_name.lower())
        for marker, developer in self.SAMBANOVA_FINETUNES.items():
            if marker in tokens:
                return developer
        return _developer_from_name(model_name, self.model_path)

    def handle(self) -> ModelInfo:
        inference_platform = self.parts[0]
        model_id = self.model_path
        developer = 'unknown'
        routing = None

        path_lower = self.model_path.lower()

        # Group 1: Platform/Developer/Model format
        platforms = [
            'together',
            'cf',
            'openrouter',
            'openai-api',
            'hf-inference-providers',
        ]
        if any(path_lower.startswith(p) for p in platforms):
            model_name, routing = _split_routing_tag(self.parts[-1])
            if len(self.parts) >= 3:
                developer = self.parts[1]
            else:
                developer = _developer_from_name(model_name, self.model_path)
            model_id = f'{developer}/{model_name}'

        # Group 2: Groq specific logic
        elif path_lower.startswith('groq'):
            if len(self.parts) >= 2:
                model_name = self.parts[1]
                developer = _developer_from_name(model_name, self.model_path)
                model_id = f'{developer}/{model_name}'

        # Group 3: Sambanova specific logic
        elif path_lower.startswith('sambanova'):
            if len(self.parts) >= 2:
                developer = self._sambanova_developer(self.parts[-1])
                model_id = f'{developer}/{self.parts[-1]}'

        # Group 4: Fireworks specific logic
        elif path_lower.startswith('fireworks'):
            # e.g. fireworks/accounts/fireworks/models/deepseek-r1-0528
            model_name = self.parts[-1]
            developer = _developer_from_name(model_name, self.model_path)
            model_id = f'{developer}/{model_name}'

        if developer == 'unknown':
            raise ValueError(
                f'Cannot determine model developer from {self.model_path!r}'
            )

        return ModelInfo(
            name=self.model_path,
            id=model_id,
            developer=developer,
            inference_platform=inference_platform,
            additional_details={'routing': routing} if routing else None,
        )


class InferenceEngineHandler(ModelPathHandler):
    """Handles paths for inference engines (vLLM, Ollama, SGLang, etc.)."""

    def handle(self) -> ModelInfo:
        inference_engine = self.parts[0]
        model_id = self.model_path
        developer = 'unknown'  # Default value

        # Group 1: /Engine/Developer/Model format (e.g., vllm/meta-llama/Llama-2-7b-chat)
        if any(self.model_path.startswith(e) for e in ['vllm', 'sglang', 'hf']):
            if len(self.parts) >= 3:
                developer = self.parts[1]
                model_id = f'{self.parts[1]}/{self.parts[2]}'
            elif len(self.parts) == 2:
                developer = _developer_from_name(self.parts[1], self.model_path)
                model_id = f'{developer}/{self.parts[1]}'

        # Group 2: Ollama and Llama-cpp-python format (e.g., ollama/llama2:7b).
        # An Ollama tag names a size or quantization, so it stays in the id.
        elif any(
            self.model_path.startswith(e)
            for e in ['ollama', 'llama-cpp-python']
        ):
            if len(self.parts) >= 2:
                model_name = self.parts[1].replace(':', '-')
                developer = _developer_from_name(model_name, self.model_path)
                model_id = f'{developer}/{model_name}'

        if developer == 'unknown':
            raise ValueError(
                f'Cannot determine model developer from {self.model_path!r}'
            )

        return ModelInfo(
            name=self.model_path,
            id=model_id,
            developer=developer,
            inference_engine=InferenceEngine(
                name=inference_engine  # TODO add version if possible
            ),
        )


# Mapping the provider/engine prefix to the specific Handler class
# This is where the extension point is for *new* provider categories.
MODEL_HANDLER_MAP: Dict[str, Type[ModelPathHandler]] = {
    # Closed API Providers
    'openai': ClosedApiHandler,
    'anthropic': ClosedApiHandler,
    'google': ClosedApiHandler,
    'grok': ClosedApiHandler,
    'mistral': ClosedApiHandler,
    'deepseek': ClosedApiHandler,
    'perplexity': ClosedApiHandler,
    # Cloud API Providers
    'bedrock': CloudApiHandler,
    'azure-ai': CloudApiHandler,
    'azureai': CloudApiHandler,
    # Hosted Open Providers
    'groq': HostedOpenHandler,
    'together': HostedOpenHandler,
    'fireworks': HostedOpenHandler,
    'cf': HostedOpenHandler,
    'hf-inference-providers': HostedOpenHandler,
    'sambanova': HostedOpenHandler,
    'openrouter': HostedOpenHandler,
    'openai-api': HostedOpenHandler,
    # Inference Engines
    'hf': InferenceEngineHandler,
    'vllm': InferenceEngineHandler,
    'ollama': InferenceEngineHandler,
    'llamacpp': InferenceEngineHandler,
    'llama-cpp-python': InferenceEngineHandler,
    'sglang': InferenceEngineHandler,
}

PROVIDER_PREFIXES: List[str] = list(MODEL_HANDLER_MAP.keys())


def extract_model_info_from_model_path(model_path: str) -> ModelInfo:
    """
    Infers the ModelInfo by dispatching the model_path to the appropriate handler.

    This function is now simple and focuses only on dispatching.
    To add a new provider/engine, you only need to update the MODEL_HANDLER_MAP
    and create a corresponding Handler class.
    """

    provider_candidate = model_path.split('/')[0].lower()
    handler_class = MODEL_HANDLER_MAP.get(provider_candidate, None)

    if handler_class is None:
        raise ValueError(
            f'Cannot determine model developer from model path {model_path!r}'
        )

    model_info = handler_class(model_path).handle()
    # The id keeps the publishing namespace; the developer is the registry org.
    model_info.developer = (
        developer_for(model_info.developer) or model_info.developer
    )
    return model_info


# The slug that namespaces the metric ids Inspect reports which the registry does
# not carry. Inspect has no registry harness entry of its own yet, so this is the
# name the converter already publishes as `eval_library.name`.
INSPECT_HARNESS_ID = "inspect_ai"

# Fields the converter derives rather than reads out of the log, so a caller who
# knows better may override them. A field absent here is dropped in silence, which
# is why anything resolved from a table in `converters/common/metrics.py` has to be
# listed: the caller can see the value is wrong but could not replace it.
SYNTHETIC_METRIC_CONFIG_FIELDS = {
    "evaluation_description",
    "lower_is_better",
    "score_type",
    "level_names",
    "level_metadata",
    "has_unknown_level",
    "min_score",
    "max_score",
    "metric_id",
    "metric_kind",
    "metric_unit",
    "metric_parameters",
}


def parse_supplemental_eval_details(
    raw_supplemental_eval_details: Any,
) -> SupplementalEvalDetails | None:
    if raw_supplemental_eval_details is None:
        return None

    if isinstance(raw_supplemental_eval_details, SupplementalEvalDetails):
        return raw_supplemental_eval_details

    if isinstance(raw_supplemental_eval_details, dict):
        return SupplementalEvalDetails.model_validate(raw_supplemental_eval_details)

    raise ValueError(
        "metadata_args['supplemental_eval_details'] must be a dict or SupplementalEvalDetails instance."
    )


def convert_to_string_dict(data: dict[str, Any] | None) -> dict[str, str] | None:
    if data is None:
        return None
    return {
        str(key): value if isinstance(value, str) else json.dumps(value)
        for key, value in data.items()
    }


def extend_additional_details(
    existing_details: dict[str, str] | None,
    supplemental_details: dict[str, Any] | None,
) -> dict[str, str] | None:
    if supplemental_details is None:
        return existing_details

    supplemental_str = convert_to_string_dict(supplemental_details) or {}
    if existing_details is None:
        return supplemental_str or None

    merged = dict(existing_details)
    for key, value in supplemental_str.items():
        if key not in merged:
            merged[key] = value

    return merged or None


def apply_model_info_supplement(
    model_info: ModelInfo,
    supplemental_eval_details: SupplementalEvalDetails | None,
) -> None:
    if supplemental_eval_details is None or supplemental_eval_details.model_info is None:
        return

    model_info.additional_details = extend_additional_details(
        model_info.additional_details,
        supplemental_eval_details.model_info.additional_details,
    )


def apply_generation_config_supplement(
    evaluation_result: EvaluationResult,
    generation_supplement: SupplementalGenerationConfig | None,
    agentic_supplement: SupplementalAgenticEvalConfig | None,
) -> None:
    if generation_supplement is None and agentic_supplement is None:
        return

    if evaluation_result.generation_config is None:
        evaluation_result.generation_config = GenerationConfig()

    generation_config = evaluation_result.generation_config
    if generation_supplement is not None:
        generation_config.additional_details = extend_additional_details(
            generation_config.additional_details,
            generation_supplement.additional_details,
        )

    if agentic_supplement is None:
        return

    details = dict(generation_config.additional_details or {})
    agentic = json.loads(details.get(AGENTIC_EVAL_CONFIG_KEY, '{}'))
    agentic_details = extend_additional_details(
        agentic.get('additional_details'),
        agentic_supplement.additional_details,
    )
    if agentic_details:
        agentic['additional_details'] = agentic_details
        details[AGENTIC_EVAL_CONFIG_KEY] = encode_detail(agentic)
        generation_config.additional_details = details


def apply_source_data_supplement(
    evaluation_result: EvaluationResult,
    source_data_supplement: SupplementalSourceData | None,
) -> None:
    if source_data_supplement is None:
        return

    evaluation_result.source_data.additional_details = extend_additional_details(
        evaluation_result.source_data.additional_details,
        source_data_supplement.additional_details,
    )


def apply_metric_config_supplement(
    evaluation_result: EvaluationResult,
    supplement: SupplementalForEvaluationResults,
) -> None:
    metric_supplement = supplement.metric_config
    if metric_supplement is None:
        return

    current = evaluation_result.metric_config.model_dump(mode="python")
    supplemental = metric_supplement.model_dump(mode="python", exclude_none=True)

    additional_details = supplemental.pop("additional_details", None)

    for field_name, field_value in supplemental.items():
        if (
            field_name in SYNTHETIC_METRIC_CONFIG_FIELDS
        ):
            current[field_name] = field_value

    current["additional_details"] = extend_additional_details(
        current.get("additional_details"),
        additional_details,
    )

    evaluation_result.metric_config = MetricConfig.model_validate(current)


def apply_result_supplement(
    evaluation_result: EvaluationResult,
    supplement: SupplementalForEvaluationResults | None,
) -> None:
    if supplement is None:
        return

    if supplement.score_details is not None:
        evaluation_result.score_details.additional_details = (
            extend_additional_details(
                evaluation_result.score_details.additional_details,
                supplement.score_details.additional_details,
            )
        )

    apply_metric_config_supplement(evaluation_result, supplement)


def _key_supplements(
    result_supplements: list[SupplementalForEvaluationResults],
    key_field: str,
) -> dict[str, SupplementalForEvaluationResults]:
    """Index per-result supplements by one key field, rejecting duplicates."""
    keyed = {
        getattr(supplement, key_field): supplement
        for supplement in result_supplements
        if getattr(supplement, key_field) is not None
    }
    provided = [
        supplement
        for supplement in result_supplements
        if getattr(supplement, key_field) is not None
    ]
    if len(keyed) != len(provided):
        raise ValueError(
            f'Duplicate {key_field} values in '
            'supplemental_eval_details.evaluation_results.'
        )
    return keyed


def _warn_unmatched_supplements(
    by_result_id: dict[str, SupplementalForEvaluationResults],
    by_evaluation_name: dict[str, SupplementalForEvaluationResults],
    matched_keys: set[tuple[str, str]],
    evaluation_results: list[EvaluationResult],
) -> None:
    """Report supplement keys that selected no result.

    A supplemental file is hand-written, so a typo would otherwise be applied
    to nothing and reported as a successful conversion. One file may cover a
    directory of logs, so an unmatched key is a warning rather than an error.
    """
    unmatched = [
        f'{key_field}={key!r}'
        for key_field, keys in (
            ('evaluation_result_id', by_result_id),
            ('evaluation_name', by_evaluation_name),
        )
        for key in keys
        if (key_field, key) not in matched_keys
    ]
    if not unmatched:
        return

    logger.warning(
        'supplemental_eval_details entries matched no evaluation result: %s. '
        'Available evaluation_result_id values: %s; evaluation_name values: %s.',
        ', '.join(unmatched),
        sorted(
            {
                result.evaluation_result_id
                for result in evaluation_results
                if result.evaluation_result_id
            }
        ),
        sorted({result.evaluation_name for result in evaluation_results}),
    )


def apply_supplemental_eval_details(
    model_info: ModelInfo,
    evaluation_results: list[EvaluationResult],
    supplemental_eval_details: SupplementalEvalDetails | None,
) -> None:
    if supplemental_eval_details is None:
        return

    apply_model_info_supplement(model_info, supplemental_eval_details)

    for evaluation_result in evaluation_results:
        apply_source_data_supplement(
            evaluation_result,
            supplemental_eval_details.source_data,
        )
        apply_generation_config_supplement(
            evaluation_result,
            supplemental_eval_details.generation_config,
            supplemental_eval_details.agentic_eval_config,
        )

    result_supplements = supplemental_eval_details.evaluation_results or []
    both_selectors = [
        supplement
        for supplement in result_supplements
        if supplement.evaluation_result_id is not None
        and supplement.evaluation_name is not None
    ]
    if both_selectors:
        raise ValueError(
            'A supplemental_eval_details.evaluation_results entry sets both '
            'evaluation_result_id and evaluation_name. An id selects one result '
            'and a name selects every result of that evaluation, so an entry '
            'carrying both would apply to that one result and, separately, to '
            'every sibling sharing the name. Use one selector per entry.'
        )
    by_result_id = _key_supplements(result_supplements, 'evaluation_result_id')
    by_evaluation_name = _key_supplements(result_supplements, 'evaluation_name')
    unkeyed_supplements = [
        supplement
        for supplement in result_supplements
        if supplement.evaluation_result_id is None
        and supplement.evaluation_name is None
    ]
    unkeyed_idx = 0
    matched_keys: set[tuple[str, str]] = set()

    for evaluation_result in evaluation_results:
        # `evaluation_result_id` selects one result; `evaluation_name` selects
        # every result of that evaluation, so the specific key wins.
        supplement = by_result_id.get(evaluation_result.evaluation_result_id)
        if supplement is not None:
            matched_keys.add(
                ('evaluation_result_id', evaluation_result.evaluation_result_id)
            )
        else:
            supplement = by_evaluation_name.get(
                evaluation_result.evaluation_name
            )
            if supplement is not None:
                matched_keys.add(
                    ('evaluation_name', evaluation_result.evaluation_name)
                )

        if supplement is None and unkeyed_idx < len(unkeyed_supplements):
            supplement = unkeyed_supplements[unkeyed_idx]
            unkeyed_idx += 1

        apply_result_supplement(evaluation_result, supplement)

    _warn_unmatched_supplements(
        by_result_id, by_evaluation_name, matched_keys, evaluation_results
    )

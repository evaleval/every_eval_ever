import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

_INSPECT_IMPORT_ERROR: Exception | None = None
try:
    from inspect_ai.log import EvalSample, EvalSampleReductions
    from inspect_ai.model import ChatMessageUser, ModelUsage
except (
    Exception
) as ex:  # pragma: no cover - exercised only when optional deps missing
    _INSPECT_IMPORT_ERROR = ex
    ChatMessageUser = ModelUsage = EvalSample = EvalSampleReductions = Any  # type: ignore[assignment]


def _require_inspect_dependencies() -> None:
    if _INSPECT_IMPORT_ERROR is not None:
        raise ImportError(
            'Inspect converter dependencies are missing. '
            "Install with: pip install 'every_eval_ever[inspect]'"
        ) from _INSPECT_IMPORT_ERROR


from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.converters.common.metrics import infer_item_score_type
from every_eval_ever.converters.common.utils import sha256_string
from every_eval_ever.converters.inspect.trace_adapter import (
    interaction_type as classify_interaction_type,
)
from every_eval_ever.converters.inspect.trace_adapter import (
    tool_call_count,
)
from every_eval_ever.eval_types import ItemScoreType
from every_eval_ever.instance_level_types import (
    AnswerAttributionItem,
    Evaluation,
    Input,
    InstanceLevelEvaluationLog,
    InteractionType,
    Output,
    Performance,
    TokenUsage,
)

# Continuous, graded, or dispersion metric names where a 1.0 sample value is
# still not a binary correctness verdict (v0.3.0 interim is_correct rule).
_NON_BINARY_METRIC_NAMES: frozenset[str] = frozenset(
    {
        'bertscore',
        'bits_per_byte',
        'bleu',
        'bootstrap_stderr',
        'brier_score',
        'cer',
        'chrf',
        'chrf++',
        'cider',
        'edit_distance',
        'f1',
        'f1_score',
        'kendall',
        'loglikelihood',
        'mae',
        'matthews_corrcoef',
        'meteor',
        'mse',
        'pearson',
        'perplexity',
        'rmse',
        'rouge',
        'rouge1',
        'rouge2',
        'rouge_l',
        'rougel',
        'rougelsum',
        'sacrebleu',
        'spearman',
        'std',
        'stderr',
        'ter',
        'var',
        'variance',
        'wer',
    }
)
_NON_BINARY_METRIC_PREFIXES: tuple[str, ...] = (
    'bertscore_',
    'bleu_',
    'chrf_',
    'rouge',
)


def _is_non_binary_metric(
    result_id: str | None, scorer_name: str | None
) -> bool:
    """True when the metric or scorer is a known graded/continuous/dispersion metric."""
    candidates: list[str] = []
    if result_id:
        candidates.append(result_id.split(':', 1)[-1])
    if scorer_name:
        candidates.append(scorer_name)
    for raw in candidates:
        name = raw.strip().lower()
        if (
            name in _NON_BINARY_METRIC_NAMES
            or name.startswith(_NON_BINARY_METRIC_PREFIXES)
            or name.endswith('_stderr')
        ):
            return True
    return False


def evaluation_result_id(
    scorer_name: str | None, metric_name: str | None
) -> str | None:
    """Build the join key shared by aggregate results and instance rows.

    Inspect reports one set of metrics per scorer, so a metric name alone is
    not unique within a task: two scorers can each report ``accuracy``.
    """
    if not metric_name:
        return None
    if not scorer_name:
        return metric_name
    return f'{scorer_name}:{metric_name}'


class InspectInstanceLevelDataAdapter:
    def __init__(
        self,
        evaluation_id: str,
        file_basename: str,
        format: str,
        hash_algorithm: str,
        evaluation_dir: str,
        run_uuid: str | None = None,
    ):
        """Adapter for writing instance-level logs.

        Parameters
        ----------
        evaluation_id
            The aggregate log's `evaluation_id`, recorded for provenance on
            every emitted `InstanceLevelEvaluationLog` record.
        file_basename
            Filesystem-safe basename (without extension) for the output
            file. Separate from `evaluation_id` because the canonical
            aggregate id contains slashes and other path-unsafe chars.
        run_uuid
            Lowercase UUIDv4 joining items rows to the aggregate and traces.
        """
        _require_inspect_dependencies()
        self.evaluation_id = evaluation_id
        self.run_uuid = run_uuid or str(uuid.uuid4())
        self.file_basename = file_basename
        self.format = format
        self.hash_algorithm = hash_algorithm
        self.evaluation_dir = evaluation_dir
        self.path = f'{evaluation_dir}/{file_basename}.{format}'
        self.item_score_type = ItemScoreType.continuous

    def _serialize_input(self, raw_input) -> str:
        if isinstance(raw_input, str):
            return raw_input
        parts = []
        for msg in raw_input:
            if not isinstance(msg, ChatMessageUser):
                continue
            content = getattr(msg, 'content', '')
            if isinstance(content, list):
                content = ' '.join(
                    block.text if hasattr(block, 'text') else str(block)
                    for block in content
                )
            parts.append(content)
        return '\n'.join(parts)

    def _parse_content_with_reasoning(
        self, content: List[Any]
    ) -> Tuple[str, str]:
        response = None
        reasoning_trace = None
        for part in content:
            if part.type and part.type == 'reasoning':
                reasoning_trace = part.reasoning  # or part.summary
            elif part.type and part.type == 'text':
                response = part.text

        return response, reasoning_trace

    def _get_token_usage(self, usage: ModelUsage | None):
        return (
            TokenUsage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
                input_tokens_cache_write=usage.input_tokens_cache_write,
                input_tokens_cache_read=usage.input_tokens_cache_read,
                reasoning_tokens=usage.reasoning_tokens,
            )
            if usage
            else None
        )

    def _save_json(self, items: list[InstanceLevelEvaluationLog]):
        serialized = '\n'.join(
            json.dumps(
                item.model_dump(mode='json'),
                ensure_ascii=False,
                allow_nan=False,
            )
            for item in items
        )
        eval_dir_path = Path(self.evaluation_dir)
        eval_dir_path.mkdir(parents=True, exist_ok=True)
        path = Path(self.path)
        path.write_text(
            serialized + ('\n' if serialized else ''),
            encoding='utf-8',
        )

        print(
            f'Instance-level eval log was successfully saved to {self.path} path.'
        )

    def _normalize_sample_id(self, sample_id: Any) -> str:
        return '' if sample_id is None else str(sample_id)

    def _parse_score_value(self, value: Any) -> Tuple[float | None, bool]:
        if isinstance(value, bool):
            return (1.0 if value else 0.0), True

        if isinstance(value, (int, float)):
            score = float(value)
            return score, score in {0.0, 1.0}

        if isinstance(value, str):
            normalized = value.strip()
            normalized_upper = normalized.upper()
            if normalized_upper == 'C':
                return 1.0, True
            if normalized_upper == 'I':
                return 0.0, True
            if normalized_upper == 'TRUE':
                return 1.0, True
            if normalized_upper == 'FALSE':
                return 0.0, True

            try:
                score = float(normalized)
            except (TypeError, ValueError):
                return None, False

            return score, score in {0.0, 1.0}

        return None, False

    def _build_reduction_lookups(
        self, reductions: List[EvalSampleReductions] | None
    ) -> Tuple[
        Dict[Tuple[str, str], Tuple[float, bool]],
        Dict[str, List[Tuple[float, bool]]],
    ]:
        reductions_by_sample_and_scorer: Dict[
            Tuple[str, str], Tuple[float, bool]
        ] = {}
        reductions_by_sample: Dict[str, List[Tuple[float, bool]]] = {}

        if not reductions:
            return reductions_by_sample_and_scorer, reductions_by_sample

        for reduction in reductions:
            scorer_name = self._normalize_sample_id(
                getattr(reduction, 'scorer', None)
            )
            reduced_samples = getattr(reduction, 'samples', None) or []

            for reduced_sample in reduced_samples:
                sample_id = self._normalize_sample_id(
                    getattr(reduced_sample, 'sample_id', None)
                )
                if not sample_id:
                    continue

                parsed_score, parsed_is_binary = self._parse_score_value(
                    getattr(reduced_sample, 'value', None)
                )
                if parsed_score is None:
                    continue

                reductions_by_sample[sample_id] = reductions_by_sample.get(
                    sample_id, []
                ) + [(parsed_score, parsed_is_binary)]

                if scorer_name:
                    reductions_by_sample_and_scorer[
                        (sample_id, scorer_name)
                    ] = (
                        parsed_score,
                        parsed_is_binary,
                    )

        return reductions_by_sample_and_scorer, reductions_by_sample

    def _resolve_evaluation_score(
        self,
        sample: EvalSample,
        reductions_by_sample_and_scorer: Dict[
            Tuple[str, str], Tuple[float, bool]
        ],
        reductions_by_sample: Dict[str, List[Tuple[float, bool]]],
        scorer_name: str | None = None,
        *,
        value_key: str | None = None,
        allow_reductions: bool = True,
    ) -> Tuple[float | None, str | None]:
        """Resolve one rollout row's score, preferring the rollout's own value.

        Returns ``(score, reason)``: the score, or ``None`` with the reason
        the log holds no usable score for this row.

        ``scorer_name`` is the scorer whose aggregate result this row joins to
        (with ``value_key`` naming the dictionary entry when the scorer returns
        a mapping of sub-scores). Each row represents one
        ``(sample_id, rollout_id)`` attempt, so
        ``sample.scores[scorer_name].value`` is preferred whenever it parses
        directly. ``reductions`` is only consulted as a fallback when the
        rollout's own score is missing or unparseable and ``allow_reductions``
        is true (single-epoch runs, never cross-epoch reductions). No score is
        inferred from the response.
        """
        sample_id = self._normalize_sample_id(getattr(sample, 'id', None))
        sample_scores = sample.scores or {}

        if scorer_name is not None:
            own_score = sample_scores.get(scorer_name)
            if own_score is not None:
                raw_value = getattr(own_score, 'value', None)
                if value_key is not None:
                    if isinstance(raw_value, dict) and value_key in raw_value:
                        leaf_value = raw_value[value_key]
                        parsed_score, _ = self._parse_score_value(leaf_value)
                        if parsed_score is not None:
                            return parsed_score, None
                        return None, (
                            f'scorer {scorer_name!r}[{value_key!r}] recorded '
                            f'{leaf_value!r}, which is not a numeric score'
                        )
                    return None, (
                        f'scorer {scorer_name!r} did not record a score for '
                        f'{value_key!r}'
                    )
                parsed_score, _ = self._parse_score_value(raw_value)
                if parsed_score is not None:
                    return parsed_score, None

            if allow_reductions:
                lookup_name = value_key or scorer_name
                matched = reductions_by_sample_and_scorer.get(
                    (sample_id, self._normalize_sample_id(lookup_name))
                )
                if matched is not None:
                    score, _ = matched
                    return score, None

            # Do not borrow another scorer's value when the row's own scorer
            # was present on the sample but could not be parsed.
            if scorer_name in sample_scores:
                value = getattr(sample_scores[scorer_name], 'value', None)
                return None, (
                    f'scorer {scorer_name!r} recorded {value!r}, which is not '
                    'a numeric score'
                )

        if sample_scores:
            for score in sample_scores.values():
                parsed_score, _ = self._parse_score_value(
                    getattr(score, 'value', None)
                )
                if parsed_score is not None:
                    return parsed_score, None

        if allow_reductions:
            if sample_scores:
                for candidate_name in sample_scores.keys():
                    scorer_key = self._normalize_sample_id(candidate_name)
                    matched = reductions_by_sample_and_scorer.get(
                        (sample_id, scorer_key)
                    )
                    if matched is not None:
                        score, _ = matched
                        return score, None

            sample_reduction_scores = reductions_by_sample.get(sample_id, [])
            unique_sample_reduction_scores = set(sample_reduction_scores)
            if len(unique_sample_reduction_scores) == 1:
                score, _ = unique_sample_reduction_scores.pop()
                return score, None

        if scorer_name is not None:
            return None, f'the log holds no score from scorer {scorer_name!r}'
        if sample_scores:
            recorded = ', '.join(
                f'{name!r} recorded {getattr(score, "value", None)!r}'
                for name, score in sample_scores.items()
            )
            return None, f'scorer {recorded}, which is not a numeric score'
        return None, 'the log holds no score for this sample'

    @staticmethod
    def _row_error(
        sample: EvalSample, unscored_reason: str | None
    ) -> str | None:
        """The sample's own error and, for an unscored row, why it has no score."""
        parts = []
        if sample.error:
            parts.append(f'{sample.error.message}\n{sample.error.traceback}')
        if unscored_reason:
            parts.append(f'No score: {unscored_reason}.')
        return '\n'.join(parts) or None

    @staticmethod
    def _raw_scorer_value(
        sample: EvalSample,
        scorer_name: str | None,
        unscored_reason: str | None,
        *,
        value_key: str | None = None,
    ) -> Dict[str, str]:
        """The scorer's value as recorded, for a row whose score is null."""
        scores = sample.scores or {}
        if not unscored_reason or not scores:
            return {}
        if scorer_name is None and len(scores) == 1:
            scorer_name = next(iter(scores))
        own = scores.get(scorer_name) if scorer_name is not None else None
        if own is None:
            return {}
        raw_value = getattr(own, 'value', None)
        if value_key is not None and isinstance(raw_value, dict):
            raw_value = raw_value.get(value_key)
        return {'scorer_value': json.dumps(raw_value, default=str)}

    def _scorer_emissions(
        self,
        sample: EvalSample,
        result_ids_by_scorer: Dict[str, List[str]],
    ) -> List[Tuple[str | None, str | None, str | None]]:
        """The (evaluation_result_id, scorer_name, value_key) rows one sample owes.

        The instance schema asks for one record per aggregate result a sample
        contributed to, so a sample graded by one scorer reporting three
        metrics produces three rows. Dictionary-valued scorers (e.g. a rubric
        scorer whose ``Score.value`` maps leaf names to numbers while Inspect
        aggregates each leaf as its own ``EvalScore``) emit one row per
        matching leaf key. When no aggregate result can be attributed, a single
        row carries no `evaluation_result_id`.
        """
        emissions: List[Tuple[str | None, str | None, str | None]] = []
        for scorer_name, score_obj in (sample.scores or {}).items():
            direct_ids = result_ids_by_scorer.get(scorer_name, [])
            if direct_ids:
                for result_id in direct_ids:
                    emissions.append((result_id, scorer_name, None))
                continue
            raw_value = getattr(score_obj, 'value', None)
            if isinstance(raw_value, dict):
                for leaf_key in raw_value:
                    for candidate in (leaf_key, f'{scorer_name}/{leaf_key}'):
                        leaf_ids = result_ids_by_scorer.get(candidate, [])
                        if leaf_ids:
                            for result_id in leaf_ids:
                                emissions.append(
                                    (result_id, scorer_name, leaf_key)
                                )
                            break

        return emissions or [(None, None, None)]

    def _response_from_output(
        self, sample: EvalSample
    ) -> Tuple[str, str | None]:
        """The model's own response text and reasoning trace for a sample."""
        if not sample.output.choices:
            # Samples with no model output (e.g. sandbox failures in
            # agentic evals) have `output.choices == []`. Treat this
            # as an empty response rather than crashing at choices[0].
            return '', None

        content = sample.output.choices[0].message.content
        if isinstance(content, list):
            return self._parse_content_with_reasoning(content)

        return content, None

    def _response_for_scorer(
        self,
        sample: EvalSample,
        scorer_name: str | None,
        model_response: str,
    ) -> str:
        """The answer text a row's own scorer graded, else the model output.

        Inspect scorers may restate the answer they graded (`answer`) or
        explain it (`explanation`), which is closer to what the score refers
        to than the raw model output.
        """
        if not sample.scores:
            return model_response

        if scorer_name is None:
            scores = list(sample.scores.values())
        else:
            own_score = sample.scores.get(scorer_name)
            scores = [own_score] if own_score is not None else []

        response = model_response
        for score in scores:
            if score.answer:
                response = score.answer
            elif score.explanation:
                response = score.explanation

        return response

    def convert_instance_level_logs(
        self,
        evaluation_name: str,
        model_id: str,
        samples: List[EvalSample],
        reductions: List[EvalSampleReductions] | None = None,
        result_ids_by_scorer: Dict[str, List[str]] | None = None,
        metric_names_by_result_id: Dict[str, str] | None = None,
    ) -> Tuple[str, int]:
        instance_level_logs: List[InstanceLevelEvaluationLog] = []
        emitted_metric_names: List[str | None] = []
        reductions_by_sample_and_scorer, reductions_by_sample = (
            self._build_reduction_lookups(reductions)
        )
        sample_id_counts: Dict[str, int] = {}
        has_non_first_epoch = False
        for sample in samples:
            sid = self._normalize_sample_id(getattr(sample, 'id', None))
            sample_id_counts[sid] = sample_id_counts.get(sid, 0) + 1
            epoch = getattr(sample, 'epoch', 1)
            if epoch is not None and epoch != 1:
                has_non_first_epoch = True
        result_ids_by_scorer = result_ids_by_scorer or {}
        metric_names_by_result_id = metric_names_by_result_id or {}

        for sample in samples:
            sample_id_norm = self._normalize_sample_id(
                getattr(sample, 'id', None)
            )
            allow_reductions = (
                not has_non_first_epoch
                and sample_id_counts.get(sample_id_norm, 0) <= 1
            )
            sample_input = Input(
                raw=self._serialize_input(sample.input),
                reference=(
                    [sample.target]
                    if isinstance(sample.target, str)
                    else list(sample.target)
                ),
                choices=sample.choices,
                formatted=None,
            )

            model_response, reasoning_trace = self._response_from_output(sample)

            interaction_type = InteractionType(
                classify_interaction_type(sample)
            )
            single_turn = interaction_type == InteractionType.single_turn

            token_usage = self._get_token_usage(sample.output.usage)

            if sample.total_time and sample.working_time:
                performance = Performance(
                    latency_ms=int(
                        (sample.total_time - sample.working_time) * 1000
                    ),
                    generation_time_ms=int(sample.working_time * 1000),
                )
            else:
                performance = None

            for result_id, scorer_name, value_key in self._scorer_emissions(
                sample, result_ids_by_scorer
            ):
                response = self._response_for_scorer(
                    sample, scorer_name, model_response
                )

                # A single-turn row keeps the text its scorer graded. A
                # multi-call row keeps the model's own final output, and none
                # when the sample ended without one; its transcript is its
                # row of the traces file.
                graded = response if single_turn else model_response
                if single_turn or graded:
                    sample_output = Output(
                        raw=[graded]
                        if isinstance(graded, str)
                        else list(graded),
                        reasoning_trace=[reasoning_trace]
                        if isinstance(reasoning_trace, str)
                        else reasoning_trace,
                    )
                else:
                    sample_output = None

                evaluation_score, unscored_reason = (
                    self._resolve_evaluation_score(
                        sample,
                        reductions_by_sample_and_scorer,
                        reductions_by_sample,
                        scorer_name,
                        value_key=value_key,
                        allow_reductions=allow_reductions,
                    )
                )

                evaluation = Evaluation(
                    score=evaluation_score,
                    num_turns=1 if single_turn else len(sample.messages),
                    tool_calls_count=0
                    if single_turn
                    else tool_call_count(sample),
                )

                answer_attribution: List[AnswerAttributionItem] = []

                instance_level_log = InstanceLevelEvaluationLog(
                    schema_version=SCHEMA_VERSION,
                    run_uuid=self.run_uuid,
                    evaluation_id=self.evaluation_id,
                    model_id=model_id,
                    evaluation_name=evaluation_name,
                    evaluation_result_id=result_id,
                    sample_id=str(sample.id),
                    sample_hash=sha256_string(
                        sample_input.raw + ''.join(sample_input.reference)
                    ),
                    rollout_id=str(sample.epoch),
                    interaction_type=interaction_type,
                    input=sample_input,
                    output=sample_output,
                    answer_attribution=answer_attribution,
                    evaluation=evaluation,
                    token_usage=token_usage,
                    performance=performance,
                    error=self._row_error(sample, unscored_reason),
                    metadata={
                        # `stop_reason` is documented as reflecting the first
                        # choice; guard against empty `choices` so it is only
                        # surfaced when a choice actually exists.
                        'stop_reason': str(sample.output.stop_reason)
                        if sample.output.choices and sample.output.stop_reason
                        else '',
                        'epoch': str(sample.epoch),
                        **self._raw_scorer_value(
                            sample,
                            scorer_name,
                            unscored_reason,
                            value_key=value_key,
                        ),
                    },
                )

                instance_level_logs.append(instance_level_log)
                metric_name = (
                    metric_names_by_result_id.get(result_id)
                    if result_id
                    else None
                )
                if not metric_name and result_id and ':' in result_id:
                    metric_name = result_id.rsplit(':', 1)[-1]
                if not metric_name or metric_name.lower() == 'mean':
                    metric_name = value_key or scorer_name
                emitted_metric_names.append(metric_name)

        self.item_score_type = infer_item_score_type(
            (log.evaluation.score for log in instance_level_logs),
            emitted_metric_names,
            ignore_dispersion_metrics=True,
        )
        self._save_json(instance_level_logs)

        return self.path, len(instance_level_logs)

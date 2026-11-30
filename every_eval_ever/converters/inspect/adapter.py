import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union
from urllib.parse import urlparse

_INSPECT_IMPORT_ERROR: Exception | None = None
try:
    from inspect_ai.log import (
        EvalDataset,
        EvalLog,
        EvalMetric,
        EvalResults,
        EvalSample,
        EvalSampleSummary,
        EvalScore,
        EvalSpec,
        EvalStats,
        list_eval_logs,
        read_eval_log,
        read_eval_log_sample,
        read_eval_log_sample_summaries,
    )
    from inspect_ai.log import EvalPlan as InspectEvalPlan
except (
    Exception
) as ex:  # pragma: no cover - exercised only when optional deps missing
    _INSPECT_IMPORT_ERROR = ex
    EvalDataset = EvalLog = EvalMetric = EvalResults = EvalSample = (
        EvalSampleSummary
    ) = EvalScore = EvalStats = EvalSpec = Any  # type: ignore[assignment]
    InspectEvalPlan = Any  # type: ignore[assignment]


def _require_inspect_dependencies() -> None:
    if _INSPECT_IMPORT_ERROR is not None:
        raise ImportError(
            'Inspect converter dependencies are missing. '
            "Install with: pip install 'every_eval_ever[inspect]'"
        ) from _INSPECT_IMPORT_ERROR


from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.converters.common.adapter import (
    AdapterMetadata,
    BaseEvaluationAdapter,
    SupportedLibrary,
)
from every_eval_ever.converters.common.error import AdapterError
from every_eval_ever.converters.common.metrics import (
    count_unknown_bounds,
    metric_config_fields,
)
from every_eval_ever.converters.common.utils import (
    convert_timestamp_to_unix_format,
    get_current_unix_timestamp,
    sha256_file,
)
from every_eval_ever.converters.inspect.instance_level_adapter import (
    InspectInstanceLevelDataAdapter,
    evaluation_result_id,
)
from every_eval_ever.converters.inspect.trajectory_adapter import (
    trajectory_rows,
)
from every_eval_ever.converters.inspect.utils import (
    INSPECT_HARNESS_ID,
    apply_supplemental_eval_details,
    extract_model_info_from_model_path,
    parse_supplemental_eval_details,
)
from every_eval_ever.eval_types import (
    DetailedEvaluationResults,
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    Format,
    GenerationArgs,
    GenerationConfig,
    HashAlgorithm,
    MetricConfig,
    ModelInfo,
    Sandbox,
    ScoreDetails,
    SourceDataHf,
    SourceDataPrivate,
    SourceMetadata,
    SourceType,
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers.details import (
    agentic_eval_details,
    llm_scoring_details,
    merge_details,
)
from every_eval_ever.helpers.io import (
    SourceConversionResult,
    SourceRecordFailure,
    datastore_output_dir,
    datastore_repo_file_path,
    require_uuid4,
)
from every_eval_ever.helpers.trajectories import stage_trajectories

logger = logging.getLogger(__name__)

# Inspect metrics that the schema carries inside `uncertainty` instead of as a
# score of their own. `var` is deliberately absent: there is no field for a
# variance, so dropping it as a score would lose the number.
_STDDEV_METRICS = frozenset({'std', 'stddev'})
# Inspect's `stderr` is the analytic standard error of the mean; its
# `bootstrap_stderr` resamples, which the schema records as the method.
_STDERR_METHODS = {'stderr': 'analytic', 'bootstrap_stderr': 'bootstrap'}
# When a scorer reports more than one, the analytic standard error of the mean
# is the primary; a bootstrap resample is kept alongside it, not in its place.
_STDERR_PREFERENCE = ('analytic', 'bootstrap')
_UNCERTAINTY_METRICS = _STDDEV_METRICS | frozenset(_STDERR_METHODS)


class InspectAIAdapter(BaseEvaluationAdapter):
    """
    Adapter for transforming evaluation outputs from the Inspect AI library into the unified schema format.
    """

    def __init__(self, strict_validation: bool = True):
        _require_inspect_dependencies()
        super().__init__(strict_validation)

    @property
    def metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name='InspectAdapter',
            version='0.0.1',
            description='Adapter for transforming Inspect evaluation outputs to unified schema format',
        )

    @property
    def supported_library(self) -> SupportedLibrary:
        return SupportedLibrary.INSPECT_AI

    @staticmethod
    def _unselected_stderr_details(
        stderr_by_method: dict[str, EvalMetric],
        primary_method: str | None,
    ) -> dict[str, str]:
        """Preserve any standard error the primary is not.

        Choosing the analytic value for ``standard_error`` should not discard
        the bootstrap number Inspect also computed; the schema carries one
        standard error, so the rest — its value and any parameters it names,
        such as the resample count — is kept in the score's string details.
        """
        details: dict[str, str] = {}
        for method, metric in stderr_by_method.items():
            if method == primary_method:
                continue
            details[metric.name] = str(metric.value)
            params = getattr(metric, 'params', None)
            if isinstance(params, dict) and params:
                details[f'{metric.name}_params'] = json.dumps(
                    params, sort_keys=True, default=str
                )
        return details

    def _extract_uncertainty(
        self,
        stderr_value: float | None,
        stderr_method: str | None,
        stddev_value: float | None,
        num_samples: int | None,
    ) -> Uncertainty | None:
        if stderr_value is None and stddev_value is None and not num_samples:
            return None
        return Uncertainty(
            # A standard error of exactly 0.0 is what a task every sample
            # scores identically reports, so it is a value, not an absence.
            standard_error=StandardError(
                value=stderr_value, method=stderr_method
            )
            if stderr_value is not None
            else None,
            standard_deviation=stddev_value,
            num_samples=num_samples,
        )

    @staticmethod
    def _metric_config(
        scorer_name: str,
        metric_name: str,
        llm_grader: dict[str, str] | None,
    ) -> MetricConfig:
        fields = metric_config_fields(metric_name, harness=INSPECT_HARNESS_ID)
        additional_details = merge_details(
            fields.pop('additional_details', None), llm_grader
        )
        return MetricConfig(
            evaluation_description=f'{metric_name} from scorer {scorer_name}',
            metric_name=metric_name,
            additional_details=additional_details,
            **fields,
        )

    def _build_evaluation_result(
        self,
        evaluation_task_name: str,
        scorer_name: str,
        metric_info: EvalMetric,
        llm_grader: dict[str, str] | None,
        source_data: SourceDataHf,
        evaluation_timestamp: str,
        generation_config: GenerationConfig,
        stderr_value: float | None = None,
        stderr_method: str | None = None,
        stderr_extra: dict[str, str] | None = None,
        stddev_value: float | None = None,
        num_samples: int | None = None,
    ) -> EvaluationResult:
        return EvaluationResult(
            evaluation_result_id=evaluation_result_id(
                scorer_name, metric_info.name
            ),
            evaluation_name=evaluation_task_name,
            source_data=source_data,
            evaluation_results_timestamp=evaluation_timestamp,
            metric_config=self._metric_config(
                scorer_name, metric_info.name, llm_grader
            ),
            score_details=ScoreDetails(
                score=metric_info.value,
                additional_details=stderr_extra or None,
                uncertainty=self._extract_uncertainty(
                    stderr_value, stderr_method, stddev_value, num_samples
                ),
            ),
            generation_config=generation_config,
        )

    def _extract_evaluation_results(
        self,
        evaluation_task_name: str,
        scores: List[EvalScore],
        source_data: SourceDataHf,
        generation_config: GenerationConfig,
        num_samples: int,
        timestamp: str,
    ) -> Tuple[List[EvaluationResult], Dict[str, List[str]]]:
        """Convert Inspect's per-scorer metrics into aggregate results.

        Returns the results plus a scorer name -> `evaluation_result_id` map,
        which the instance-level converter needs to emit one row per aggregate
        result a sample contributed to.
        """
        results: List[EvaluationResult] = []
        result_ids_by_scorer: Dict[str, List[str]] = {}

        for scorer in scores:
            llm_grader = None
            if scorer.params and scorer.params.get('grader_model'):
                llm_grader = llm_scoring_details(
                    [
                        {
                            'model_info': extract_model_info_from_model_path(
                                self._safe_get(
                                    scorer.params.get('grader_model'), 'model'
                                )
                            )
                        }
                    ],
                    self._safe_get(scorer.params, 'grader_template'),
                )

            # A scorer can report the analytic stderr and a bootstrap resample
            # of the same score. Prefer the analytic standard error of the mean;
            # keep whichever is not chosen (with any parameters it carries) in
            # the score's details, rather than letting dict order decide which
            # survives and silently dropping the other.
            stderr_by_method = {
                _STDERR_METHODS[m.name]: m
                for m in scorer.metrics.values()
                if m.name in _STDERR_METHODS
            }
            primary_method = next(
                (
                    method
                    for method in _STDERR_PREFERENCE
                    if method in stderr_by_method
                ),
                None,
            )
            stderr_value = (
                stderr_by_method[primary_method].value
                if primary_method is not None
                else None
            )
            stderr_method = primary_method
            stderr_extra = self._unselected_stderr_details(
                stderr_by_method, primary_method
            )

            stddev_value = next(
                (
                    m.value
                    for m in scorer.metrics.values()
                    if m.name in _STDDEV_METRICS
                ),
                None,
            )

            # Inspect computes a scorer's metrics over the samples it could
            # score, and states how many those were. The run-wide count includes
            # the samples this scorer returned no value for, and is what a log
            # from before Inspect reported this per scorer leaves us with.
            scored_samples = (
                getattr(scorer, 'scored_samples', None) or num_samples
            )

            # Inspect reports dispersion as a metric of the scorer, and the
            # schema carries it on the score it describes rather than beside it.
            # Emitting it as its own score as well would repeat the number and
            # claim a direction ("a higher standard deviation is better") that
            # does not apply to it. It stays a score when it is the only thing
            # the scorer reported, so that a run is never left with none.
            scored_metrics = [
                metric_info
                for metric_info in scorer.metrics.values()
                if metric_info.name not in _UNCERTAINTY_METRICS
            ] or list(scorer.metrics.values())

            for metric_info in scored_metrics:
                scorer_name = scorer.name or scorer.scorer
                # A dispersion metric that had to stay a score is the value of
                # this result, so repeating it as the result's own uncertainty
                # would state the same number twice.
                describes_itself = metric_info.name in _UNCERTAINTY_METRICS

                result = self._build_evaluation_result(
                    evaluation_task_name=evaluation_task_name,
                    scorer_name=scorer_name,
                    metric_info=metric_info,
                    llm_grader=llm_grader,
                    source_data=source_data,
                    evaluation_timestamp=timestamp,
                    generation_config=generation_config,
                    stderr_value=None if describes_itself else stderr_value,
                    stderr_method=None if describes_itself else stderr_method,
                    stderr_extra=None if describes_itself else stderr_extra,
                    stddev_value=None if describes_itself else stddev_value,
                    num_samples=scored_samples,
                )
                results.append(result)

                if scorer_name and result.evaluation_result_id:
                    result_ids_by_scorer.setdefault(scorer_name, []).append(
                        result.evaluation_result_id
                    )

        return results, result_ids_by_scorer

    # A HuggingFace repo identifier: exactly `namespace/name` with no
    # extra path segments, schemes, or path-unsafe prefixes. We use an
    # allowlist regex because the set of "real HF repos" is much easier
    # to characterize precisely than the set of "local paths".
    _HF_REPO_RE = re.compile(r'^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$')

    @classmethod
    def _looks_like_local_path(cls, location: str | None) -> bool:
        """Heuristic: is `dataset.location` a local filesystem path rather
        than a HuggingFace repo identifier?

        A valid HF repo is exactly `namespace/name`. Anything else —
        absolute/relative paths (`/`, `./`, `../`, `~`), Windows drive
        letters, URL schemes (`file://`, `http://`), three-or-more
        segment paths (e.g. `inspect_evals/gaia_dataset/GAIA` from older
        Inspect versions), or plain single words — we treat as local.
        """
        if not location:
            return False
        return not cls._HF_REPO_RE.match(location)

    def _extract_source_data(
        self, dataset: EvalDataset, task_name: str
    ) -> SourceDataHf | SourceDataPrivate:
        sample_ids = (
            [str(sid) for sid in dataset.sample_ids]
            if dataset.sample_ids is not None
            else None
        )

        if self._looks_like_local_path(dataset.location):
            # dataset.location is not a valid HF repo identifier: it may
            # be an absolute filesystem path (e.g. a cached HF dataset
            # or a benchmark's bundled challenges directory) or some
            # other non-HF reference. We can't claim this is an HF
            # dataset, and `dataset.name` is often an internal filename
            # that doesn't identify the benchmark (e.g. 'challenges' for
            # cyberseceval_2 vulnerability_exploit, 'ic_ctf' for
            # gdm_intercode_ctf). Use the canonical inspect_evals task
            # name as `dataset_name`, and preserve the harness-provided
            # `dataset.name` and `dataset.location` in
            # `additional_details` for anyone who needs the raw values.
            dataset_name = (
                task_name.split('/')[-1]
                if task_name
                else (dataset.name.split('/')[-1] if dataset.name else '')
            )
            additional_details: dict[str, str] = {
                'shuffled': str(dataset.shuffled),
            }
            if dataset.location:
                additional_details['inspect_dataset_location'] = str(
                    dataset.location
                )
            if dataset.name:
                additional_details['inspect_dataset_name'] = dataset.name
            if dataset.samples is not None:
                additional_details['samples_number'] = str(dataset.samples)
            if sample_ids is not None:
                additional_details['sample_ids'] = ','.join(sample_ids)
            return SourceDataPrivate(
                source_type='other',
                dataset_name=dataset_name,
                additional_details=additional_details,
            )

        # Real HF dataset: trust `dataset.name` as the benchmark
        # identifier. When the harness sets it to the full repo id
        # (e.g. `bigbio/pubmed_qa`), take the final path segment.
        dataset_name = (
            dataset.name.split('/')[-1]
            if dataset.name
            else task_name.split('/')[-1]
        )
        return SourceDataHf(  # TODO add hf_split
            source_type='hf_dataset',
            dataset_name=dataset_name,
            hf_repo=dataset.location,
            samples_number=dataset.samples,
            sample_ids=sample_ids,
            additional_details={'shuffled': str(dataset.shuffled)},
        )

    def _safe_get(self, obj: Any, field: str):
        cur = obj

        if cur is None:
            return None

        if isinstance(cur, dict):
            cur = cur.get(field)
        else:
            cur = getattr(cur, field, None)

        return cur

    def _extract_available_tools(
        self, eval_plan: InspectEvalPlan
    ) -> List[dict[str, Any]]:
        """Extracts and flattens tools from the evaluation plan steps."""

        tools_in_plan_steps = [
            step.params.get('tools', [])
            for step in eval_plan.steps
            if step.solver == 'use_tools'
        ]

        return [
            {
                'name': self._safe_get(tool, 'name'),
                'description': self._safe_get(tool, 'description'),
                'parameters': (
                    {str(k): json.dumps(v) for k, v in raw_params.items()}
                    if (raw_params := self._safe_get(tool, 'params'))
                    and isinstance(raw_params, dict)
                    else None
                ),
            }
            for tool_list in tools_in_plan_steps
            if isinstance(tool_list, list) and tool_list
            for tool in tool_list[0]
        ]

    def _extract_prompt_template(self, plan: InspectEvalPlan) -> str | None:
        for step in plan.steps:
            if step.solver == 'prompt_template':
                return self._safe_get(step.params, 'template')

        return None

    def _extract_generation_config(
        self, spec: EvalSpec, inspect_plan: InspectEvalPlan
    ) -> GenerationConfig:
        eval_config = spec.model_generate_config
        eval_generation_config = {
            gen_config: json.dumps(value)
            for gen_config, value in vars(eval_config).items()
            if value is not None
        }
        eval_sandbox = spec.task_args.get('sandbox', None)
        if eval_sandbox and not isinstance(eval_sandbox, list):
            eval_sandbox = [eval_sandbox]
        sandbox_type, sandbox_config = ((eval_sandbox or []) + [None, None])[:2]

        eval_plan = {
            'name': inspect_plan.name,
            'steps': [
                json.dumps(
                    step.model_dump()
                    if hasattr(step, 'model_dump')
                    else vars(step)
                )
                for step in inspect_plan.steps
            ],
            'config': {
                str(k): json.dumps(v)
                for k, v in inspect_plan.config.model_dump().items()
                if v is not None
            },
        }

        eval_limits = {
            'time_limit': spec.config.time_limit,
            'message_limit': spec.config.message_limit,
            'token_limit': spec.config.token_limit,
        }

        max_attempts = (
            spec.task_args.get('max_attempts') or eval_config.max_retries
        )  # TODO not sure if max_attempts == max_retries in this case

        reasoning = (
            True
            if eval_config.reasoning_effort
            and eval_config.reasoning_effort.lower() != 'none'
            else False
        )

        available_tools = self._extract_available_tools(inspect_plan)

        generation_args = GenerationArgs(
            temperature=eval_config.temperature,
            top_p=eval_config.top_p,
            top_k=eval_config.top_k,
            max_tokens=eval_config.max_tokens,
            reasoning=reasoning,
            reasoning_effort=eval_config.reasoning_effort,
            verbosity=getattr(eval_config, 'verbosity', None),
            max_reasoning_tokens=eval_config.reasoning_tokens,
            prompt_template=self._extract_prompt_template(inspect_plan),
            sandbox=Sandbox(type=sandbox_type, config=sandbox_config),
            max_attempts=max_attempts,
        )

        return GenerationConfig(
            generation_args=generation_args,
            additional_details=merge_details(
                eval_generation_config,
                agentic_eval_details(
                    available_tools=available_tools,
                    eval_plan=eval_plan,
                    eval_limits=eval_limits,
                ),
            ),
        )

    def _extract_library_version(self, packages: Dict[str, str]) -> str:
        parts = [
            f'{name}:{version}' for name, version in packages.items() if version
        ]
        return ','.join(parts)

    def transform_from_directory(
        self, dir_path: Union[str, Path], metadata_args: Dict[str, Any] = None
    ) -> List[EvaluationLog]:
        result = self.transform_from_directory_result(dir_path, metadata_args)
        result.raise_if_incomplete()
        return [log for log, _ in result.records]

    def transform_from_directory_result(
        self, dir_path: Union[str, Path], metadata_args: Dict[str, Any] = None
    ) -> SourceConversionResult[tuple[EvaluationLog, str | None]]:
        """Convert every Inspect log while retaining per-file failures."""
        metadata_args = metadata_args or {}

        if isinstance(dir_path, str):
            dir_path = Path(dir_path)

        if not dir_path.exists():
            raise FileNotFoundError(
                f'Directory path {dir_path} does not exist!'
            )

        log_paths: List[Path] = sorted(
            list_eval_logs(dir_path.absolute().as_posix()),
            key=lambda path: path.name,
        )
        file_uuids = metadata_args.get('file_uuids')
        writes_samples = bool(metadata_args.get('parent_eval_output_dir'))
        if not log_paths:
            raise AdapterError(
                f'No Inspect evaluation logs found in directory {dir_path}'
            )
        if writes_samples and (
            not isinstance(file_uuids, list)
            or len(file_uuids) != len(log_paths)
        ):
            raise AdapterError(
                'metadata_args["file_uuids"] must contain exactly one UUID '
                f'for each Inspect log ({len(log_paths)} required)'
            )
        transformed_logs: list[tuple[EvaluationLog, str | None]] = []
        failures: list[SourceRecordFailure] = []
        for idx, log_path in enumerate(log_paths):
            per_log_metadata_args = dict(metadata_args)
            file_uuid = None
            try:
                if writes_samples:
                    file_uuid = require_uuid4(
                        file_uuids[idx],
                        f'file_uuids[{idx}]',
                    )
                    per_log_metadata_args['file_uuid'] = file_uuid
                transformed_logs.append(
                    (
                        self.transform_from_file(
                            urlparse(log_path.name).path,
                            per_log_metadata_args,
                        ),
                        file_uuid,
                    )
                )
            except Exception as exc:
                failures.append(
                    SourceRecordFailure(
                        source_ref=str(log_path),
                        reason=str(exc),
                        source_record={'path': str(log_path)},
                    )
                )

        return SourceConversionResult(
            source_name=f'Inspect logs under {dir_path}',
            total_records=len(log_paths),
            records=transformed_logs,
            failures=failures,
        )

    def transform_from_file(
        self,
        file_path: Union[str, Path],
        metadata_args: Dict[str, Any] = None,
        header_only: bool = False,
    ) -> Union[EvaluationLog, List[EvaluationLog]]:
        metadata_args = metadata_args or {}

        if not os.path.exists(file_path):
            raise FileNotFoundError(f'File path {file_path} does not exists!')

        try:
            file_path = (
                Path(file_path) if isinstance(file_path, str) else file_path
            )
            eval_data: Tuple[
                EvalLog, List[EvalSampleSummary], EvalSample | None
            ] = self._load_file(file_path, header_only=header_only)
            return self.transform(eval_data, metadata_args)
        except AdapterError as e:
            raise e
        except Exception as e:
            raise AdapterError(
                f'Failed to load file {file_path}: {str(e)} for InspectAIAdapter'
            )

    def _transform_single(
        self,
        raw_data: Tuple[EvalLog, List[EvalSampleSummary], EvalSample | None],
        metadata_args: Dict[str, Any],
    ) -> EvaluationLog:
        metadata_args = metadata_args or {}

        raw_eval_log, sample_summaries, single_sample = raw_data
        eval_spec: EvalSpec = raw_eval_log.eval
        eval_stats: EvalStats = raw_eval_log.stats

        evaluation_timestamp = eval_stats.started_at or eval_spec.created
        evaluation_unix_timestamp = convert_timestamp_to_unix_format(
            evaluation_timestamp
        )
        retrieved_unix_timestamp = get_current_unix_timestamp()

        if not evaluation_unix_timestamp:
            evaluation_unix_timestamp = retrieved_unix_timestamp

        library_version = self._extract_library_version(eval_spec.packages)
        eval_library = EvalLibrary(
            name=metadata_args.get('eval_library_name', 'inspect_ai'),
            version=library_version
            or metadata_args.get('eval_library_version', 'unknown'),
        )

        evaluator_relationship = metadata_args.get(
            'evaluator_relationship', EvaluatorRelationship.third_party
        )
        if isinstance(evaluator_relationship, str):
            evaluator_relationship = EvaluatorRelationship(
                evaluator_relationship
            )

        source_data = self._extract_source_data(
            eval_spec.dataset, eval_spec.task
        )

        model_path = eval_spec.model

        single_sample = (
            raw_eval_log.samples[0] if raw_eval_log.samples else single_sample
        )

        if single_sample:
            detailed_model_name = single_sample.output.model

            if '/' in model_path:
                prefix, rest = model_path.split('/', 1)

                if rest != detailed_model_name:
                    model_path = f'{prefix}/{detailed_model_name}'
                else:
                    model_path = f'{prefix}/{rest}'
            else:
                model_path = detailed_model_name

        model_info: ModelInfo = extract_model_info_from_model_path(model_path)

        generation_config = self._extract_generation_config(
            eval_spec, raw_eval_log.plan
        )

        results: EvalResults | None = raw_eval_log.results

        # The scores were computed over the samples that completed, which the
        # results header states. `raw_eval_log.samples` is only populated when
        # the log was read with its samples, so its length is a fallback: for a
        # header-only log it is 0, which would understate every score's
        # num_samples rather than leave it unstated.
        num_samples = (
            results.completed_samples or results.total_samples
            if results
            else None
        ) or (len(raw_eval_log.samples) if raw_eval_log.samples else None)

        evaluation_task_name = eval_spec.task_display_name or eval_spec.task

        evaluation_results, result_ids_by_scorer = (
            self._extract_evaluation_results(
                evaluation_task_name,
                results.scores if results else [],
                source_data,
                generation_config,
                num_samples,
                evaluation_unix_timestamp,
            )
            if results and results.scores
            else ([], {})
        )

        supplemental_eval_details = parse_supplemental_eval_details(
            metadata_args.get('supplemental_eval_details')
        )

        apply_supplemental_eval_details(
            model_info=model_info,
            evaluation_results=evaluation_results,
            supplemental_eval_details=supplemental_eval_details,
        )

        # Built here rather than beside `eval_library` because the count needs
        # the finished results, including anything a supplement replaced.
        unknown_bounds_count = count_unknown_bounds(
            result.metric_config for result in evaluation_results
        )
        source_metadata = SourceMetadata(
            source_name='inspect_ai',
            source_type=SourceType.evaluation_run,
            source_organization_name=metadata_args.get(
                'source_organization_name', 'unknown'
            ),
            source_organization_url=metadata_args.get(
                'source_organization_url'
            ),
            source_organization_logo_url=metadata_args.get(
                'source_organization_logo_url'
            ),
            evaluator_relationship=evaluator_relationship,
            additional_details=(
                {'metrics_with_unknown_bounds': str(unknown_bounds_count)}
                if unknown_bounds_count
                else None
            ),
        )

        evaluation_id = f'{source_data.dataset_name}/{model_path.replace("/", "_")}/{evaluation_unix_timestamp}'

        detailed_trajectories = None
        parent_eval_output_dir = metadata_args.get('parent_eval_output_dir')
        if raw_eval_log.samples and parent_eval_output_dir:
            file_uuid = require_uuid4(
                metadata_args.get('file_uuid'),
                "metadata_args['file_uuid']",
            )
            evaluation_dir = datastore_output_dir(
                parent_eval_output_dir,
                source_data.dataset_name,
                model_info.id,
                model_info.developer,
            ).as_posix()
            # The aggregate `evaluation_id` is the foreign key consumers
            # use to join instance-level records back to the aggregate,
            # so pass it through verbatim. The file basename is a
            # separate, filesystem-safe identifier since the aggregate
            # id contains slashes and other path-unsafe characters.
            file_basename = f'{file_uuid}_samples'

            metric_names_by_result_id = {
                result.evaluation_result_id: result.metric_config.metric_name
                for result in evaluation_results
                if result.evaluation_result_id
                and result.metric_config.metric_name
            }
            instance_adapter = InspectInstanceLevelDataAdapter(
                evaluation_id=evaluation_id,
                file_basename=file_basename,
                format=Format.jsonl.value,
                hash_algorithm=HashAlgorithm.sha256.value,
                evaluation_dir=evaluation_dir,
            )
            instance_level_log_path, instance_level_rows_number = (
                instance_adapter.convert_instance_level_logs(
                    evaluation_task_name,
                    model_info.id,
                    raw_eval_log.samples,
                    getattr(raw_eval_log, 'reductions', None),
                    result_ids_by_scorer,
                    metric_names_by_result_id,
                )
            )

            detailed_evaluation_results = DetailedEvaluationResults(
                format=Format.jsonl,
                file_path=datastore_repo_file_path(
                    source_data.dataset_name,
                    model_info.id,
                    model_info.developer,
                    Path(instance_level_log_path).name,
                ),
                item_score_type=instance_adapter.item_score_type,
                hash_algorithm=HashAlgorithm.sha256.value,
                checksum=sha256_file(instance_level_log_path),
                total_rows=instance_level_rows_number,
            )
            # One row per agentic sample; a log with none gets no file.
            detailed_trajectories = stage_trajectories(
                trajectory_rows(
                    raw_eval_log.samples,
                    evaluation_id=evaluation_id,
                    evaluation_name=evaluation_task_name,
                    model_id=model_info.id,
                    agent_name=eval_spec.solver or raw_eval_log.plan.name,
                    agent_version='unknown',
                    default_model=eval_spec.model,
                    agent_extra={
                        'eval_library': eval_library.name,
                        'eval_library_version': eval_library.version,
                    },
                    scorer_emissions=lambda sample: (
                        instance_adapter._scorer_emissions(
                            sample, result_ids_by_scorer
                        )
                    ),
                    parse_score=lambda value: (
                        instance_adapter._parse_score_value(value)[0]
                    ),
                ),
                staged_output_dir=parent_eval_output_dir,
                collection=source_data.dataset_name,
                model_id=model_info.id,
                developer=model_info.developer,
                file_uuid=file_uuid,
            )
        else:
            detailed_evaluation_results = None

        return EvaluationLog(
            schema_version=SCHEMA_VERSION,
            evaluation_id=evaluation_id,
            evaluation_timestamp=evaluation_unix_timestamp,
            retrieved_timestamp=retrieved_unix_timestamp,
            source_metadata=source_metadata,
            eval_library=eval_library,
            model_info=model_info,
            evaluation_results=evaluation_results,
            detailed_evaluation_results=detailed_evaluation_results,
            detailed_trajectories=detailed_trajectories,
        )

    def _load_file(
        self, file_path, header_only=False
    ) -> Tuple[EvalLog, List[EvalSampleSummary], EvalSample | None]:
        log = read_eval_log(file_path, header_only=header_only)
        if header_only:
            summaries = read_eval_log_sample_summaries(file_path)
            first_sample = (
                read_eval_log_sample(
                    file_path, summaries[0].id, summaries[0].epoch
                )
                if summaries
                else None
            )
        else:
            summaries = []
            first_sample = None

        return log, summaries, first_sample

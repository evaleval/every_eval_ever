"""Adapter for converting sayf-eval results records to every_eval_ever format.

sayf-eval writes a canonical *results record* per run
(``<output_dir>/results/<model>/results_<ts>.json``) that embeds the full
pipeline configuration (decoding params, ``<think>`` handling, denominator
policy, judge model) next to the per-task metrics, plus declared per-task dataset
provenance (``task_sources``). This adapter maps that record onto the Every Eval
Ever schema: **one EvaluationLog per task**, with each task's metrics
(accuracy, plus CVSS MAD for VSP / micro-F1 for ATE) as ``evaluation_results``.

Aggregate-only: the record carries no prompt/gold/response text, and this adapter
never produces instance-level ``_samples.jsonl`` — matching sayf-eval's dual-use
security posture (item text stays private).
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.converters.common.adapter import (
    AdapterMetadata,
    BaseEvaluationAdapter,
    SupportedLibrary,
)
from every_eval_ever.converters.common.utils import (
    convert_timestamp_to_unix_format,
    get_current_unix_timestamp,
)
from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    GenerationArgs,
    GenerationConfig,
    InferenceEngine,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataHf,
    SourceDataPrivate,
    SourceDataUrl,
    SourceMetadata,
    SourceType,
)
from every_eval_ever.helpers.details import llm_scoring_details, merge_details
from every_eval_ever.helpers.developer import developer_for, get_developer
from every_eval_ever.helpers.io import (
    SourceConversionResult,
    SourceRecordFailure,
)

# sayf-eval methodology paper, attached to every record's source_metadata so a
# consumer can route back to the methodology behind the numbers. arXiv landing
# page (not the PDF), matching the rest of the repo.
_PAPER_URL = 'https://arxiv.org/abs/2609.08765'

# API providers whose weights are not publicly available. Best-effort; anything
# else is recorded as "unknown" rather than guessed.
_CLOSED_PROVIDERS = {
    'openai',
    'anthropic',
    'azure',
    'gemini',
    'google',
    'vertex_ai',
    'xai',
    'bedrock',
    'cohere',
    'mistral',
}

# litellm transport prefixes stripped from a local model string to recover the
# real (HuggingFace-style) model id, e.g. "hosted_vllm/Qwen/Qwen3-8B" -> "Qwen/Qwen3-8B".
_LOCAL_PREFIXES = ('hosted_vllm/', 'openai/')

# litellm providers that are a vendor's own API, so the vendor developed any
# model served through it that the name does not attribute otherwise.
_FIRST_PARTY_PROVIDERS = {
    'openai': 'openai',
    'anthropic': 'anthropic',
    'gemini': 'google',
    'xai': 'xai',
    'cohere': 'cohere',
    'mistral': 'mistralai',
    'deepseek': 'deepseek',
}

# A provider routing tag on the model name (``:free``, ``:nitro``).
_ROUTING_TAG = re.compile(r'^(?P<model>.+?):(?P<tag>[A-Za-z][A-Za-z0-9._-]*)$')

# Namespace of the metric ids the registry does not carry.
_HARNESS_ID = 'sayf_eval'

# Secondary per-task metrics beyond accuracy, keyed by the record's metric name.
# (metric_id, metric_name, metric_kind, metric_unit, lower_is_better, min, max, description)
_SECONDARY_METRICS = [
    (
        'mad',
        f'{_HARNESS_ID}.cvss_mad',
        'CVSS MAD',
        'mae',
        'points',
        True,
        0.0,
        10.0,
        'Mean absolute difference between predicted and gold CVSS v3.1 base scores (0 identical, 10 worst).',
    ),
    (
        'f1',
        f'{_HARNESS_ID}.f1_micro',
        'Micro-F1',
        'f1',
        'proportion',
        False,
        0.0,
        1.0,
        'Micro-averaged F1 over parent MITRE ATT&CK technique IDs.',
    ),
]


class SayfEvalAdapter(BaseEvaluationAdapter):
    """Converts a sayf-eval results record to every_eval_ever format."""

    @property
    def metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name='sayf-eval-adapter',
            version='0.1.0',
            supported_library_versions=['0.1.*'],
            description='Converts sayf-eval results records (aggregate scores + pipeline/judge config) to every_eval_ever format',
        )

    @property
    def supported_library(self) -> SupportedLibrary:
        return SupportedLibrary.CUSTOM

    # -- model / judge -------------------------------------------------------

    def _build_model_info(
        self, m: Dict[str, Any], require_developer: bool = True
    ) -> ModelInfo:
        """Map a sayf-eval ModelInfo dict {name, provider, base_url} to EEE ModelInfo.

        ``id`` drops the litellm provider prefix and any ``:tag`` (kept as
        ``additional_details.routing``); ``developer`` is the registry org of
        the id's namespace. A model no evidence attributes raises
        ``ValueError``, unless ``require_developer`` is false (the judge),
        where the developer is left unset.
        """
        name = m.get('name', '') or ''
        provider = (m.get('provider') or '').lower()
        base_url = m.get('base_url')
        is_local = bool(base_url) or provider.startswith('hosted_vllm')

        ident = name
        if is_local:
            for pref in _LOCAL_PREFIXES:
                if ident.startswith(pref):
                    ident = ident[len(pref) :]
                    break
        elif provider and ident.lower().startswith(f'{provider}/'):
            ident = ident[len(provider) + 1 :]
        routing = None
        if match := _ROUTING_TAG.match(ident):
            ident, routing = match.group('model'), match.group('tag')

        if '/' in ident:
            namespace = ident.split('/')[0]
        else:
            namespace = get_developer(ident)
            if namespace == 'unknown' and not is_local:
                namespace = _FIRST_PARTY_PROVIDERS.get(provider, 'unknown')
            if namespace != 'unknown':
                ident = f'{namespace}/{ident}'
        if namespace == 'unknown':
            if require_developer:
                raise ValueError(
                    f'Cannot determine the developer of model {name!r} '
                    f'(provider {provider or "unset"!r})'
                )
            namespace = None
        developer = developer_for(namespace) if namespace else None

        inference_platform = None
        inference_engine = None
        if is_local:
            deployment_type = 'self_deployed'
            model_availability = 'open_weights'
            inference_engine = InferenceEngine(name='vllm', version=None)
        else:
            deployment_type = 'externally_managed'
            model_availability = (
                'closed_weights' if provider in _CLOSED_PROVIDERS else 'unknown'
            )
            inference_platform = provider or None

        additional_details = {
            'deployment_type': deployment_type,
            'model_availability': model_availability,
        }
        if routing:
            additional_details['routing'] = routing
        return ModelInfo(
            name=name,
            id=ident,
            developer=developer,
            inference_platform=inference_platform,
            inference_engine=inference_engine,
            additional_details=additional_details,
        )

    def _build_llm_scoring(
        self, record: Dict[str, Any], task: str, judge_info: ModelInfo
    ) -> Optional[Dict[str, str]]:
        """Build the llm_scoring detail only when the record carries the real judge prompt.

        We never fabricate a prompt: if the source did not record the actual
        template for this task, return None; the judge model is then recorded in
        the metric's ``additional_details`` instead (see _build_evaluation_results).
        """
        template = (record.get('judge_prompt_templates') or {}).get(task)
        if not template:
            return None
        return llm_scoring_details(
            [{'model_info': judge_info}],
            template,
        )

    # -- source data ---------------------------------------------------------

    def _build_source_data(self, task: str, src: Optional[Dict[str, Any]]):
        """Map a task's declared provenance to an EEE source_data variant.

        ``dataset_name`` keeps the upstream dataset name (provenance, e.g.
        "CTI-Bench MCQ"); datastore routing is handled separately by an explicit
        collection override at publish time, not by overwriting this field.
        """
        src = src or {}
        name = src.get('dataset_name') or task
        stype = src.get('type', 'other')

        if stype == 'hf_dataset':
            extra = (
                {'subset': str(src['subset'])} if src.get('subset') else None
            )
            return SourceDataHf(
                dataset_name=name,
                source_type='hf_dataset',
                hf_repo=src.get('hf_repo'),
                hf_split=src.get('split'),
                additional_details=extra,
            )
        if stype == 'url' and src.get('url'):
            return SourceDataUrl(
                dataset_name=name,
                source_type='url',
                url=list(src['url']),
            )
        return SourceDataPrivate(
            dataset_name=name,
            source_type='other',
        )

    # -- generation config ---------------------------------------------------

    def _build_generation_config(
        self, record: Dict[str, Any]
    ) -> GenerationConfig:
        pipeline = record.get('pipeline', {})
        override = pipeline.get('max_tokens_override')
        args = GenerationArgs(
            temperature=pipeline.get('temperature'),
            top_p=pipeline.get('top_p'),
            max_tokens=override if isinstance(override, int) else None,
        )
        # Everything GenerationArgs forbids goes into additional_details (strings).
        additional: Dict[str, str] = {}
        if pipeline.get('seed') is not None:
            additional['seed'] = str(pipeline['seed'])
        if pipeline.get('answer_stop'):
            additional['answer_stop'] = json.dumps(pipeline['answer_stop'])
        for key in ('max_tokens', 'think_handling', 'denominator_policy'):
            if pipeline.get(key):
                # 'max_tokens' here is sayf-eval's budget *policy* string.
                out_key = 'max_tokens_policy' if key == 'max_tokens' else key
                additional[out_key] = str(pipeline[key])
        return GenerationConfig(
            generation_args=args,
            additional_details=additional or None,
        )

    # -- evaluation results --------------------------------------------------

    def _build_evaluation_results(
        self,
        task: str,
        metrics: Dict[str, Any],
        source_data,
        llm_scoring: Optional[Dict[str, str]],
        gen_config: GenerationConfig,
        judge_id: Optional[str],
    ) -> List[EvaluationResult]:
        results: List[EvaluationResult] = []
        # When no real judge prompt is available (llm_scoring is None), still
        # record which model judged, without fabricating a prompt.
        judge_details = (
            {} if llm_scoring or not judge_id else {'judge_model': judge_id}
        )

        def _result(
            metric_id,
            name,
            kind,
            unit,
            lower,
            lo,
            hi,
            desc,
            score,
            details=None,
        ):
            return EvaluationResult(
                evaluation_result_id=f'{task}/{metric_id}',
                evaluation_name=task,
                source_data=source_data,
                metric_config=MetricConfig(
                    evaluation_description=desc,
                    metric_id=metric_id,
                    metric_name=name,
                    metric_kind=kind,
                    metric_unit=unit,
                    lower_is_better=lower,
                    score_type=ScoreType.continuous,
                    min_score=lo,
                    max_score=hi,
                    additional_details=merge_details(
                        llm_scoring,
                        {**judge_details, 'metric_id_status': 'unregistered'}
                        if metric_id.startswith(f'{_HARNESS_ID}.')
                        else judge_details,
                    ),
                ),
                score_details=ScoreDetails(
                    score=score, additional_details=details
                ),
                generation_config=gen_config,
            )

        if isinstance(metrics.get('accuracy'), (int, float)):
            details = {
                k: str(metrics[k])
                for k in ('correct', 'total', 'skipped')
                if k in metrics
            }
            results.append(
                _result(
                    'accuracy',
                    'Accuracy',
                    'accuracy',
                    'proportion',
                    False,
                    0.0,
                    1.0,
                    'LLM-as-judge accuracy over attempted items (unparseable/empty answers count as '
                    'incorrect; judge-API failures excluded from numerator and denominator).',
                    float(metrics['accuracy']),
                    details or None,
                )
            )

        for (
            key,
            mid,
            name,
            kind,
            unit,
            lower,
            lo,
            hi,
            desc,
        ) in _SECONDARY_METRICS:
            if isinstance(metrics.get(key), (int, float)):
                results.append(
                    _result(
                        mid,
                        name,
                        kind,
                        unit,
                        lower,
                        lo,
                        hi,
                        desc,
                        float(metrics[key]),
                    )
                )

        return results

    # -- single task -> one EvaluationLog ------------------------------------

    def _transform_single(
        self, raw_data: Dict[str, Any], metadata_args: Dict[str, Any]
    ) -> EvaluationLog:
        """Build one EvaluationLog for the task named in ``metadata_args['task_name']``."""
        record = raw_data
        task = metadata_args['task_name']
        metrics = record.get('results', {}).get(task, {})

        model_info = self._build_model_info(record.get('model', {}))
        judge_info = self._build_model_info(
            record.get('judge', {}), require_developer=False
        )
        llm_scoring = self._build_llm_scoring(record, task, judge_info)
        gen_config = self._build_generation_config(record)

        source_data = self._build_source_data(
            task, (record.get('task_sources') or {}).get(task)
        )

        eval_results = self._build_evaluation_results(
            task, metrics, source_data, llm_scoring, gen_config, judge_info.id
        )
        if not eval_results:
            raise ValueError(f'Task {task!r} has no numeric metrics to convert')

        # Stable identity: the evaluation_id's run segment comes from the source
        # run's created_at, so re-converting the same record yields the same id.
        # A record with no parseable created_at has no stable identity to give,
        # and minting one from the clock publishes the same run twice under two
        # ids. Fail the task instead. The per-task boundary in
        # _transform_record_file records it and keeps its siblings.
        created_at = record.get('created_at')
        if not created_at:
            raise ValueError(
                f'Task {task!r} has no created_at to derive a stable '
                'evaluation_id from'
            )
        try:
            run_token = convert_timestamp_to_unix_format(created_at)
        except Exception as exc:
            raise ValueError(
                f'Task {task!r} has an unparseable created_at '
                f'{created_at!r}: {exc}'
            ) from exc
        retrieved_timestamp = get_current_unix_timestamp()
        evaluation_id = f'{task}/{model_info.id}/{run_token}'
        eval_timestamp = run_token

        source_metadata = SourceMetadata(
            source_name='sayf-eval',
            source_type=SourceType.evaluation_run,
            source_organization_name=metadata_args.get(
                'source_organization_name', ''
            ),
            source_organization_url=metadata_args.get(
                'source_organization_url'
            ),
            source_organization_logo_url=metadata_args.get(
                'source_organization_logo_url'
            ),
            evaluator_relationship=EvaluatorRelationship(
                metadata_args.get('evaluator_relationship', 'third_party')
            ),
            additional_details={'paper_url': _PAPER_URL},
        )

        eval_library = EvalLibrary(
            name=metadata_args.get('eval_library_name') or 'sayf-eval',
            version=record.get('sayf_eval_version')
            or metadata_args.get('eval_library_version', 'unknown'),
        )

        return EvaluationLog(
            schema_version=SCHEMA_VERSION,
            evaluation_id=evaluation_id,
            retrieved_timestamp=retrieved_timestamp,
            evaluation_timestamp=eval_timestamp,
            source_metadata=source_metadata,
            eval_library=eval_library,
            model_info=model_info,
            evaluation_results=eval_results,
        )

    # -- file / directory entrypoints ----------------------------------------

    def _transform_record_file(
        self, file_path: Union[str, Path], metadata_args: Dict[str, Any]
    ) -> tuple[List[EvaluationLog], List[SourceRecordFailure]]:
        """Transform one record file with a per-task error boundary.

        A task that fails to convert is recorded as a failure and skipped; its
        valid sibling tasks in the same record are still returned.
        """
        file_path = Path(file_path)
        record = self._load_file(file_path)
        tasks = sorted((record.get('results') or {}).keys())
        logs: List[EvaluationLog] = []
        failures: List[SourceRecordFailure] = []
        for task in tasks:
            try:
                logs.append(
                    self._transform_single(
                        record, {**metadata_args, 'task_name': task}
                    )
                )
            except Exception as exc:
                failures.append(
                    SourceRecordFailure(
                        source_ref=f'{file_path}::{task}',
                        reason=str(exc),
                        source_record={'path': str(file_path), 'task': task},
                    )
                )
        return logs, failures

    def transform_from_file(
        self, file_path: Union[str, Path], metadata_args: Dict[str, Any]
    ) -> List[EvaluationLog]:
        """Transform a sayf-eval results record JSON into one EvaluationLog per task.

        Tasks that fail to convert are skipped (logged); valid siblings are kept.
        """
        logs, failures = self._transform_record_file(file_path, metadata_args)
        for failure in failures:
            self.logger.warning(
                'sayf-eval: skipping task in %s: %s',
                file_path,
                failure.reason,
            )
        return logs

    @staticmethod
    def _find_records(dir_path: Path) -> List[Path]:
        """Locate sayf-eval results records under an output directory.

        Records live at ``<output_dir>/results/<model>/results_<ts>.json``; a
        recursive ``results_*.json`` glob finds them wherever the dir is rooted.
        """
        return sorted(dir_path.glob('**/results_*.json'))

    def transform_from_directory(
        self, dir_path: Union[str, Path], metadata_args: Dict[str, Any] = None
    ) -> List[EvaluationLog]:
        result = self.transform_from_directory_result(
            dir_path, metadata_args or {}
        )
        result.raise_if_incomplete()
        return result.records

    def transform_from_directory_result(
        self, dir_path: Union[str, Path], metadata_args: Dict[str, Any]
    ) -> SourceConversionResult[EvaluationLog]:
        dir_path = Path(dir_path)
        record_files = self._find_records(dir_path)
        if not record_files:
            raise ValueError(
                f'No sayf-eval results_*.json records found under {dir_path}'
            )

        all_logs: List[EvaluationLog] = []
        failures: List[SourceRecordFailure] = []
        for record_file in record_files:
            try:
                logs, task_failures = self._transform_record_file(
                    record_file, metadata_args
                )
                all_logs.extend(logs)
                failures.extend(task_failures)
            except Exception as exc:
                # File-level failure (e.g. unreadable/invalid JSON).
                failures.append(
                    SourceRecordFailure(
                        source_ref=str(record_file),
                        reason=str(exc),
                        source_record={'path': str(record_file)},
                    )
                )

        return SourceConversionResult(
            source_name=f'sayf-eval records under {dir_path}',
            total_records=len(all_logs) + len(failures),
            records=all_logs,
            failures=failures,
        )

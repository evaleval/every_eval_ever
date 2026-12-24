"""Harbor adapter: converts Harbor job and trial JSON outputs to every_eval_ever."""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Union

from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.converters.common.adapter import (
    AdapterMetadata,
    BaseEvaluationAdapter,
    SupportedLibrary,
)
from every_eval_ever.converters.common.metrics import (
    SHARED_METRIC_BOUNDS,
    count_unknown_bounds,
    metric_config_fields,
)
from every_eval_ever.eval_types import (
    AgenticEvalConfig,
    EvalLibrary,
    EvalLimits,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    GenerationArgs,
    GenerationConfig,
    MetricConfig,
    ModelInfo,
    Sandbox,
    ScoreDetails,
    SourceDataPrivate,
    SourceDataUrl,
    SourceMetadata,
    SourceType,
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers.io import (
    SourceConversionResult,
    SourceRecordFailure,
)

from .utils import (
    HARBOR_HARNESS_ID,
    evaluation_result_id,
    extract_trial_rewards,
    format_agent_evals_key,
    is_int,
    is_nonfinite_number,
    is_number,
    metric_key,
    parse_agent_evals_key,
    parse_iso_timestamp,
    pass_at_k_result_id,
    trial_reward_valid,
)

# Bounds are asserted only where Harbor's own implementation fixes the scale:
# harbor.utils.pass_at_k.compute_pass_at_k_by_evals only runs over strict
# {0, 1} rewards and always yields a proportion in [0, 1]. Generic reward
# aggregators (mean, min, max, sum) and custom verifier reward keys can take
# any finite numeric range, so they keep unknown bounds unless listed in
# SHARED_METRIC_BOUNDS.
HARBOR_METRIC_BOUNDS: dict[str, tuple[float, float]] = {
    'pass_at_k': (0.0, 1.0),
}


@dataclass
class HarborMetricBinding:
    """Links one aggregate EvaluationResult to the trial rewards it summarizes."""

    result_id: str
    metric_name: str
    reward_key: str | None
    is_pass_at_k: bool = False
    is_binary_metric: bool = False


@dataclass
class HarborEvalContext:
    """Per-EvaluationLog trial context retained for instance-level sidecars."""

    evaluation_name: str
    agent_name: str
    trials: list[dict[str, Any]]
    trial_dirs: dict[str, Path] = field(default_factory=dict)
    metric_bindings: list[HarborMetricBinding] = field(default_factory=list)


class HarborAdapter(BaseEvaluationAdapter):
    """Converts Harbor job outputs to every_eval_ever format.

    Each ``(agent, model, dataset)`` entry in ``JobResult.stats.evals``
    becomes one ``EvaluationLog`` with one ``EvaluationResult`` per metric in
    ``AgentDatasetStats.metrics`` plus one per entry in
    ``AgentDatasetStats.pass_at_k``. Per-trial ``TrialResult`` files (inline
    or discovered in sibling trial subdirectories) populate uncertainty,
    agentic configuration, and instance-level sidecars.
    """

    def __init__(self) -> None:
        super().__init__()
        self.context_by_evaluation_id: dict[str, HarborEvalContext] = {}

    @property
    def metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            name='Harbor to every_eval_ever Adapter',
            version='1.0.0',
            supported_library_versions=['0.28.0'],
            description=(
                'Converts Harbor job result.json and per-trial artifacts '
                'to the every_eval_ever schema'
            ),
        )

    @property
    def supported_library(self) -> SupportedLibrary:
        return SupportedLibrary.HARBOR

    @staticmethod
    def _is_job_result_payload(payload: Any) -> bool:
        if not isinstance(payload, dict):
            return False
        if 'trial_name' in payload:
            return False
        stats = payload.get('stats')
        return isinstance(stats, dict) and isinstance(stats.get('evals'), dict)

    @staticmethod
    def _is_trial_result_payload(payload: Any) -> bool:
        return (
            isinstance(payload, dict)
            and isinstance(payload.get('trial_name'), str)
            and isinstance(payload.get('task_name'), str)
            and isinstance(payload.get('agent_info'), dict)
        )

    def transform_from_file(
        self, file_path: Union[str, Path], metadata_args: Dict[str, Any]
    ) -> List[EvaluationLog]:
        """Transform one Harbor job ``result.json`` file into EvaluationLogs."""
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f'File not found: {file_path}')
        raw_data = self._load_file(file_path)
        if not self._is_job_result_payload(raw_data):
            raise ValueError(
                f'{file_path} is not a Harbor JobResult JSON file '
                '(expected top-level stats.evals mapping)'
            )
        job_dir = file_path.parent
        job_config = self._load_optional_job_config(job_dir)
        trials, trial_dirs = self._load_trials(raw_data, job_dir)
        return self._transform_job(
            raw_data,
            metadata_args,
            trials=trials,
            trial_dirs=trial_dirs,
            job_config=job_config,
            source_hint=file_path.name,
        )

    def transform_from_directory(
        self, dir_path: Union[str, Path], metadata_args: Dict[str, Any]
    ) -> List[EvaluationLog]:
        result = self.transform_from_directory_result(dir_path, metadata_args)
        result.raise_if_incomplete()
        return result.records

    def transform_from_directory_result(
        self, dir_path: Union[str, Path], metadata_args: Dict[str, Any]
    ) -> SourceConversionResult[EvaluationLog]:
        """Transform a Harbor job directory or a parent directory of jobs."""
        dir_path = Path(dir_path)
        if not dir_path.is_dir():
            raise FileNotFoundError(f'Directory not found: {dir_path}')

        candidates = self._discover_job_files(dir_path)
        if not candidates:
            raise ValueError(
                f'No Harbor job result.json files found under {dir_path}'
            )

        all_logs: list[EvaluationLog] = []
        failures: list[SourceRecordFailure] = []
        for candidate in candidates:
            try:
                all_logs.extend(
                    self.transform_from_file(candidate, metadata_args)
                )
            except Exception as exc:
                failures.append(
                    SourceRecordFailure(
                        source_ref=str(candidate),
                        reason=str(exc),
                        source_record={'path': str(candidate)},
                    )
                )

        return SourceConversionResult(
            source_name=f'Harbor evaluations under {dir_path}',
            total_records=len(all_logs) + len(failures),
            records=all_logs,
            failures=failures,
        )

    def _discover_job_files(self, dir_path: Path) -> list[Path]:
        direct = dir_path / 'result.json'
        if direct.is_file():
            return [direct]

        # Collect direct child job directories first so trial result.json files
        # nested under a job directory are never treated as standalone jobs.
        job_files: list[Path] = []
        seen_job_dirs: list[Path] = []
        for candidate in sorted(dir_path.rglob('result.json')):
            parent = candidate.parent
            if any(job_dir in parent.parents for job_dir in seen_job_dirs):
                continue
            try:
                payload = self._load_file(candidate)
            except Exception:
                # Preserve malformed top-level result.json so it is reported as
                # a conversion failure rather than silently ignored.
                if parent.parent == dir_path:
                    job_files.append(candidate)
                    seen_job_dirs.append(parent)
                continue
            if self._is_job_result_payload(payload):
                job_files.append(candidate)
                seen_job_dirs.append(parent)
        return job_files

    def _transform_single(
        self, raw_data: Dict[str, Any], metadata_args: Dict[str, Any]
    ) -> EvaluationLog:
        if not self._is_job_result_payload(raw_data):
            raise ValueError(
                'Harbor payload must be a JobResult dict with stats.evals'
            )
        inline_trials = [
            t
            for t in (raw_data.get('trial_results') or [])
            if self._is_trial_result_payload(t)
        ]
        logs = self._transform_job(
            raw_data,
            metadata_args,
            trials=inline_trials,
            trial_dirs={},
            job_config=None,
            source_hint=None,
        )
        if len(logs) != 1:
            raise ValueError(
                f'Expected a single evaluation in JobResult, got {len(logs)}; '
                'use transform_from_file or transform_from_directory_result'
            )
        return logs[0]

    def _load_optional_job_config(self, job_dir: Path) -> dict[str, Any] | None:
        config_path = job_dir / 'config.json'
        if not config_path.is_file():
            return None
        try:
            loaded = self._load_file(config_path)
        except Exception:
            return None
        return loaded if isinstance(loaded, dict) else None

    def _load_trials(
        self, raw_data: dict[str, Any], job_dir: Path
    ) -> tuple[list[dict[str, Any]], dict[str, Path]]:
        inline = [
            t
            for t in (raw_data.get('trial_results') or [])
            if self._is_trial_result_payload(t)
        ]
        trial_dirs: dict[str, Path] = {}
        disk_trials: list[dict[str, Any]] = []

        if job_dir.is_dir():
            for entry in sorted(job_dir.iterdir(), key=lambda p: p.name):
                if not entry.is_dir():
                    continue
                trial_result_path = entry / 'result.json'
                if not trial_result_path.is_file():
                    continue
                trial_payload = self._load_file(trial_result_path)
                if not self._is_trial_result_payload(trial_payload):
                    continue
                trial_name = str(trial_payload['trial_name'])
                trial_dirs[trial_name] = entry
                if not inline:
                    disk_trials.append(trial_payload)

        trials = inline if inline else disk_trials
        return trials, trial_dirs

    def _match_trials_to_evals(
        self, evals: dict[str, Any], trials: list[dict[str, Any]]
    ) -> dict[str, list[dict[str, Any]]]:
        """Group trials by their matching key in ``JobStats.evals``.

        Matches Harbor's exact ``format_agent_evals_key(agent, model, dataset)``
        first, then falls back to ``provider/model`` when ``stats.evals``
        carries a provider-prefixed model name alongside flat trial
        ``model_info.name`` entries.
        """
        exact_by_key: dict[str, list[int]] = {}
        prefixed_by_key: dict[str, list[int]] = {}
        for idx, trial in enumerate(trials):
            agent_info = trial.get('agent_info') or {}
            agent_name = str(agent_info.get('name') or 'unknown')
            model_info = agent_info.get('model_info')
            model_name = (
                str(model_info['name']).strip()
                if isinstance(model_info, dict) and model_info.get('name')
                else None
            )
            provider = (
                str(model_info['provider']).strip()
                if isinstance(model_info, dict) and model_info.get('provider')
                else None
            )
            source = trial.get('source')
            dataset_name = str(source) if source else 'adhoc'
            exact_key = format_agent_evals_key(
                agent_name, model_name, dataset_name
            )
            exact_by_key.setdefault(exact_key, []).append(idx)
            if model_name and provider and '/' not in model_name:
                prefixed_key = format_agent_evals_key(
                    agent_name, f'{provider}/{model_name}', dataset_name
                )
                prefixed_by_key.setdefault(prefixed_key, []).append(idx)

        matched: dict[str, list[dict[str, Any]]] = {}
        claimed: set[int] = set()
        for evals_key in evals:
            indices = exact_by_key.get(evals_key)
            if indices:
                matched[evals_key] = [trials[i] for i in indices]
                claimed.update(indices)
        for evals_key in evals:
            if evals_key in matched:
                continue
            indices = [
                i
                for i in prefixed_by_key.get(evals_key, [])
                if i not in claimed
            ]
            if indices:
                matched[evals_key] = [trials[i] for i in indices]
                claimed.update(indices)
        return matched

    def _transform_job(
        self,
        raw_data: dict[str, Any],
        metadata_args: dict[str, Any],
        *,
        trials: list[dict[str, Any]],
        trial_dirs: dict[str, Path],
        job_config: dict[str, Any] | None,
        source_hint: str | None,
    ) -> list[EvaluationLog]:
        stats = raw_data.get('stats')
        if not isinstance(stats, dict):
            raise ValueError('Harbor JobResult is missing a stats object')
        evals = stats.get('evals')
        if not isinstance(evals, dict) or not evals:
            raise ValueError(
                'Harbor JobResult stats.evals is empty; nothing to convert'
            )

        started_dt = parse_iso_timestamp(raw_data.get('started_at'))
        if started_dt is None:
            raise ValueError(
                'Harbor JobResult is missing a parseable started_at timestamp'
            )
        run_timestamp = int(started_dt.timestamp())
        retrieved_timestamp = str(int(time.time()))

        trials_by_key = self._match_trials_to_evals(evals, trials)
        explicit_model_id = metadata_args.get('model_id')
        if explicit_model_id:
            distinct_source_models = self._distinct_source_models(
                evals, trials_by_key
            )
            if len(distinct_source_models) > 1:
                raise ValueError(
                    '--model_id cannot be applied to a Harbor job with '
                    f'multiple models ({sorted(distinct_source_models)})'
                )

        # Pre-resolve (evaluation_name, model_id) pairs so we can disambiguate
        # evaluation_id when two agents evaluate the same model and dataset in
        # one Harbor job.
        resolved_entries: list[
            tuple[
                str,
                dict[str, Any],
                list[dict[str, Any]],
                str,
                str,
                ModelInfo,
                str,
            ]
        ] = []
        pair_counts: dict[tuple[str, str], int] = {}
        for evals_key, eval_stats in evals.items():
            if not isinstance(eval_stats, dict):
                raise ValueError(
                    f'Harbor stats.evals[{evals_key!r}] must be an object'
                )
            group_trials = trials_by_key.get(evals_key, [])
            agent_name, raw_model_name, raw_dataset_name = (
                self._extract_group_identity(evals_key, group_trials)
            )
            evaluation_name = (
                metadata_args.get('dataset_name') or raw_dataset_name
            )
            model_info = self._resolve_model_info(
                raw_model_name, group_trials, metadata_args
            )
            pair = (evaluation_name, model_info.id)
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
            resolved_entries.append(
                (
                    evals_key,
                    eval_stats,
                    group_trials,
                    agent_name,
                    evaluation_name,
                    model_info,
                    raw_dataset_name,
                )
            )

        logs: list[EvaluationLog] = []
        for (
            evals_key,
            eval_stats,
            group_trials,
            agent_name,
            evaluation_name,
            model_info,
            raw_dataset_name,
        ) in resolved_entries:
            pair = (evaluation_name, model_info.id)
            if pair_counts[pair] > 1:
                run_key = f'{run_timestamp}_{metric_key(agent_name)}'
            else:
                run_key = str(run_timestamp)
            evaluation_id = f'{evaluation_name}/{model_info.id}/{run_key}'

            source_data = self._build_source_data(
                evaluation_name, raw_dataset_name, group_trials, job_config
            )
            generation_config = self._build_generation_config(
                agent_name, group_trials, job_config
            )
            (
                evaluation_results,
                metric_bindings,
                nonfinite_names,
                nonfinite_total,
            ) = self._build_results(
                eval_stats=eval_stats,
                group_trials=group_trials,
                evaluation_name=evaluation_name,
                source_data=source_data,
                generation_config=generation_config,
                evaluation_timestamp=str(run_timestamp),
                agent_name=agent_name,
            )
            if not evaluation_results:
                if nonfinite_total:
                    raise ValueError(
                        f'Harbor evaluation {evals_key!r} has only non-finite '
                        'metric scores and cannot be published'
                    )
                raise ValueError(
                    f'Harbor evaluation {evals_key!r} contains no convertible '
                    'metrics or pass@k scores'
                )

            source_metadata = self._build_source_metadata(
                raw_data=raw_data,
                stats=stats,
                eval_stats=eval_stats,
                group_trials=group_trials,
                agent_name=agent_name,
                evaluation_results=evaluation_results,
                nonfinite_names=nonfinite_names,
                nonfinite_total=nonfinite_total,
                metadata_args=metadata_args,
                source_hint=source_hint,
            )
            eval_library = EvalLibrary(
                name=metadata_args.get('eval_library_name', 'harbor'),
                version=metadata_args.get('eval_library_version', 'unknown'),
            )
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=evaluation_id,
                retrieved_timestamp=retrieved_timestamp,
                evaluation_timestamp=str(run_timestamp),
                source_metadata=source_metadata,
                eval_library=eval_library,
                model_info=model_info,
                evaluation_results=evaluation_results,
            )
            self.context_by_evaluation_id[evaluation_id] = HarborEvalContext(
                evaluation_name=evaluation_name,
                agent_name=agent_name,
                trials=group_trials,
                trial_dirs={
                    str(t['trial_name']): trial_dirs[str(t['trial_name'])]
                    for t in group_trials
                    if str(t['trial_name']) in trial_dirs
                },
                metric_bindings=metric_bindings,
            )
            logs.append(log)

        return logs

    @staticmethod
    def _distinct_source_models(
        evals: dict[str, Any],
        trials_by_key: dict[str, list[dict[str, Any]]],
    ) -> set[str]:
        models: set[str] = set()
        for evals_key in evals:
            group_trials = trials_by_key.get(evals_key, [])
            if group_trials:
                for trial in group_trials:
                    mi = (trial.get('agent_info') or {}).get('model_info')
                    if isinstance(mi, dict) and mi.get('name'):
                        provider = mi.get('provider')
                        name = str(mi['name']).strip()
                        if '/' in name:
                            models.add(name)
                        elif provider:
                            models.add(f'{str(provider).strip()}/{name}')
                        else:
                            models.add(name)
            else:
                _, model_name, _ = parse_agent_evals_key(evals_key)
                if model_name:
                    models.add(model_name)
        return models

    @staticmethod
    def _extract_group_identity(
        evals_key: str, group_trials: list[dict[str, Any]]
    ) -> tuple[str, str | None, str]:
        if group_trials:
            first = group_trials[0]
            agent_info = first.get('agent_info') or {}
            agent_name = str(agent_info.get('name') or 'unknown')
            mi = agent_info.get('model_info')
            model_name = (
                str(mi['name']).strip()
                if isinstance(mi, dict) and mi.get('name')
                else None
            )
            dataset_name = str(first.get('source') or 'adhoc')
            return agent_name, model_name, dataset_name
        return parse_agent_evals_key(evals_key)

    @staticmethod
    def _resolve_model_info(
        raw_model_name: str | None,
        group_trials: list[dict[str, Any]],
        metadata_args: dict[str, Any],
    ) -> ModelInfo:
        provider: str | None = None
        for trial in group_trials:
            mi = (trial.get('agent_info') or {}).get('model_info')
            if isinstance(mi, dict) and mi.get('provider'):
                provider = str(mi['provider']).strip() or None
                break

        explicit_id = metadata_args.get('model_id')
        if explicit_id:
            model_id = str(explicit_id).strip()
            developer = (
                model_id.split('/', 1)[0]
                if '/' in model_id
                else (provider or None)
            )
            model_name = metadata_args.get('model_name') or model_id
            return ModelInfo(name=model_name, id=model_id, developer=developer)

        if not raw_model_name:
            raise ValueError(
                'Harbor evaluation has no model_info (for example oracle or '
                'nop agents); supply --model_id <developer/model> explicitly'
            )

        if '/' in raw_model_name:
            model_id = raw_model_name
            developer = model_id.split('/', 1)[0]
        elif provider:
            model_id = f'{provider}/{raw_model_name}'
            developer = provider
        else:
            raise ValueError(
                f'Harbor model name {raw_model_name!r} has no provider prefix; '
                'supply --model_id <developer/model> explicitly'
            )

        model_name = metadata_args.get('model_name') or raw_model_name
        return ModelInfo(name=model_name, id=model_id, developer=developer)

    @staticmethod
    def _build_source_data(
        evaluation_name: str,
        raw_dataset_name: str,
        group_trials: list[dict[str, Any]],
        job_config: dict[str, Any] | None,
    ) -> SourceDataUrl | SourceDataPrivate:
        details: dict[str, str] = {}
        if raw_dataset_name != evaluation_name:
            details['harbor_source'] = raw_dataset_name

        git_urls: set[str] = set()
        git_commits: set[str] = set()
        package_refs: set[str] = set()
        for trial in group_trials:
            task_id = trial.get('task_id')
            if not isinstance(task_id, dict):
                continue
            git_url = task_id.get('git_url')
            if isinstance(git_url, str) and git_url.startswith(
                ('http://', 'https://')
            ):
                git_urls.add(git_url)
            git_commit = task_id.get('git_commit_id')
            if isinstance(git_commit, str) and git_commit:
                git_commits.add(git_commit)
            if task_id.get('org') and task_id.get('name'):
                ref = task_id.get('ref')
                pkg = f'{task_id["org"]}/{task_id["name"]}'
                if ref:
                    pkg = f'{pkg}@{ref}'
                package_refs.add(pkg)

        if len(git_commits) == 1:
            details['git_commit_id'] = next(iter(git_commits))
        if len(package_refs) == 1:
            details['harbor_package'] = next(iter(package_refs))

        if isinstance(job_config, dict):
            datasets = job_config.get('datasets')
            if isinstance(datasets, list):
                for ds in datasets:
                    if not isinstance(ds, dict):
                        continue
                    if ds.get('name') == raw_dataset_name:
                        if ds.get('version'):
                            details['dataset_version'] = str(ds['version'])
                        if ds.get('registry_url'):
                            details['registry_url'] = str(ds['registry_url'])
                        break

        if len(git_urls) == 1 and len(git_urls) == len(
            {
                t.get('task_id', {}).get('git_url')
                for t in group_trials
                if isinstance(t.get('task_id'), dict)
            }
        ):
            return SourceDataUrl(
                dataset_name=evaluation_name,
                source_type='url',
                url=[next(iter(git_urls))],
                additional_details=details or None,
            )

        return SourceDataPrivate(
            dataset_name=evaluation_name,
            source_type='other',
            additional_details=details or None,
        )

    @staticmethod
    def _build_generation_config(
        agent_name: str,
        group_trials: list[dict[str, Any]],
        job_config: dict[str, Any] | None,
    ) -> GenerationConfig | None:
        versions = sorted(
            {
                str((t.get('agent_info') or {}).get('version'))
                for t in group_trials
                if (t.get('agent_info') or {}).get('version')
            }
        )
        agent_details: dict[str, str] = {'agent_name': agent_name}
        if len(versions) == 1:
            agent_details['agent_version'] = versions[0]

        env_types = sorted(
            {
                str(
                    ((t.get('config') or {}).get('environment') or {}).get(
                        'type'
                    )
                )
                for t in group_trials
                if isinstance(t.get('config'), dict)
                and isinstance(t['config'].get('environment'), dict)
                and t['config']['environment'].get('type')
            }
        )
        sandbox = Sandbox(type=env_types[0]) if len(env_types) == 1 else None

        timeouts = {
            int(t['config']['agent']['override_timeout_sec'])
            for t in group_trials
            if isinstance(t.get('config'), dict)
            and isinstance(t['config'].get('agent'), dict)
            and is_number(t['config']['agent'].get('override_timeout_sec'))
            and float(t['config']['agent']['override_timeout_sec']) > 0
        }
        eval_limits = (
            EvalLimits(time_limit=next(iter(timeouts)))
            if len(timeouts) == 1
            else None
        )

        extra: dict[str, str] = {}
        verifier_modes = sorted(
            {
                str(t['verifier_environment_mode'])
                for t in group_trials
                if isinstance(t.get('verifier_environment_mode'), str)
                and t['verifier_environment_mode']
            }
        )
        if len(verifier_modes) == 1:
            extra['verifier_environment_mode'] = verifier_modes[0]
        elif verifier_modes:
            extra['verifier_environment_modes'] = json.dumps(verifier_modes)

        if isinstance(job_config, dict):
            n_samples = job_config.get('n_samples')
            if not is_int(n_samples):
                n_samples = job_config.get('n_attempts')
            if is_int(n_samples):
                extra['n_samples'] = str(n_samples)

        gen_args = GenerationArgs(
            agentic_eval_config=AgenticEvalConfig(
                additional_details=agent_details
            ),
            sandbox=sandbox,
            eval_limits=eval_limits,
        )
        return GenerationConfig(
            generation_args=gen_args,
            additional_details=extra or None,
        )

    @staticmethod
    def _collect_per_key_rewards(
        eval_stats: dict[str, Any],
        group_trials: list[dict[str, Any]],
    ) -> dict[str, list[float]]:
        """Collect per-trial finite reward samples by reward key."""
        by_key: dict[str, list[float]] = {}
        if group_trials:
            for trial in group_trials:
                for reward_key, reward_val in extract_trial_rewards(
                    trial
                ).items():
                    by_key.setdefault(reward_key, []).append(reward_val)
            return by_key

        # Fallback for aggregate-only result.json without trial subdirectories:
        # reward_stats maps reward_key -> {reward_value_str: [trial_name, ...]}.
        reward_stats = eval_stats.get('reward_stats')
        if isinstance(reward_stats, dict):
            for reward_key, buckets in reward_stats.items():
                if not isinstance(buckets, dict):
                    continue
                values: list[float] = []
                for val_str, trial_names in buckets.items():
                    try:
                        numeric = float(val_str)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(numeric):
                        continue
                    count = (
                        len(trial_names) if isinstance(trial_names, list) else 0
                    )
                    values.extend([numeric] * count)
                if values:
                    by_key[str(reward_key)] = values
        return by_key

    def _build_results(
        self,
        *,
        eval_stats: dict[str, Any],
        group_trials: list[dict[str, Any]],
        evaluation_name: str,
        source_data: SourceDataUrl | SourceDataPrivate,
        generation_config: GenerationConfig | None,
        evaluation_timestamp: str,
        agent_name: str,
    ) -> tuple[
        list[EvaluationResult],
        list[HarborMetricBinding],
        set[str],
        int,
    ]:
        results: list[EvaluationResult] = []
        bindings: list[HarborMetricBinding] = []
        seen_result_ids: set[str] = set()
        nonfinite_names: set[str] = set()
        nonfinite_total = 0

        rewards_by_key = self._collect_per_key_rewards(eval_stats, group_trials)
        sole_reward_key = (
            next(iter(rewards_by_key)) if len(rewards_by_key) == 1 else None
        )

        n_trials = (
            int(eval_stats['n_trials'])
            if is_int(eval_stats.get('n_trials'))
            else len(group_trials)
        )
        n_errors = (
            int(eval_stats['n_errors'])
            if is_int(eval_stats.get('n_errors'))
            else 0
        )

        base_details: dict[str, str] = {
            'agent_name': agent_name,
            'n_trials': str(n_trials),
        }
        if n_errors:
            base_details['n_errors'] = str(n_errors)

        raw_metrics = eval_stats.get('metrics') or []
        if not isinstance(raw_metrics, list):
            raise ValueError('Harbor AgentDatasetStats.metrics must be a list')

        for metric_dict in raw_metrics:
            if not isinstance(metric_dict, dict):
                continue
            for raw_name, raw_score in metric_dict.items():
                name_str = str(raw_name)
                if is_nonfinite_number(raw_score):
                    nonfinite_names.add(name_str)
                    nonfinite_total += 1
                    continue
                if not is_number(raw_score):
                    continue

                score = float(raw_score)
                key = metric_key(name_str)
                result_id = evaluation_result_id(name_str)
                if result_id in seen_result_ids:
                    raise ValueError(
                        f'Duplicate Harbor metric result id {result_id!r} '
                        f'in evaluation {evaluation_name!r}'
                    )
                seen_result_ids.add(result_id)

                fields = metric_config_fields(key, harness=HARBOR_HARNESS_ID)
                self._check_score_within_bounds(key, score, fields)
                additional_details = dict(fields['additional_details'] or {})
                if name_str != key:
                    additional_details['harbor_metric_name'] = name_str
                fields['additional_details'] = additional_details or None

                # Resolve per-trial reward samples belonging to this metric.
                bound_reward_key: str | None = None
                sample_values: list[float] = []
                if name_str in rewards_by_key:
                    bound_reward_key = name_str
                    sample_values = rewards_by_key[name_str]
                elif key in rewards_by_key:
                    bound_reward_key = key
                    sample_values = rewards_by_key[key]
                elif sole_reward_key is not None:
                    bound_reward_key = sole_reward_key
                    sample_values = rewards_by_key[sole_reward_key]

                # Analytic standard error and standard deviation apply only to
                # Harbor's explicit mean aggregate; non-mean or custom metrics
                # record num_samples only.
                uncertainty = self._build_uncertainty(
                    sample_values=sample_values,
                    fallback_n=n_trials,
                    include_spread=(key == 'mean'),
                )

                results.append(
                    EvaluationResult(
                        evaluation_name=evaluation_name,
                        evaluation_result_id=result_id,
                        source_data=source_data,
                        evaluation_timestamp=evaluation_timestamp,
                        metric_config=MetricConfig(
                            metric_name=key,
                            llm_scoring=None,
                            **fields,
                        ),
                        score_details=ScoreDetails(
                            score=score,
                            details=dict(base_details),
                            uncertainty=uncertainty,
                        ),
                        generation_config=generation_config,
                    )
                )
                all_binary = bool(sample_values) and all(
                    v in (0.0, 1.0) for v in sample_values
                )
                bindings.append(
                    HarborMetricBinding(
                        result_id=result_id,
                        metric_name=key,
                        reward_key=bound_reward_key,
                        is_pass_at_k=False,
                        is_binary_metric=all_binary,
                    )
                )

        # pass@k results (always in [0, 1] by Harbor's pass_at_k definition).
        pass_at_k = eval_stats.get('pass_at_k') or {}
        if isinstance(pass_at_k, dict) and pass_at_k:
            parsed_k_entries: list[tuple[int, Any]] = []
            for k_raw, score_raw in pass_at_k.items():
                try:
                    k_int = int(k_raw)
                except (TypeError, ValueError):
                    continue
                if k_int < 1:
                    continue
                parsed_k_entries.append((k_int, score_raw))
            parsed_k_entries.sort(key=lambda pair: pair[0])

            # Count distinct eligible tasks only when per-trial records are
            # present; aggregate-only logs do not record distinct task counts,
            # and falling back to n_trials would overstate tasks when attempts
            # repeat a task.
            n_tasks = self._count_pass_at_k_tasks(group_trials)
            for k_int, raw_score in parsed_k_entries:
                label = f'pass@{k_int}'
                if is_nonfinite_number(raw_score):
                    nonfinite_names.add(label)
                    nonfinite_total += 1
                    continue
                if not is_number(raw_score):
                    continue
                score = float(raw_score)
                result_id = pass_at_k_result_id(k_int)
                if result_id in seen_result_ids:
                    raise ValueError(
                        f'Duplicate Harbor pass@k result id {result_id!r} '
                        f'in evaluation {evaluation_name!r}'
                    )
                seen_result_ids.add(result_id)

                fields = metric_config_fields(
                    label,
                    harness=HARBOR_HARNESS_ID,
                    bounds_table=HARBOR_METRIC_BOUNDS,
                    lookup_name='pass_at_k',
                    metric_parameters={'k': k_int},
                )
                self._check_score_within_bounds(label, score, fields)
                results.append(
                    EvaluationResult(
                        evaluation_name=evaluation_name,
                        evaluation_result_id=result_id,
                        source_data=source_data,
                        evaluation_timestamp=evaluation_timestamp,
                        metric_config=MetricConfig(
                            metric_name=label,
                            llm_scoring=None,
                            **fields,
                        ),
                        score_details=ScoreDetails(
                            score=score,
                            details=dict(base_details),
                            uncertainty=(
                                Uncertainty(num_samples=n_tasks)
                                if n_tasks > 0
                                else None
                            ),
                        ),
                        generation_config=generation_config,
                    )
                )
                bindings.append(
                    HarborMetricBinding(
                        result_id=result_id,
                        metric_name=label,
                        reward_key=sole_reward_key,
                        is_pass_at_k=True,
                        is_binary_metric=True,
                    )
                )

        return results, bindings, nonfinite_names, nonfinite_total

    @staticmethod
    def _check_score_within_bounds(
        metric_name: str, score: float, fields: dict[str, object]
    ) -> None:
        min_score = fields.get('min_score')
        max_score = fields.get('max_score')
        if min_score is None or max_score is None:
            return
        if not (float(min_score) <= score <= float(max_score)):
            raise ValueError(
                f'Harbor metric {metric_name!r} score {score} lies outside '
                f'asserted bounds [{min_score}, {max_score}]'
            )

    @staticmethod
    def _build_uncertainty(
        *,
        sample_values: list[float],
        fallback_n: int,
        include_spread: bool,
    ) -> Uncertainty | None:
        num_samples = len(sample_values) if sample_values else fallback_n
        if num_samples <= 0:
            return None
        if include_spread and len(sample_values) > 1:
            std = statistics.stdev(sample_values)
            return Uncertainty(
                standard_error=StandardError(
                    value=std / math.sqrt(len(sample_values)),
                    method='analytic',
                ),
                standard_deviation=std,
                num_samples=len(sample_values),
            )
        return Uncertainty(num_samples=num_samples)

    @staticmethod
    def _count_pass_at_k_tasks(group_trials: list[dict[str, Any]]) -> int:
        tasks: set[str] = set()
        for trial in group_trials:
            rewards = extract_trial_rewards(trial)
            if len(rewards) == 1 and next(iter(rewards.values())) in (0.0, 1.0):
                tasks.add(str(trial.get('task_name', '')))
        return len(tasks)

    @staticmethod
    def _build_source_metadata(
        *,
        raw_data: dict[str, Any],
        stats: dict[str, Any],
        eval_stats: dict[str, Any],
        group_trials: list[dict[str, Any]],
        agent_name: str,
        evaluation_results: list[EvaluationResult],
        nonfinite_names: set[str],
        nonfinite_total: int,
        metadata_args: dict[str, Any],
        source_hint: str | None,
    ) -> SourceMetadata:
        unknown_bounds_count = count_unknown_bounds(
            result.metric_config for result in evaluation_results
        )
        details: dict[str, str] = {}
        if unknown_bounds_count:
            details['metrics_with_unknown_bounds'] = str(unknown_bounds_count)
        if nonfinite_names:
            details['metrics_with_nonfinite_scores'] = str(len(nonfinite_names))
        if nonfinite_total:
            details['nonfinite_scores_excluded'] = str(nonfinite_total)
        if raw_data.get('id'):
            details['harbor_job_id'] = str(raw_data['id'])
        details['harbor_agent_name'] = agent_name
        if is_int(eval_stats.get('n_trials')):
            details['harbor_n_trials'] = str(eval_stats['n_trials'])
        if is_int(eval_stats.get('n_errors')) and eval_stats['n_errors'] > 0:
            details['harbor_n_errors'] = str(eval_stats['n_errors'])
        if (
            is_number(stats.get('cost_usd'))
            and len(stats.get('evals', {})) == 1
        ):
            details['harbor_cost_usd'] = str(stats['cost_usd'])
        if group_trials:
            invalid_count = sum(
                1 for t in group_trials if not trial_reward_valid(t)
            )
            if invalid_count:
                details['harbor_invalid_reward_trials'] = str(invalid_count)
        if source_hint:
            details['source_file'] = source_hint

        return SourceMetadata(
            source_name='harbor',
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
            additional_details=details or None,
        )


# Re-export for tools/verify_metric_ids.py callers.
__all__ = [
    'HARBOR_HARNESS_ID',
    'HARBOR_METRIC_BOUNDS',
    'SHARED_METRIC_BOUNDS',
    'HarborAdapter',
    'HarborEvalContext',
    'HarborMetricBinding',
]

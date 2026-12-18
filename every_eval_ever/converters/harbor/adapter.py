"""Convert Harbor job and trial directories into Every Eval Ever records.

A Harbor trial is one rollout: one attempt by an agent at one task. Its
directory holds ``result.json`` (the trial result), ``config.json`` and
usually ``agent/trajectory.json``, the agent's ATIF trajectory. A job
directory holds trial directories and, once the job finished, its own
``result.json`` (job statistics and metrics) and ``config.json``.

Trials are grouped as Harbor groups them for its metrics, by job directory,
agent name, model name and dataset, and each group becomes one run:

- an aggregate with one result per reward key and aggregation Harbor
  reported (or, when the job's ``result.json`` is absent, the mean Harbor's
  default metric computes) and one per ``pass@k`` Harbor reported or would
  report;
- a samples file with one row per trial and reward key;
- a traces file with one row per trial, carrying ``agent/trajectory.json``
  unmodified and every other ATIF file of the trial under ``linked_traces``.

Every file read is source data; nothing in it is executed.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import ValidationError

from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.converters.common.metrics import (
    count_unknown_bounds,
    infer_item_score_type,
    metric_config_fields,
)
from every_eval_ever.converters.common.utils import get_current_unix_timestamp
from every_eval_ever.converters.harbor.error_policy import (
    recorded_exceptions,
    reward_is_valid,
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
    ScoreDetails,
    SourceDataPrivate,
    SourceDataUrl,
    SourceMetadata,
    SourceType,
    Uncertainty,
)
from every_eval_ever.helpers.details import agentic_eval_details
from every_eval_ever.helpers.io import (
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
)
from every_eval_ever.helpers.traces import stage_traces, trace_provenance
from every_eval_ever.instance_level_types import (
    Evaluation,
    Input,
    InstanceLevelEvaluationLog,
    InteractionType,
    Output,
    Performance,
    TokenUsage,
)
from every_eval_ever.trace_types import AtifTrajectory, TraceLog

HARBOR_SOURCE_NAME = 'harbor'
# The dataset Harbor files a trial under when it names none.
HARBOR_ADHOC_DATASET = 'adhoc'
_ATIF_PREFIX = 'ATIF-'
_MAIN_TRAJECTORY = PurePosixPath('agent/trajectory.json')
_URL_SCHEMES = ('http://', 'https://', 's3://', 'gs://')
# Generation settings an agent's kwargs may state; anything else in kwargs
# (endpoints, keys, environment) is not carried over.
_GENERATION_KWARGS = {
    'temperature': float,
    'top_p': float,
    'top_k': float,
    'max_tokens': int,
    'reasoning_effort': str,
}


@dataclass
class HarborTrial:
    """One trial directory as read from disk."""

    path: Path
    result: dict[str, Any]
    trajectory: dict[str, Any] | None = None
    trajectory_problem: str | None = None
    linked: dict[str, dict[str, Any]] = field(default_factory=dict)
    skipped_files: list[tuple[str, str]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return str(self.result.get('trial_name') or self.path.name)

    @property
    def rewards(self) -> dict[str, float]:
        verifier = self.result.get('verifier_result')
        rewards = (
            verifier.get('rewards') if isinstance(verifier, dict) else None
        )
        if not isinstance(rewards, dict):
            return {}
        return {
            str(key): float(value)
            for key, value in rewards.items()
            if _is_number(value)
        }


@dataclass
class _Group:
    job_dir: Path
    agent_name: str
    model_name: str | None
    dataset: str
    trials: list[HarborTrial] = field(default_factory=list)

    @property
    def evals_key(self) -> str:
        """The key Harbor files this group's statistics under."""
        if self.model_name:
            return f'{self.agent_name}__{self.model_name}__{self.dataset}'
        return f'{self.agent_name}__{self.dataset}'


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _read_json(path: Path) -> tuple[Any, str | None]:
    """Return a file's JSON value, or None and why it could not be read."""
    try:
        text = path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError) as exc:
        return None, f'could not be read: {exc}'
    if not text.strip():
        return None, 'is empty'
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, f'is not JSON: {exc}'


def _is_trial_result(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get('trial_name'), str)
        and isinstance(value.get('task_name'), str)
    )


def find_trial_dirs(root: str | Path) -> list[Path]:
    """Return every trial directory under ``root``, ``root`` itself included.

    A trial directory holds a ``result.json`` that is a Harbor trial result.
    The search does not descend into a trial directory.
    """
    root = Path(root)
    found: list[Path] = []
    pending = [root]
    while pending:
        directory = pending.pop()
        result_path = directory / 'result.json'
        if result_path.is_file():
            value, _ = _read_json(result_path)
            if _is_trial_result(value):
                found.append(directory)
                continue
        pending.extend(
            sorted(
                (child for child in directory.iterdir() if child.is_dir()),
                reverse=True,
            )
        )
    return sorted(found)


def _is_atif(value: Any) -> bool:
    return isinstance(value, dict) and str(
        value.get('schema_version', '')
    ).startswith(_ATIF_PREFIX)


def _atif_problem(value: Any) -> str | None:
    """Why ``value`` is not a valid ATIF trajectory, or None when it is."""
    if not _is_atif(value):
        stated = (
            value.get('schema_version') if isinstance(value, dict) else None
        )
        return f'is not ATIF (schema_version {stated!r})'
    try:
        AtifTrajectory.model_validate(value)
    except ValidationError as exc:
        first = exc.errors()[0]
        location = '.'.join(str(part) for part in first['loc'])
        return f'is not valid ATIF: {location}: {first["msg"]}'
    return None


def _file_references(trajectory: Mapping[str, Any]) -> list[str]:
    """The file paths a trajectory names for sub-agents and continuations."""
    found: list[str] = []
    continued = trajectory.get('continued_trajectory_ref')
    if isinstance(continued, str) and continued:
        found.append(continued)
    for step in trajectory.get('steps') or []:
        observation = (
            step.get('observation') if isinstance(step, dict) else None
        )
        results = (
            observation.get('results')
            if isinstance(observation, dict)
            else None
        )
        for result in results or []:
            refs = (
                result.get('subagent_trajectory_ref')
                if isinstance(result, dict)
                else None
            )
            for ref in refs or []:
                path = (
                    ref.get('trajectory_path')
                    if isinstance(ref, dict)
                    else None
                )
                if isinstance(path, str) and path:
                    found.append(path)
    for embedded in trajectory.get('subagent_trajectories') or []:
        if isinstance(embedded, dict):
            found.extend(_file_references(embedded))
    return found


def _local_file(agent_dir: Path, reference: str) -> Path | None:
    """The file a relative reference names inside ``agent_dir``, if any."""
    if (
        reference.startswith(_URL_SCHEMES)
        or PurePosixPath(reference).is_absolute()
    ):
        return None
    candidate = (agent_dir / reference).resolve()
    try:
        candidate.relative_to(agent_dir.resolve())
    except ValueError:
        return None
    return candidate if candidate.is_file() else None


def _read_agent_dir(trial: HarborTrial) -> None:
    agent_dir = trial.path / 'agent'
    main_path = trial.path / _MAIN_TRAJECTORY
    if not main_path.is_file():
        trial.trajectory_problem = f'{_MAIN_TRAJECTORY} is missing'
        return
    value, problem = _read_json(main_path)
    problem = problem or _atif_problem(value)
    if problem:
        trial.trajectory_problem = f'{_MAIN_TRAJECTORY} {problem}'
        return
    trial.trajectory = value

    claimed = {main_path.resolve()}
    queue = [value]
    while queue:
        document = queue.pop(0)
        for reference in _file_references(document):
            if reference in trial.linked:
                continue
            path = _local_file(agent_dir, reference)
            if path is None or path in claimed:
                continue
            linked, problem = _read_json(path)
            problem = problem or _atif_problem(linked)
            claimed.add(path)
            if problem:
                trial.skipped_files.append((f'agent/{reference}', problem))
                continue
            trial.linked[reference] = linked
            queue.append(linked)

    for path in sorted(agent_dir.glob('*.json')):
        if path.resolve() in claimed:
            continue
        other, problem = _read_json(path)
        if problem is None and not _is_atif(other):
            # A harness's own log beside the ATIF file, not a trajectory.
            trial.skipped_files.append(
                (f'agent/{path.name}', 'is not an ATIF trajectory')
            )
            continue
        problem = problem or _atif_problem(other)
        if problem:
            trial.skipped_files.append((f'agent/{path.name}', problem))
            continue
        trial.linked[path.name] = other


def load_trial(path: str | Path) -> HarborTrial:
    """Read one trial directory: its result and its ATIF trajectories."""
    path = Path(path)
    result, problem = _read_json(path / 'result.json')
    if problem or not _is_trial_result(result):
        raise ValueError(
            f'{path / "result.json"} '
            + (problem or 'is not a Harbor trial result')
        )
    trial = HarborTrial(path=path, result=result)
    _read_agent_dir(trial)
    return trial


def _model_name(result: Mapping[str, Any]) -> str | None:
    agent_info = result.get('agent_info') or {}
    model_info = agent_info.get('model_info') or {}
    name = model_info.get('name')
    return name if isinstance(name, str) and name else None


def _model_path(trial: HarborTrial) -> str | None:
    """The model as Harbor names it: ``provider/name``, or the name alone."""
    agent_info = trial.result.get('agent_info') or {}
    model_info = agent_info.get('model_info') or {}
    name = model_info.get('name')
    provider = model_info.get('provider')
    if isinstance(name, str) and name:
        return f'{provider}/{name}' if provider else name
    agent_config = (trial.result.get('config') or {}).get('agent') or {}
    configured = agent_config.get('model_name')
    return configured if isinstance(configured, str) and configured else None


def _group_trials(trials: Iterable[HarborTrial]) -> list[_Group]:
    groups: dict[tuple[Path, str, str | None, str], _Group] = {}
    for trial in trials:
        agent_info = trial.result.get('agent_info') or {}
        key = (
            trial.path.parent,
            str(agent_info.get('name') or 'unknown'),
            _model_name(trial.result),
            str(trial.result.get('source') or HARBOR_ADHOC_DATASET),
        )
        groups.setdefault(key, _Group(*key)).trials.append(trial)
    for group in groups.values():
        group.trials.sort(key=lambda trial: trial.name)
    return [groups[key] for key in sorted(groups, key=str)]


def _job_file(job_dir: Path, required_key: str) -> dict[str, Any] | None:
    for name in ('result.json', 'config.json'):
        value, _ = _read_json(job_dir / name)
        if isinstance(value, dict) and required_key in value:
            return value
    return None


def _timestamp(value: Any) -> datetime | None:
    """An ISO 8601 time that states its zone; None for one that does not."""
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else None


def _unix(moment: datetime) -> str:
    return str(moment.timestamp())


def _duration_ms(span: Any) -> float | None:
    if not isinstance(span, Mapping):
        return None
    start = _timestamp(span.get('started_at'))
    end = _timestamp(span.get('finished_at'))
    if start is None or end is None or end < start:
        return None
    return (end - start).total_seconds() * 1000


# ----------------------------------------------------------------------------
# Scores: Harbor's metrics and pass@k


@dataclass
class _Score:
    reward_key: str | None
    aggregation: str
    value: float
    num_samples: int | None
    details: dict[str, str]

    @property
    def result_id(self) -> str:
        if self.aggregation.startswith('pass@'):
            return self.aggregation
        return f'{self.reward_key}:{self.aggregation}'


def _reward_keys(trials: Iterable[HarborTrial]) -> list[str]:
    return sorted({key for trial in trials for key in trial.rewards})


def harbor_mean(rewards: list[dict[str, float]]) -> dict[str, float]:
    """Harbor's default ``Mean`` metric over a list of reward dicts.

    With one reward key across the list the result is ``{'mean': value}``;
    with several it is one mean per key, a trial missing a key counting 0.
    """
    keys = sorted({key for reward in rewards for key in reward})
    if len(keys) <= 1:
        values = [next(iter(reward.values()), 0) for reward in rewards]
        return {'mean': sum(values) / len(values)}
    return {
        key: sum(reward.get(key, 0) for reward in rewards) / len(rewards)
        for key in keys
    }


def _eligible_k_values(max_k: int) -> list[int]:
    values: set[int] = set()
    k = 2
    while k <= max_k:
        values.add(k)
        k *= 2
    k = 5
    while k <= max_k:
        values.add(k)
        k += 5
    return sorted(values)


def _pass_at_k_for_task(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    product = 1.0
    for i in range(k):
        product *= (n - c - i) / (n - i)
    return 1.0 - product


def harbor_pass_at_k(trials: Iterable[HarborTrial]) -> dict[int, float]:
    """pass@k as Harbor computes it for one group of trials.

    Only trials with a valid single 0/1 reward count; any other reward makes
    pass@k undefined (empty). ``k`` runs over 2, 4, 8, ... and 5, 10, 15, ...
    up to the fewest trials any task has.
    """
    successes: dict[str, list[int]] = defaultdict(list)
    seen_keys: set[str] = set()
    for trial in trials:
        if not reward_is_valid(trial.result):
            continue
        rewards = trial.rewards
        if not rewards:
            continue
        if len(rewards) != 1:
            return {}
        key, value = next(iter(rewards.items()))
        seen_keys.add(key)
        if len(seen_keys) > 1 or value not in (0, 1):
            return {}
        successes[str(trial.result['task_name'])].append(int(value))
    if not successes:
        return {}
    k_values = _eligible_k_values(min(len(s) for s in successes.values()))
    return {
        k: sum(
            _pass_at_k_for_task(len(s), sum(s), k) for s in successes.values()
        )
        / len(successes)
        for k in k_values
    }


def _recorded_scores(
    group: _Group,
    reward_keys: list[str],
    stats: Mapping[str, Any],
    job_result: Mapping[str, Any],
) -> list[_Score]:
    details = {
        'computed_by': 'harbor',
        'harbor_evals_key': group.evals_key,
        'trials_converted': str(len(group.trials)),
    }
    for source, name in (
        (stats, 'n_trials'),
        (stats, 'n_errors'),
        (job_result, 'n_total_trials'),
    ):
        if _is_number(source.get(name)):
            details[f'harbor_{name}'] = str(source[name])

    scores: list[_Score] = []
    metrics = stats.get('metrics') or []
    for index, metric in enumerate(metrics):
        if not isinstance(metric, Mapping):
            continue
        for name, value in metric.items():
            if not _is_number(value):
                continue
            if len(reward_keys) <= 1:
                # One reward key: Harbor names the value after the metric.
                reward_key = reward_keys[0] if reward_keys else None
                aggregation = str(name)
            else:
                # Several keys: Harbor names each value after its reward key
                # and the metric's own name is not recorded.
                reward_key = str(name)
                aggregation = (
                    'mean' if len(metrics) == 1 else f'metric{index + 1}'
                )
            scores.append(
                _Score(
                    reward_key,
                    aggregation,
                    float(value),
                    None,
                    {**details, 'harbor_metric_index': str(index)},
                )
            )
    pass_at_k = stats.get('pass_at_k')
    recorded_k = (
        sorted(pass_at_k.items(), key=lambda item: int(item[0]))
        if isinstance(pass_at_k, Mapping)
        else []
    )
    for k, value in recorded_k:
        if _is_number(value):
            scores.append(
                _Score(
                    None, f'pass@{int(k)}', float(value), None, dict(details)
                )
            )
    return scores


def _computed_scores(group: _Group) -> list[_Score]:
    valid = [
        trial.rewards
        for trial in group.trials
        if reward_is_valid(trial.result) and trial.rewards
    ]
    if not valid:
        return []
    details = {
        'computed_by': 'every_eval_ever',
        'method': (
            "Harbor's default Mean metric (harbor.metrics.mean) over the "
            'trials whose reward Harbor counts as valid'
        ),
        'harbor_evals_key': group.evals_key,
        'trials_converted': str(len(group.trials)),
        'trials_with_valid_reward': str(len(valid)),
    }
    valid_keys = sorted({key for reward in valid for key in reward})
    scores = []
    for name, value in harbor_mean(valid).items():
        reward_key = name if len(valid_keys) > 1 else valid_keys[0]
        scores.append(
            _Score(reward_key, 'mean', float(value), len(valid), dict(details))
        )
    pass_details = {
        **details,
        'method': (
            "Harbor's pass@k (harbor.utils.pass_at_k) over the trials whose "
            'reward Harbor counts as valid'
        ),
    }
    for k, value in harbor_pass_at_k(group.trials).items():
        scores.append(
            _Score(None, f'pass@{k}', value, len(valid), dict(pass_details))
        )
    return scores


# ----------------------------------------------------------------------------
# Building the records


@dataclass
class HarborConversionOptions:
    """What the caller states that Harbor's files do not."""

    source_organization_name: str = 'unknown'
    evaluator_relationship: str = 'third_party'
    source_organization_url: str | None = None
    source_organization_logo_url: str | None = None
    eval_library_name: str = HARBOR_SOURCE_NAME
    eval_library_version: str = 'unknown'
    dataset_name: str | None = None
    model_id: str | None = None
    tasks_dir: Path | None = None


def _text(message: Any) -> str | None:
    """The text of an ATIF message: a string, or its text parts joined."""
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        parts = [
            part.get('text')
            for part in message
            if isinstance(part, dict)
            and part.get('type') == 'text'
            and isinstance(part.get('text'), str)
        ]
        return '\n'.join(parts) if parts else None
    return None


def _task_instruction(trial: HarborTrial, tasks_dir: Path | None) -> str | None:
    if tasks_dir is None:
        return None
    task_id = trial.result.get('task_id') or {}
    candidates = []
    if isinstance(task_id, Mapping) and isinstance(task_id.get('path'), str):
        candidates.append(task_id['path'])
    candidates.append(str(trial.result['task_name']))
    for relative in candidates:
        path = tasks_dir / relative / 'instruction.md'
        if path.is_file():
            return path.read_text(encoding='utf-8')
    return None


def _sample_hash(raw: str, reference: list[str]) -> str:
    payload = json.dumps(
        {'raw': raw, 'reference': reference},
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _interaction(trajectory: Mapping[str, Any]) -> InteractionType:
    steps = trajectory.get('steps') or []
    if any(step.get('tool_calls') for step in steps):
        return InteractionType.agentic
    agent_steps = [step for step in steps if step.get('source') == 'agent']
    if len(agent_steps) > 1:
        return InteractionType.multi_turn
    return InteractionType.single_turn


def _error(trial: HarborTrial) -> str | None:
    messages = [
        f'{exception.get("exception_type")}: '
        f'{exception.get("exception_message")}'
        for exception in recorded_exceptions(trial.result)
    ]
    return '\n'.join(messages) or None


def _string_metadata(values: Mapping[str, Any]) -> dict[str, str]:
    return {
        key: str(value)
        for key, value in values.items()
        if value is not None and value != ''
    }


def _sample_rows(
    trial: HarborTrial,
    *,
    run_uuid: str,
    evaluation_id: str,
    evaluation_name: str,
    model_id: str,
    result_ids: Mapping[str, str],
    reward_keys: list[str],
    options: HarborConversionOptions,
) -> list[InstanceLevelEvaluationLog]:
    trajectory = trial.trajectory or {}
    steps = trajectory.get('steps') or []
    first_user = next(
        (
            _text(step.get('message'))
            for step in steps
            if step.get('source') == 'user'
        ),
        None,
    )
    instruction = _task_instruction(trial, options.tasks_dir)
    if instruction is not None:
        input_source = 'task instruction.md'
        input_ = Input(raw=instruction, formatted=first_user, reference=[])
        sample_hash = _sample_hash(instruction, [])
    elif first_user is not None:
        input_source = 'first user step of agent/trajectory.json'
        input_ = Input(raw=first_user, reference=[])
        sample_hash = None
    elif trial.trajectory is None:
        raise ValueError(
            f'{trial.trajectory_problem} and no task instruction was given '
            '(--tasks_dir), so the trial has no input to record; its reward '
            'still counts in the aggregate'
        )
    else:
        raise ValueError(
            'no task instruction was given and agent/trajectory.json has no '
            'user step to take the input from'
        )

    # A trial is one agent's attempt at a task; with no usable trajectory
    # there are no steps to classify, so it is recorded as the agent run it is.
    interaction_type = (
        _interaction(trajectory)
        if trial.trajectory is not None
        else InteractionType.agentic
    )
    output = None
    if interaction_type == InteractionType.single_turn:
        final = next(
            (
                _text(step.get('message'))
                for step in reversed(steps)
                if step.get('source') == 'agent'
            ),
            None,
        )
        if final is None:
            raise ValueError(
                'agent/trajectory.json records no agent step, so there is no '
                'output to record'
            )
        output = Output(raw=[final])

    agent_info = trial.result.get('agent_info') or {}
    agent_result = trial.result.get('agent_result') or {}
    task_id = trial.result.get('task_id') or {}
    token_usage = None
    if _is_number(agent_result.get('n_input_tokens')) and _is_number(
        agent_result.get('n_output_tokens')
    ):
        token_usage = TokenUsage(
            input_tokens=int(agent_result['n_input_tokens']),
            output_tokens=int(agent_result['n_output_tokens']),
            total_tokens=int(agent_result['n_input_tokens'])
            + int(agent_result['n_output_tokens']),
        )
    trial_ms = _duration_ms(trial.result)
    agent_ms = _duration_ms(trial.result.get('agent_execution'))
    phases = {
        name: duration
        for name in (
            'environment_setup',
            'agent_setup',
            'agent_execution',
            'verifier',
        )
        if (duration := _duration_ms(trial.result.get(name))) is not None
    }
    performance = (
        Performance(
            latency_ms=trial_ms,
            generation_time_ms=agent_ms,
            additional_details={
                f'{name}_ms': value for name, value in phases.items()
            }
            or None,
        )
        if trial_ms is not None or agent_ms is not None
        else None
    )
    exceptions = recorded_exceptions(trial.result)
    valid_reward = reward_is_valid(trial.result)
    base_metadata = _string_metadata(
        {
            'input_source': input_source,
            'trace_missing': trial.trajectory_problem
            if trial.trajectory is None
            else None,
            'harbor_trial_id': trial.result.get('id'),
            'task_checksum': trial.result.get('task_checksum'),
            'task_path': task_id.get('path')
            if isinstance(task_id, Mapping)
            else None,
            'task_git_url': task_id.get('git_url')
            if isinstance(task_id, Mapping)
            else None,
            'task_git_commit_id': task_id.get('git_commit_id')
            if isinstance(task_id, Mapping)
            else None,
            'agent_version': agent_info.get('version'),
            'n_cache_tokens': agent_result.get('n_cache_tokens'),
            'cost_usd': agent_result.get('cost_usd'),
            'reward_valid': str(valid_reward).lower(),
            'exception_type': ','.join(
                str(exception.get('exception_type')) for exception in exceptions
            ),
        }
    )
    tool_calls = sum(len(step.get('tool_calls') or []) for step in steps)
    rewards = trial.rewards
    error = _error(trial)
    rows = []
    for reward_key in reward_keys or [None]:
        raw_score = rewards.get(reward_key) if reward_key is not None else None
        score = raw_score if valid_reward else None
        row_metadata = dict(base_metadata)
        row_error = error
        if not valid_reward and raw_score is not None:
            row_metadata['raw_verifier_reward'] = str(raw_score)
            invalid_reason = "Harbor marked this trial's reward invalid"
            row_error = (
                f'{error}\n{invalid_reason}' if error else invalid_reason
            )
        elif score is None:
            missing = (
                f'the verifier recorded no {reward_key!r} reward for this trial'
                if rewards
                else 'the verifier recorded no reward for this trial'
            )
            row_error = f'{error}\n{missing}' if error else missing
        rows.append(
            InstanceLevelEvaluationLog(
                schema_version=SCHEMA_VERSION,
                run_uuid=run_uuid,
                evaluation_id=evaluation_id,
                model_id=model_id,
                evaluation_name=evaluation_name,
                evaluation_result_id=result_ids.get(reward_key)
                if reward_key is not None
                else None,
                sample_id=str(trial.result['task_name']),
                sample_hash=sample_hash,
                rollout_id=trial.name,
                interaction_type=interaction_type,
                input=input_,
                output=output,
                answer_attribution=[],
                evaluation=Evaluation(
                    score=score,
                    num_turns=len(steps) or None,
                    tool_calls_count=tool_calls,
                ),
                token_usage=token_usage,
                performance=performance,
                error=row_error,
                metadata=row_metadata,
            )
        )
    return rows


def _trace_row(
    trial: HarborTrial,
    *,
    run_uuid: str,
    evaluation_id: str,
    evaluation_name: str,
    model_id: str,
    sample_hash: str | None,
    result_ids: Mapping[str, str],
) -> dict[str, Any]:
    valid_reward = reward_is_valid(trial.result)
    scores = (
        [
            {'evaluation_result_id': result_ids[key], 'score': value}
            for key, value in trial.rewards.items()
            if key in result_ids
        ]
        if valid_reward
        else []
    )
    linked = dict(trial.linked)
    unresolved = sorted(
        reference
        for document in (trial.trajectory, *linked.values())
        for reference in _file_references(document)
        # A URL resolves for a reader; only a file that was not carried is missing.
        if reference not in linked and '://' not in reference
    )
    additional_details: dict[str, str] = trace_provenance(
        'native_atif',
        [
            f'referenced trajectory file {reference!r} is not in the trial'
            for reference in unresolved
        ],
    )
    if not valid_reward:
        additional_details['reward_valid'] = 'false'
        if trial.rewards:
            additional_details['raw_verifier_rewards'] = json.dumps(
                trial.rewards, sort_keys=True, ensure_ascii=False
            )
    row: dict[str, Any] = {
        'schema_version': SCHEMA_VERSION,
        'run_uuid': run_uuid,
        'evaluation_id': evaluation_id,
        'model_id': model_id,
        'evaluation_name': evaluation_name,
        'sample_id': str(trial.result['task_name']),
        'sample_hash': sample_hash,
        'rollout_id': trial.name,
        'scores': scores or None,
        'trace': trial.trajectory,
        'linked_traces': linked or None,
        'additional_details': additional_details,
    }
    TraceLog.model_validate(row)
    return row


def _model_info(group: _Group, options: HarborConversionOptions) -> ModelInfo:
    paths = {_model_path(trial) for trial in group.trials} - {None}
    if len(paths) != 1:
        raise ValueError(
            'the trials name no model'
            if not paths
            else f'the trials name several models: {sorted(paths)}'
        )
    (model_path,) = paths
    model_id = options.model_id or model_path
    provider = next(
        (
            (trial.result.get('agent_info') or {})
            .get('model_info', {})
            .get('provider')
            for trial in group.trials
            if (trial.result.get('agent_info') or {}).get('model_info')
        ),
        None,
    )
    return ModelInfo(
        name=model_path,
        id=model_id,
        developer=model_id.split('/', 1)[0] if '/' in model_id else None,
        inference_platform=provider,
    )


def _source_data(
    group: _Group, dataset_name: str, job_config: Mapping[str, Any] | None
) -> SourceDataUrl | SourceDataPrivate:
    task_ids = [trial.result.get('task_id') or {} for trial in group.trials]
    git_urls = {
        task_id.get('git_url')
        for task_id in task_ids
        if isinstance(task_id, Mapping)
    }
    commits = {
        task_id.get('git_commit_id')
        for task_id in task_ids
        if isinstance(task_id, Mapping)
    }
    details: dict[str, str] = {'harbor_dataset': group.dataset}
    for dataset in (job_config or {}).get('datasets') or []:
        if (
            isinstance(dataset, Mapping)
            and dataset.get('name') == group.dataset
        ):
            if dataset.get('version'):
                details['harbor_dataset_version'] = str(dataset['version'])
    if len(commits) == 1 and None not in commits:
        details['git_commit_id'] = str(next(iter(commits)))
    if len(git_urls) == 1 and None not in git_urls:
        return SourceDataUrl(
            dataset_name=dataset_name,
            source_type='url',
            url=[str(next(iter(git_urls)))],
            additional_details=details,
        )
    return SourceDataPrivate(
        dataset_name=dataset_name,
        source_type='other',
        additional_details=details,
    )


def _generation_config(
    group: _Group, job_config: Mapping[str, Any] | None
) -> GenerationConfig:
    versions = sorted(
        {
            str((trial.result.get('agent_info') or {}).get('version'))
            for trial in group.trials
            if (trial.result.get('agent_info') or {}).get('version')
        }
    )
    agent_config = (group.trials[0].result.get('config') or {}).get(
        'agent'
    ) or {}
    kwargs = agent_config.get('kwargs') or {}
    args: dict[str, Any] = {}
    for name, kind in _GENERATION_KWARGS.items():
        value = kwargs.get(name)
        if value is None or isinstance(value, bool):
            continue
        if kind is str and isinstance(value, str):
            args[name] = value
        elif kind is not str and _is_number(value):
            args[name] = kind(value)
    attempts = (job_config or {}).get('n_attempts')
    if isinstance(attempts, int) and not isinstance(attempts, bool):
        args['max_attempts'] = attempts
    agent_details = _string_metadata(
        {
            'agent_name': group.agent_name,
            'agent_version': ','.join(versions),
            'agent_import_path': agent_config.get('import_path'),
        }
    )
    return GenerationConfig(
        generation_args=GenerationArgs(**args) if args else None,
        additional_details=agentic_eval_details(
            agentic_additional_details=agent_details
        )
        or None,
    )


def _evaluation_result(
    score: _Score,
    *,
    evaluation_name: str,
    source_data: SourceDataUrl | SourceDataPrivate,
    timestamp: str,
    generation_config: GenerationConfig,
) -> EvaluationResult:
    if score.aggregation.startswith('pass@'):
        description = (
            f'{score.aggregation}: the chance that at least one of k trials '
            'of a task passes, averaged over tasks'
        )
        fields = metric_config_fields(
            score.aggregation, harness=HARBOR_SOURCE_NAME
        )
        fields.update(min_score=0.0, max_score=1.0)
        fields['additional_details'] = {
            key: value
            for key, value in (fields.get('additional_details') or {}).items()
            if key != 'bounds_status'
        } or None
    else:
        description = (
            f"{score.aggregation} of the verifier's {score.reward_key!r} "
            'reward over trials'
        )
        fields = metric_config_fields(
            score.reward_key,
            harness=HARBOR_SOURCE_NAME,
            metric_parameters={'aggregation': score.aggregation},
        )
    return EvaluationResult(
        evaluation_result_id=score.result_id,
        evaluation_name=evaluation_name,
        source_data=source_data,
        evaluation_results_timestamp=timestamp,
        metric_config=MetricConfig(
            evaluation_description=description,
            metric_name=score.aggregation
            if score.aggregation.startswith('pass@')
            else score.reward_key,
            **fields,
        ),
        score_details=ScoreDetails(
            score=score.value,
            uncertainty=Uncertainty(num_samples=score.num_samples)
            if score.num_samples
            else None,
            additional_details=score.details,
        ),
        generation_config=generation_config,
    )


def _write_samples(
    rows: list[InstanceLevelEvaluationLog], path: Path
) -> tuple[str, int]:
    digest = hashlib.sha256()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        for row in rows:
            record = row.model_dump(mode='json', exclude_none=True)
            payload = (
                json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'
            ).encode('utf-8')
            handle.write(payload)
            digest.update(payload)
    return digest.hexdigest(), len(rows)


def _convert_group(
    group: _Group,
    options: HarborConversionOptions,
    staged_output_dir: Path | None,
    failures: list[SourceRecordFailure],
) -> tuple[EvaluationLog, str] | None:
    job_result = _job_file(group.job_dir, 'stats')
    job_config = _job_file(group.job_dir, 'agents')
    stats = (((job_result or {}).get('stats') or {}).get('evals') or {}).get(
        group.evals_key
    )
    recorded_keys = (
        (stats.get('reward_stats') or {}).keys()
        if isinstance(stats, Mapping)
        else ()
    )
    valid_reward_keys = _reward_keys(
        trial for trial in group.trials if reward_is_valid(trial.result)
    )
    reward_keys = sorted(
        set(valid_reward_keys or _reward_keys(group.trials))
        | {str(key) for key in recorded_keys}
    )
    scores = (
        _recorded_scores(group, reward_keys, stats, job_result or {})
        if isinstance(stats, Mapping) and stats.get('metrics')
        else _computed_scores(group)
    )
    if not scores:
        raise ValueError(
            f'{group.evals_key}: no trial has a reward Harbor counts as valid '
            'and the job records no metric, so there is no score to publish'
        )

    dataset_name = options.dataset_name or group.dataset
    model_info = _model_info(group, options)
    # The first trial's start; Harbor writes the job's own start without a
    # time zone, so it cannot be placed on the timeline.
    started = [
        moment
        for trial in group.trials
        if (moment := _timestamp(trial.result.get('started_at'))) is not None
    ]
    timestamp = _unix(min(started)) if started else get_current_unix_timestamp()
    evaluation_id = (
        f'{dataset_name}/{group.agent_name}__'
        f'{model_info.id.replace("/", "_")}/{timestamp}'
    )
    source_data = _source_data(group, dataset_name, job_config)
    generation_config = _generation_config(group, job_config)
    results = [
        _evaluation_result(
            score,
            evaluation_name=dataset_name,
            source_data=source_data,
            timestamp=timestamp,
            generation_config=generation_config,
        )
        for score in scores
    ]
    result_ids: dict[str, str] = {}
    for score in scores:
        if score.reward_key is not None and not score.aggregation.startswith(
            'pass@'
        ):
            result_ids.setdefault(score.reward_key, score.result_id)

    file_uuid = str(uuid.uuid4())
    sample_rows: list[InstanceLevelEvaluationLog] = []
    trace_rows: list[dict[str, Any]] = []
    for trial in group.trials:
        source_ref = str(trial.path)
        try:
            rows = _sample_rows(
                trial,
                run_uuid=file_uuid,
                evaluation_id=evaluation_id,
                evaluation_name=dataset_name,
                model_id=model_info.id,
                result_ids=result_ids,
                reward_keys=reward_keys,
                options=options,
            )
            # A trial without a usable trajectory keeps its samples rows;
            # it just has no trace row.
            trace = (
                _trace_row(
                    trial,
                    run_uuid=file_uuid,
                    evaluation_id=evaluation_id,
                    evaluation_name=dataset_name,
                    model_id=model_info.id,
                    sample_hash=rows[0].sample_hash,
                    result_ids=result_ids,
                )
                if trial.trajectory is not None
                else None
            )
        except (ValueError, ValidationError) as exc:
            failures.append(
                SourceRecordFailure(source_ref=source_ref, reason=str(exc))
            )
            continue
        sample_rows.extend(rows)
        if trace is not None:
            trace_rows.append(trace)

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        run_uuid=file_uuid,
        evaluation_id=evaluation_id,
        evaluation_timestamp=timestamp,
        retrieved_timestamp=get_current_unix_timestamp(),
        source_metadata=SourceMetadata(
            source_name=HARBOR_SOURCE_NAME,
            source_type=SourceType.evaluation_run,
            source_organization_name=options.source_organization_name,
            source_organization_url=options.source_organization_url,
            source_organization_logo_url=options.source_organization_logo_url,
            evaluator_relationship=EvaluatorRelationship(
                options.evaluator_relationship
            ),
            additional_details=(
                {'metrics_with_unknown_bounds': str(unknown)}
                if (
                    unknown := count_unknown_bounds(
                        result.metric_config for result in results
                    )
                )
                else None
            ),
        ),
        eval_library=EvalLibrary(
            name=options.eval_library_name,
            version=options.eval_library_version,
        ),
        model_info=model_info,
        evaluation_results=results,
    )

    if sample_rows and staged_output_dir is not None:
        from every_eval_ever import io as eee_io
        from every_eval_ever.helpers.io import flat_object_path

        items_repo_path = flat_object_path(
            file_uuid, suffix=eee_io.ITEMS_SUFFIX
        )
        checksum, total = _write_samples(
            sample_rows,
            Path(staged_output_dir) / items_repo_path,
        )
        log.detailed_evaluation_results = DetailedEvaluationResults(
            format=Format.jsonl,
            file_path=items_repo_path,
            item_score_type=infer_item_score_type(
                row.evaluation.score for row in sample_rows
            ),
            hash_algorithm=HashAlgorithm.sha256,
            checksum=checksum,
            total_rows=total,
        )
        log.detailed_traces = stage_traces(
            trace_rows,
            staged_output_dir=staged_output_dir,
            collection=dataset_name,
            model_id=model_info.id,
            developer=model_info.developer,
            file_uuid=file_uuid,
        )
    return log, file_uuid


def convert_directory(
    root: str | Path,
    options: HarborConversionOptions | None = None,
    *,
    staged_output_dir: str | Path | None = None,
) -> SourceConversionResult[tuple[EvaluationLog, str]]:
    """Convert every Harbor trial under ``root``.

    Returns one ``(aggregate, file_uuid)`` record per group of trials. With
    ``staged_output_dir`` the samples and traces files are written there,
    named by ``file_uuid``, for ``publish_evaluation_logs``; without it only
    the aggregates are built. A trial that cannot be read, or whose main
    trajectory is missing or not valid ATIF, is a failure: its samples rows
    and trace are left out while its reward still counts in the aggregate.
    A file in ``agent/`` that is not an ATIF trajectory is an exclusion.
    """
    options = options or HarborConversionOptions()
    staged = Path(staged_output_dir) if staged_output_dir is not None else None
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    trials: list[HarborTrial] = []
    trial_dirs = find_trial_dirs(root)
    if not trial_dirs:
        raise ValueError(f'no Harbor trial directories found under {root}')
    for trial_dir in trial_dirs:
        try:
            trial = load_trial(trial_dir)
        except ValueError as exc:
            failures.append(
                SourceRecordFailure(source_ref=str(trial_dir), reason=str(exc))
            )
            continue
        trials.append(trial)
        exclusions.extend(
            SourceRecordExclusion(
                source_ref=str(trial.path / relative),
                reason=f'{problem}; not carried in linked_traces',
            )
            for relative, problem in trial.skipped_files
        )

    records: list[tuple[EvaluationLog, str]] = []
    for group in _group_trials(trials):
        try:
            converted = _convert_group(group, options, staged, failures)
        except (ValueError, ValidationError) as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=str(group.job_dir),
                    reason=f'{group.evals_key}: {exc}',
                )
            )
            continue
        if converted is not None:
            records.append(converted)
    return SourceConversionResult(
        source_name=f'Harbor trials under {root}',
        total_records=len(trial_dirs),
        records=records,
        failures=failures,
        exclusions=exclusions,
    )

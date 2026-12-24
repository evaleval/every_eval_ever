"""Instance-level adapter for converting Harbor per-trial results and ATIF trajectories."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, Optional, Union

from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.eval_types import (
    DetailedEvaluationResults,
    Format,
    HashAlgorithm,
)
from every_eval_ever.helpers.io import datastore_repo_file_path
from every_eval_ever.instance_level_types import (
    AnswerAttributionItem,
    Evaluation,
    Input,
    InstanceLevelEvaluationLog,
    InteractionType,
    Message,
    Output,
    Performance,
    TokenUsage,
    ToolCall,
)

from .adapter import HarborEvalContext, HarborMetricBinding
from .utils import (
    duration_ms,
    extract_trial_rewards,
    is_int,
    is_number,
    metric_key,
)

# Graded, continuous, or dispersion metric names where a 1.0 trial reward is
# never a binary correctness claim under the v0.3.0 is_correct rule.
_NON_BINARY_METRIC_NAMES: frozenset[str] = frozenset(
    {
        'bertscore',
        'bits_per_byte',
        'bleu',
        'bootstrap_stderr',
        'brier_score',
        'cer',
        'chrf',
        'cider',
        'edit_distance',
        'f1',
        'f1_score',
        'kendall',
        'latency',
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
        'spearman',
        'speedup',
        'std',
        'stderr',
        'ter',
        'var',
        'variance',
        'wer',
    }
)
_NON_BINARY_PREFIXES: tuple[str, ...] = (
    'bertscore_',
    'bleu_',
    'chrf_',
    'rouge',
)


def _is_non_binary_name(name: str | None) -> bool:
    if not name:
        return False
    normalized = metric_key(name)
    return (
        normalized in _NON_BINARY_METRIC_NAMES
        or normalized.startswith(_NON_BINARY_PREFIXES)
        or normalized.endswith('_stderr')
    )


class HarborInstanceLevelAdapter:
    """Converts Harbor per-trial results into EEE instance-level JSONL rows.

    Emits one row per ``(trial, aggregate result)`` pair that carries a valid
    finite numeric reward. When an ATIF trajectory file exists under
    ``<trial_dir>/agent/trajectory.json``, its steps and tool observations are
    mapped into ``messages`` with ``interaction_type='agentic'`` (or
    ``'multi_turn'`` when no tool calls occurred); otherwise the row uses
    ``interaction_type='single_turn'``.
    """

    def transform_samples(
        self,
        context: HarborEvalContext,
        evaluation_id: str,
        model_id: str,
    ) -> list[InstanceLevelEvaluationLog]:
        """Transform one Harbor evaluation group's trials into instance rows."""
        rows: list[InstanceLevelEvaluationLog] = []
        for trial in context.trials:
            rewards = extract_trial_rewards(trial)
            if not rewards:
                continue
            trial_name = str(trial['trial_name'])
            trial_dir = context.trial_dirs.get(trial_name)
            trajectory, trajectory_error = self._load_trajectory(trial_dir)
            rows.extend(
                self._transform_trial(
                    trial=trial,
                    rewards=rewards,
                    trajectory=trajectory,
                    trajectory_error=trajectory_error,
                    bindings=context.metric_bindings,
                    evaluation_id=evaluation_id,
                    model_id=model_id,
                    evaluation_name=context.evaluation_name,
                )
            )
        return rows

    def transform_and_save(
        self,
        context: HarborEvalContext,
        evaluation_id: str,
        model_id: str,
        output_dir: Optional[Union[str, Path]] = None,
        file_uuid: Optional[str] = None,
        collection: Optional[str] = None,
        developer: Optional[str] = None,
    ) -> Optional[DetailedEvaluationResults]:
        """Transform trials and write ``{uuid}_samples.jsonl``, returning a pointer."""
        if output_dir is None:
            return None
        if file_uuid is None:
            raise ValueError(
                'file_uuid is required when writing Harbor samples'
            )
        try:
            parsed_uuid = uuid.UUID(file_uuid)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f'invalid file_uuid: {file_uuid!r}') from exc
        if parsed_uuid.version != 4:
            raise ValueError(f'file_uuid must be UUIDv4: {file_uuid!r}')
        file_uuid = str(parsed_uuid)
        expected_name = f'{file_uuid}_samples.jsonl'
        repository_file_path = datastore_repo_file_path(
            collection,
            model_id,
            developer,
            expected_name,
        )

        logs = self.transform_samples(context, evaluation_id, model_id)
        if not logs:
            return None

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_dir / expected_name
        serialized = '\n'.join(
            json.dumps(
                log.model_dump(mode='json'),
                ensure_ascii=False,
                allow_nan=False,
            )
            for log in logs
        )
        out_file.write_text(serialized + '\n', encoding='utf-8')
        file_hash = hashlib.sha256(out_file.read_bytes()).hexdigest()

        return DetailedEvaluationResults(
            format=Format.jsonl,
            file_path=repository_file_path,
            hash_algorithm=HashAlgorithm.sha256,
            checksum=file_hash,
            total_rows=len(logs),
        )

    @staticmethod
    def _load_trajectory(
        trial_dir: Path | None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Load an ATIF trajectory file, returning ``(payload, error_note)``."""
        if trial_dir is None:
            return None, None
        traj_path = trial_dir / 'agent' / 'trajectory.json'
        if not traj_path.is_file():
            return None, None
        try:
            loaded = json.loads(traj_path.read_text(encoding='utf-8'))
        except Exception as exc:
            return None, f'invalid JSON: {exc}'
        if not isinstance(loaded, dict):
            return None, 'trajectory root must be a JSON object'
        steps = loaded.get('steps')
        if not isinstance(steps, list) or not steps:
            return None, 'missing or empty steps list'
        return loaded, None

    @staticmethod
    def _flatten_content(content: Any) -> str:
        if content is None:
            return ''
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    text = part.get('text')
                    if isinstance(text, str):
                        parts.append(text)
                elif isinstance(part, str):
                    parts.append(part)
            return '\n'.join(parts)
        return str(content)

    def _convert_trajectory(
        self, trajectory: dict[str, Any]
    ) -> tuple[list[Message], str | None, int]:
        """Convert ATIF steps to EEE Messages, returning (messages, first_user_text, tool_calls)."""
        messages: list[Message] = []
        first_user_text: str | None = None
        total_tool_calls = 0
        turn_idx = 0

        role_map = {
            'system': 'system',
            'user': 'user',
            'agent': 'assistant',
        }

        for step in trajectory.get('steps') or []:
            if not isinstance(step, dict):
                continue
            source = str(step.get('source') or '')
            role = role_map.get(source, source or 'assistant')
            text = self._flatten_content(step.get('message'))
            if role == 'user' and first_user_text is None and text:
                first_user_text = text

            reasoning = step.get('reasoning_content')
            raw_tool_calls = step.get('tool_calls') or []
            tool_calls: list[ToolCall] | None = None
            if isinstance(raw_tool_calls, list) and raw_tool_calls:
                parsed_calls: list[ToolCall] = []
                for idx, tc in enumerate(raw_tool_calls):
                    if not isinstance(tc, dict):
                        continue
                    call_id = str(
                        tc.get('tool_call_id') or f'call_{turn_idx}_{idx}'
                    )
                    func_name = str(tc.get('function_name') or 'tool')
                    raw_args = tc.get('arguments')
                    args_map: dict[str, str] | None = None
                    if isinstance(raw_args, dict) and raw_args:
                        args_map = {
                            str(k): (
                                v
                                if isinstance(v, str)
                                else json.dumps(v, sort_keys=True)
                            )
                            for k, v in raw_args.items()
                        }
                    parsed_calls.append(
                        ToolCall(id=call_id, name=func_name, arguments=args_map)
                    )
                if parsed_calls:
                    tool_calls = parsed_calls
                    total_tool_calls += len(parsed_calls)

            messages.append(
                Message(
                    turn_idx=turn_idx,
                    role=role,
                    content=text if text != '' else None,
                    reasoning_trace=(
                        str(reasoning) if reasoning is not None else None
                    ),
                    tool_calls=tool_calls,
                )
            )
            turn_idx += 1

            observation = step.get('observation')
            if isinstance(observation, dict):
                for obs in observation.get('results') or []:
                    if not isinstance(obs, dict):
                        continue
                    obs_text = self._flatten_content(obs.get('content'))
                    source_call_id = obs.get('source_call_id')
                    messages.append(
                        Message(
                            turn_idx=turn_idx,
                            role='tool',
                            content=obs_text if obs_text != '' else None,
                            tool_call_id=(
                                [str(source_call_id)]
                                if source_call_id is not None
                                else None
                            ),
                        )
                    )
                    turn_idx += 1

        return messages, first_user_text, total_tool_calls

    def _transform_trial(
        self,
        *,
        trial: dict[str, Any],
        rewards: dict[str, float],
        trajectory: dict[str, Any] | None,
        trajectory_error: str | None = None,
        bindings: list[HarborMetricBinding],
        evaluation_id: str,
        model_id: str,
        evaluation_name: str,
    ) -> list[InstanceLevelEvaluationLog]:
        task_name = str(trial.get('task_name') or '')
        trial_name = str(trial.get('trial_name') or task_name)

        messages: list[Message] | None = None
        output: Output | None = None
        input_raw = task_name
        total_tool_calls = 0

        if trajectory is not None:
            converted_msgs, first_user_text, total_tool_calls = (
                self._convert_trajectory(trajectory)
            )
            if converted_msgs:
                if first_user_text:
                    input_raw = first_user_text
                has_tool_activity = total_tool_calls > 0 or any(
                    msg.role == 'tool' for msg in converted_msgs
                )
                interaction_type = (
                    InteractionType.agentic
                    if has_tool_activity
                    else InteractionType.multi_turn
                )
                messages = converted_msgs
            else:
                if trajectory_error is None:
                    trajectory_error = (
                        'trajectory contained no valid step objects'
                    )
                interaction_type = InteractionType.single_turn
                output = Output(raw=[''])
        else:
            interaction_type = InteractionType.single_turn
            output = Output(raw=[''])

        hash_payload = json.dumps(
            {'raw': input_raw, 'reference': ''}, sort_keys=True
        )
        sample_hash = hashlib.sha256(hash_payload.encode('utf-8')).hexdigest()

        token_usage = self._token_usage(trial)
        performance = self._performance(trial)
        error_text = self._error_text(trial)
        base_metadata = self._trial_metadata(trial)
        if trajectory_error is not None:
            base_metadata['trajectory_load_error'] = trajectory_error

        sole_key = next(iter(rewards)) if len(rewards) == 1 else None
        rows: list[InstanceLevelEvaluationLog] = []
        for binding in bindings:
            reward_key = binding.reward_key or sole_key
            if reward_key is None or reward_key not in rewards:
                continue
            score = rewards[reward_key]
            if binding.is_pass_at_k and score not in (0.0, 1.0):
                continue

            is_correct = (
                binding.is_binary_metric
                and not _is_non_binary_name(binding.metric_name)
                and not _is_non_binary_name(reward_key)
                and score == 1.0
            )
            row_metadata = dict(base_metadata)
            row_metadata['reward_key'] = reward_key
            row_metadata['metric'] = binding.metric_name

            answer_attribution: list[AnswerAttributionItem] = []
            if messages is None:
                answer_attribution = [
                    AnswerAttributionItem(
                        turn_idx=0,
                        source='output.raw',
                        extracted_value='',
                        extraction_method='harbor_verifier',
                        is_terminal=True,
                    )
                ]

            rows.append(
                InstanceLevelEvaluationLog(
                    schema_version=SCHEMA_VERSION,
                    evaluation_id=evaluation_id,
                    model_id=model_id,
                    evaluation_name=evaluation_name,
                    evaluation_result_id=binding.result_id,
                    sample_id=trial_name,
                    sample_hash=sample_hash,
                    interaction_type=interaction_type,
                    input=Input(raw=input_raw, reference=[]),
                    output=output,
                    messages=messages,
                    answer_attribution=answer_attribution,
                    evaluation=Evaluation(
                        score=score,
                        is_correct=is_correct,
                        num_turns=len(messages) if messages else 1,
                        tool_calls_count=total_tool_calls if messages else 0,
                    ),
                    token_usage=token_usage,
                    performance=performance,
                    error=error_text,
                    metadata=row_metadata,
                )
            )
        return rows

    @staticmethod
    def _token_usage(trial: dict[str, Any]) -> Optional[TokenUsage]:
        contexts: list[dict[str, Any]] = []
        agent_result = trial.get('agent_result')
        if isinstance(agent_result, dict):
            contexts.append(agent_result)
        else:
            for step in trial.get('step_results') or []:
                if isinstance(step, dict) and isinstance(
                    step.get('agent_result'), dict
                ):
                    contexts.append(step['agent_result'])

        if not contexts:
            return None

        in_tokens: int | None = None
        out_tokens: int | None = None
        cache_tokens: int | None = None
        for ctx in contexts:
            raw_in = ctx.get('n_input_tokens')
            raw_out = ctx.get('n_output_tokens')
            raw_cache = ctx.get('n_cache_tokens')
            if is_int(raw_in) and raw_in >= 0:
                in_tokens = (in_tokens or 0) + raw_in
            if is_int(raw_out) and raw_out >= 0:
                out_tokens = (out_tokens or 0) + raw_out
            if is_int(raw_cache) and raw_cache >= 0:
                cache_tokens = (cache_tokens or 0) + raw_cache

        if in_tokens is None and out_tokens is None:
            return None
        in_val = in_tokens or 0
        out_val = out_tokens or 0
        return TokenUsage(
            input_tokens=in_val,
            output_tokens=out_val,
            total_tokens=in_val + out_val,
            input_tokens_cache_read=cache_tokens,
        )

    @staticmethod
    def _performance(trial: dict[str, Any]) -> Optional[Performance]:
        total_ms = duration_ms(
            trial.get('started_at'), trial.get('finished_at')
        )
        agent_exec = trial.get('agent_execution')
        gen_ms = (
            duration_ms(
                agent_exec.get('started_at'), agent_exec.get('finished_at')
            )
            if isinstance(agent_exec, dict)
            else None
        )
        details: dict[str, str] = {}
        for phase_key, detail_key in (
            ('environment_setup', 'environment_setup_ms'),
            ('agent_setup', 'agent_setup_ms'),
            ('verifier', 'verifier_ms'),
        ):
            phase = trial.get(phase_key)
            if isinstance(phase, dict):
                ms = duration_ms(
                    phase.get('started_at'), phase.get('finished_at')
                )
                if ms is not None:
                    details[detail_key] = f'{ms:.1f}'

        agent_result = trial.get('agent_result')
        if isinstance(agent_result, dict) and is_number(
            agent_result.get('cost_usd')
        ):
            details['cost_usd'] = str(agent_result['cost_usd'])

        if total_ms is None and gen_ms is None and not details:
            return None
        return Performance(
            latency_ms=total_ms,
            generation_time_ms=gen_ms,
            additional_details=details or None,
        )

    @staticmethod
    def _error_text(trial: dict[str, Any]) -> str | None:
        exc = trial.get('exception_info')
        if not isinstance(exc, dict):
            return None
        exc_type = exc.get('exception_type') or 'Exception'
        exc_msg = exc.get('exception_message') or ''
        return f'{exc_type}: {exc_msg}' if exc_msg else str(exc_type)

    @staticmethod
    def _trial_metadata(trial: dict[str, Any]) -> dict[str, str]:
        meta: dict[str, str] = {}
        for src_key, dst_key in (
            ('task_name', 'task_name'),
            ('trial_name', 'trial_name'),
            ('task_checksum', 'task_checksum'),
            ('verifier_environment_mode', 'verifier_environment_mode'),
        ):
            val = trial.get(src_key)
            if val is not None and str(val):
                meta[dst_key] = str(val)
        agent_info = trial.get('agent_info')
        if isinstance(agent_info, dict):
            if agent_info.get('name'):
                meta['agent_name'] = str(agent_info['name'])
            if agent_info.get('version'):
                meta['agent_version'] = str(agent_info['version'])
        exc = trial.get('exception_info')
        if isinstance(exc, dict) and exc.get('exception_type'):
            meta['exception_type'] = str(exc['exception_type'])
        return meta

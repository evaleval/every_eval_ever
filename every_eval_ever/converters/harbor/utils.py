"""Shared helpers for the Harbor converter."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone

HARBOR_HARNESS_ID = 'harbor'


def metric_key(name: str) -> str:
    """Normalize a Harbor metric name to snake_case."""
    key = re.sub(r'[^a-z0-9]+', '_', name.strip().lower())
    return key.strip('_') or 'metric'


def evaluation_result_id(metric_name: str) -> str:
    """Build the deterministic join key shared by aggregate and instance rows."""
    return metric_key(metric_name)


def pass_at_k_result_id(k: int) -> str:
    """Build the deterministic join key for a Harbor pass@k aggregate result."""
    return f'pass_at_{k}'


def parse_iso_timestamp(value: object) -> datetime | None:
    """Parse an ISO 8601 timestamp string, treating naive datetimes as UTC."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith(('Z', 'z')):
        text = text[:-1] + '+00:00'
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def duration_ms(started_at: object, finished_at: object) -> float | None:
    """Return elapsed milliseconds between two ISO 8601 timestamps."""
    start = parse_iso_timestamp(started_at)
    end = parse_iso_timestamp(finished_at)
    if start is None or end is None:
        return None
    elapsed = (end - start).total_seconds() * 1000.0
    if not math.isfinite(elapsed) or elapsed < 0.0:
        return None
    return elapsed


def is_int(value: object) -> bool:
    """True for genuine ints; JSON booleans are not counts or indices."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: object) -> bool:
    """True for finite numeric values; booleans and NaN/Inf are excluded."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def is_nonfinite_number(value: object) -> bool:
    """True for NaN or infinite numbers; booleans are excluded."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and not math.isfinite(value)
    )


def format_agent_evals_key(
    agent_name: str, model_name: str | None, dataset_name: str
) -> str:
    """Mirror ``harbor.models.job.result.JobStats.format_agent_evals_key``."""
    if model_name:
        return f'{agent_name}__{model_name}__{dataset_name}'
    return f'{agent_name}__{dataset_name}'


def parse_agent_evals_key(
    evals_key: str,
) -> tuple[str, str | None, str]:
    """Parse ``agent__model__dataset`` or ``agent__dataset`` keys."""
    parts = evals_key.split('__')
    if len(parts) >= 3:
        return parts[0], '__'.join(parts[1:-1]), parts[-1]
    if len(parts) == 2:
        return parts[0], None, parts[1]
    return evals_key, None, 'adhoc'


def trial_reward_valid(trial: dict[str, object]) -> bool:
    """Return whether a Harbor TrialResult carries a valid reward."""
    explicit = trial.get('reward_valid')
    if isinstance(explicit, bool):
        return explicit
    verifier = trial.get('verifier_result')
    if not isinstance(verifier, dict):
        return False
    rewards = verifier.get('rewards')
    if not isinstance(rewards, dict) or not rewards:
        return False
    return trial.get('exception_info') is None


def extract_trial_rewards(
    trial: dict[str, object],
) -> dict[str, float]:
    """Return finite numeric rewards from a valid Harbor TrialResult."""
    if not trial_reward_valid(trial):
        return {}
    verifier = trial.get('verifier_result')
    if not isinstance(verifier, dict):
        return {}
    rewards = verifier.get('rewards')
    if not isinstance(rewards, dict):
        return {}
    return {str(k): float(v) for k, v in rewards.items() if is_number(v)}

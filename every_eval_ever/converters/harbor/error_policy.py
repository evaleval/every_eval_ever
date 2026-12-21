"""Which Harbor trial exceptions leave a trial without a valid reward.

Mirrors ``harbor.models.trial.error_policy`` (Harbor 0.27.0, Apache-2.0): an
exception type listed here has ``has_valid_reward=False``; any other type,
including one Harbor does not know, keeps the reward valid. A trial result
written by Harbor 0.27.0 or later states the outcome itself as
``reward_valid``, which is used in preference to this table.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

NO_VALID_REWARD_EXCEPTIONS: frozenset[str] = frozenset(
    {
        # Environment and sandbox failures (retried, not graded).
        'EnvironmentStartTimeoutError',
        'SandboxBuildFailedError',
        'AgentSetupTimeoutError',
        'HealthcheckError',
        'SandboxLikelyOutOfMemoryError',
        'MemoryLimitExceededError',
        'SSHAccessError',
        'GKEExecStreamClosedError',
        'GKEPodNotFoundError',
        'RuntimeRequestError',
        'AddTestsDirError',
        'DownloadVerifierDirError',
        # Model API failures (retried, graded).
        'ApiError',
        'ApiRateLimitError',
        'ApiInternalServerError',
        'ApiOverloadedError',
        'ApiConnectionClosedError',
        'ApiResponseStalledError',
        'UnknownApiError',
        'NetworkConnectionError',
        'ApiConnectionError',
        'ApiUsageLimitError',
        'RateLimitError',
        'InternalServerError',
        'ServiceUnavailableError',
        'APIConnectionError',
        'APIError',
        'Timeout',
        # Request and verifier failures (not retried, graded).
        'UnsupportedModelParametersError',
        'BadRequestError',
        'UnprocessableEntityError',
        'UnsupportedParamsError',
        'APIResponseValidationError',
        'BudgetExceededError',
        'VerifierTimeoutError',
        'RewardFileNotFoundError',
        'RewardFileEmptyError',
        'VerifierOutputParseError',
        # Configuration failures (not retried, not graded).
        'AgentAuthenticationError',
        'ModelNotFoundError',
        'ApiProviderResourceNotFoundError',
        'AgentVersionTooOldError',
        'AuthenticationError',
        'PermissionDeniedError',
        'NotFoundError',
        'ServiceOperationsUnsupportedError',
        'VercelScopeError',
        'DspyImportError',
        'MissingExtraError',
        'RegradeError',
        'CancelledError',
    }
)


def recorded_exceptions(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The trial's exception, then each step's, as Harbor records them."""
    found: list[Mapping[str, Any]] = []
    if isinstance(result.get('exception_info'), Mapping):
        found.append(result['exception_info'])
    for step in result.get('step_results') or []:
        if isinstance(step, Mapping) and isinstance(
            step.get('exception_info'), Mapping
        ):
            found.append(step['exception_info'])
    return found


def _exception_keeps_reward(exception: Mapping[str, Any]) -> bool:
    override = exception.get('policy_override')
    if isinstance(override, Mapping) and isinstance(
        override.get('has_valid_reward'), bool
    ):
        return override['has_valid_reward']
    return exception.get('exception_type') not in NO_VALID_REWARD_EXCEPTIONS


def reward_is_valid(result: Mapping[str, Any]) -> bool:
    """Whether Harbor counts this trial's reward in a job's metrics.

    Uses the trial result's own ``reward_valid`` when it records one;
    otherwise applies Harbor's rule: the verifier recorded at least one reward
    and no recorded exception invalidates it.
    """
    stated = result.get('reward_valid')
    if isinstance(stated, bool):
        return stated
    verifier = result.get('verifier_result')
    rewards = verifier.get('rewards') if isinstance(verifier, Mapping) else None
    if not rewards:
        return False
    return all(
        _exception_keeps_reward(exception)
        for exception in recorded_exceptions(result)
    )

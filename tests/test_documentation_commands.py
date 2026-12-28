"""Keep runnable documentation commands inside the uv project environment."""

from __future__ import annotations

import json
import re
from pathlib import Path

from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog
from every_eval_ever.trace_types import TraceLog
from every_eval_ever.validator.validation_core import REGISTERED_CHECKS

REPO_ROOT = Path(__file__).resolve().parents[1]

COMMAND_PATTERNS = {
    'python': re.compile(r'\bpython3?\s+(?:-m\b|-c\b|[^\s`]+\.py\b)'),
    'pip install': re.compile(r'\bpip3?\s+install\b'),
    'pytest': re.compile(r'\bpytest\s+(?:-[^\s`]+|[^\s`]+)'),
    'ruff check': re.compile(r'\bruff\s+check\b'),
    'datamodel-codegen': re.compile(r'\bdatamodel-codegen\b'),
}


def documentation_paths() -> list[Path]:
    """Return committed documentation surfaces that contain runnable commands."""
    paths = {
        REPO_ROOT / 'AGENTS.md',
        REPO_ROOT / 'CONTRIBUTING.md',
        REPO_ROOT / 'README.md',
    }
    for root in (
        REPO_ROOT / '.agents',
        REPO_ROOT / '.github',
        REPO_ROOT / 'every_eval_ever',
        REPO_ROOT / 'tests' / 'data',
    ):
        paths.update(root.rglob('*.md'))
    return sorted(path for path in paths if path.is_file())


def test_documented_commands_use_uv() -> None:
    """Reject bare Python and project-tool commands in documentation."""
    violations: list[str] = []
    for path in documentation_paths():
        for line_number, line in enumerate(
            path.read_text(encoding='utf-8').splitlines(), start=1
        ):
            lowered = line.lower()
            for command, pattern in COMMAND_PATTERNS.items():
                for match in pattern.finditer(lowered):
                    prefix = lowered[: match.start()]
                    uses_uv = (
                        'uv run' in prefix
                        if command != 'pip install'
                        else 'uv ' in prefix
                    )
                    if not uses_uv:
                        relative_path = path.relative_to(REPO_ROOT)
                        violations.append(
                            f'{relative_path}:{line_number}: bare {command}: '
                            f'{line.strip()}'
                        )

    assert not violations, (
        'Run documented project commands through uv:\n' + '\n'.join(violations)
    )


_JSON_FENCE_RE = re.compile(r'```json\s*\n(.*?)```', re.DOTALL)


def test_readme_standalone_json_examples_validate() -> None:
    """Every complete JSON object example in README.md must match the 0.4.0 schemas."""
    readme = (REPO_ROOT / 'README.md').read_text(encoding='utf-8')
    validated = 0
    for match in _JSON_FENCE_RE.finditer(readme):
        snippet = match.group(1).strip()
        if not snippet.startswith('{'):
            continue
        payload = json.loads(snippet)
        assert isinstance(payload, dict)
        if 'trace' in payload:
            TraceLog.model_validate(payload)
        elif 'sample_id' in payload:
            InstanceLevelEvaluationLog.model_validate(payload)
        else:
            EvaluationLog.model_validate(payload)
        validated += 1

    assert validated >= 3, (
        f'Expected at least 3 standalone JSON examples in README.md, found {validated}'
    )


def test_datastore_gate_doc_covers_registered_checks() -> None:
    """Keep reference/datastore-gate.md aligned with REGISTERED_CHECKS."""
    gate_doc = (
        REPO_ROOT
        / '.agents'
        / 'skills'
        / 'eee-dataset-conversion'
        / 'reference'
        / 'datastore-gate.md'
    ).read_text(encoding='utf-8')

    # Every registered check name maps to a keyword/symbol documented in the gate doc.
    expected_markers = {
        'path structure': 'check_path_structure',
        'companion file': 'check_companion_exists',
        'aggregate file': 'check_instance_companion',
        'sample id redaction': 'check_sample_id_redaction',
        'traces file': 'check_traces_companion_exists',
        'rollout identity': 'check_rollout_identity',
        'trace media paths': 'media',
        'score metadata': 'check_score_metadata',
        'participant roster': 'roster_errors',
        'model deployment': 'check_model_deployment',
        'removed fields': 'removed',
        'model identity path': 'check_model_identity_path',
    }
    missing = [
        check.name
        for check in REGISTERED_CHECKS
        if check.name not in expected_markers
        or expected_markers[check.name].lower() not in gate_doc.lower()
    ]
    assert not missing, (
        'Update .agents/skills/eee-dataset-conversion/reference/datastore-gate.md '
        f'for registered check(s): {missing}'
    )

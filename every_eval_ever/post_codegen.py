"""
Post-codegen patches for every_eval_ever/eval_types.py, every_eval_ever/instance_level_types.py and every_eval_ever/trace_types.py.

Run after datamodel-codegen to re-apply model validators that codegen cannot generate.

Usage:
    uv run datamodel-codegen --input every_eval_ever/schemas/eval.schema.json --output every_eval_ever/eval_types.py ...
    uv run datamodel-codegen --input every_eval_ever/schemas/instance_level_eval.schema.json --output every_eval_ever/instance_level_types.py ...
    uv run datamodel-codegen --input every_eval_ever/schemas/trace.schema.json --output every_eval_ever/trace_types.py ...
    uv run python -m every_eval_ever.post_codegen
    uv run python -m every_eval_ever.post_codegen --repo-root /path/to/repository
"""

import argparse
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Patch definitions
# Each patch targets a specific file + class and appends a validator method.
# ---------------------------------------------------------------------------

PATCHES = [
    {
        'file': 'every_eval_ever/instance_level_types.py',
        'import_add': ['SerializerFunctionWrapHandler', 'model_serializer'],
        'class_name': 'Evaluation',
        'marker': 'def keep_null_score',
        'validator': """
    # --- serializer (added by every_eval_ever.post_codegen) ---

    @model_serializer(mode="wrap")
    def keep_null_score(self, handler: SerializerFunctionWrapHandler):
        # score is required even when null, so exclude_none must not drop it.
        data = handler(self)
        if isinstance(data, dict):
            data.setdefault("score", self.score)
        return data
""",
    },
    {
        'file': 'every_eval_ever/instance_level_types.py',
        'import_add': 'model_validator',
        'class_name': 'InstanceLevelEvaluationLog',
        'marker': 'def validate_interaction_type_consistency',
        'validator': """
    # --- validators (added by every_eval_ever.post_codegen) ---

    @model_validator(mode="before")
    @classmethod
    def reject_removed_transcript_fields(cls, data):
        if isinstance(data, dict):
            if "messages" in data:
                raise ValueError(
                    "messages was removed in 0.4.0: the transcript of a "
                    "multi_turn or agentic sample is its row in the traces "
                    "file (<uuid>_traces.jsonl)"
                )
            for item in data.get("answer_attribution") or []:
                if isinstance(item, dict) and item.get("trajectory_id") is not None and (
                    type(item.get("step_id")) is not int or item["step_id"] < 1
                ):
                    raise ValueError("trajectory_id requires a positive step_id")
                if isinstance(item, dict) and "turn_idx" in item:
                    raise ValueError(
                        "answer_attribution[].turn_idx was removed in 0.4.0: "
                        "use step_id, the trace step the value was extracted "
                        "from, or omit it when the value comes from output"
                    )
        return data

    @model_validator(mode="after")
    def validate_interaction_type_consistency(self):
        if (
            self.interaction_type == InteractionType.single_turn
            and self.output is None
        ):
            raise ValueError("single_turn interaction_type requires output")
        return self

    @model_validator(mode="after")
    def validate_unscored_attempt_has_error(self):
        if self.evaluation.score is None and not self.error:
            raise ValueError(
                "evaluation.score is null, so error must say why the attempt "
                "produced no score"
            )
        return self
""",
    },
    {
        'file': 'every_eval_ever/eval_types.py',
        'import_add': 'model_validator',
        'class_name': 'ModelInfo',
        'marker': 'def default_model_metadata',
        'validator': """
    # --- validator (added by every_eval_ever.post_codegen) ---

    @model_validator(mode="after")
    def default_model_metadata(self):
        '''Emit compatibility placeholders for the new model metadata axes.'''
        details = dict(self.additional_details or {})
        details.setdefault("deployment_type", "unknown")
        details.setdefault("model_availability", "unknown")
        allowed = {
            "deployment_type": {
                "self_deployed", "externally_managed", "unknown"
            },
            "model_availability": {
                "open_weights", "closed_weights", "unknown"
            },
        }
        for name, values in allowed.items():
            if details[name] not in values:
                raise ValueError(
                    f"{name} must be one of {sorted(values)}, "
                    f"got {details[name]!r}"
                )
        self.additional_details = details
        return self
""",
    },
    {
        'file': 'every_eval_ever/eval_types.py',
        'import_add': [
            'model_validator',
            'field_serializer',
            'field_validator',
        ],
        'class_name': 'MetricConfig',
        'marker': 'def validate_score_type_requirements',
        'validator': """
    # --- validators (added by every_eval_ever.post_codegen) ---

    @field_validator("min_score", "max_score", mode="before")
    @classmethod
    def validate_bound_wire_type(cls, value):
        if value == "Infinity":
            return float("inf")
        if value == "-Infinity":
            return float("-inf")
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                "metric bounds must be JSON numbers or the exact strings "
                "'Infinity'/'-Infinity'"
            )
        return value

    @model_validator(mode="after")
    def validate_score_type_requirements(self):
        if self.score_type == ScoreType.levels:
            if self.level_names is None:
                raise ValueError("score_type 'levels' requires level_names")
            if self.has_unknown_level is None:
                raise ValueError("score_type 'levels' requires has_unknown_level")
        elif self.score_type == ScoreType.continuous:
            if self.min_score is None:
                raise ValueError("score_type 'continuous' requires min_score")
            if self.max_score is None:
                raise ValueError("score_type 'continuous' requires max_score")
        for name in ('min_score', 'max_score'):
            value = getattr(self, name)
            if value is not None and value != value:
                raise ValueError(f'{name} must not be NaN')
        return self

    @field_serializer('min_score', 'max_score', when_used='json')
    def _serialize_bound(self, value):
        if value == float('inf'):
            return 'Infinity'
        if value == float('-inf'):
            return '-Infinity'
        return value
""",
    },
    {
        'file': 'every_eval_ever/trace_types.py',
        'import_add': 'model_validator',
        'class_name': 'AtifSubagentTrajectoryRef',
        'marker': 'def validate_is_resolvable',
        'validator': """
    # --- validator (added by every_eval_ever.post_codegen) ---

    @model_validator(mode="after")
    def validate_is_resolvable(self):
        if self.trajectory_id is None and self.trajectory_path is None:
            raise ValueError(
                "subagent_trajectory_ref must set trajectory_id (embedded) "
                "or trajectory_path (external file); session_id alone does "
                "not resolve"
            )
        return self
""",
    },
    {
        'file': 'every_eval_ever/trace_types.py',
        'import_add': 'model_validator',
        'class_name': 'AtifContentPart',
        'marker': 'def validate_content_type',
        'validator': """
    # --- validator (added by every_eval_ever.post_codegen) ---

    @model_validator(mode="after")
    def validate_content_type(self):
        kind = self.type.value
        if self.type == AtifContentType.text:
            if self.text is None:
                raise ValueError("'text' is required when type='text'")
            if self.source is not None:
                raise ValueError("'source' is not allowed when type='text'")
            return self
        if self.source is None:
            raise ValueError(f"'source' is required when type='{kind}'")
        if self.text is not None:
            raise ValueError(f"'text' is not allowed when type='{kind}'")
        expected = (
            AtifImageSource
            if self.type == AtifContentType.image
            else AtifAudioSource
        )
        if not isinstance(self.source, expected):
            raise ValueError(
                f"type='{kind}' requires a matching source, but the source's "
                f"media_type is {self.source.media_type.value!r}"
            )
        return self
""",
    },
    {
        'file': 'every_eval_ever/trace_types.py',
        'import_add': ['model_validator', 'field_validator'],
        'class_name': 'AtifStep',
        'marker': 'def validate_agent_only_fields',
        'validator': """
    # --- validators (added by every_eval_ever.post_codegen) ---

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value):
        if value is not None:
            try:
                datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(f"invalid ISO 8601 timestamp: {exc}") from exc
        return value

    @model_validator(mode="after")
    def validate_agent_only_fields(self):
        if self.source != AtifStepSource.agent:
            for name in (
                "model_name",
                "reasoning_effort",
                "reasoning_content",
                "tool_calls",
                "metrics",
            ):
                if getattr(self, name) is not None:
                    raise ValueError(
                        f"'{name}' is only applicable when source is 'agent', "
                        f"but source is '{self.source.value}'"
                    )
        elif self.llm_call_count == 0:
            for name in ("metrics", "reasoning_content"):
                if getattr(self, name) is not None:
                    raise ValueError(
                        f"'{name}' must be absent when llm_call_count is 0 "
                        "(deterministic dispatch on an agent step)"
                    )
        return self
""",
    },
    {
        'file': 'every_eval_ever/trace_types.py',
        'import_add': 'model_validator',
        'class_name': 'AtifTrajectory',
        'marker': 'def validate_step_ids',
        'validator': """
    # --- validators (added by every_eval_ever.post_codegen) ---

    @model_validator(mode="after")
    def validate_step_ids(self):
        for index, step in enumerate(self.steps):
            if step.step_id != index + 1:
                raise ValueError(
                    f"steps[{index}].step_id: expected {index + 1} "
                    f"(sequential from 1), got {step.step_id}"
                )
        return self

    @model_validator(mode="after")
    def validate_tool_call_references(self):
        for step in self.steps:
            if step.observation is None:
                continue
            tool_call_ids = {call.tool_call_id for call in step.tool_calls or []}
            for result in step.observation.results:
                if (
                    result.source_call_id is not None
                    and result.source_call_id not in tool_call_ids
                ):
                    raise ValueError(
                        "observation result references source_call_id "
                        f"{result.source_call_id!r}, which is not among step "
                        f"{step.step_id}'s tool_calls"
                    )
        return self

    @model_validator(mode="after")
    def validate_embedded_subagent_trajectory_ids(self):
        seen = set()
        for index, sub in enumerate(self.subagent_trajectories or []):
            if sub.trajectory_id is None:
                raise ValueError(
                    f"subagent_trajectories[{index}].trajectory_id is "
                    "required on an embedded subagent trace"
                )
            if sub.trajectory_id in seen:
                raise ValueError(
                    f"subagent_trajectories[{index}].trajectory_id "
                    f"{sub.trajectory_id!r} is not unique within "
                    "subagent_trajectories"
                )
            seen.add(sub.trajectory_id)
        for step in self.steps:
            results = step.observation.results if step.observation else []
            for result in results:
                for ref in result.subagent_trajectory_ref or []:
                    if (
                        ref.trajectory_path is None
                        and ref.trajectory_id not in seen
                    ):
                        raise ValueError(
                            f"step {step.step_id}: subagent_trajectory_ref "
                            f"trajectory_id {ref.trajectory_id!r} matches no "
                            "entry of this trajectory's subagent_trajectories"
                        )
        return self
""",
    },
]

MODULE_IMPORT_PATCHES = {
    'every_eval_ever/trace_types.py': 'from datetime import datetime',
}

GENERATED_FIELD_PATCHES = [
    {
        'file': 'every_eval_ever/eval_types.py',
        'class_name': 'ModelInfo',
        'field_name': 'additional_details',
        'replacement': """    additional_details: dict[str, str] | None = Field(
        None,
        description='Additional parameters (key-value pairs, all values must be strings)',
    )""",
    },
    {
        'file': 'every_eval_ever/eval_types.py',
        'class_name': 'MetricConfig',
        'field_name': 'min_score',
        'replacement': """    min_score: float | None = Field(
        None,
        description='Minimum possible score for a continuous metric. Use -inf if unbounded below; null means not provided.',
    )""",
    },
    {
        'file': 'every_eval_ever/eval_types.py',
        'class_name': 'MetricConfig',
        'field_name': 'max_score',
        'replacement': """    max_score: float | None = Field(
        None,
        description='Maximum possible score for a continuous metric. Use inf if unbounded above; null means not provided.',
    )""",
    },
]

REMOVED_GENERATED_CLASSES = {
    'every_eval_ever/eval_types.py': [
        'AdditionalDetails',
        'DeploymentType',
        'MaxScore',
        'MinScore',
        'ModelAvailability',
    ]
}

# ---------------------------------------------------------------------------
# Discriminator patch for source_data union in EvaluationResult
# ---------------------------------------------------------------------------

DISCRIMINATOR_PATCH = {
    'file': 'every_eval_ever/eval_types.py',
    'target_line': '    source_data: SourceDataUrl | SourceDataHf | SourceDataPrivate = Field(',
    'replacement': '    source_data: Annotated[SourceDataUrl | SourceDataHf | SourceDataPrivate, Discriminator("source_type")] = Field(',
    'imports': ['Annotated', 'Discriminator'],
}


def add_import(content: str, symbol: str) -> str:
    """Add a symbol to the pydantic import line if not already present."""
    block_match = re.search(
        r'from pydantic import \(\n(?P<body>.*?)\n\)',
        content,
        re.DOTALL,
    )
    if block_match:
        imports = [
            line.strip().removesuffix(',')
            for line in block_match.group('body').splitlines()
            if line.strip()
        ]
        if symbol in imports:
            return content
        imports.append(symbol)
        body = ''.join(
            f'    {item},\n' for item in sorted(set(imports))
        ).rstrip()
        replacement = f'from pydantic import (\n{body}\n)'
        return (
            content[: block_match.start()]
            + replacement
            + content[block_match.end() :]
        )

    line_match = re.search(r'from pydantic import (.+)', content)
    if line_match is None:
        raise ValueError('pydantic import not found')
    imports = [item.strip() for item in line_match.group(1).split(',')]
    if symbol in imports:
        return content
    imports.append(symbol)
    replacement = 'from pydantic import ' + ', '.join(sorted(set(imports)))
    return (
        content[: line_match.start()]
        + replacement
        + content[line_match.end() :]
    )


def append_to_last_class_field(
    content: str, class_name: str, validator_code: str
) -> str:
    """Append validator code after the last field of a class, before the next class or EOF."""
    # Find the class definition
    class_pattern = rf'^class {class_name}\(.*?\):'
    class_match = re.search(class_pattern, content, re.MULTILINE)
    if not class_match:
        raise ValueError(f'Class {class_name} not found')

    class_start = class_match.start()

    # Find the next class definition or EOF after this class
    next_class = re.search(
        r'^\nclass ', content[class_start + 1 :], re.MULTILINE
    )
    if next_class:
        insert_pos = class_start + 1 + next_class.start()
    else:
        insert_pos = len(content)

    # Insert validator before the next class (or at EOF), replacing trailing whitespace
    before = content[:insert_pos].rstrip('\n')
    after = content[insert_pos:]

    return before + '\n' + validator_code + after


def replace_class_field(content: str, patch: dict) -> str:
    """Replace one generated field without depending on its generated type."""
    class_match = re.search(
        rf'^class {patch["class_name"]}\(.*?\):',
        content,
        re.MULTILINE,
    )
    if class_match is None:
        raise ValueError(f'class {patch["class_name"]} not found')
    next_class = re.search(
        r'^\nclass ', content[class_match.end() :], re.MULTILINE
    )
    class_end = (
        class_match.end() + next_class.start()
        if next_class is not None
        else len(content)
    )
    class_body = content[class_match.end() : class_end]
    field_pattern = re.compile(
        rf'^    {patch["field_name"]}:.*?'
        r'(?=^    (?:[A-Za-z_]\w*\s*:|@|#)|\Z)',
        re.MULTILINE | re.DOTALL,
    )
    replaced, count = field_pattern.subn(
        patch['replacement'] + '\n\n', class_body, count=1
    )
    if count != 1:
        raise ValueError(
            f'{patch["class_name"]}.{patch["field_name"]} field not found'
        )
    return content[: class_match.end()] + replaced + content[class_end:]


def resolve_repository_root(repo_root: Path | None = None) -> Path:
    """Resolve and validate the repository root used for generated files."""
    root = (repo_root or Path.cwd()).resolve()
    package_dir = root / 'every_eval_ever'
    if not package_dir.is_dir():
        raise ValueError(
            f'Not an Every Eval Ever repository root: {root}. '
            'Expected an every_eval_ever/ package directory.'
        )
    return root


def repository_path(repo_root: Path, relative_path: str) -> Path:
    """Resolve a generated-file path while keeping it inside the repository."""
    root = resolve_repository_root(repo_root)
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f'Generated path escapes repository root: {relative_path}') from exc
    return path


def apply_generated_field_patch(patch: dict, repo_root: Path) -> None:
    path = repository_path(repo_root, patch['file'])
    content = replace_class_field(path.read_text(), patch)
    path.write_text(content)
    print(
        f'  {patch["file"]}: patched '
        f'{patch["class_name"]}.{patch["field_name"]}'
    )


def remove_generated_classes(
    file: str, class_names: list[str], repo_root: Path
) -> None:
    """Remove helper enums/models made obsolete by generated field patches."""
    path = repository_path(repo_root, file)
    content = path.read_text()
    for class_name in class_names:
        class_pattern = re.compile(
            rf'^class {class_name}\(.*?(?=^\nclass |\Z)',
            flags=re.MULTILINE | re.DOTALL,
        )
        class_match = class_pattern.search(content)
        if class_match is None:
            continue
        without_class = (
            content[: class_match.start()] + content[class_match.end() :]
        )
        if re.search(rf'\b{class_name}\b', without_class):
            continue
        content = without_class
    path.write_text(content)
    print(f'  {file}: removed obsolete generated helper classes')


def patch_file(patch: dict, repo_root: Path) -> None:
    path = repository_path(repo_root, patch['file'])
    content = path.read_text()

    if patch['marker'] in content:
        print(f'  {patch["file"]}: already patched, skipping')
        return

    imports = patch['import_add']
    for symbol in [imports] if isinstance(imports, str) else imports:
        content = add_import(content, symbol)
    content = append_to_last_class_field(
        content, patch['class_name'], patch['validator']
    )

    path.write_text(content)
    print(f'  {patch["file"]}: patched {patch["class_name"]}')


def apply_discriminator_patch(patch: dict, repo_root: Path) -> None:
    """Add Discriminator annotation to a union field for better error messages."""
    path = repository_path(repo_root, patch['file'])
    content = path.read_text()

    # Ruff may expand the replacement across several lines, so detect the
    # resulting annotation structurally instead of relying on exact formatting.
    discriminator_pattern = re.compile(
        r'source_data:\s*Annotated\[\s*'
        r'SourceDataUrl\s*\|\s*SourceDataHf\s*\|\s*SourceDataPrivate\s*,'
        r'\s*Discriminator\([\'"]source_type[\'"]\)',
        re.DOTALL,
    )
    if discriminator_pattern.search(content):
        print(f'  {patch["file"]}: discriminator already patched, skipping')
        return

    # Add imports
    for symbol in patch['imports']:
        if symbol == 'Annotated':
            if 'from typing import' in content:
                if 'Annotated' not in content:
                    content = content.replace(
                        'from typing import ',
                        'from typing import Annotated, ',
                    )
            else:
                # Add typing import after pydantic import
                content = content.replace(
                    'from pydantic import ',
                    'from typing import Annotated\nfrom pydantic import ',
                )
        elif symbol == 'Discriminator':
            content = add_import(content, 'Discriminator')

    # Replace the target line
    target_line = patch['target_line']
    occurrences = content.count(target_line)
    if occurrences == 0:
        raise ValueError(
            f'Target line for discriminator patch not found in {patch["file"]}'
        )
    if occurrences > 1:
        print(
            f'  {patch["file"]}: warning: multiple ({occurrences}) occurrences of '
            'target line found; patching all occurrences'
        )

    content = content.replace(target_line, patch['replacement'])
    path.write_text(content)
    print(f'  {patch["file"]}: patched source_data with Discriminator')


def omit_absent_peer_fields(root: Path) -> None:
    """Do not add null extension fields to an unmodified legacy wire record."""
    for name, fields in {
        'eval_types.py': {'participants': 1},
        'instance_level_types.py': {'trajectory_id': 1, 'agent_id': 2},
        'trace_types.py': {'agent_id': 1},
    }.items():
        path = repository_path(root, 'every_eval_ever/' + name)
        original = content = path.read_text()
        for field, expected in fields.items():
            # Each addition is an optional Field with default None. Limit the
            # edit to its declaration; never affect ATIF trajectory_id.
            pattern = rf'(?m)(^    {field}: [^\n]* = Field\(\s*None,)'
            marker = 'exclude_if=lambda v: v is None,'

            def insert(match):
                if marker in content[match.end() : match.end() + 64]:
                    return match.group()
                return match.group() + '\n        ' + marker

            content, n = re.subn(pattern, insert, content)
            if n != expected:
                raise ValueError(
                    f'{name}: expected {expected} optional {field} field(s), found {n}'
                )
        if content != original:
            path.write_text(content)


def add_module_import(file: str, import_line: str, repo_root: Path) -> None:
    """Add a module-level import the appended validators rely on."""
    path = repository_path(repo_root, file)
    content = path.read_text()
    if re.search(rf'^{re.escape(import_line)}$', content, re.MULTILINE):
        return
    anchor = 'from enum import Enum\n'
    if anchor not in content:
        raise ValueError(f'import anchor not found in {file}')
    path.write_text(content.replace(anchor, f'{import_line}\n{anchor}', 1))
    print(f'  {file}: added {import_line!r}')


def main(argv: list[str] | None = None, *, repo_root: Path | None = None) -> None:
    parser = argparse.ArgumentParser(
        description='Apply maintained patches to generated Pydantic models.'
    )
    parser.add_argument(
        '--repo-root',
        type=Path,
        help=(
            'Validated repository root containing every_eval_ever/. '
            'Defaults to the current directory.'
        ),
    )
    args = parser.parse_args(argv)
    root = resolve_repository_root(repo_root or args.repo_root)
    print('Applying post-codegen patches...')
    for patch in GENERATED_FIELD_PATCHES:
        apply_generated_field_patch(patch, root)
    for file, class_names in REMOVED_GENERATED_CLASSES.items():
        remove_generated_classes(file, class_names, root)
    for patch in PATCHES:
        patch_file(patch, root)
    for file, import_line in MODULE_IMPORT_PATCHES.items():
        add_module_import(file, import_line, root)
    apply_discriminator_patch(DISCRIMINATOR_PATCH, root)
    omit_absent_peer_fields(root)
    print('Done.')


if __name__ == '__main__':
    main()
